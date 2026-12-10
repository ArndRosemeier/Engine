//! Loose cloth that hangs, swings and gives way to the limbs: the parts of
//! a dressed character's garments that do not lie on the underlying surface
//! (a tunic's skirt, a robe, a hem, a cloak) move as XPBD cloth, pinned where
//! they meet fitted fabric, bounded by per-particle Max-Distance and Backstop
//! spheres around the animated skinned pose, tethered by Long-Range
//! Attachments, and kept out of tapered limb/torso capsules
//! ([`crate::anim::Collider`]).
//!
//! [`ClothRig::of`] finds the loose cloth of a dressed model (what dressing
//! marked with [`SkinMesh::push`]); a [`Cloth`] is one character's cloth in
//! motion: [`Cloth::step`] it once per frame with the pose, and read where
//! each loose vertex and its normal are via [`Cloth::write_particles`].

use crate::anim::{posed_colliders_into, AnimatedModel, Collider, PosedCollider, SkinMesh};
use crate::dress::{skin_vertex, Layered};
use glam::{Mat4, Vec3};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// How the cloth behaves.
#[derive(Clone, Copy, Debug)]
pub struct ClothStyle {
    /// XPBD constraint iterations per substep (default 3; Long-Range
    /// Attachment tethers prevent sag without high iteration counts).
    pub iterations: usize,
    /// Velocity kept per 60 Hz frame equivalent (1 never slows, 0 stops at once).
    pub damping: f32,
    /// Gravity (metres per second squared, model space, -Y down).
    pub gravity: f32,
    /// Hard upper cap (metres) on how far loose cloth may stray from its
    /// skinned pose.
    pub reach: f32,
    /// How much of a bend between second neighbours is kept (0 drapes like
    /// silk, 1 stands like card).
    pub bend: f32,
    /// Nominal substep duration (seconds).
    pub max_step: f32,
    /// How strongly loose cloth is drawn back to the shape it was made in
    /// (its skinned pose) per 60 Hz frame: keeps a skirt's cut, not a bell.
    pub shape: f32,
}

impl Default for ClothStyle {
    fn default() -> Self {
        ClothStyle {
            iterations: 3,
            damping: 0.94,
            gravity: 9.81,
            reach: 0.3,
            bend: 0.1,
            max_step: 1.0 / 120.0,
            shape: 0.05,
        }
    }
}

/// Fixed substeps per normal frame: eliminates substep-count flips at 120 Hz
/// boundaries and prevents frame-time death spirals on slow frames.
const FIXED_SUBSTEPS: usize = 2;

/// Maximum frame dt simulated in one call (seconds): bounds energy and work
/// on long frames / hitches.
const MAX_FRAME_DT: f32 = 1.0 / 30.0;

/// Maximum particle speed (m/s) carried across substeps.
const MAX_PARTICLE_SPEED: f32 = 8.0;

/// XPBD stretch compliance (m/N): tiny finite compliance keeps cloth crisp and
/// nearly inextensible while preventing hard fighting against colliders.
const STRETCH_COMPLIANCE: f32 = 2e-6;

/// Allowed geodesic slack factor on Long-Range Attachment tethers (3% drape).
const TETHER_SLACK: f32 = 1.03;

/// Tangential sliding friction applied when a particle collides with a capsule
/// or backstop sphere (0 = ice, 1 = sticky).
const COLLISION_FRICTION: f32 = 0.4;

/// How far (metres) cloth stays out from the surfaces under it besides its
/// layer's own gap: a triangle between two particles must clear them too.
const KEEP_OUT: f32 = 0.006;

/// Extra clearance (metres) added around tapered capsules (clamped by rest
/// clearance so cloth made tight at rest is never puffed out), ensuring triangle
/// chords clear curved limbs without expensive edge-vs-capsule solves.
const CAPSULE_MARGIN: f32 = 0.005;

/// Default radius (metres) of per-particle backstop spheres (matches typical
/// limb/torso curvature so backstops curve naturally behind the cloth).
const BACKSTOP_RADIUS: f32 = 0.08;

/// How strongly a partly pinned point is drawn to its skinned pose per 60 Hz
/// frame (times how pinned it is).
const PIN: f32 = 0.25;

/// How far (metres) beyond a limb's capsule cloth counts as near it for a step.
const NEAR_LIMB: f32 = 0.10;

/// How far (metres) cloth may be from loose cloth under it to rest on it.
const FOLLOW_REACH: f32 = 0.04;

/// How close (metres) cloth lies on what is under it to be held by it:
/// fully within this, free from twice this out.
pub(crate) const ON_LAYER: f32 = 0.015;

/// How far (metres) cloth carried by the cloth under it stays over it
/// besides the gap it was made with.
const FOLLOW_GAP: f32 = 0.002;

/// Easing steps when starting directly from rest pose into a non-rest pose.
const WARM_UP: usize = 8;

/// How far (metres) round a particle at rest lower-layer surfaces are checked
/// when baking backstop sphere clearance.
const UNDER_REACH: f32 = 0.10;

/// One mesh's loose cloth.
#[derive(Clone, Debug)]
struct ClothMesh {
    mesh: usize,
    /// Per particle: the particles of inner loose cloth (earlier in the rig)
    /// that carry it, with `(cloth_mesh_idx, particle_idx, weight, depth)`.
    follow: Vec<Vec<(u32, u32, f32, f32)>>,
    /// Triangles between particles (as drawn), for the cloth's normals.
    tris: Vec<[u32; 3]>,
    /// Whether the triangles wind against the mesh's normals.
    flip: bool,
    /// Each particle's mesh vertex (one per place: seam twins share one).
    vertex: Vec<u32>,
    /// How loose each particle is (0 pinned to its skinned pose, 1 free).
    free: Vec<f32>,
    /// How far beyond the limbs' capsules each particle is kept (metres).
    beyond: Vec<f32>,
    /// Each mesh vertex's particle, for the vertices that have one.
    of_vertex: HashMap<u32, u32>,
    /// Edges between particles with their rest length.
    edges: Vec<(u32, u32, f32)>,
    /// Second neighbours (across a triangle pair) with their rest length.
    bends: Vec<(u32, u32, f32)>,
    /// Per particle: maximum distance (metres) from its animated skinned pose
    /// (`0` at pinned vertices, ramping smoothly with geodesic distance).
    max_dist: Vec<f32>,
    /// Per particle: inward clearance (metres) behind `p_skin` along `-n_skin`
    /// before hitting the backstop sphere.
    backstop_dist: Vec<f32>,
    /// Per particle: backstop sphere radius (`0` disables backstop in open air).
    backstop_radius: Vec<f32>,
    /// Per particle: nearest pinned particle index (`u32::MAX` if none) for
    /// Long-Range Attachment (tether) constraints.
    tether_anchor: Vec<u32>,
    /// Per particle: geodesic distance (metres) to `tether_anchor`.
    tether_len: Vec<f32>,
    /// Per particle and collider (`i * nc + c`): rest-pose signed distance to
    /// the tapered capsule surface. A limb never pushes cloth further out than
    /// where it was made at rest.
    clear: Vec<f32>,
}

/// The loose cloth of one dressed model: what to simulate, shared by every
/// character wearing it.
#[derive(Clone, Debug, Default)]
pub struct ClothRig {
    meshes: Vec<ClothMesh>,
}

impl ClothRig {
    /// The loose cloth of `model`: vertices dressing marked as giving way
    /// ([`SkinMesh::push`] above 0), with the ring of vertices round them
    /// that hold them (pinned).
    /// `layers` are the model's skin and garment meshes with their layers
    /// (as dressing returns them): used once at bake time to compute
    /// per-particle backstop clearances and inner-cloth riding weights.
    pub fn of(model: &AnimatedModel, layers: &[Layered]) -> Self {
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
        let layer_of: HashMap<usize, f32> = layers.iter().map(|l| (l.mesh, l.layer)).collect();
        for l in layers {
            let m = &model.meshes[l.mesh];
            for (v, p) in m.positions.iter().enumerate() {
                cells.entry(key(*p)).or_default().push(points.len() as u32);
                points.push((l.mesh, v as u32));
                point_layer.push(l.layer);
            }
        }
        let rest_caps: Vec<PosedCollider> = model
            .colliders
            .iter()
            .take(crate::anim::MAX_COLLIDERS)
            .map(|c| PosedCollider {
                a: c.a,
                b: c.b,
                r_a: c.radius_a,
                r_b: c.radius_b,
            })
            .collect();
        let mut meshes = vec![];
        for (mi, m) in model.meshes.iter().enumerate() {
            if m.push.iter().all(|p| p[0] <= 0.0) {
                continue;
            }
            let Some(mut c) = cloth_mesh(mi, m) else {
                continue;
            };
            let mine = layer_of.get(&mi).copied().unwrap_or(f32::MAX);
            c.clear.reserve(c.vertex.len() * rest_caps.len());
            for (i, &v) in c.vertex.iter().enumerate() {
                let p = m.positions[v as usize];
                let n_p = m.normals[v as usize].normalize_or_zero();
                let (cx, cy, cz) = key(p);
                let mut min_inward = f32::MAX;
                for x in cx - 1..=cx + 1 {
                    for y in cy - 1..=cy + 1 {
                        for z in cz - 1..=cz + 1 {
                            for &k in cells.get(&(x, y, z)).map_or(&[][..], |l| l.as_slice()) {
                                if point_layer[k as usize] >= mine {
                                    continue;
                                }
                                let (si, sv) = points[k as usize];
                                let sm = &model.meshes[si];
                                let (q, n_q) = (sm.positions[sv as usize], sm.normals[sv as usize]);
                                let d = p - q;
                                let dist2 = d.length_squared();
                                if dist2 >= UNDER_REACH * UNDER_REACH {
                                    continue;
                                }
                                // Lower-layer point underneath/behind `p`.
                                let h_q = d.dot(n_q);
                                if h_q < -0.005 {
                                    continue;
                                }
                                let inward = if n_p.length_squared() > 0.5 {
                                    let inw = d.dot(n_p);
                                    if inw < -0.005 {
                                        continue;
                                    }
                                    let lat = (d - n_p * inw).length();
                                    if lat > 0.035 + 0.5 * inw.abs() {
                                        continue;
                                    }
                                    inw.max(0.0)
                                } else {
                                    h_q.max(0.0)
                                };
                                min_inward = min_inward.min(inward);
                            }
                        }
                    }
                }
                if min_inward < f32::MAX {
                    let keep = c.beyond[i] + KEEP_OUT;
                    c.backstop_dist[i] = (min_inward - keep).max(0.0);
                    c.backstop_radius[i] = BACKSTOP_RADIUS;
                }
                for col in &rest_caps {
                    let (sd, _) = tapered_capsule_sd_and_normal(p, *col, n_p);
                    c.clear.push(sd);
                }
            }
            meshes.push((mine, c));
        }
        // Inner layers first: each rests on what is under it.
        meshes.sort_by(|a, b| a.0.total_cmp(&b.0));
        let layers_of: Vec<f32> = meshes.iter().map(|m| m.0).collect();
        let mut meshes: Vec<ClothMesh> = meshes.into_iter().map(|(_, c)| c).collect();
        let index_of: HashMap<usize, usize> = meshes
            .iter()
            .enumerate()
            .map(|(k, c)| (c.mesh, k))
            .collect();
        let rest_normals: Vec<Vec<Vec3>> = meshes
            .iter()
            .map(|c| {
                let m = &model.meshes[c.mesh];
                let at: Vec<Vec3> = c.vertex.iter().map(|&v| m.positions[v as usize]).collect();
                let mut n = vec![Vec3::ZERO; at.len()];
                particle_normals_into(&at, &c.tris, c.flip, &mut n);
                n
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
            // Recompute geodesic max_dist / tethers if inner-layer clamping pinned more vertices.
            recompute_geodesic_constraints(c);
        }
        ClothRig { meshes }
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
    /// [`Cloth::write_particles`] / [`Cloth::write_positions`] (empty for a
    /// mesh without cloth).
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

/// Computes per-particle geodesic distance from the pinned boundary (`free == 0`),
/// setting `max_dist`, `tether_anchor`, and `tether_len` via multi-source Dijkstra.
fn recompute_geodesic_constraints(cm: &mut ClothMesh) {
    let n = cm.vertex.len();
    let mut adj: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
    for &(a, b, rest) in &cm.edges {
        adj[a as usize].push((b, rest));
        adj[b as usize].push((a, rest));
    }
    let mut dist = vec![f32::INFINITY; n];
    let mut anchor = vec![u32::MAX; n];
    // Quantize distances in micrometres for deterministic BinaryHeap ordering.
    let mut heap: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::new();
    for i in 0..n {
        if cm.free[i] <= 0.0 {
            dist[i] = 0.0;
            anchor[i] = i as u32;
            heap.push(Reverse((0, i as u32)));
        }
    }
    while let Some(Reverse((d_um, u))) = heap.pop() {
        let u_idx = u as usize;
        let d_u = d_um as f32 * 1e-6;
        if d_u > dist[u_idx] + 1e-5 {
            continue;
        }
        let anc = anchor[u_idx];
        for &(v, w) in &adj[u_idx] {
            let nd = dist[u_idx] + w;
            let v_idx = v as usize;
            if nd + 1e-6 < dist[v_idx] {
                dist[v_idx] = nd;
                anchor[v_idx] = anc;
                let key_um = (nd * 1e6).min(u32::MAX as f32) as u32;
                heap.push(Reverse((key_um, v)));
            }
        }
    }
    cm.max_dist.resize(n, 0.0);
    cm.tether_anchor.resize(n, u32::MAX);
    cm.tether_len.resize(n, 0.0);
    for i in 0..n {
        let f = cm.free[i];
        if f <= 0.0 {
            cm.max_dist[i] = 0.0;
            cm.tether_anchor[i] = u32::MAX;
            cm.tether_len[i] = 0.0;
        } else if dist[i].is_finite() {
            cm.tether_anchor[i] = anchor[i];
            cm.tether_len[i] = dist[i];
            // Smooth ramp from 0 at pinned boundary with geodesic distance.
            cm.max_dist[i] = (dist[i] * 0.85).max(0.02 * f) * f;
        } else {
            cm.tether_anchor[i] = u32::MAX;
            cm.tether_len[i] = 0.0;
            cm.max_dist[i] = f32::MAX;
        }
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
        let ids: [Option<u32>; 3] = [
            of_vertex.get(&t[0]).copied(),
            of_vertex.get(&t[1]).copied(),
            of_vertex.get(&t[2]).copied(),
        ];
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
    edges.sort_by_key(|e| (e.0, e.1));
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
    let rest_pos: Vec<Vec3> = vertex.iter().map(|&v| m.positions[v as usize]).collect();
    let mut made = vec![Vec3::ZERO; rest_pos.len()];
    particle_normals_into(&rest_pos, &tris, false, &mut made);
    let agree: f32 = made
        .iter()
        .zip(&vertex)
        .map(|(n, &v)| n.dot(m.normals[v as usize]))
        .sum();
    let flip = agree < 0.0;
    let np = vertex.len();
    let mut cm = ClothMesh {
        mesh: mi,
        follow: vec![vec![]; np],
        tris,
        flip,
        vertex,
        free,
        beyond,
        of_vertex,
        edges,
        bends,
        max_dist: vec![0.0; np],
        backstop_dist: vec![0.0; np],
        backstop_radius: vec![0.0; np],
        tether_anchor: vec![u32::MAX; np],
        tether_len: vec![0.0; np],
        clear: vec![],
    };
    recompute_geodesic_constraints(&mut cm);
    Some(cm)
}

/// Reusable scratch buffers stored on [`Cloth`] so `advance()` performs zero
/// per-frame heap allocations.
#[derive(Clone, Debug, Default)]
struct ClothScratch {
    caps: Vec<PosedCollider>,
    from_caps: Vec<PosedCollider>,
    caps_was: Vec<PosedCollider>,
    caps_now: Vec<PosedCollider>,
    prep_was: Vec<PreppedCapsule>,
    prep_now: Vec<PreppedCapsule>,
    target: Vec<Vec3>,
    target_n: Vec<Vec3>,
    from_target: Vec<Vec3>,
    from_target_n: Vec<Vec3>,
    tgt: Vec<Vec3>,
    tgt_n: Vec<Vec3>,
    free: Vec<f32>,
    rides: Vec<bool>,
    sides: Vec<Vec3>,
    near: Vec<u32>,
    edge_lambda: Vec<f32>,
    bend_lambda: Vec<f32>,
    col_n: Vec<Vec3>,
    collided: Vec<bool>,
    eased_mats: Vec<Mat4>,
}

/// One character's cloth in motion.
#[derive(Clone, Debug)]
pub struct Cloth {
    rig: std::sync::Arc<ClothRig>,
    style: ClothStyle,
    /// Per mesh, per particle: where it is and where it was a substep ago
    /// (model space).
    now: Vec<Vec<Vec3>>,
    was: Vec<Vec<Vec3>>,
    started: bool,
    /// Previous substep duration `h` (seconds) for variable-`dt` Verlet
    /// velocity scaling (`0.0` right after reset/follow => zero launch).
    prev_h: f32,
    /// The limbs' tapered capsules at the last step (model space).
    last_caps: Vec<PosedCollider>,
    /// Each particle's skinned pose at the last step, per mesh.
    last_target: Vec<Vec<Vec3>>,
    /// Each particle's skinned outward normal at the last step, per mesh.
    last_target_n: Vec<Vec<Vec3>>,
    /// Each particle's simulated outward normal after the last step, per mesh.
    normals: Vec<Vec<Vec3>>,
    /// Reusable per-frame scratch buffers (zero steady-state allocations).
    scratch: ClothScratch,
}

impl Cloth {
    pub fn new(rig: std::sync::Arc<ClothRig>, style: ClothStyle) -> Self {
        let now: Vec<Vec<Vec3>> = rig
            .meshes
            .iter()
            .map(|m| vec![Vec3::ZERO; m.vertex.len()])
            .collect();
        let normals: Vec<Vec<Vec3>> = rig
            .meshes
            .iter()
            .map(|m| vec![Vec3::Y; m.vertex.len()])
            .collect();
        let max_p = rig.meshes.iter().map(|m| m.vertex.len()).max().unwrap_or(0);
        let max_e = rig.meshes.iter().map(|m| m.edges.len()).max().unwrap_or(0);
        let max_b = rig.meshes.iter().map(|m| m.bends.len()).max().unwrap_or(0);
        let max_c = crate::anim::MAX_COLLIDERS;
        let scratch = ClothScratch {
            caps: Vec::with_capacity(max_c),
            from_caps: Vec::with_capacity(max_c),
            caps_was: Vec::with_capacity(max_c),
            caps_now: Vec::with_capacity(max_c),
            prep_was: Vec::with_capacity(max_c),
            prep_now: Vec::with_capacity(max_c),
            target: Vec::with_capacity(max_p),
            target_n: Vec::with_capacity(max_p),
            from_target: Vec::with_capacity(max_p),
            from_target_n: Vec::with_capacity(max_p),
            tgt: Vec::with_capacity(max_p),
            tgt_n: Vec::with_capacity(max_p),
            free: Vec::with_capacity(max_p),
            rides: Vec::with_capacity(max_p),
            sides: Vec::with_capacity(max_p * max_c),
            near: Vec::with_capacity(max_p),
            edge_lambda: Vec::with_capacity(max_e),
            bend_lambda: Vec::with_capacity(max_b),
            col_n: Vec::with_capacity(max_p),
            collided: Vec::with_capacity(max_p),
            eased_mats: Vec::new(),
        };
        Cloth {
            was: now.clone(),
            now,
            rig,
            style,
            started: false,
            prev_h: 0.0,
            last_caps: Vec::with_capacity(max_c),
            last_target: Vec::new(),
            last_target_n: Vec::new(),
            normals,
            scratch,
        }
    }

    /// Moves the cloth on by `dt` seconds with the body in pose `mats`
    /// ([`crate::anim::sample_joint_matrices`]) of `model` (whose tapered
    /// colliders push it).
    pub fn step(&mut self, model: &AnimatedModel, mats: &[Mat4], dt: f32) {
        if !self.started {
            // Start from the rest pose (where the cloth was made, outside the
            // body) and ease into this pose so it never starts inside a limb.
            self.started = true;
            self.prev_h = 0.0;
            self.last_target.clear();
            self.last_target_n.clear();
            self.last_caps.clear();
            for (k, cm) in self.rig.meshes.iter().enumerate() {
                let m = &model.meshes[cm.mesh];
                for (i, &v) in cm.vertex.iter().enumerate() {
                    self.now[k][i] = m.positions[v as usize];
                    self.was[k][i] = m.positions[v as usize];
                }
                particle_normals_into(&self.now[k], &cm.tris, cm.flip, &mut self.normals[k]);
            }
            for j in 1..=WARM_UP {
                let t = j as f32 / WARM_UP as f32;
                let mut eased = std::mem::take(&mut self.scratch.eased_mats);
                eased.clear();
                eased.extend(mats.iter().map(|m| Mat4::IDENTITY * (1.0 - t) + *m * t));
                self.advance_with_substeps(model, &eased, 1.0 / 60.0, 1);
                self.scratch.eased_mats = eased;
            }
            return;
        }
        self.advance_with_substeps(model, mats, dt, FIXED_SUBSTEPS);
    }

    /// Puts the cloth where its skin weights carry it in pose `mats`, at
    /// rest, without simulating. A later [`Cloth::step`] continues smoothly
    /// from there with zero launch velocity (`prev_h = 0`).
    pub fn follow(&mut self, model: &AnimatedModel, mats: &[Mat4]) {
        for (k, cm) in self.rig.meshes.iter().enumerate() {
            let m = &model.meshes[cm.mesh];
            if self.last_target.len() <= k {
                self.last_target.resize(k + 1, Vec::new());
            }
            if self.last_target_n.len() <= k {
                self.last_target_n.resize(k + 1, Vec::new());
            }
            self.last_target[k].resize(cm.vertex.len(), Vec3::ZERO);
            self.last_target_n[k].resize(cm.vertex.len(), Vec3::Y);
            for (i, &v) in cm.vertex.iter().enumerate() {
                let (p, n) = skin_vertex(m, v as usize, mats);
                self.now[k][i] = p;
                self.was[k][i] = p;
                self.last_target[k][i] = p;
                self.last_target_n[k][i] = n;
            }
            particle_normals_into(&self.now[k], &cm.tris, cm.flip, &mut self.normals[k]);
        }
        self.started = true;
        self.prev_h = 0.0;
        posed_colliders_into(&model.colliders, mats, &mut self.last_caps);
    }

    fn advance_with_substeps(
        &mut self,
        model: &AnimatedModel,
        mats: &[Mat4],
        dt: f32,
        substeps: usize,
    ) {
        let dt = dt.clamp(0.0, MAX_FRAME_DT);
        if dt <= 1e-6 || substeps == 0 || self.rig.meshes.is_empty() {
            return;
        }
        let s = self.style;
        let iters = s.iterations.max(1);
        let h = dt / substeps as f32;
        let damp = s.damping.clamp(0.0, 1.0).powf(h * 60.0);
        let shape_alpha = 1.0 - (1.0 - s.shape.clamp(0.0, 1.0)).powf(h * 60.0);
        let pin_alpha = 1.0 - (1.0 - PIN).powf(h * 60.0);
        let max_disp = MAX_PARTICLE_SPEED * h;
        let max_disp2 = max_disp * max_disp;
        let inv_h2 = 1.0 / (h * h);
        let alpha_edge = STRETCH_COMPLIANCE * inv_h2;
        let bend_active = s.bend > 1e-5;
        let alpha_bend = if bend_active {
            let b = s.bend.clamp(1e-4, 0.999);
            ((1.0 - b) / b) * 5e-4 * inv_h2
        } else {
            0.0
        };

        let scratch = &mut self.scratch;
        posed_colliders_into(&model.colliders, mats, &mut scratch.caps);
        let nc = scratch.caps.len();
        if self.last_caps.len() == nc {
            scratch.from_caps.clear();
            scratch.from_caps.extend_from_slice(&self.last_caps);
        } else {
            scratch.from_caps.clear();
            scratch.from_caps.extend_from_slice(&scratch.caps);
        }

        let initial_prev_h = self.prev_h;
        for (k, cm) in self.rig.meshes.iter().enumerate() {
            let np = cm.vertex.len();
            let m = &model.meshes[cm.mesh];
            scratch.target.resize(np, Vec3::ZERO);
            scratch.target_n.resize(np, Vec3::Y);
            for (i, &v) in cm.vertex.iter().enumerate() {
                let (p, n) = skin_vertex(m, v as usize, mats);
                scratch.target[i] = p;
                scratch.target_n[i] = n;
            }
            scratch.free.clear();
            scratch.free.extend_from_slice(&cm.free);
            scratch.rides.clear();
            scratch.rides.resize(np, false);
            // Outer cloth riding on inner loose cloth (earlier in the rig).
            for (i, f) in cm.follow.iter().enumerate() {
                if f.is_empty() {
                    continue;
                }
                let mut at = Vec3::ZERO;
                let mut nrm = Vec3::ZERO;
                for &(ko, po, w, depth) in f {
                    let (ko, po) = (ko as usize, po as usize);
                    let on = self
                        .normals
                        .get(ko)
                        .and_then(|n| n.get(po))
                        .copied()
                        .unwrap_or(Vec3::ZERO);
                    at += (self.now[ko][po] + on * (depth + FOLLOW_GAP)) * w;
                    nrm += on * w;
                }
                scratch.target[i] = at;
                if nrm.length_squared() > 1e-8 {
                    scratch.target_n[i] = nrm.normalize();
                }
                scratch.free[i] = 0.0;
                scratch.rides[i] = true;
            }

            if self.last_target.get(k).is_some_and(|lt| lt.len() == np)
                && self.last_target_n.get(k).is_some_and(|ltn| ltn.len() == np)
            {
                scratch.from_target.clear();
                scratch.from_target.extend_from_slice(&self.last_target[k]);
                scratch.from_target_n.clear();
                scratch
                    .from_target_n
                    .extend_from_slice(&self.last_target_n[k]);
            } else {
                scratch.from_target.clear();
                scratch.from_target.extend_from_slice(&scratch.target);
                scratch.from_target_n.clear();
                scratch.from_target_n.extend_from_slice(&scratch.target_n);
            }

            scratch.tgt.resize(np, Vec3::ZERO);
            scratch.tgt_n.resize(np, Vec3::Y);
            scratch.caps_was.clear();
            scratch.caps_was.extend_from_slice(&scratch.from_caps);
            scratch.caps_now.clear();
            scratch.caps_now.extend_from_slice(&scratch.from_caps);
            scratch.sides.resize(np * nc, Vec3::ZERO);
            scratch.near.resize(np, 0);
            scratch.edge_lambda.resize(cm.edges.len(), 0.0);
            scratch.bend_lambda.resize(cm.bends.len(), 0.0);
            scratch.col_n.resize(np, Vec3::ZERO);
            scratch.collided.resize(np, false);

            let (now, was) = (&mut self.now[k], &mut self.was[k]);
            let mut mesh_prev_h = initial_prev_h;

            for j in 0..substeps {
                let along = (j + 1) as f32 / substeps as f32;
                let dt_scale = if mesh_prev_h > 1e-6 {
                    (h / mesh_prev_h).clamp(0.5, 2.0)
                } else {
                    0.0
                };
                mesh_prev_h = h;

                scratch.prep_was.clear();
                scratch.prep_now.clear();
                for c in 0..nc {
                    let f = scratch.from_caps[c];
                    let t = scratch.caps[c];
                    let cn = PosedCollider {
                        a: f.a.lerp(t.a, along),
                        b: f.b.lerp(t.b, along),
                        r_a: t.r_a,
                        r_b: t.r_b,
                    };
                    scratch.caps_now[c] = cn;
                    scratch
                        .prep_was
                        .push(PreppedCapsule::from_posed(scratch.caps_was[c]));
                    scratch.prep_now.push(PreppedCapsule::from_posed(cn));
                }
                for i in 0..np {
                    scratch.tgt[i] = scratch.from_target[i].lerp(scratch.target[i], along);
                    let n = scratch.from_target_n[i].lerp(scratch.target_n[i], along);
                    scratch.tgt_n[i] = if n.length_squared() > 1e-8 {
                        n.normalize()
                    } else {
                        scratch.target_n[i]
                    };
                }

                // Determine near limbs and stable outward side direction per
                // particle before moving limbs (bounding-sphere broadphase
                // rejects far capsules in 3 FLOPs; side never drops to zero,
                // preventing opposite-side flips).
                for (i, &q) in now.iter().enumerate() {
                    scratch.near[i] = 0;
                    let fallback = scratch.tgt_n[i];
                    let reach = NEAR_LIMB + cm.beyond[i] + CAPSULE_MARGIN;
                    for c in 0..nc {
                        let cw = scratch.prep_was[c];
                        let cn = scratch.prep_now[c];
                        let rw = cw.bound_r + reach;
                        let rn = cn.bound_r + reach;
                        if (q - cw.center).length_squared() > rw * rw
                            && (q - cn.center).length_squared() > rn * rn
                        {
                            continue;
                        }
                        let (sd_w, n_w) = cw.sd_and_normal(q, fallback);
                        let (sd_n, _) = cn.sd_and_normal(q, fallback);
                        if sd_w < reach || sd_n < reach {
                            let min_r = cw.r_a.min(cw.r_b);
                            let side = if sd_w > -0.5 * min_r && n_w.length_squared() > 0.5 {
                                n_w
                            } else {
                                let (_, n_tgt) = cn.sd_and_normal(scratch.tgt[i], fallback);
                                if n_tgt.length_squared() > 0.5 {
                                    n_tgt
                                } else {
                                    fallback
                                }
                            };
                            scratch.sides[i * nc + c] = side;
                            scratch.near[i] |= 1u32 << c;
                        }
                    }
                }
                scratch.caps_was.copy_from_slice(&scratch.caps_now);

                // Verlet prediction with variable-dt velocity scaling,
                // speed clamp, gravity, and h-independent shape/pin pull.
                let vel_mul = dt_scale * damp;
                let grav_step = Vec3::NEG_Y * (s.gravity * h * h);
                for i in 0..np {
                    let f = scratch.free[i];
                    if f <= 0.0 {
                        now[i] = scratch.tgt[i];
                        was[i] = scratch.tgt[i];
                        continue;
                    }
                    let mut disp = (now[i] - was[i]) * vel_mul;
                    let d2 = disp.length_squared();
                    if d2 > max_disp2 {
                        disp *= max_disp / d2.sqrt();
                    }
                    was[i] = now[i];
                    now[i] += disp + grav_step;
                    now[i] = now[i].lerp(scratch.tgt[i], f * shape_alpha);
                    if f < 1.0 {
                        now[i] = now[i].lerp(scratch.tgt[i], (1.0 - f) * pin_alpha);
                    }
                }

                // Reset XPBD Lagrange multipliers & collision accumulators.
                scratch.edge_lambda.fill(0.0);
                scratch.bend_lambda.fill(0.0);
                scratch.col_n.fill(Vec3::ZERO);
                scratch.collided.fill(false);

                // XPBD constraint solve (no unrelaxed final teleport pass).
                for _ in 0..iters {
                    // 1. Unilateral XPBD stretch constraints (cloth may fold, resists stretch).
                    for (e, &(a, b, rest)) in cm.edges.iter().enumerate() {
                        let (ai, bi) = (a as usize, b as usize);
                        let (wa, wb) = (scratch.free[ai], scratch.free[bi]);
                        let w_sum = wa + wb;
                        if w_sum <= 0.0 {
                            continue;
                        }
                        let d = now[bi] - now[ai];
                        let len = d.length();
                        if len < 1e-9 {
                            continue;
                        }
                        let c = len - rest;
                        let lam = scratch.edge_lambda[e];
                        if c <= 0.0 && lam >= 0.0 {
                            continue;
                        }
                        let dl_raw = (-c - alpha_edge * lam) / (w_sum + alpha_edge);
                        let new_lam = (lam + dl_raw).min(0.0);
                        let dl = new_lam - lam;
                        if dl == 0.0 {
                            continue;
                        }
                        scratch.edge_lambda[e] = new_lam;
                        let corr = d * (-dl / len);
                        now[ai] += corr * wa;
                        now[bi] -= corr * wb;
                    }

                    // 2. Bilateral XPBD bending constraints.
                    if bend_active {
                        for (e, &(a, b, rest)) in cm.bends.iter().enumerate() {
                            let (ai, bi) = (a as usize, b as usize);
                            let (wa, wb) = (scratch.free[ai], scratch.free[bi]);
                            let w_sum = wa + wb;
                            if w_sum <= 0.0 {
                                continue;
                            }
                            let d = now[bi] - now[ai];
                            let len = d.length();
                            if len < 1e-9 {
                                continue;
                            }
                            let c = len - rest;
                            let lam = scratch.bend_lambda[e];
                            let dl = (-c - alpha_bend * lam) / (w_sum + alpha_bend);
                            scratch.bend_lambda[e] = lam + dl;
                            let corr = d * (-dl / len);
                            now[ai] += corr * wa;
                            now[bi] -= corr * wb;
                        }
                    }

                    // 3. Long-Range Attachment (Tether) constraints (O(P)),
                    //    Max-Distance, Backstop Sphere, and Tapered-Capsule collisions.
                    for i in 0..np {
                        let f = scratch.free[i];
                        if f <= 0.0 {
                            now[i] = scratch.tgt[i];
                            if !scratch.rides[i] {
                                continue;
                            }
                        } else {
                            // Long-Range Attachment tether to nearest pinned vertex.
                            let anc = cm.tether_anchor[i];
                            if anc != u32::MAX {
                                let anchor_pos = now[anc as usize];
                                let max_len = cm.tether_len[i] * TETHER_SLACK;
                                let d = now[i] - anchor_pos;
                                let len2 = d.length_squared();
                                if len2 > max_len * max_len {
                                    now[i] = anchor_pos + d * (max_len / len2.sqrt());
                                }
                            }
                            // Max-Distance sphere around animated skinned pose.
                            let max_d = cm.max_dist[i].min(s.reach * f);
                            let d = now[i] - scratch.tgt[i];
                            let len2 = d.length_squared();
                            if len2 > max_d * max_d {
                                now[i] = scratch.tgt[i] + d * (max_d / len2.sqrt());
                            }
                            // Backstop sphere behind `(tgt, tgt_n)` prevents
                            // body/inner-layer penetration continuously in O(1).
                            let r_bs = cm.backstop_radius[i];
                            if r_bs > 0.0 {
                                let n_skin = scratch.tgt_n[i];
                                if n_skin.length_squared() > 0.5 {
                                    let center =
                                        scratch.tgt[i] - n_skin * (cm.backstop_dist[i] + r_bs);
                                    let off = now[i] - center;
                                    let len2 = off.length_squared();
                                    if len2 < r_bs * r_bs {
                                        let dir = if len2 > 1e-12 {
                                            off / len2.sqrt()
                                        } else {
                                            n_skin
                                        };
                                        now[i] = center + dir * r_bs;
                                        scratch.col_n[i] += dir;
                                        scratch.collided[i] = true;
                                    }
                                }
                            }
                        }

                        // Point vs tapered-capsule limb/torso collision.
                        let mut bits = scratch.near[i];
                        while bits != 0 {
                            let c = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let col = scratch.prep_now[c];
                            let rest_sd = cm.clear.get(i * nc + c).copied().unwrap_or(f32::MAX);
                            let keep = (cm.beyond[i] + CAPSULE_MARGIN).min(rest_sd);
                            let side = scratch.sides[i * nc + c];
                            if let Some((pushed, push_n)) = col.push(now[i], keep, side) {
                                now[i] = pushed;
                                scratch.col_n[i] += push_n;
                                scratch.collided[i] = true;
                            }
                        }
                    }
                }

                // Absorb collision push-out into `was` with tangential friction
                // so collider projection never injects outward launch velocity
                // into the next substep (eliminates collider-vs-edge flicker).
                for i in 0..np {
                    if !scratch.collided[i] || scratch.free[i] <= 0.0 {
                        continue;
                    }
                    let n = scratch.col_n[i].normalize_or_zero();
                    let v = now[i] - was[i];
                    let v_kept = if n.length_squared() > 0.5 {
                        let vn = v.dot(n);
                        let v_tan = v - n * vn;
                        v_tan * (1.0 - COLLISION_FRICTION) + n * vn.min(0.0)
                    } else {
                        v * (1.0 - COLLISION_FRICTION)
                    };
                    was[i] = now[i] - v_kept;
                }
            }

            if self.last_target.len() <= k {
                self.last_target.resize(k + 1, Vec::new());
            }
            self.last_target[k].clear();
            self.last_target[k].extend_from_slice(&scratch.target);
            if self.last_target_n.len() <= k {
                self.last_target_n.resize(k + 1, Vec::new());
            }
            self.last_target_n[k].clear();
            self.last_target_n[k].extend_from_slice(&scratch.target_n);
            if self.normals.len() <= k {
                self.normals.resize(k + 1, Vec::new());
            }
            particle_normals_into(&self.now[k], &cm.tris, cm.flip, &mut self.normals[k]);
        }

        self.last_caps.clear();
        self.last_caps.extend_from_slice(&self.scratch.caps);
        self.prev_h = h;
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

    /// Every particle's place (model space, w 1) in slot order
    /// ([`ClothRig::slots`]).
    pub fn write_positions(&self, out: &mut Vec<[f32; 4]>) {
        out.clear();
        for now in &self.now {
            out.extend(now.iter().map(|p| [p.x, p.y, p.z, 1.0]));
        }
    }

    /// Every particle's `(position, normal)` pair in slot order for `cs_skin`:
    /// two `vec4<f32>` entries per particle (`[px, py, pz, 1.0]`, `[nx, ny, nz, 0.0]`).
    pub fn write_particles(&self, out: &mut Vec<[f32; 4]>) {
        out.clear();
        for (k, now) in self.now.iter().enumerate() {
            let nrms = self.normals.get(k);
            for (i, p) in now.iter().enumerate() {
                let n = nrms.and_then(|v| v.get(i)).copied().unwrap_or(Vec3::ZERO);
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

/// Precomputed per-substep tapered capsule geometry so axis length, cone trig,
/// and bounding sphere are evaluated once per capsule instead of per particle.
#[derive(Clone, Copy, Debug)]
struct PreppedCapsule {
    a: Vec3,
    b: Vec3,
    axis: Vec3,
    len: f32,
    r_a: f32,
    r_b: f32,
    sin_t: f32,
    cos_t: f32,
    center: Vec3,
    bound_r: f32,
    /// 0 = frustum + two caps, 1 = sphere at `a`, 2 = sphere at `b`.
    kind: u8,
}

impl PreppedCapsule {
    fn from_posed(col: PosedCollider) -> Self {
        let ab = col.b - col.a;
        let l2 = ab.length_squared();
        let center = (col.a + col.b) * 0.5;
        if l2 <= 1e-12 {
            let r = col.r_a.max(col.r_b);
            return Self {
                a: col.a,
                b: col.a,
                axis: Vec3::Y,
                len: 0.0,
                r_a: r,
                r_b: r,
                sin_t: 0.0,
                cos_t: 1.0,
                center: col.a,
                bound_r: r,
                kind: 1,
            };
        }
        let len = l2.sqrt();
        let dr = col.r_a - col.r_b;
        if dr >= len {
            return Self {
                a: col.a,
                b: col.b,
                axis: ab / len,
                len,
                r_a: col.r_a,
                r_b: col.r_b,
                sin_t: 1.0,
                cos_t: 0.0,
                center: col.a,
                bound_r: col.r_a,
                kind: 1,
            };
        }
        if -dr >= len {
            return Self {
                a: col.a,
                b: col.b,
                axis: ab / len,
                len,
                r_a: col.r_a,
                r_b: col.r_b,
                sin_t: -1.0,
                cos_t: 0.0,
                center: col.b,
                bound_r: col.r_b,
                kind: 2,
            };
        }
        let sin_t = dr / len;
        let cos_t = (1.0 - sin_t * sin_t).max(0.0).sqrt();
        Self {
            a: col.a,
            b: col.b,
            axis: ab / len,
            len,
            r_a: col.r_a,
            r_b: col.r_b,
            sin_t,
            cos_t,
            center,
            bound_r: len * 0.5 + col.r_a.max(col.r_b),
            kind: 0,
        }
    }

    #[inline]
    fn sd_and_normal(&self, p: Vec3, fallback_dir: Vec3) -> (f32, Vec3) {
        let safe_dir = |v: Vec3| -> Vec3 {
            let l = v.length();
            if l > 1e-6 {
                v / l
            } else {
                fallback_dir.normalize_or_zero()
            }
        };
        if self.kind == 1 {
            let off = p - self.a;
            let l = off.length();
            return (l - self.r_a, safe_dir(off));
        }
        if self.kind == 2 {
            let off = p - self.b;
            let l = off.length();
            return (l - self.r_b, safe_dir(off));
        }
        let ap = p - self.a;
        let s = ap.dot(self.axis);
        let rad_vec = ap - self.axis * s;
        let rad = rad_vec.length();
        // Boundary plane between cap `a` and conical frustum: dot(p - a, g) = 0.
        let u = s * self.cos_t - rad * self.sin_t;
        if u <= 0.0 {
            let off = p - self.a;
            let l = off.length();
            return (l - self.r_a, safe_dir(off));
        }
        if u >= self.len * self.cos_t {
            let off = p - self.b;
            let l = off.length();
            return (l - self.r_b, safe_dir(off));
        }
        let sd = s * self.sin_t + rad * self.cos_t - self.r_a;
        let e_r = if rad > 1e-6 {
            rad_vec / rad
        } else {
            (fallback_dir - self.axis * fallback_dir.dot(self.axis)).normalize_or_zero()
        };
        let n = if e_r.length_squared() > 0.5 {
            (e_r * self.cos_t + self.axis * self.sin_t).normalize_or_zero()
        } else {
            fallback_dir.normalize_or_zero()
        };
        (sd, n)
    }

    #[inline]
    fn push(&self, p: Vec3, keep: f32, side_dir: Vec3) -> Option<(Vec3, Vec3)> {
        let (sd, n) = self.sd_and_normal(p, side_dir);
        if sd >= keep {
            return None;
        }
        let has_side = side_dir.length_squared() > 0.5;
        if has_side && n.dot(side_dir) < -0.1 {
            let t = if self.len > 1e-6 {
                ((p - self.a).dot(self.axis) / self.len).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let on_axis = self.a.lerp(self.b, t);
            let r_t = self.r_a + (self.r_b - self.r_a) * t;
            let dir = side_dir.normalize();
            let mut out = on_axis + dir * (r_t + keep).max(0.0);
            let (sd2, n2) = self.sd_and_normal(out, dir);
            if sd2 < keep && n2.length_squared() > 0.5 {
                out += n2 * (keep - sd2);
            }
            return Some((out, dir));
        }
        if n.length_squared() <= 0.5 {
            return None;
        }
        Some((p + n * (keep - sd), n))
    }
}

/// Exact signed distance and outward unit normal from `p` to a tapered capsule
/// (`col.a` with `col.r_a` to `col.b` with `col.r_b`). Negative inside, zero
/// on the surface, positive outside. Reduces identically to a uniform capsule
/// when `r_a == r_b`.
pub(crate) fn tapered_capsule_sd_and_normal(
    p: Vec3,
    col: PosedCollider,
    fallback_dir: Vec3,
) -> (f32, Vec3) {
    PreppedCapsule::from_posed(col).sd_and_normal(p, fallback_dir)
}

/// Pushes `p` outside tapered capsule `col` by clearance `keep`, keeping `p` on
/// its previous side `side_dir` if a fast-moving limb crossed past the axis.
/// Returns `Some((new_pos, push_normal))` when pushed.
#[cfg(test)]
pub(crate) fn tapered_capsule_push(
    p: Vec3,
    col: PosedCollider,
    keep: f32,
    side_dir: Vec3,
) -> Option<(Vec3, Vec3)> {
    PreppedCapsule::from_posed(col).push(p, keep, side_dir)
}

/// Writes each particle's unit normal from the triangles round it into `out`
/// without reallocating when `out` already has capacity.
fn particle_normals_into(p: &[Vec3], tris: &[[u32; 3]], flip: bool, out: &mut Vec<Vec3>) {
    out.clear();
    out.resize(p.len(), Vec3::ZERO);
    for t in tris {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        let f = (p[b] - p[a]).cross(p[c] - p[a]);
        out[a] += f;
        out[b] += f;
        out[c] += f;
    }
    let s = if flip { -1.0 } else { 1.0 };
    for v in out.iter_mut() {
        *v = v.normalize_or_zero() * s;
    }
}

/// Keep [`Collider`] referenced for doc links and convenience tests.
#[allow(dead_code)]
fn _collider_doc_anchor(_: Collider) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anim::{AnimationClip, JointChannels, QuatTrack, Skeleton};
    use crate::mesh::MaterialMaps;
    use glam::{Quat, Vec4};

    #[test]
    fn tapered_capsule_math_handles_ends_mid_taper_and_uniform_fallback() {
        // Tapered capsule along Y: y=0 (r=0.20) to y=1 (r=0.10).
        let cap = PosedCollider {
            a: Vec3::new(0.0, 0.0, 0.0),
            b: Vec3::new(0.0, 1.0, 0.0),
            r_a: 0.20,
            r_b: 0.10,
        };
        // Bottom cap (below a): exact sphere distance to (0, 0, 0), r=0.20.
        let (sd_bot, n_bot) =
            tapered_capsule_sd_and_normal(Vec3::new(0.0, -0.35, 0.0), cap, Vec3::NEG_Y);
        assert!((sd_bot - 0.15).abs() < 1e-5, "sd_bot={sd_bot}");
        assert!((n_bot - Vec3::NEG_Y).length() < 1e-5);

        // Top cap (above b): exact sphere distance to (0, 1, 0), r=0.10.
        let (sd_top, n_top) =
            tapered_capsule_sd_and_normal(Vec3::new(0.0, 1.25, 0.0), cap, Vec3::Y);
        assert!((sd_top - 0.15).abs() < 1e-5, "sd_top={sd_top}");
        assert!((n_top - Vec3::Y).length() < 1e-5);

        // Mid-taper point inside the frustum: push-out lands strictly on surface (sd ~= 0).
        let p_in = Vec3::new(0.05, 0.5, 0.0);
        let (sd_in, n_in) = tapered_capsule_sd_and_normal(p_in, cap, Vec3::X);
        assert!(sd_in < 0.0, "expected inside frustum, got sd={sd_in}");
        // Cone tapers toward +Y, so outward normal tilts slightly toward +Y.
        assert!(n_in.x > 0.9 && n_in.y > 0.05, "n_in={n_in:?}");
        let (pushed, _) = tapered_capsule_push(p_in, cap, 0.01, Vec3::X).expect("pushed");
        let (sd_after, _) = tapered_capsule_sd_and_normal(pushed, cap, Vec3::X);
        assert!(
            (sd_after - 0.01).abs() < 1e-4,
            "expected sd=0.01 after push, got {sd_after}"
        );

        // Opposite-side crossover: particle was on +X, limb swept it to -X;
        // push returns it cleanly to +X side without flipping!
        let p_crossed = Vec3::new(-0.04, 0.5, 0.0);
        let (pushed_back, _) =
            tapered_capsule_push(p_crossed, cap, 0.005, Vec3::X).expect("returned");
        assert!(
            pushed_back.x > 0.1,
            "must return to +X side, got {pushed_back:?}"
        );
        let (sd_ret, _) = tapered_capsule_sd_and_normal(pushed_back, cap, Vec3::X);
        assert!(sd_ret >= 0.0049, "must clear capsule, got sd={sd_ret}");

        // Uniform capsule fallback (r_a == r_b == 0.15).
        let uni = PosedCollider {
            a: Vec3::ZERO,
            b: Vec3::Y,
            r_a: 0.15,
            r_b: 0.15,
        };
        let (sd_u, n_u) = tapered_capsule_sd_and_normal(Vec3::new(0.25, 0.5, 0.0), uni, Vec3::X);
        assert!((sd_u - 0.10).abs() < 1e-5, "sd_u={sd_u}");
        assert!((n_u - Vec3::X).length() < 1e-5, "n_u={n_u:?}");
    }

    /// Builds a simple cloth strip hanging in front of a single-joint body
    /// surface for testing backstop, max-distance, and XPBD dt-jump stability.
    fn hanging_strip_model() -> (AnimatedModel, Vec<Layered>) {
        // Backing body plane at z = 0, normal +Z.
        let mut body = SkinMesh {
            positions: vec![],
            normals: vec![],
            colors: vec![],
            uvs: vec![],
            joints: vec![],
            weights: vec![],
            indices: vec![],
            double_sided: false,
            albedo: None,
            maps: MaterialMaps::default(),
            morphs: vec![],
            material: "skin".into(),
            push: vec![],
        };
        let (cols, rows) = (6usize, 8usize);
        for r in 0..=rows {
            for c in 0..=cols {
                let x = (c as f32 / cols as f32 - 0.5) * 0.3;
                let y = 1.0 - (r as f32 / rows as f32) * 0.4;
                body.positions.push(Vec3::new(x, y, 0.0));
                body.normals.push(Vec3::Z);
                body.colors.push(Vec4::ONE);
                body.uvs.push([0.0, 0.0]);
                body.joints.push([0, 0, 0, 0]);
                body.weights.push([1.0, 0.0, 0.0, 0.0]);
            }
        }
        for r in 0..rows {
            for c in 0..cols {
                let a = (r * (cols + 1) + c) as u32;
                let b = a + 1;
                let d = a + (cols + 1) as u32;
                let e = d + 1;
                body.indices.extend([a, b, d, b, e, d]);
            }
        }

        // Cloth strip at z = 0.04 (top row r=0 pinned free=0, lower rows free=1).
        let mut cloth = body.clone();
        cloth.material = "cloth".into();
        cloth.push = Vec::with_capacity(cloth.positions.len());
        for r in 0..=rows {
            for c in 0..=cols {
                let idx = r * (cols + 1) + c;
                cloth.positions[idx].z = 0.04;
                let f = if r == 0 { 0.0 } else { 1.0 };
                cloth.push.push([f, 0.003]);
            }
        }

        let model = AnimatedModel {
            skeleton: Skeleton {
                joint_names: vec!["root".into(), "limb".into()],
                parents: vec![None, Some(0)],
                inverse_bind: vec![Mat4::IDENTITY, Mat4::from_translation(-Vec3::Y)],
                joint_node_indices: vec![0, 1],
                root_transforms: vec![Mat4::IDENTITY, Mat4::IDENTITY],
            },
            meshes: vec![body, cloth],
            clips: vec![AnimationClip {
                name: "swing".into(),
                duration: 1.0,
                channels: vec![
                    JointChannels::default(),
                    JointChannels {
                        rotation: Some(QuatTrack {
                            times: vec![0.0, 0.5, 1.0],
                            values: vec![
                                Quat::IDENTITY,
                                Quat::from_rotation_x(-35f32.to_radians()),
                                Quat::IDENTITY,
                            ],
                        }),
                        ..Default::default()
                    },
                ],
            }],
            bind_local: vec![
                (Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
                (Vec3::Y, Quat::IDENTITY, Vec3::ONE),
            ],
            morph_targets: vec![],
            colliders: vec![Collider::tapered(
                1,
                Vec3::new(0.0, 1.0, -0.05),
                0.05,
                Vec3::new(0.0, 0.6, -0.05),
                0.035,
            )],
            cloth: None,
        };
        let layers = vec![
            Layered {
                mesh: 0,
                layer: 0.0,
                garment: None,
            },
            Layered {
                mesh: 1,
                layer: 1.0,
                garment: Some(0),
            },
        ];
        (model, layers)
    }

    #[test]
    fn backstop_and_max_distance_invariants_hold() {
        let (model, layers) = hanging_strip_model();
        let rig = std::sync::Arc::new(ClothRig::of(&model, &layers));
        assert!(!rig.is_empty());
        let cm = &rig.meshes[0];
        let style = ClothStyle {
            gravity: 30.0, // strong pull to stress constraints
            ..ClothStyle::default()
        };
        let mut cloth = Cloth::new(std::sync::Arc::clone(&rig), style);
        let mats = [Mat4::IDENTITY, Mat4::IDENTITY];
        cloth.follow(&model, &mats);
        // Push particles inward behind the backstop and far away, then step.
        for i in 0..cm.vertex.len() {
            if cm.free[i] > 0.0 {
                cloth.now[0][i] += Vec3::new(0.0, -1.5, -0.5);
                cloth.was[0][i] = cloth.now[0][i];
            }
        }
        cloth.step(&model, &mats, 1.0 / 60.0);
        let mesh = &model.meshes[cm.mesh];
        for (i, &v) in cm.vertex.iter().enumerate() {
            let (p_skin, n_skin) = skin_vertex(mesh, v as usize, &mats);
            let p = cloth.now[0][i];
            assert!(p.is_finite(), "particle {i} is non-finite: {p:?}");
            let max_d = cm.max_dist[i].min(style.reach * cm.free[i]);
            let d = p.distance(p_skin);
            assert!(
                d <= max_d + 1e-3,
                "particle {i} exceeded max_dist ({d} > {max_d})"
            );
            if cm.free[i] > 0.0 && cm.backstop_radius[i] > 0.0 {
                let r_bs = cm.backstop_radius[i];
                let center = p_skin - n_skin * (cm.backstop_dist[i] + r_bs);
                let bs_d = p.distance(center);
                assert!(
                    bs_d >= r_bs - 1e-3,
                    "particle {i} penetrated backstop ({bs_d} < {r_bs})"
                );
            }
        }
    }

    #[test]
    fn xpbd_stays_stable_under_sudden_dt_jumps_and_moving_limb() {
        let (model, layers) = hanging_strip_model();
        let rig = std::sync::Arc::new(ClothRig::of(&model, &layers));
        let mut cloth = Cloth::new(std::sync::Arc::clone(&rig), ClothStyle::default());
        // Alternate rapidly between 8.2 ms and 16.7 ms frames (the exact F2
        // substep boundary trigger) while swinging the limb capsule into the cloth.
        let mut t = 0.0f32;
        let mut max_speed = 0.0f32;
        for frame in 0..80 {
            let dt = if frame % 2 == 0 { 0.0082 } else { 0.0167 };
            t = (t + dt) % 1.0;
            let mats = crate::anim::sample_joint_matrices(&model, 0, t);
            let prev = cloth.now[0].clone();
            cloth.step(&model, &mats, dt);
            if frame > 0 {
                for (a, b) in prev.iter().zip(&cloth.now[0]) {
                    assert!(b.is_finite(), "NaN/inf at frame {frame}");
                    let speed = a.distance(*b) / dt;
                    max_speed = max_speed.max(speed);
                }
            }
            // Verify zero penetration against the posed tapered limb capsule.
            let caps = crate::anim::posed_colliders(&model.colliders, &mats);
            let cm = &rig.meshes[0];
            for (i, &p) in cloth.now[0].iter().enumerate() {
                if cm.free[i] <= 0.0 {
                    continue;
                }
                let (sd, _) = tapered_capsule_sd_and_normal(p, caps[0], Vec3::Z);
                assert!(
                    sd >= -2e-3,
                    "frame {frame} particle {i} clipped limb capsule (sd={sd})"
                );
            }
        }
        assert!(
            max_speed < 12.0,
            "cloth velocity exploded under dt jumps: max_speed={max_speed} m/s"
        );
        // Verify write_particles outputs valid pos + unit normal pairs.
        let mut packed = Vec::new();
        cloth.write_particles(&mut packed);
        assert_eq!(packed.len(), rig.particles() * 2);
        assert!(packed.iter().flatten().all(|x| x.is_finite()));
        for pair in packed.chunks_exact(2) {
            assert_eq!(pair[0][3], 1.0);
            assert_eq!(pair[1][3], 0.0);
            let n_len = Vec3::new(pair[1][0], pair[1][1], pair[1][2]).length();
            assert!(
                (n_len - 1.0).abs() < 1e-3,
                "normal not unit length: {n_len}"
            );
        }
    }

    #[test]
    #[ignore = "full"]
    fn cloth_1000_particle_step_is_fast_and_stable() {
        // 32x32 cylindrical skirt (~1,056 particles, ~3,100 edges) + 8 tapered capsules.
        let (cols, rows) = (32usize, 32usize);
        let mut body = SkinMesh {
            positions: vec![],
            normals: vec![],
            colors: vec![],
            uvs: vec![],
            joints: vec![],
            weights: vec![],
            indices: vec![],
            double_sided: false,
            albedo: None,
            maps: MaterialMaps::default(),
            morphs: vec![],
            material: "skin".into(),
            push: vec![],
        };
        for r in 0..=rows {
            for c in 0..=cols {
                let a = c as f32 / cols as f32 * std::f32::consts::TAU;
                let y = 1.2 - (r as f32 / rows as f32) * 0.6;
                let n = Vec3::new(a.cos(), 0.0, a.sin());
                body.positions.push(n * 0.12 + Vec3::Y * y);
                body.normals.push(n);
                body.colors.push(Vec4::ONE);
                body.uvs.push([0.0, 0.0]);
                body.joints.push([0, 0, 0, 0]);
                body.weights.push([1.0, 0.0, 0.0, 0.0]);
            }
        }
        for r in 0..rows {
            for c in 0..cols {
                let a = (r * (cols + 1) + c) as u32;
                let b = a + 1;
                let d = a + (cols + 1) as u32;
                let e = d + 1;
                body.indices.extend([a, b, d, b, e, d]);
            }
        }
        let mut skirt = body.clone();
        skirt.material = "skirt".into();
        skirt.push = Vec::with_capacity(skirt.positions.len());
        for r in 0..=rows {
            for c in 0..=cols {
                let idx = r * (cols + 1) + c;
                let n = skirt.normals[idx];
                let y = skirt.positions[idx].y;
                skirt.positions[idx] = n * 0.16 + Vec3::Y * y;
                skirt.push.push([if r == 0 { 0.0 } else { 1.0 }, 0.003]);
            }
        }
        let colliders = vec![
            Collider::tapered(
                0,
                Vec3::new(0.0, 1.3, 0.0),
                0.14,
                Vec3::new(0.0, 1.0, 0.0),
                0.13,
            ),
            Collider::tapered(
                0,
                Vec3::new(0.0, 1.0, 0.0),
                0.13,
                Vec3::new(0.0, 0.85, 0.0),
                0.12,
            ),
            Collider::tapered(
                1,
                Vec3::new(-0.08, 0.85, 0.0),
                0.08,
                Vec3::new(-0.08, 0.45, 0.0),
                0.055,
            ),
            Collider::tapered(
                1,
                Vec3::new(0.08, 0.85, 0.0),
                0.08,
                Vec3::new(0.08, 0.45, 0.0),
                0.055,
            ),
            Collider::tapered(
                1,
                Vec3::new(-0.08, 0.45, 0.0),
                0.055,
                Vec3::new(-0.08, 0.05, 0.0),
                0.038,
            ),
            Collider::tapered(
                1,
                Vec3::new(0.08, 0.45, 0.0),
                0.055,
                Vec3::new(0.08, 0.05, 0.0),
                0.038,
            ),
            Collider::tapered(
                0,
                Vec3::new(-0.22, 1.35, 0.0),
                0.05,
                Vec3::new(-0.26, 1.05, 0.0),
                0.04,
            ),
            Collider::tapered(
                0,
                Vec3::new(0.22, 1.35, 0.0),
                0.05,
                Vec3::new(0.26, 1.05, 0.0),
                0.04,
            ),
        ];
        let model = AnimatedModel {
            skeleton: Skeleton {
                joint_names: vec!["root".into(), "thigh".into()],
                parents: vec![None, Some(0)],
                inverse_bind: vec![Mat4::IDENTITY, Mat4::from_translation(-Vec3::Y * 0.85)],
                joint_node_indices: vec![0, 1],
                root_transforms: vec![Mat4::IDENTITY, Mat4::IDENTITY],
            },
            meshes: vec![body, skirt],
            clips: vec![AnimationClip {
                name: "walk".into(),
                duration: 1.0,
                channels: vec![
                    JointChannels::default(),
                    JointChannels {
                        rotation: Some(QuatTrack {
                            times: vec![0.0, 0.5, 1.0],
                            values: vec![
                                Quat::IDENTITY,
                                Quat::from_rotation_x(-30f32.to_radians()),
                                Quat::IDENTITY,
                            ],
                        }),
                        ..Default::default()
                    },
                ],
            }],
            bind_local: vec![
                (Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
                (Vec3::Y * 0.85, Quat::IDENTITY, Vec3::ONE),
            ],
            morph_targets: vec![],
            colliders,
            cloth: None,
        };
        let layers = vec![
            Layered {
                mesh: 0,
                layer: 0.0,
                garment: None,
            },
            Layered {
                mesh: 1,
                layer: 1.0,
                garment: Some(0),
            },
        ];
        let rig = std::sync::Arc::new(ClothRig::of(&model, &layers));
        let mut cloth = Cloth::new(std::sync::Arc::clone(&rig), ClothStyle::default());
        let poses: Vec<Vec<Mat4>> = (0..60)
            .map(|f| crate::anim::sample_joint_matrices(&model, 0, f as f32 / 60.0))
            .collect();
        cloth.follow(&model, &poses[0]);
        let start = std::time::Instant::now();
        let frames = 120usize;
        for f in 0..frames {
            cloth.step(&model, &poses[f % poses.len()], 1.0 / 60.0);
        }
        let per_frame_ms = start.elapsed().as_secs_f64() * 1000.0 / frames as f64;
        eprintln!(
            "cloth bench: {} particles, {} edges, 8 tapered capsules -> {:.3} ms/frame",
            rig.particles(),
            rig.meshes[0].edges.len(),
            per_frame_ms
        );
        assert!(cloth.now[0].iter().all(|p| p.is_finite()));
    }
}
