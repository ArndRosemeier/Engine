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
use crate::fast_map::HashMap;
use glam::{Mat4, Vec3};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

mod cage;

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

/// Additional tapered-capsule clearance (metres) for decimated proxy cages
/// whose coarser triangle edges have slightly larger chord sagitta across
/// curved thighs/knees (still clamped by `rest_sd` so rest fit never puffs).
const PROXY_CAPSULE_EXTRA: f32 = 0.006;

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

/// Radius (metres) of the tightest limb a proxy cage wraps round, for how
/// far its faces cut inside it.
const LIMB_CURVE: f32 = 0.06;
/// At most this much (metres) is kept out for that.
const MAX_CHORD_SAG: f32 = 0.025;

/// Easing steps when starting directly from rest pose into a non-rest pose.
const WARM_UP: usize = 8;

/// How far (metres) round a particle at rest lower-layer surfaces are checked
/// when baking backstop sphere clearance.
const UNDER_REACH: f32 = 0.10;

/// Loose cloth regions with more welded vertices than this are automatically
/// decimated into a compact proxy simulation cage; smaller
/// meshes keep exact 1:1 particles.
const PROXY_THRESHOLD: usize = 220;

/// The most points a cage has.
const PROXY_VERTS: usize = 260;

/// Maximum rest-pose surface distance (metres) allowed when binding a render
/// vertex to its nearest proxy triangle before falling back cleanly to 1:1.
const PROXY_MAX_BIND_DIST: f32 = 0.15;

/// A render vertex hangs on the part of the cage that faces its way, unless
/// that is further off (metres) than this.
const SAME_SIDE_DIST: f32 = 0.05;

/// A cage's edges keep this much of what its particles keep beyond the limbs...
const EDGE_KEEP: f32 = 0.5;
/// ...and those shorter (metres) than this leave it to the particles.
const SHORT_EDGE: f32 = 0.02;
/// How far (metres) an edge may come nearer to a limb within one step.
const STEP_REACH: f32 = 0.02;

/// Maximum normal offset (metres) baked into a skin-wrap binding.
const MAX_NORMAL_OFFSET: f32 = 0.03;

/// Sentinel particle index in [`ClothBind::tri`] meaning a vertex is not bound
/// to cloth simulation.
pub const NO_CLOTH_PARTICLE: u32 = u32::MAX;

/// Per-render-vertex binding into the simulated cloth particle buffer
/// (`cloth_buf`), read by `cs_skin` on the GPU and evaluated identically on
/// the CPU for dress/clipping meters.
///
/// Matches the 32-byte, 16-byte-aligned WGSL `ClothBind` layout:
/// - `tri`: three proxy particle indices `[p0, p1, p2]` (`tri[0] == NO_CLOTH_PARTICLE`
///   for non-cloth vertices).
/// - `flags`: bit 0 (`FLAG_DIRECT`) marks a direct 1:1 binding to `tri[0]`.
/// - `bary_off`: `[u, v, normal_offset, free_weight]` with `w = 1 - u - v`.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable, engine_shelf::Keep)]
pub struct ClothBind {
    pub tri: [u32; 3],
    pub flags: u32,
    pub bary_off: [f32; 4],
}

impl ClothBind {
    /// Binding flag for a direct 1:1 particle lookup (`tri[0]`).
    pub const FLAG_DIRECT: u32 = 1;

    /// Binding flag: `tri` names particles of the whole rig (another mesh's
    /// cloth: outer cloth drawn over the inner cloth it rides on), not of
    /// its own mesh.
    pub const FLAG_RIG: u32 = 2;

    /// Unbound vertex (follows bone skinning only).
    pub const NONE: Self = Self {
        tri: [NO_CLOTH_PARTICLE; 3],
        flags: 0,
        bary_off: [0.0; 4],
    };

    /// Direct 1:1 binding to particle `slot`.
    #[inline]
    pub const fn direct(slot: u32, free_weight: f32) -> Self {
        Self {
            tri: [slot, slot, slot],
            flags: Self::FLAG_DIRECT,
            bary_off: [0.0, 0.0, 0.0, free_weight],
        }
    }

    /// Barycentric + normal-offset skin-wrap binding to proxy triangle `tri`.
    #[inline]
    pub const fn wrap(tri: [u32; 3], u: f32, v: f32, normal_offset: f32, free_weight: f32) -> Self {
        Self {
            tri,
            flags: 0,
            bary_off: [u, v, normal_offset, free_weight],
        }
    }

    /// Whether this vertex is bound to a cloth particle or proxy triangle.
    #[inline]
    pub const fn is_bound(&self) -> bool {
        self.tri[0] != NO_CLOTH_PARTICLE
    }

    /// Shifts all bound particle indices by `base` (mesh offset inside `cloth_buf`).
    #[inline]
    pub const fn offset_by(self, base: u32) -> Self {
        if !self.is_bound() || self.flags & Self::FLAG_RIG != 0 {
            return self;
        }
        Self {
            tri: [self.tri[0] + base, self.tri[1] + base, self.tri[2] + base],
            flags: self.flags,
            bary_off: self.bary_off,
        }
    }

    /// Proxy particle with the largest barycentric weight in this binding.
    #[inline]
    pub fn primary_particle(&self) -> u32 {
        if self.flags & Self::FLAG_DIRECT != 0 {
            return self.tri[0];
        }
        let u = self.bary_off[0];
        let v = self.bary_off[1];
        let w = 1.0 - u - v;
        if w >= u && w >= v {
            self.tri[0]
        } else if u >= v {
            self.tri[1]
        } else {
            self.tri[2]
        }
    }
}

/// Evaluates a mesh-local [`ClothBind`] against simulated proxy `positions`
/// and `normals`, returning `(wrapped_pos, wrapped_normal)` using the exact
/// formula executed by `cs_skin` on the GPU.
#[inline]
pub fn eval_cloth_bind(bind: &ClothBind, positions: &[Vec3], normals: &[Vec3]) -> (Vec3, Vec3) {
    let i0 = bind.tri[0] as usize;
    if bind.flags & ClothBind::FLAG_DIRECT != 0 {
        return (positions[i0], normals[i0]);
    }
    let i1 = bind.tri[1] as usize;
    let i2 = bind.tri[2] as usize;
    let u = bind.bary_off[0];
    let v = bind.bary_off[1];
    let w = 1.0 - u - v;
    let off = bind.bary_off[2];
    let n = (normals[i0] * w + normals[i1] * u + normals[i2] * v).normalize_or_zero();
    let p = positions[i0] * w + positions[i1] * u + positions[i2] * v + n * off;
    (p, n)
}

/// One mesh's loose cloth (either a compact decimated proxy cage or 1:1
/// particles for small cloth regions).
#[derive(Clone, Debug, engine_shelf::Keep)]
struct ClothMesh {
    mesh: usize,
    /// Whether this mesh uses a decimated proxy cage (`true`) or 1:1 particles.
    is_proxy: bool,
    /// Per particle: the particles of inner loose cloth (earlier in the rig)
    /// that carry it, with `(cloth_mesh_idx, particle_idx, weight, depth)`.
    follow: Vec<Vec<(u32, u32, f32, f32)>>,
    /// Triangles between simulated particles, for smooth particle normals.
    tris: Vec<[u32; 3]>,
    /// Whether the triangles wind against the mesh's normals.
    flip: bool,
    /// Each simulated particle's representative render mesh vertex.
    vertex: Vec<u32>,
    /// How loose each simulated particle is (0 pinned to its skinned pose, 1 free).
    free: Vec<f32>,
    /// How far beyond the limbs' capsules each particle is kept (metres).
    beyond: Vec<f32>,
    /// Per bound render vertex: mesh-local skin-wrap binding into `0..vertex.len()`.
    binds: HashMap<u32, ClothBind>,
    /// Edges between simulated particles with their rest length.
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
#[derive(Clone, Debug, Default, engine_shelf::Keep)]
pub struct ClothRig {
    meshes: Vec<ClothMesh>,
}

impl ClothRig {
    /// The loose cloth of `model`: vertices dressing marked as giving way
    /// ([`SkinMesh::push`] above 0), with the ring of vertices round them
    /// that hold them (pinned). Dense cloth meshes (`> 220` welded vertices)
    /// are automatically decimated into a compact proxy simulation cage with
    /// barycentric + normal-offset skin-wrap bindings for every render vertex.
    /// `layers` are the model's skin and garment meshes with their layers
    /// (as dressing returns them): used once at bake time to compute
    /// per-particle backstop clearances and inner-cloth riding weights.
    pub fn of(model: &AnimatedModel, layers: &[Layered]) -> Self {
        Self::build(model, layers, true)
    }

    #[cfg(test)]
    fn of_without_proxy(model: &AnimatedModel, layers: &[Layered]) -> Self {
        Self::build(model, layers, false)
    }

    fn build(model: &AnimatedModel, layers: &[Layered], allow_proxy: bool) -> Self {
        let mut points: Vec<(usize, u32)> = vec![];
        let mut point_layer: Vec<f32> = vec![];
        let mut cells: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::default();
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
        let joint_pos: Vec<Vec3> = model
            .skeleton
            .inverse_bind
            .iter()
            .map(|ib| ib.inverse().w_axis.truncate())
            .collect();
        let mut meshes = vec![];
        for (mi, m) in model.meshes.iter().enumerate() {
            if m.push.iter().all(|p| p[0] <= 0.0) {
                continue;
            }
            let Some(mut c) = cloth_mesh(mi, m, &joint_pos, allow_proxy) else {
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
            let orig_free = c.free.clone();
            let mut free_changed = false;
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
                                let Some(bind2) = lower[k2].binds.get(&sv) else {
                                    gap = gap.min(d);
                                    continue;
                                };
                                let p2 = bind2.primary_particle();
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
                // Deduplicate proxy particles so outer cloth averages up to 3
                // distinct inner proxy particles instead of repeating one.
                let mut deduped: Vec<(f32, u32, u32, f32)> = Vec::with_capacity(3);
                for cand in on_cloth {
                    if !deduped.iter().any(|x| x.1 == cand.1 && x.2 == cand.2) {
                        deduped.push(cand);
                        if deduped.len() == 3 {
                            break;
                        }
                    }
                }
                if deduped
                    .first()
                    .is_some_and(|n| n.0 <= gap && n.0 < 2.0 * ON_LAYER)
                {
                    let sum: f32 = deduped.iter().map(|n| 1.0 / (n.0 + 0.005)).sum();
                    c.follow[i] = deduped
                        .iter()
                        .map(|n| (n.1, n.2, 1.0 / (n.0 + 0.005) / sum, n.3))
                        .collect();
                } else {
                    let clamped = c.free[i].min(lies);
                    if (clamped - c.free[i]).abs() > 1e-6 {
                        c.free[i] = clamped;
                        free_changed = true;
                    }
                }
            }
            if free_changed {
                let scale: Vec<f32> = orig_free
                    .iter()
                    .zip(&c.free)
                    .map(|(&o, &n)| {
                        if o > 1e-6 {
                            (n / o).clamp(0.0, 1.0)
                        } else {
                            1.0
                        }
                    })
                    .collect();
                for bind in c.binds.values_mut() {
                    let s = if bind.flags & ClothBind::FLAG_DIRECT != 0 {
                        scale[bind.tri[0] as usize]
                    } else {
                        let u = bind.bary_off[0];
                        let v = bind.bary_off[1];
                        let w = 1.0 - u - v;
                        w * scale[bind.tri[0] as usize]
                            + u * scale[bind.tri[1] as usize]
                            + v * scale[bind.tri[2] as usize]
                    };
                    bind.bary_off[3] *= s;
                }
            }
            // Recompute geodesic max_dist / tethers if inner-layer clamping pinned more vertices.
            recompute_geodesic_constraints(c);
        }
        draw_over_inner_cloth(model, &mut meshes);
        ClothRig { meshes }
    }

    /// Whether the model has any loose cloth.
    pub fn is_empty(&self) -> bool {
        self.meshes.is_empty()
    }

    /// How many simulated particles (proxy or 1:1) this rig owns across all meshes.
    pub fn particles(&self) -> usize {
        self.meshes.iter().map(|m| m.vertex.len()).sum()
    }

    /// Mesh `mesh`'s bound render vertices, each with its GPU-ready
    /// [`ClothBind`] (particle indices shifted into the model's `cloth_buf`).
    /// Empty for a mesh without loose cloth.
    pub fn binds(&self, mesh: usize) -> HashMap<u32, ClothBind> {
        let mut base = 0u32;
        for cm in &self.meshes {
            if cm.mesh == mesh {
                return cm
                    .binds
                    .iter()
                    .map(|(&v, &b)| (v, b.offset_by(base)))
                    .collect();
            }
            base += cm.vertex.len() as u32;
        }
        HashMap::default()
    }

    /// Mesh `mesh`'s vertices that the cloth moves, each with its primary slot
    /// in [`Cloth::write_particles`] / [`Cloth::write_positions`] (empty for a
    /// mesh without cloth).
    pub fn slots(&self, mesh: usize) -> HashMap<u32, u32> {
        let mut base = 0u32;
        for cm in &self.meshes {
            if cm.mesh == mesh {
                return cm
                    .binds
                    .iter()
                    .map(|(&v, b)| {
                        if b.flags & ClothBind::FLAG_RIG != 0 {
                            (v, b.primary_particle())
                        } else {
                            (v, base + b.primary_particle())
                        }
                    })
                    .collect();
            }
            base += cm.vertex.len() as u32;
        }
        HashMap::default()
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

/// Closest point on triangle `(a, b, c)` to `p`, returning `(point, u, v)`
/// where `point = (1 - u - v) * a + u * b + v * c` with `u, v >= 0, u + v <= 1`.
#[inline]
fn closest_point_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, f32, f32) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, 0.0, 0.0);
    }

    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, 1.0, 0.0);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let u = if denom > 1e-12 { d1 / denom } else { 0.0 };
        return (a + ab * u, u, 0.0);
    }

    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, 0.0, 1.0);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let v = if denom > 1e-12 { d2 / denom } else { 0.0 };
        return (a + ac * v, 0.0, v);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let t = if denom > 1e-12 {
            (d4 - d3) / denom
        } else {
            0.0
        };
        return (b + (c - b) * t, 1.0 - t, t);
    }

    let denom = va + vb + vc;
    if denom <= 1e-12 {
        return (a, 0.0, 0.0);
    }
    let inv = 1.0 / denom;
    let u = (vb * inv).clamp(0.0, 1.0);
    let v = (vc * inv).clamp(0.0, 1.0 - u);
    (a + ab * u + ac * v, u, v)
}

type SpringEdge = (u32, u32, f32);

/// Builds deterministic sorted stretch edges and second-neighbour bend pairs
/// from triangle connectivity `tris` and rest positions `pos`.
fn build_edges_and_bends(tris: &[[u32; 3]], pos: &[Vec3]) -> (Vec<SpringEdge>, Vec<SpringEdge>) {
    let mut edge_set: HashMap<(u32, u32), ()> = HashMap::default();
    let mut tri_of_edge: HashMap<(u32, u32), Vec<u32>> = HashMap::default();
    for t in tris {
        for k in 0..3 {
            let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
            if a != b {
                let key = (a.min(b), a.max(b));
                edge_set.insert(key, ());
                tri_of_edge.entry(key).or_default().push(c);
            }
        }
    }
    let rest = |a: u32, b: u32| pos[a as usize].distance(pos[b as usize]);
    let mut edges: Vec<SpringEdge> = edge_set
        .keys()
        .map(|&(a, b)| (a, b, rest(a, b)))
        .filter(|e| e.2 > 1e-5)
        .collect();
    edges.sort_by_key(|e| (e.0, e.1));
    let mut bends: Vec<SpringEdge> = tri_of_edge
        .values()
        .filter(|o| o.len() == 2 && o[0] != o[1])
        .map(|o| (o[0].min(o[1]), o[0].max(o[1])))
        .map(|(a, b)| (a, b, rest(a, b)))
        .filter(|e| e.2 > 1e-5)
        .collect();
    bends.sort_by_key(|e| (e.0, e.1));
    bends.dedup_by(|x, y| x.0 == y.0 && x.1 == y.1);
    (edges, bends)
}

/// Decimated proxy cage + per-source-vertex skin-wrap bindings.
struct ProxyCage {
    vertex: Vec<u32>,
    free: Vec<f32>,
    beyond: Vec<f32>,
    tris: Vec<[u32; 3]>,
    flip: bool,
    src_binds: Vec<ClothBind>,
}

/// Attempts to decimate a dense welded cloth region (`src_pos.len() > PROXY_THRESHOLD`)
/// into a compact proxy simulation cage (at most [`PROXY_VERTS`]; see [`cage`]) and
/// precompute barycentric + normal-offset skin-wrap bindings for every welded
/// source vertex. Returns `None` if simplification cannot preserve clean,
/// non-degenerate topology, letting the caller fall back seamlessly to 1:1.
fn build_proxy_cage(
    m: &SkinMesh,
    joint_pos: &[Vec3],
    src_vertex: &[u32],
    src_pos: &[Vec3],
    src_free: &[f32],
    src_beyond: &[f32],
    src_tris: &[[u32; 3]],
) -> Option<ProxyCage> {
    let src_n = src_pos.len();
    if src_n <= PROXY_THRESHOLD || src_tris.len() < 32 {
        return None;
    }

    let pinned_count = src_free.iter().filter(|&&f| f <= 0.0).count();
    // Where the joints that move each point are, on the whole.
    let bone: Vec<Vec3> = src_vertex
        .iter()
        .map(|&v| {
            let (js, ws) = (m.joints[v as usize], m.weights[v as usize]);
            (0..4).map(|k| joint_pos[js[k] as usize] * ws[k]).sum()
        })
        .collect();
    let seeds = cage::even_seeds(
        src_pos,
        &bone,
        src_tris,
        src_free,
        // A net nearly as fine as the cloth would spare nothing.
        PROXY_VERTS.min(src_n * 2 / 3),
    );
    let (cage_tris, owner) = cage::triangles(src_pos, src_tris, &seeds);

    // Filter non-degenerate triangles and compact referenced proxy vertices in
    // deterministic ascending source-vertex order.
    let mut valid_src_tris: Vec<[u32; 3]> = Vec::with_capacity(cage_tris.len());
    let mut used = vec![false; src_n];
    for t in &cage_tris {
        let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
        if a == b || b == c || a == c || a >= src_n || b >= src_n || c >= src_n {
            continue;
        }
        if (src_pos[b] - src_pos[a])
            .cross(src_pos[c] - src_pos[a])
            .length_squared()
            <= 1e-16
        {
            continue;
        }
        valid_src_tris.push([t[0], t[1], t[2]]);
        used[a] = true;
        used[b] = true;
        used[c] = true;
    }
    if valid_src_tris.is_empty() {
        return None;
    }

    let mut src_to_proxy = vec![NO_CLOTH_PARTICLE; src_n];
    let mut proxy_vertex = Vec::new();
    let mut proxy_pos = Vec::new();
    let mut proxy_free = Vec::new();
    let mut proxy_beyond: Vec<f32> = Vec::new();
    for s in 0..src_n {
        if used[s] {
            src_to_proxy[s] = proxy_vertex.len() as u32;
            proxy_vertex.push(src_vertex[s]);
            proxy_pos.push(src_pos[s]);
            proxy_free.push(src_free[s]);
            proxy_beyond.push(src_beyond[s]);
        }
    }
    let proxy_n = proxy_vertex.len();
    // Require meaningful reduction and valid pinned/free anchors.
    if proxy_n < 3 || proxy_n * 5 >= src_n * 4 {
        return None;
    }
    if pinned_count > 0 && !proxy_free.iter().any(|&f| f <= 0.0) {
        return None;
    }
    if !proxy_free.iter().any(|&f| f > 0.0) {
        return None;
    }

    let proxy_tris: Vec<[u32; 3]> = valid_src_tris
        .into_iter()
        .map(|[a, b, c]| {
            [
                src_to_proxy[a as usize],
                src_to_proxy[b as usize],
                src_to_proxy[c as usize],
            ]
        })
        .collect();
    // A coarse cage's faces cut the corners of the limbs it wraps round (a
    // chord inside the curve): each particle keeps out by that much more.
    let mut longest = vec![0.0f32; proxy_pos.len()];
    for t in &proxy_tris {
        for k in 0..3 {
            let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
            let l = proxy_pos[a].distance(proxy_pos[b]);
            longest[a] = longest[a].max(l);
            longest[b] = longest[b].max(l);
        }
    }
    for (b, l) in proxy_beyond.iter_mut().zip(&longest) {
        *b += (l * l / (8.0 * LIMB_CURVE)).min(MAX_CHORD_SAG);
    }

    // Determine consistent outward winding and smooth rest normals on proxy.
    let mut proxy_normals = vec![Vec3::ZERO; proxy_n];
    particle_normals_into(&proxy_pos, &proxy_tris, false, &mut proxy_normals);
    let agree: f32 = proxy_normals
        .iter()
        .zip(&proxy_vertex)
        .map(|(n, &v)| n.dot(m.normals[v as usize]))
        .sum();
    let proxy_flip = agree < 0.0;
    if proxy_flip {
        for n in &mut proxy_normals {
            *n = -*n;
        }
    }
    let valid_n = proxy_normals
        .iter()
        .filter(|n| n.is_finite() && n.length_squared() > 0.25)
        .count();
    if valid_n * 10 < proxy_n * 9 {
        return None;
    }

    // Precompute proxy triangle bounding spheres and outward face normals for
    // fast closest-triangle skin-wrap binding.
    let flip_sign = if proxy_flip { -1.0 } else { 1.0 };
    struct TriInfo {
        tri: [u32; 3],
        a: Vec3,
        b: Vec3,
        c: Vec3,
        center: Vec3,
        radius: f32,
        face_n: Vec3,
    }
    let tri_infos: Vec<TriInfo> = proxy_tris
        .iter()
        .map(|&tri| {
            let a = proxy_pos[tri[0] as usize];
            let b = proxy_pos[tri[1] as usize];
            let c = proxy_pos[tri[2] as usize];
            let center = (a + b + c) * (1.0 / 3.0);
            let radius = center
                .distance(a)
                .max(center.distance(b))
                .max(center.distance(c));
            let face_n = (b - a).cross(c - a).normalize_or_zero() * flip_sign;
            TriInfo {
                tri,
                a,
                b,
                c,
                center,
                radius,
                face_n,
            }
        })
        .collect();

    let all_faces: Vec<usize> = (0..tri_infos.len()).collect();
    let mut faces_of = vec![vec![]; proxy_n];
    for (ti, info) in tri_infos.iter().enumerate() {
        for p in info.tri {
            faces_of[p as usize].push(ti);
        }
    }
    let mut src_binds = Vec::with_capacity(src_n);
    let max_bind_d2 = PROXY_MAX_BIND_DIST * PROXY_MAX_BIND_DIST;
    for s in 0..src_n {
        let free_w = src_free[s].clamp(0.0, 1.0);
        let direct_p = src_to_proxy[s];
        if direct_p != NO_CLOTH_PARTICLE {
            src_binds.push(ClothBind::direct(direct_p, free_w));
            continue;
        }
        let p = src_pos[s];
        let src_n = m.normals[src_vertex[s] as usize].normalize_or_zero();
        let has_src_n = src_n.length_squared() > 0.25;

        let mut best_same_d2 = f32::MAX;
        let mut best_same_d = f32::MAX;
        let mut best_same: Option<(usize, Vec3, f32, f32)> = None;

        let mut best_any_d2 = f32::MAX;
        let mut best_any_d = f32::MAX;
        let mut best_any: Option<(usize, Vec3, f32, f32)> = None;

        // The faces round its own seed: the nearest in space can be the other
        // side of a fold, or the cloth on the other leg.
        let own = src_to_proxy.get(owner[s] as usize).copied();
        let own = own.and_then(|o| faces_of.get(o as usize));
        let near = own.filter(|f| !f.is_empty()).unwrap_or(&all_faces);
        for &ti in near {
            let info = &tri_infos[ti];
            let same_side = !has_src_n || info.face_n.dot(src_n) >= -0.1;
            let bound_d = if same_side {
                best_same_d.max(best_any_d)
            } else {
                best_any_d
            };
            if bound_d < f32::MAX {
                let lim = bound_d + info.radius;
                if (p - info.center).length_squared() >= lim * lim {
                    continue;
                }
            }
            let (q, u, v) = closest_point_on_triangle(p, info.a, info.b, info.c);
            let d2 = p.distance_squared(q);
            if d2 < best_any_d2 {
                best_any_d2 = d2;
                best_any_d = d2.sqrt();
                best_any = Some((ti, q, u, v));
            }
            if same_side && d2 < best_same_d2 {
                best_same_d2 = d2;
                best_same_d = d2.sqrt();
                best_same = Some((ti, q, u, v));
            }
        }

        let chosen = if best_same_d2 <= SAME_SIDE_DIST * SAME_SIDE_DIST {
            best_same
        } else {
            best_any
        };
        let (ti, q, mut u, mut v) = chosen?;
        if p.distance_squared(q) > max_bind_d2 {
            return None;
        }
        let info = &tri_infos[ti];
        let [p0, p1, p2] = info.tri;
        let (n0, n1, n2) = (
            proxy_normals[p0 as usize],
            proxy_normals[p1 as usize],
            proxy_normals[p2 as usize],
        );
        let eval_off = |u: f32, v: f32, q: Vec3| -> (f32, Vec3) {
            let w = 1.0 - u - v;
            let cn = (n0 * w + n1 * u + n2 * v).normalize_or_zero();
            let off = if cn.length_squared() > 0.25 {
                (p - q).dot(cn).clamp(-MAX_NORMAL_OFFSET, MAX_NORMAL_OFFSET)
            } else {
                0.0
            };
            (off, q + cn * off)
        };
        let (mut off, recon) = eval_off(u, v, q);
        // 1-step normal-ray refinement eliminates residual tangential error
        // between flat triangle normal and smooth interpolated proxy normal.
        let mut best_err2 = p.distance_squared(recon);
        if best_err2 > 1e-10 {
            let w = 1.0 - u - v;
            let cn = (n0 * w + n1 * u + n2 * v).normalize_or_zero();
            if cn.length_squared() > 0.25 {
                let (q2, u2, v2) = closest_point_on_triangle(p - cn * off, info.a, info.b, info.c);
                let (off2, recon2) = eval_off(u2, v2, q2);
                let err2 = p.distance_squared(recon2);
                if err2 < best_err2 {
                    u = u2;
                    v = v2;
                    off = off2;
                    best_err2 = err2;
                }
            }
        }
        if !best_err2.is_finite() {
            return None;
        }
        src_binds.push(ClothBind::wrap(info.tri, u, v, off, free_w));
    }

    Some(ProxyCage {
        vertex: proxy_vertex,
        free: proxy_free,
        beyond: proxy_beyond,
        tris: proxy_tris,
        flip: proxy_flip,
        src_binds,
    })
}

fn cloth_mesh(mi: usize, m: &SkinMesh, joint_pos: &[Vec3], allow_proxy: bool) -> Option<ClothMesh> {
    // One welded source vertex per 3D place (UV-seam twins share it).
    let mut place: HashMap<(i64, i64, i64), u32> = HashMap::default();
    let mut src_vertex = vec![];
    let mut src_free = vec![];
    let mut src_beyond = vec![];
    let mut src_of_vertex = HashMap::default();
    let mut drawn = vec![false; m.positions.len()];
    for &i in &m.indices {
        drawn[i as usize] = true;
    }
    // Loose vertices and their neighbours (the pins that hold them).
    let mut wanted = vec![false; m.positions.len()];
    for t in m.indices.as_chunks::<3>().0 {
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
            src_vertex.push(v as u32);
            src_free.push(push[0]);
            src_beyond.push(push[1]);
            (src_vertex.len() - 1) as u32
        });
        // Twins: the loosest decides.
        src_free[id as usize] = src_free[id as usize].max(push[0]);
        src_of_vertex.insert(v as u32, id);
    }
    if src_vertex.is_empty() {
        return None;
    }
    let src_pos: Vec<Vec3> = src_vertex
        .iter()
        .map(|&v| m.positions[v as usize])
        .collect();
    let mut src_tris = vec![];
    for t in m.indices.as_chunks::<3>().0 {
        if let (Some(&a), Some(&b), Some(&c)) = (
            src_of_vertex.get(&t[0]),
            src_of_vertex.get(&t[1]),
            src_of_vertex.get(&t[2]),
        ) {
            if a != b && b != c && a != c {
                src_tris.push([a, b, c]);
            }
        }
    }

    let proxy = if allow_proxy && src_vertex.len() > PROXY_THRESHOLD {
        build_proxy_cage(
            m,
            joint_pos,
            &src_vertex,
            &src_pos,
            &src_free,
            &src_beyond,
            &src_tris,
        )
    } else {
        None
    };

    let (is_proxy, vertex, free, beyond, tris, flip, binds) = if let Some(proxy) = proxy {
        let mut binds = crate::fast_map::map_with_capacity(src_of_vertex.len());
        for (v, s) in src_of_vertex {
            binds.insert(v, proxy.src_binds[s as usize]);
        }
        (
            true,
            proxy.vertex,
            proxy.free,
            proxy.beyond,
            proxy.tris,
            proxy.flip,
            binds,
        )
    } else {
        // Direct 1:1 particles (small cloth regions or clean fallback).
        let mut made = vec![Vec3::ZERO; src_pos.len()];
        particle_normals_into(&src_pos, &src_tris, false, &mut made);
        let agree: f32 = made
            .iter()
            .zip(&src_vertex)
            .map(|(n, &v)| n.dot(m.normals[v as usize]))
            .sum();
        let flip = agree < 0.0;
        let mut binds = crate::fast_map::map_with_capacity(src_of_vertex.len());
        for (v, s) in src_of_vertex {
            binds.insert(
                v,
                ClothBind::direct(s, src_free[s as usize].clamp(0.0, 1.0)),
            );
        }
        (
            false, src_vertex, src_free, src_beyond, src_tris, flip, binds,
        )
    };

    let sim_pos: Vec<Vec3> = vertex.iter().map(|&v| m.positions[v as usize]).collect();
    let (edges, bends) = build_edges_and_bends(&tris, &sim_pos);
    let np = vertex.len();
    let mut cm = ClothMesh {
        mesh: mi,
        is_proxy,
        follow: vec![vec![]; np],
        tris,
        flip,
        vertex,
        free,
        beyond,
        binds,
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
    cuts: Vec<Cut>,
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
            cuts: vec![],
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
                let capsule_margin = CAPSULE_MARGIN
                    + if cm.is_proxy {
                        PROXY_CAPSULE_EXTRA
                    } else {
                        0.0
                    };
                for (i, &q) in now.iter().enumerate() {
                    scratch.near[i] = 0;
                    let fallback = scratch.tgt_n[i];
                    let reach = NEAR_LIMB + cm.beyond[i] + capsule_margin;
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

                scratch.cuts.clear();
                if cm.is_proxy {
                    find_cuts(cm, scratch, now);
                }

                // XPBD constraint solve (no unrelaxed final teleport pass).
                for it in 0..iters {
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
                            let keep = (cm.beyond[i] + capsule_margin).min(rest_sd);
                            let side = scratch.sides[i * nc + c];
                            if let Some((pushed, push_n)) = col.push(now[i], keep, side) {
                                now[i] = pushed;
                                scratch.col_n[i] += push_n;
                                scratch.collided[i] = true;
                            }
                        }
                    }

                    // 4. The cage's edges out of the limbs too: a knee between
                    //    two particles would else come through the cloth.
                    if it >= 1 {
                        keep_edges_out(scratch, now);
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

    /// Number of simulated particles (proxy or 1:1) written by
    /// [`Cloth::write_particles`] / [`Cloth::write_positions`].
    pub fn particle_count(&self) -> usize {
        self.rig.particles()
    }

    /// Where the cloth is: per mesh of the model, (vertex, offset from its
    /// skinned place) for every render vertex the cloth moves.
    pub fn offsets(&self, model: &AnimatedModel, mats: &[Mat4]) -> Vec<(usize, Vec<(u32, Vec3)>)> {
        self.sample_bindings(true, |mesh, vertex, target, weight| {
            (target - skin_vertex(&model.meshes[mesh], vertex as usize, mats).0) * weight
        })
    }

    /// Positions used by the renderer at a given cloth activation. The transition at
    /// pinned seams and the distance fade both blend against the skinned point.
    pub fn shown_positions(
        &self,
        model: &AnimatedModel,
        mats: &[Mat4],
        blend: f32,
    ) -> Vec<(usize, Vec<(u32, Vec3)>)> {
        self.sample_bindings(false, |mesh, vertex, target, weight| {
            let w = blend * weight;
            if w == 1.0 {
                target
            } else {
                skin_vertex(&model.meshes[mesh], vertex as usize, mats)
                    .0
                    .lerp(target, w)
            }
        })
    }

    /// Every simulated particle's place (model space, w 1) in slot order.
    pub fn write_positions(&self, out: &mut Vec<[f32; 4]>) {
        out.clear();
        for now in &self.now {
            out.extend(now.iter().map(|p| [p.x, p.y, p.z, 1.0]));
        }
    }

    /// Every simulated particle's `(position, normal)` pair in slot order for
    /// `cs_skin`: two `vec4<f32>` entries per particle (`[px, py, pz, 1.0]`,
    /// `[nx, ny, nz, 0.0]`).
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

    /// Raw simulation targets before the renderer blends with bone skinning.
    /// For drawn points use [`Self::shown_positions`]. Targets are in model space,
    /// evaluated via skin-wrap bindings (omitting pinned `free_weight == 0`
    /// vertices so callers use exact bone skinning at the pinned seam).
    pub fn positions(&self) -> Vec<(usize, Vec<(u32, Vec3)>)> {
        self.sample_bindings(false, |_, _, target, _| target)
    }

    // Cross-mesh wraps address the entire particle buffer. A local binding
    // addresses only its own mesh. Use the same indexing in every CPU readback.
    fn sample_bindings(
        &self,
        include_pins: bool,
        evaluate: impl Fn(usize, u32, Vec3, f32) -> Vec3,
    ) -> Vec<(usize, Vec<(u32, Vec3)>)> {
        let all_now: Vec<Vec3> = self.now.iter().flatten().copied().collect();
        let all_n: Vec<Vec3> = self
            .rig
            .meshes
            .iter()
            .enumerate()
            .flat_map(|(k, cm)| {
                (0..cm.vertex.len()).map(move |i| {
                    self.normals
                        .get(k)
                        .and_then(|n| n.get(i))
                        .copied()
                        .unwrap_or(Vec3::ZERO)
                })
            })
            .collect();
        self.rig
            .meshes
            .iter()
            .enumerate()
            .map(|(k, cm)| {
                let now = &self.now[k];
                let nrms = &self.normals[k];
                (
                    cm.mesh,
                    cm.binds
                        .iter()
                        .filter(|(_, bind)| include_pins || bind.bary_off[3] > 0.0)
                        .map(|(&v, bind)| {
                            if bind.bary_off[3] <= 0.0 {
                                return (v, Vec3::ZERO);
                            }
                            let at = if bind.flags & ClothBind::FLAG_RIG != 0 {
                                eval_cloth_bind(bind, &all_now, &all_n)
                            } else {
                                eval_cloth_bind(bind, now, nrms)
                            };
                            (v, evaluate(cm.mesh, v, at.0, bind.bary_off[3]))
                        })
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

    /// Where on the line between two points this limb's axis is nearest, and
    /// how far off.
    #[inline]
    fn nearest_on(&self, p: [Vec3; 2]) -> (f32, f32) {
        let (d, e, r) = (p[1] - p[0], self.axis * self.len, p[0] - self.a);
        let (dd, ee) = (d.length_squared().max(1e-9), e.length_squared().max(1e-9));
        let (de, dr, er) = (d.dot(e), d.dot(r), e.dot(r));
        let den = dd * ee - de * de;
        let t = if den > 1e-9 {
            ((de * er - dr * ee) / den).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let u = ((de * t + er) / ee).clamp(0.0, 1.0);
        let t = ((de * u - dr) / dd).clamp(0.0, 1.0);
        (t, (r + d * t - e * u).length())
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

/// How far (metres) over inner cloth an outer cloth's vertex may stand and
/// still be drawn on the inner cloth.
const DRAW_OVER_REACH: f32 = 0.05;

/// Outer cloth that rides on inner cloth (a mail skirt over a gambeson's) is
/// drawn on the inner cloth's own particles, at a height over every vertex
/// of the inner cloth there: both are drawn from the same particles, so the
/// inner one never comes through, however coarse the cages.
fn draw_over_inner_cloth(model: &AnimatedModel, meshes: &mut [ClothMesh]) {
    let mut bases = Vec::with_capacity(meshes.len());
    let mut base = 0u32;
    for cm in meshes.iter() {
        bases.push(base);
        base += cm.vertex.len() as u32;
    }
    // Rest particles, normals and per-particle floors (the height of the
    // mesh's own drawn vertices over them) of each cloth mesh.
    let rest: Vec<(Vec<Vec3>, Vec<Vec3>, Vec<f32>)> = meshes
        .iter()
        .map(|cm| {
            let m = &model.meshes[cm.mesh];
            let p: Vec<Vec3> = cm.vertex.iter().map(|&v| m.positions[v as usize]).collect();
            let mut n = Vec::new();
            particle_normals_into(&p, &cm.tris, cm.flip, &mut n);
            let mut floor = vec![0.0f32; p.len()];
            for b in cm.binds.values() {
                if b.flags & ClothBind::FLAG_DIRECT != 0 || !b.is_bound() {
                    continue;
                }
                for k in 0..3 {
                    let f = &mut floor[b.tri[k] as usize];
                    *f = f.max(b.bary_off[2]);
                }
            }
            (p, n, floor)
        })
        .collect();
    for k in 0..meshes.len() {
        let m = &model.meshes[meshes[k].mesh];
        let mut changed = vec![];
        for (&v, bind) in &meshes[k].binds {
            if !bind.is_bound() || bind.flags & ClothBind::FLAG_RIG != 0 {
                continue;
            }
            // Only where all its particles ride on inner cloth.
            let parts: &[u32] = if bind.flags & ClothBind::FLAG_DIRECT != 0 {
                &bind.tri[..1]
            } else {
                &bind.tri[..]
            };
            if parts
                .iter()
                .any(|&i| meshes[k].follow[i as usize].is_empty())
            {
                continue;
            }
            let carrier = meshes[k].follow[bind.primary_particle() as usize]
                .iter()
                .max_by(|a, b| a.2.total_cmp(&b.2))
                .map(|f| f.0 as usize);
            let Some(ko) = carrier.filter(|&ko| ko != k) else {
                continue;
            };
            let (ip, inr, ifloor) = &rest[ko];
            let p = m.positions[v as usize];
            let mut best: Option<(f32, usize, Vec3, f32, f32)> = None;
            for (ti, t) in meshes[ko].tris.iter().enumerate() {
                let (q, u, w) = closest_point_on_triangle(
                    p,
                    ip[t[0] as usize],
                    ip[t[1] as usize],
                    ip[t[2] as usize],
                );
                let d = p.distance_squared(q);
                if best.is_none_or(|b| d < b.0) {
                    best = Some((d, ti, q, u, w));
                }
            }
            let Some((_, ti, q, u, w)) = best else {
                continue;
            };
            let t = meshes[ko].tris[ti];
            let b0 = 1.0 - u - w;
            let n = (inr[t[0] as usize] * b0 + inr[t[1] as usize] * u + inr[t[2] as usize] * w)
                .normalize_or_zero();
            if n.length_squared() < 0.25 {
                continue;
            }
            let off = (p - q).dot(n);
            let floor =
                ifloor[t[0] as usize] * b0 + ifloor[t[1] as usize] * u + ifloor[t[2] as usize] * w;
            if off > floor + DRAW_OVER_REACH || off < -DRAW_OVER_REACH {
                continue;
            }
            let off = off.max(floor + FOLLOW_GAP);
            let g = bases[ko];
            changed.push((
                v,
                ClothBind {
                    tri: [g + t[0], g + t[1], g + t[2]],
                    flags: ClothBind::FLAG_RIG,
                    bary_off: [u, w, off, bind.bary_off[3]],
                },
            ));
        }
        for (v, b) in changed {
            meshes[k].binds.insert(v, b);
        }
    }
}

/// An edge of a cage a limb may cut through in this step.
#[derive(Clone, Copy, Debug)]
struct Cut {
    edge: (u32, u32),
    limb: u32,
    /// Which way out of the limb the edge belongs.
    side: Vec3,
    /// What it keeps beyond the limb at its two ends.
    keep: [f32; 2],
}

/// Finds the edges near a limb, once a step.
fn find_cuts(cm: &ClothMesh, scratch: &mut ClothScratch, now: &[Vec3]) {
    for &(a, b, rest) in &cm.edges {
        let (ai, bi) = (a as usize, b as usize);
        let mut bits = scratch.near[ai] & scratch.near[bi];
        if rest < SHORT_EDGE || scratch.free[ai] + scratch.free[bi] <= 0.0 {
            continue;
        }
        while bits != 0 {
            let limb = bits.trailing_zeros();
            bits &= bits - 1;
            let c = &scratch.prep_now[limb as usize];
            let keep = [cm.beyond[ai], cm.beyond[bi]].map(|k| k * EDGE_KEEP + CAPSULE_MARGIN);
            let (_, d) = c.nearest_on([now[ai], now[bi]]);
            if d > c.r_a.max(c.r_b) + keep[0].max(keep[1]) + STEP_REACH {
                continue;
            }
            // Its cut says which way: a knee between two particles would else
            // pull the edge in behind itself.
            let out = (scratch.tgt_n[ai] + scratch.tgt_n[bi]).normalize_or_zero();
            let cut = (scratch.tgt[ai] + scratch.tgt[bi]) * 0.5 + out * 0.03;
            scratch.cuts.push(Cut {
                edge: (a, b),
                limb,
                side: c.sd_and_normal(cut, out).1,
                keep,
            });
        }
    }
}

/// Moves the edges found by [`find_cuts`] out of their limbs.
fn keep_edges_out(scratch: &mut ClothScratch, now: &mut [Vec3]) {
    for cut in &scratch.cuts {
        let (a, b) = (cut.edge.0 as usize, cut.edge.1 as usize);
        let limb = &scratch.prep_now[cut.limb as usize];
        let (t, _) = limb.nearest_on([now[a], now[b]]);
        if !(0.1..=0.9).contains(&t) {
            continue; // the particles' own push
        }
        let at = now[a].lerp(now[b], t);
        let keep = cut.keep[0] + (cut.keep[1] - cut.keep[0]) * t;
        let Some((to, _)) = limb.push(at, keep, cut.side) else {
            continue;
        };
        // Shared so that the place on the edge moves by the whole push.
        let (ka, kb) = ((1.0 - t) * scratch.free[a], t * scratch.free[b]);
        let sum = ka * (1.0 - t) + kb * t;
        if sum < 0.05 {
            continue; // held cloth
        }
        now[a] += (to - at) * (ka / sum);
        now[b] += (to - at) * (kb / sum);
        for (i, k) in [(a, ka), (b, kb)] {
            if k > 0.2 {
                scratch.col_n[i] += (to - at).normalize_or_zero();
                scratch.collided[i] = true;
            }
        }
    }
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

    #[test]
    #[ignore = "full"]
    fn drawn_cloth_blends_at_seams_and_during_fade() {
        let (mut model, layers) = hanging_strip_model();
        for v in &mut model.meshes[1].push {
            v[0] *= 0.5;
        }
        let rig = std::sync::Arc::new(ClothRig::of(&model, &layers));
        let binds = rig.binds(1);
        let mut cloth = Cloth::new(rig, ClothStyle::default());
        let mats = [Mat4::IDENTITY; 2];
        for _ in 0..10 {
            cloth.step(&model, &mats, 1.0 / 60.0);
        }
        let raw = cloth.positions();
        let mut moved = false;
        for blend in [0.0, 0.5, 1.0] {
            let shown = cloth.shown_positions(&model, &mats, blend);
            for (&(v, target), &(id, pos)) in raw[0].1.iter().zip(&shown[0].1) {
                assert_eq!(v, id);
                let start = skin_vertex(&model.meshes[1], v as usize, &mats).0;
                let weight = binds[&v].bary_off[3];
                moved |= weight < 1.0 && target.distance(start) > 0.0001;
                assert!(pos.distance(start + (target - start) * (blend * weight)) < 1e-6);
            }
        }
        assert!(moved);
    }

    /// Builds a simple cloth strip hanging in front of a single-joint body
    /// surface for testing backstop, max-distance, and XPBD dt-jump stability.
    fn hanging_strip_model() -> (AnimatedModel, Vec<Layered>) {
        // Backing body plane at z = 0, normal +Z.
        let mut body = SkinMesh {
            positions: vec![].into(),
            normals: vec![].into(),
            colors: vec![].into(),
            uvs: vec![].into(),
            joints: vec![].into(),
            weights: vec![].into(),
            indices: vec![].into(),
            double_sided: false,
            albedo: None,
            maps: MaterialMaps::default(),
            morphs: vec![],
            material: "skin".into(),
            push: Default::default(),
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
        cloth.push = Vec::with_capacity(cloth.positions.len()).into();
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
                            times: vec![0.0, 0.5, 1.0].into(),
                            values: vec![
                                Quat::IDENTITY,
                                Quat::from_rotation_x(-35f32.to_radians()),
                                Quat::IDENTITY,
                            ]
                            .into(),
                        }),
                        ..Default::default()
                    },
                ]
                .into(),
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
        for pair in packed.as_chunks::<2>().0 {
            assert_eq!(pair[0][3], 1.0);
            assert_eq!(pair[1][3], 0.0);
            let n_len = Vec3::new(pair[1][0], pair[1][1], pair[1][2]).length();
            assert!(
                (n_len - 1.0).abs() < 1e-3,
                "normal not unit length: {n_len}"
            );
        }
    }

    fn cylindrical_skirt_model(cols: usize, rows: usize) -> (AnimatedModel, Vec<Layered>) {
        let mut body = SkinMesh {
            positions: vec![].into(),
            normals: vec![].into(),
            colors: vec![].into(),
            uvs: vec![].into(),
            joints: vec![].into(),
            weights: vec![].into(),
            indices: vec![].into(),
            double_sided: false,
            albedo: None,
            maps: MaterialMaps::default(),
            morphs: vec![],
            material: "skin".into(),
            push: Default::default(),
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
        skirt.push = Vec::with_capacity(skirt.positions.len()).into();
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
                            times: vec![0.0, 0.5, 1.0].into(),
                            values: vec![
                                Quat::IDENTITY,
                                Quat::from_rotation_x(-30f32.to_radians()),
                                Quat::IDENTITY,
                            ]
                            .into(),
                        }),
                        ..Default::default()
                    },
                ]
                .into(),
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
        (model, layers)
    }

    // Over budget: meshopt proxy decimation and rest-pose skin-wrap verification across a 1,056-vertex skirt (~10 ms).
    #[test]
    fn proxy_decimation_reduces_dense_skirt_preserves_pins_and_wraps_accurately() {
        assert_eq!(std::mem::size_of::<ClothBind>(), 32);
        // 32x32 cylindrical skirt: 32 * 33 = 1,056 welded vertices (1,089 render vertices).
        let (model, layers) = cylindrical_skirt_model(32, 32);
        let rig = std::sync::Arc::new(ClothRig::of(&model, &layers));
        assert!(!rig.is_empty());
        let cm = &rig.meshes[0];
        assert!(cm.is_proxy, "1,056-vertex skirt must build a proxy cage");
        let proxy_n = rig.particles();
        assert!(
            (120..=PROXY_VERTS).contains(&proxy_n),
            "expected 120-{PROXY_VERTS} proxy particles, got {proxy_n}"
        );
        assert!(
            1056 / proxy_n >= 4,
            "expected >=4x particle reduction from 1056, got {proxy_n}"
        );
        // Pinned boundary vertices must remain pinned (`free == 0`).
        let proxy_pinned = cm.free.iter().filter(|&&f| f <= 0.0).count();
        assert!(
            proxy_pinned >= 16,
            "expected pinned waist ring preserved, got {proxy_pinned}"
        );
        // Every proxy triangle must be non-degenerate.
        let skirt = &model.meshes[cm.mesh];
        let proxy_pos: Vec<Vec3> = cm
            .vertex
            .iter()
            .map(|&v| skirt.positions[v as usize])
            .collect();
        for &[a, b, c] in &cm.tris {
            let area2 = (proxy_pos[b as usize] - proxy_pos[a as usize])
                .cross(proxy_pos[c as usize] - proxy_pos[a as usize])
                .length_squared();
            assert!(area2 > 1e-12, "degenerate proxy triangle [{a}, {b}, {c}]");
        }
        let mut proxy_nrms = vec![Vec3::ZERO; proxy_n];
        particle_normals_into(&proxy_pos, &cm.tris, cm.flip, &mut proxy_nrms);
        assert!(proxy_nrms.iter().all(|n| n.is_finite() && n.length() > 0.9));

        // Rest-pose skin-wrap accuracy for ALL render vertices must be < 2 mm.
        let binds = rig.binds(cm.mesh);
        assert_eq!(binds.len(), skirt.positions.len());
        let mut max_err = 0.0f32;
        for (v, &orig_p) in skirt.positions.iter().enumerate() {
            let bind = binds[&(v as u32)];
            assert!(bind.is_bound());
            if skirt.push[v][0] <= 0.0 {
                assert_eq!(
                    bind.bary_off[3], 0.0,
                    "pinned render vertex {v} must have free_weight == 0"
                );
            }
            let (wrapped, wn) = eval_cloth_bind(&bind, &proxy_pos, &proxy_nrms);
            assert!(wrapped.is_finite() && wn.is_finite());
            max_err = max_err.max(wrapped.distance(orig_p));
        }
        assert!(
            max_err < 0.002,
            "skin-wrap rest-pose reconstruction error too large: {:.4} m",
            max_err
        );

        let mut cloth = Cloth::new(std::sync::Arc::clone(&rig), ClothStyle::default());
        assert_eq!(cloth.particle_count(), proxy_n);
        let mats = [Mat4::IDENTITY, Mat4::IDENTITY];
        cloth.follow(&model, &mats);
        let mut packed = Vec::new();
        cloth.write_particles(&mut packed);
        assert_eq!(packed.len(), proxy_n * 2);
        assert!(packed.iter().flatten().all(|x| x.is_finite()));
    }

    #[test]
    fn an_edge_of_the_net_is_led_round_a_knee_between_its_ends() {
        // A thigh along z, 6 cm thick; the cloth's edge crosses it with both
        // ends clear of it. Cloth goes over it (+y), where its skinned cut is.
        let knee = PreppedCapsule::from_posed(PosedCollider {
            a: Vec3::NEG_Z * 0.2,
            b: Vec3::Z * 0.2,
            r_a: 0.06,
            r_b: 0.06,
        });
        let mut now = vec![Vec3::new(-0.09, -0.01, 0.0), Vec3::new(0.09, -0.01, 0.0)];
        assert!(now.iter().all(|p| knee.sd_and_normal(*p, Vec3::Y).0 > 0.0));
        let mut scratch = ClothScratch {
            prep_now: vec![knee],
            free: vec![1.0; 2],
            col_n: vec![Vec3::ZERO; 2],
            collided: vec![false; 2],
            cuts: vec![Cut {
                edge: (0, 1),
                limb: 0,
                side: Vec3::Y,
                keep: [0.0; 2],
            }],
            ..Default::default()
        };
        keep_edges_out(&mut scratch, &mut now);
        let mid = (now[0] + now[1]) * 0.5;
        assert!(mid.y >= 0.06 - 1e-4, "the edge still cuts the knee: {mid}");
        assert!(scratch.collided.iter().all(|c| *c));
    }

    #[test]
    fn small_cloth_mesh_uses_exact_one_to_one_bindings() {
        let (model, layers) = hanging_strip_model();
        let rig = ClothRig::of(&model, &layers);
        assert!(!rig.is_empty());
        let cm = &rig.meshes[0];
        assert!(
            !cm.is_proxy,
            "small <=220 particle cloth must stay 1:1 without decimation"
        );
        assert_eq!(rig.particles(), 63);
        let mesh = &model.meshes[cm.mesh];
        let binds = rig.binds(cm.mesh);
        assert_eq!(binds.len(), mesh.positions.len());
        for (&v, bind) in &binds {
            assert_ne!(
                bind.flags & ClothBind::FLAG_DIRECT,
                0,
                "vertex {v} must take exact 1:1 direct path"
            );
            assert_eq!(bind.bary_off[0], 0.0);
            assert_eq!(bind.bary_off[1], 0.0);
            assert_eq!(bind.bary_off[2], 0.0);
        }
    }

    // Over budget: meshopt proxy decimation plus 16-frame XPBD bend collision check on proxy particles and wrapped render vertices (~12 ms).
    #[test]
    fn proxy_cloth_stays_outside_bending_tapered_capsule_with_smooth_wrap() {
        // 20x20 cylindrical skirt (400 welded verts > PROXY_THRESHOLD -> proxy cage).
        let (model, layers) = cylindrical_skirt_model(20, 20);
        let rig = std::sync::Arc::new(ClothRig::of(&model, &layers));
        assert!(rig.meshes[0].is_proxy);
        let mut cloth = Cloth::new(std::sync::Arc::clone(&rig), ClothStyle::default());
        // Step through a 30-degree thigh swing and verify both proxy particles
        // and skin-wrapped render vertices stay outside all tapered limb capsules.
        let frames = 16usize;
        for f in 0..frames {
            let t = (f as f32 / (frames - 1) as f32) * 0.5;
            let mats = crate::anim::sample_joint_matrices(&model, 0, t);
            cloth.step(&model, &mats, 1.0 / 60.0);
            let caps = crate::anim::posed_colliders(&model.colliders, &mats);
            let cm = &rig.meshes[0];
            for (i, &p) in cloth.now[0].iter().enumerate() {
                assert!(p.is_finite());
                if cm.free[i] <= 0.0 {
                    continue;
                }
                for col in &caps {
                    let (sd, _) = tapered_capsule_sd_and_normal(p, *col, cloth.normals[0][i]);
                    assert!(
                        sd >= -2e-3,
                        "frame {f} proxy particle {i} clipped tapered capsule (sd={sd})"
                    );
                }
            }
            if f % 4 == 0 || f + 1 == frames {
                for (&v, bind) in &cm.binds {
                    if bind.bary_off[3] <= 0.0 {
                        continue;
                    }
                    let (wp, wn) = eval_cloth_bind(bind, &cloth.now[0], &cloth.normals[0]);
                    assert!(wp.is_finite() && wn.is_finite());
                    assert!(
                        (wn.length() - 1.0).abs() < 1e-3,
                        "wrapped normal at vertex {v} not unit length: {}",
                        wn.length()
                    );
                    for col in &caps {
                        let (sd, _) = tapered_capsule_sd_and_normal(wp, *col, wn);
                        assert!(
                            sd >= -3e-3,
                            "frame {f} wrapped render vertex {v} clipped tapered capsule (sd={sd})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "full"]
    fn cloth_1000_particle_step_is_fast_and_stable() {
        let (model, layers) = cylindrical_skirt_model(32, 32);
        let rig = std::sync::Arc::new(ClothRig::of(&model, &layers));
        let mut cloth = Cloth::new(std::sync::Arc::clone(&rig), ClothStyle::default());
        let poses: Vec<Vec<Mat4>> = (0..60)
            .map(|f| crate::anim::sample_joint_matrices(&model, 0, f as f32 / 60.0))
            .collect();
        cloth.follow(&model, &poses[0]);
        let start = crate::platform::time::Instant::now();
        let frames = 120usize;
        for f in 0..frames {
            cloth.step(&model, &poses[f % poses.len()], 1.0 / 60.0);
        }
        let per_frame_ms = start.elapsed().as_secs_f64() * 1000.0 / frames as f64;
        eprintln!(
            "cloth bench (proxy): {} particles, {} edges, 8 tapered capsules -> {:.3} ms/frame",
            rig.particles(),
            rig.meshes[0].edges.len(),
            per_frame_ms
        );
        assert!(cloth.now[0].iter().all(|p| p.is_finite()));
    }

    #[test]
    #[ignore = "full"]
    fn proxy_1500_vertex_skirt_benchmark_beats_full_res() {
        // 40x38 cylindrical skirt: 40 * 39 = 1,560 welded vertices (~3,040 tris).
        let (model, layers) = cylindrical_skirt_model(40, 38);
        let poses: Vec<Vec<Mat4>> = (0..60)
            .map(|f| crate::anim::sample_joint_matrices(&model, 0, f as f32 / 60.0))
            .collect();
        let frames = 120usize;

        let full_rig = std::sync::Arc::new(ClothRig::of_without_proxy(&model, &layers));
        let mut full_cloth = Cloth::new(std::sync::Arc::clone(&full_rig), ClothStyle::default());
        full_cloth.follow(&model, &poses[0]);
        let t0 = crate::platform::time::Instant::now();
        for f in 0..frames {
            full_cloth.step(&model, &poses[f % poses.len()], 1.0 / 60.0);
        }
        let full_ms = t0.elapsed().as_secs_f64() * 1000.0 / frames as f64;

        let proxy_rig = std::sync::Arc::new(ClothRig::of(&model, &layers));
        assert!(proxy_rig.meshes[0].is_proxy);
        let mut proxy_cloth = Cloth::new(std::sync::Arc::clone(&proxy_rig), ClothStyle::default());
        proxy_cloth.follow(&model, &poses[0]);
        let t1 = crate::platform::time::Instant::now();
        for f in 0..frames {
            proxy_cloth.step(&model, &poses[f % poses.len()], 1.0 / 60.0);
        }
        let proxy_ms = t1.elapsed().as_secs_f64() * 1000.0 / frames as f64;

        let speedup = full_ms / proxy_ms.max(1e-6);
        eprintln!(
            "1560-vert skirt bench: full={} particles ({:.3} ms/frame) vs proxy={} particles ({:.3} ms/frame) -> {:.1}x speedup",
            full_rig.particles(),
            full_ms,
            proxy_rig.particles(),
            proxy_ms,
            speedup
        );
        assert!(
            proxy_rig.particles() * 5 <= full_rig.particles(),
            "expected >=5x particle reduction on 1,560-vert skirt ({} -> {})",
            full_rig.particles(),
            proxy_rig.particles()
        );
        assert!(
            speedup >= 3.0,
            "expected >=3x speedup from proxy cage, got {speedup:.2}x ({full_ms:.3} -> {proxy_ms:.3} ms/frame)"
        );
    }
}
