//! Unified GPU-driven biome scatter layer (`GroundLayers::with_scatter`).
//!
//! Places compact procedural ground clutter (`Pebble`, `Twig`, `Leaf`,
//! `Mushroom`, `Fern`, `Reed`) entirely on the GPU around the camera from
//! painted ground layer weights, terrain height/slope, altitude bands and
//! noise clumping.
//!
//! - Zero CPU instances; zero GPU compute/draw work when no scatter rules are
//!   configured.
//! - Rule parameters are dirty-gated by [`GroundLayers::rev`].
//! - Integer world-space cell anchoring keeps instances locked to the ground
//!   as the camera moves, with smooth scale-down fade before `reach`.
//! - No `discard` in either solid or foliage fragment shaders, preserving full
//!   hardware Early-Z.

use crate::render::gpu_kit as kit;
use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use wgpu::util::DeviceExt;

use super::frustum::Frustum;
use crate::ground_paint::{GroundLayers, ScatterKind, ScatterRule, MAX_SCATTER_RULES};

/// Maximum candidate cells dispatched per frame across all scatter rules.
pub(crate) const MAX_SCATTER_CELLS: u32 = 262_144;

/// Maximum surviving instances stored per [`ScatterKind`] slice per frame.
pub(crate) const MAX_INSTANCES_PER_KIND: u32 = 65_536;

/// Size in bytes of one compact `ScatterInstance` written by `cs_scatter`.
pub(crate) const SCATTER_INSTANCE_BYTES: u64 = 64;

/// Byte stride between per-kind dynamic uniform slices (satisfies the 256-byte
/// guaranteed WebGPU `min_uniform_buffer_offset_alignment`).
const SLICE_STRIDE_BYTES: u64 = 256;

/// Indirect draw buffer size: 7 `DrawIndexedIndirectArgs` (20 bytes each),
/// padded to 160 bytes.
const INDIRECT_BYTES: u64 = 160;
const _: () =
    assert!(ScatterKind::COUNT * 20 <= INDIRECT_BYTES as usize && ScatterKind::COUNT <= 8);

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct ScatterVertex {
    /// Local position in metres at scale 1.0 (Y up, base near y = 0).
    pub pos: [f32; 3],
    /// Local outward unit normal.
    pub normal: [f32; 3],
    /// x: colour gradient (0 = color_a, 1 = color_b)
    /// y: wind sway weight (0 at root, 1 at tip)
    /// z: vertical AO / grounding factor (0 at ground, 1 at top)
    /// w: material hint (>=0: foliage translucency, <=-0.75: pale mushroom stem,
    ///    -0.75..-0.45: moss, -0.45..-0.1: dark reed seed head)
    pub attr: [f32; 4],
}

const _: () = assert!(std::mem::size_of::<ScatterVertex>() == 40);

/// Sub-mesh slice inside the shared scatter vertex/index buffers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScatterMeshRange {
    pub first_index: u32,
    pub index_count: u32,
    pub base_vertex: i32,
    #[cfg(test)]
    pub vertex_count: u32,
    /// Conservative local bounding sphere radius (metres) at scale 1.0.
    #[cfg(test)]
    pub bound_radius: f32,
}

/// Static rule configuration uploaded only when [`GroundLayers::rev`] changes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct ScatterRuleStatic {
    /// x: kind (0..5), y: seed, z: like_ground (bits), w: padding
    pub meta: [u32; 4],
    /// Four consecutive groups of 32 painted layers, low bits first.
    pub layer_mask: [u32; 4],
    /// x: min_layer_weight, y: density, z: spacing, w: base_reach
    pub dist: [f32; 4],
    /// x: scale_min, y: scale_max, z: max_slope, w: align_to_ground
    pub shape: [f32; 4],
    /// x: min_alt, y: max_alt, z: clump_inv_scale, w: clump_strength
    pub env: [f32; 4],
    /// rgb: linear color_a, w: roughness
    pub color_a: [f32; 4],
    /// rgb: linear color_b, w: wind
    pub color_b: [f32; 4],
    /// x, y: least x and z, z, w: most x and z it may grow at
    pub within: [f32; 4],
}

// The WGSL mask is one vec4<u32>. Every layer needs one bit.
const _: () = assert!(crate::ground_paint::MAX_GROUND_LAYERS == 4 * u32::BITS as usize);
const _: () = assert!(std::mem::size_of::<ScatterRuleStatic>() == 128);

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct ScatterRulesUniform {
    /// x: active rule count (0..=16).
    pub count: [u32; 4],
    pub rules: [ScatterRuleStatic; MAX_SCATTER_RULES],
}

const _: () = assert!(std::mem::size_of::<ScatterRulesUniform>() == 16 + 128 * MAX_SCATTER_RULES);

impl Default for ScatterRulesUniform {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// Per-frame dispatch, frustum, grid-anchor and slice parameters (512 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct ScatterDispatchUniform {
    /// Six inward-pointing frustum planes (nx, ny, nz, d).
    pub planes: [[f32; 4]; 6],
    /// x: active rule count, y: total cells dispatched, z: instance buf cap, w: 0
    pub counts: [u32; 4],
    /// x: y_min, y: y_max, z: time, w: world wind
    pub frame_info: [f32; 4],
    /// Per-rule integer grid anchor: x=base_x, y=base_z, z=grid_n, w=cell_offset
    pub grids: [[i32; 4]; MAX_SCATTER_RULES],
    /// Per-rule effective quality-scaled reach (4 rules per vec4).
    pub reaches: [[f32; 4]; MAX_SCATTER_RULES / 4],
    /// Per-kind output slice offsets in `scatter_instances` (kinds 0..3, 4..5).
    pub slice_offsets: [[u32; 4]; 2],
    /// Per-kind output slice capacities in `scatter_instances` (kinds 0..3, 4..5).
    pub slice_caps: [[u32; 4]; 2],
}

const _: () = assert!(std::mem::size_of::<ScatterDispatchUniform>() == 512);

impl Default for ScatterDispatchUniform {
    fn default() -> Self {
        Self::zeroed()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct ScatterSliceUniform {
    offset: u32,
    cap: u32,
    _pad: [u32; 2],
}

/// CPU-side compact rule summary kept after syncing [`GroundLayers`].
#[derive(Clone, Copy, Debug)]
struct ActiveRule {
    kind: ScatterKind,
    spacing: f32,
    reach: f32,
}

/// Per-frame grid plan computed on CPU (only when scatter rules are active).
#[derive(Clone, Debug, Default)]
pub(crate) struct ScatterFramePlan {
    pub total_cells: u32,
    pub total_instance_cap: u32,
    pub grids: [[i32; 4]; MAX_SCATTER_RULES],
    pub reaches: [[f32; 4]; MAX_SCATTER_RULES / 4],
    pub slice_offsets: [u32; ScatterKind::COUNT],
    pub slice_caps: [u32; ScatterKind::COUNT],
}

impl ScatterFramePlan {
    fn build(rules: &[ActiveRule], eye: Vec3, scale: f32) -> Self {
        let mut plan = Self::default();
        if rules.is_empty() || scale <= 0.0 {
            return plan;
        }
        let q = scale.sqrt();
        // First pass: estimate raw cell counts across all active rules.
        let mut eff_reaches = [0.0f32; MAX_SCATTER_RULES];
        let mut raw_total = 0u64;
        for (i, r) in rules.iter().enumerate() {
            let eff = (r.reach * q).clamp(0.0, 160.0);
            if eff < 1.0 {
                continue;
            }
            eff_reaches[i] = eff;
            let n = ((2.0 * eff / r.spacing).ceil() as u64 + 1).max(1);
            raw_total += n * n;
        }
        if raw_total == 0 {
            return plan;
        }
        // Gracefully pull reach in if the combined budget exceeds MAX_SCATTER_CELLS.
        let shrink = if raw_total > u64::from(MAX_SCATTER_CELLS) {
            (MAX_SCATTER_CELLS as f32 / raw_total as f32).sqrt() * 0.96
        } else {
            1.0
        };

        let mut cell_offset = 0u32;
        let mut kind_cells = [0u32; ScatterKind::COUNT];
        for (i, r) in rules.iter().enumerate() {
            let eff = (eff_reaches[i] * shrink).clamp(0.0, 160.0);
            if eff < 1.0 {
                continue;
            }
            let sp = r.spacing;
            let base_x = ((eye.x - eff) / sp).floor() as i32;
            let base_z = ((eye.z - eff) / sp).floor() as i32;
            let mut n = ((2.0 * eff / sp).ceil() as u32 + 1).max(1);
            let mut cells = n.saturating_mul(n);
            let avail = MAX_SCATTER_CELLS.saturating_sub(cell_offset);
            if cells > avail {
                n = (avail as f32).sqrt() as u32;
                cells = n.saturating_mul(n);
            }
            if cells == 0 {
                continue;
            }
            plan.grids[i] = [base_x, base_z, n as i32, cell_offset as i32];
            plan.reaches[i / 4][i % 4] = eff;
            cell_offset += cells;
            let k = r.kind.index();
            kind_cells[k] = kind_cells[k].saturating_add(cells);
        }
        plan.total_cells = cell_offset;

        let mut inst_off = 0u32;
        for (k, &cells) in kind_cells.iter().enumerate() {
            let cap = cells.min(MAX_INSTANCES_PER_KIND);
            plan.slice_offsets[k] = inst_off;
            plan.slice_caps[k] = cap;
            inst_off = inst_off.saturating_add(cap);
        }
        plan.total_instance_cap = inst_off;
        plan
    }
}

// ---------------------------------------------------------------------------
// Procedural indexed meshes for all ScatterKind archetypes
// ---------------------------------------------------------------------------

struct MeshBuilder {
    verts: Vec<ScatterVertex>,
    indices: Vec<u16>,
    /// Start/end index ranges for closed sub-meshes (verified in unit tests).
    #[cfg(test)]
    closed_parts: Vec<(usize, usize)>,
}

impl MeshBuilder {
    fn new() -> Self {
        Self {
            verts: Vec::new(),
            indices: Vec::new(),
            #[cfg(test)]
            closed_parts: Vec::new(),
        }
    }

    fn push_vert(&mut self, pos: Vec3, normal: Vec3, attr: [f32; 4]) -> u16 {
        let idx = u16::try_from(self.verts.len()).expect("scatter archetype fits in u16");
        self.verts.push(ScatterVertex {
            pos: pos.to_array(),
            normal: normal.normalize_or_zero().to_array(),
            attr,
        });
        idx
    }

    fn push_tri(&mut self, a: u16, b: u16, c: u16) {
        self.indices.push(a);
        self.indices.push(b);
        self.indices.push(c);
    }

    /// Closed tube along `points` with matching `radii`, strictly outward CCW.
    fn add_closed_tube(
        &mut self,
        points: &[Vec3],
        radii: &[f32],
        sides: usize,
        attr_fn: impl Fn(f32, usize) -> [f32; 4],
    ) {
        assert!(points.len() >= 2 && points.len() == radii.len() && sides >= 3);
        #[cfg(test)]
        let part_start = self.indices.len();

        let mut rings: Vec<Vec<u16>> = Vec::with_capacity(points.len());
        let mut prev_right = Vec3::X;
        let n_pts = points.len();
        for k in 0..n_pts {
            let tangent = if k == 0 {
                (points[1] - points[0]).normalize()
            } else if k + 1 == n_pts {
                (points[k] - points[k - 1]).normalize()
            } else {
                (points[k + 1] - points[k - 1]).normalize()
            };
            let ref_up = if tangent.y.abs() > 0.92 {
                Vec3::Z
            } else {
                Vec3::Y
            };
            let mut right = if k == 0 {
                ref_up.cross(tangent).normalize()
            } else {
                let proj = prev_right - tangent * prev_right.dot(tangent);
                if proj.length_squared() > 1e-6 {
                    proj.normalize()
                } else {
                    ref_up.cross(tangent).normalize()
                }
            };
            // Right-handed orthonormal frame: right × up = tangent.
            let up = tangent.cross(right).normalize();
            right = up.cross(tangent).normalize();
            prev_right = right;

            let t = k as f32 / (n_pts - 1) as f32;
            let mut ring = Vec::with_capacity(sides);
            for s in 0..sides {
                let a = s as f32 * std::f32::consts::TAU / sides as f32;
                let dir = right * a.cos() + up * a.sin();
                let pos = points[k] + dir * radii[k];
                ring.push(self.push_vert(pos, dir, attr_fn(t, s)));
            }
            rings.push(ring);
        }

        // Side quads: right × up = tangent -> (p00, p10, p01) is outward CCW.
        for k in 0..(n_pts - 1) {
            for s in 0..sides {
                let s1 = (s + 1) % sides;
                let p00 = rings[k][s];
                let p10 = rings[k][s1];
                let p01 = rings[k + 1][s];
                let p11 = rings[k + 1][s1];
                self.push_tri(p00, p10, p01);
                self.push_tri(p10, p11, p01);
            }
        }

        // Start cap (normal -tangent): (p00, center, p10) is outward CCW.
        let t0 = (points[1] - points[0]).normalize();
        let start_c = self.push_vert(points[0] - t0 * (radii[0] * 0.3), -t0, attr_fn(0.0, 0));
        for s in 0..sides {
            let s1 = (s + 1) % sides;
            self.push_tri(rings[0][s], start_c, rings[0][s1]);
        }

        // End cap (normal +tangent): (p10, center, p00) is outward CCW.
        let t1 = (points[n_pts - 1] - points[n_pts - 2]).normalize();
        let end_c = self.push_vert(
            points[n_pts - 1] + t1 * (radii[n_pts - 1] * 0.35),
            t1,
            attr_fn(1.0, 0),
        );
        for s in 0..sides {
            let s1 = (s + 1) % sides;
            self.push_tri(rings[n_pts - 1][s1], end_c, rings[n_pts - 1][s]);
        }

        #[cfg(test)]
        self.closed_parts.push((part_start, self.indices.len()));
    }

    /// Closed rotational solid around `+Y` (lathe rings + bottom/top caps),
    /// strictly outward CCW.
    #[allow(clippy::too_many_arguments)]
    fn add_closed_lathe(
        &mut self,
        offset: Vec3,
        tilt_x: f32,
        tilt_z: f32,
        rings_spec: &[(f32, f32, f32, f32, f32)], // (y, radius, color_t, ao_t, mat_hint)
        bot_cap: (f32, f32, f32, f32),            // (y, color_t, ao_t, mat_hint)
        top_cap: (f32, f32, f32, f32),            // (y, color_t, ao_t, mat_hint)
        sides: usize,
        wobble: impl Fn(usize, usize) -> (f32, f32), // (radial_mul, y_add)
    ) {
        #[cfg(test)]
        let part_start = self.indices.len();

        let rot = glam::Quat::from_euler(glam::EulerRot::XYZ, tilt_x, 0.0, tilt_z);
        let xform = |p: Vec3| offset + rot * p;
        let xnorm = |n: Vec3| (rot * n).normalize_or_zero();

        let centre_y = 0.5 * (bot_cap.0 + top_cap.0);
        let mut rings: Vec<Vec<u16>> = Vec::with_capacity(rings_spec.len());
        for (ri, &(y, r, col_t, ao_t, hint)) in rings_spec.iter().enumerate() {
            let mut ring = Vec::with_capacity(sides);
            for s in 0..sides {
                let a = s as f32 * std::f32::consts::TAU / sides as f32;
                let (rm, dy) = wobble(ri, s);
                let rr = r * rm;
                let local = Vec3::new(a.cos() * rr, y + dy, a.sin() * rr);
                let n = Vec3::new(local.x, (local.y - centre_y) * 1.15, local.z).normalize();
                ring.push(self.push_vert(xform(local), xnorm(n), [col_t, 0.0, ao_t, hint]));
            }
            rings.push(ring);
        }

        // Band quads around +Y: (p00, p01, p10) and (p10, p01, p11) are outward CCW.
        for ri in 0..(rings.len() - 1) {
            for s in 0..sides {
                let s1 = (s + 1) % sides;
                let p00 = rings[ri][s];
                let p10 = rings[ri][s1];
                let p01 = rings[ri + 1][s];
                let p11 = rings[ri + 1][s1];
                self.push_tri(p00, p01, p10);
                self.push_tri(p10, p01, p11);
            }
        }

        // Bottom cap (-Y): (p1, bot, p0) is outward CCW.
        let bot = self.push_vert(
            xform(Vec3::new(0.0, bot_cap.0, 0.0)),
            xnorm(-Vec3::Y),
            [bot_cap.1, 0.0, bot_cap.2, bot_cap.3],
        );
        for s in 0..sides {
            let s1 = (s + 1) % sides;
            self.push_tri(rings[0][s1], bot, rings[0][s]);
        }

        // Top cap (+Y): (p0, top, p1) is outward CCW.
        let top = self.push_vert(
            xform(Vec3::new(0.0, top_cap.0, 0.0)),
            xnorm(Vec3::Y),
            [top_cap.1, 0.0, top_cap.2, top_cap.3],
        );
        let last = rings.len() - 1;
        for s in 0..sides {
            let s1 = (s + 1) % sides;
            self.push_tri(rings[last][s], top, rings[last][s1]);
        }

        #[cfg(test)]
        self.closed_parts.push((part_start, self.indices.len()));
    }

    /// Tapered arched foliage ribbon (two-sided, zero `discard`).
    #[allow(clippy::too_many_arguments)]
    fn add_arched_blade(
        &mut self,
        yaw: f32,
        length: f32,
        height: f32,
        half_width: f32,
        v_fold: f32,
        droop: f32,
        base_offset: Vec3,
        translucency: f32,
    ) {
        let dir = Vec3::new(yaw.cos(), 0.0, yaw.sin());
        let side = Vec3::new(-dir.z, 0.0, dir.x);
        // 4 stations: base (0), lower-mid (0.33), upper-mid (0.68), pointed tip (1.0).
        let stations = [
            (0.00f32, 0.00f32, 0.25f32),
            (0.32, 0.56, 1.00),
            (0.68, 0.94, 0.72),
            (1.00, 1.00 - droop, 0.00),
        ];
        let mut mid_ids = [0u16; 4];
        let mut left_ids = [0u16; 4];
        let mut right_ids = [0u16; 4];

        for (i, &(f_len, f_h, f_w)) in stations.iter().enumerate() {
            let t = i as f32 / 3.0;
            let c = base_offset + dir * (length * f_len) + Vec3::Y * (height * f_h);
            let tang = if i < 3 {
                let (nl, nh, _) = stations[i + 1];
                (dir * (length * (nl - f_len)) + Vec3::Y * (height * (nh - f_h))).normalize()
            } else {
                let (pl, ph, _) = stations[i - 1];
                (dir * (length * (f_len - pl)) + Vec3::Y * (height * (f_h - ph))).normalize()
            };
            let up_n = side.cross(tang).normalize();
            let up_n = if up_n.y < 0.0 { -up_n } else { up_n };
            let attr = [t, t, 0.25 + 0.75 * t, translucency];
            mid_ids[i] = self.push_vert(c, up_n, attr);
            if f_w > 0.0 {
                let w = half_width * f_w;
                let fold = up_n * (v_fold * f_w);
                let nl = (up_n - side * 0.25).normalize();
                let nr = (up_n + side * 0.25).normalize();
                left_ids[i] = self.push_vert(c - side * w + fold, nl, attr);
                right_ids[i] = self.push_vert(c + side * w + fold, nr, attr);
            }
        }
        // Lower two quads (each split along midrib for V-fold silhouette).
        for i in 0..2 {
            self.push_tri(left_ids[i], mid_ids[i], left_ids[i + 1]);
            self.push_tri(mid_ids[i], mid_ids[i + 1], left_ids[i + 1]);
            self.push_tri(mid_ids[i], right_ids[i], mid_ids[i + 1]);
            self.push_tri(right_ids[i], right_ids[i + 1], mid_ids[i + 1]);
        }
        // Tapered tip triangles.
        self.push_tri(left_ids[2], mid_ids[2], mid_ids[3]);
        self.push_tri(mid_ids[2], right_ids[2], mid_ids[3]);
    }
}

/// One frond of a fern ([`MeshBuilder::add_frond`]), in metres.
struct Frond {
    yaw: f32,
    length: f32,
    height: f32,
    /// Reach of the longest leaflets to either side.
    half_width: f32,
    droop: f32,
    foot_y: f32,
    translucency: f32,
}

/// Pairs of leaflets on a frond. Each leaflet is one triangle.
const FROND_PAIRS: usize = 15;

impl MeshBuilder {
    /// A frond: an arching rib with leaflets in pairs, longest at a third of
    /// its way and shorter toward the tip, swept forward and hanging a little.
    /// The gaps between them are gaps, so its edge is a fern's, not a strap's.
    fn add_frond(&mut self, f: &Frond) {
        let dir = Vec3::new(f.yaw.cos(), 0.0, f.yaw.sin());
        let side = Vec3::new(-dir.z, 0.0, dir.x);
        // Rises fast, bends over and hangs at the tip.
        let rib = |t: f32| {
            let up = 1.0 - (1.0 - t).powi(2);
            dir * (f.length * t)
                + Vec3::Y * (f.foot_y + f.height * (up * 1.08 - (f.droop + 0.08) * t.powi(3)))
        };
        let upright = |t: f32| {
            let along = (rib((t + 0.05).min(1.0)) - rib(t - 0.05)).normalize();
            let n = side.cross(along).normalize();
            (along, if n.y < 0.0 { -n } else { n })
        };
        // The bare stalk, then the rib to the tip.
        let bare = 0.16;
        let attr = |t: f32| [t, t, 0.3 + 0.7 * t, f.translucency];
        let (_, foot_n) = upright(0.05);
        let foot = [-1.0f32, 1.0]
            .map(|s| self.push_vert(rib(0.0) + side * (0.004 * s), foot_n, attr(0.0)));
        let (_, neck_n) = upright(bare);
        let neck = self.push_vert(rib(bare + 0.04), neck_n, attr(bare));
        self.push_tri(foot[0], foot[1], neck);
        let step = (1.0 - bare) / FROND_PAIRS as f32;
        for i in 0..FROND_PAIRS {
            let from = bare + step * i as f32;
            let mid = from + step * 0.5;
            let (along, n) = upright(mid);
            // Full at a third of the way, a point at the tip.
            let k = i as f32 / FROND_PAIRS as f32;
            let reach = f.half_width * (0.62 + 1.3 * k).min(1.12 * (1.0 - k * k));
            for s in [-1.0f32, 1.0] {
                // No two leaflets of a pair are alike, nor start together.
                let odd = 1.0 + 0.1 * ((i as f32 * 2.7 + s * 1.3 + f.yaw * 3.0).sin());
                let at = from + step * 0.12 * (s + 1.0);
                let tip = rib(mid) + side * (s * reach * odd) + along * (reach * 0.42)
                    - n * (reach * 0.2);
                let lean = (n + side * (s * 0.3)).normalize();
                let shade = attr(mid);
                let v0 = self.push_vert(rib(at), n, [shade[0], shade[1], shade[2] * 0.8, shade[3]]);
                let v1 = self.push_vert(rib((at + step * 0.92).min(1.0)), n, shade);
                let v2 = self.push_vert(tip, lean, [(mid + 0.25).min(1.0), mid, 1.0, shade[3]]);
                self.push_tri(v0, v1, v2);
            }
        }
        let (_, tip_n) = upright(0.95);
        let w = f.half_width * 0.1;
        let end =
            [-1.0f32, 1.0].map(|s| self.push_vert(rib(0.9) + side * (w * s), tip_n, attr(0.9)));
        let tip = self.push_vert(rib(1.0), tip_n, attr(1.0));
        self.push_tri(end[0], end[1], tip);
    }
}

fn build_pebble(b: &mut MeshBuilder) {
    // A river stone: flat, longer than wide, a little uneven, sunk in the
    // ground. As tall as it is wide it looks like an egg.
    let rings = [
        (-0.015f32, 0.076f32, 0.15f32, 0.25f32, 0.0f32),
        (0.021, 0.092, 0.55, 0.72, 0.0),
        (0.044, 0.060, 0.85, 0.95, 0.0),
    ];
    b.add_closed_lathe(
        Vec3::ZERO,
        0.05,
        -0.04,
        &rings,
        (-0.034, 0.0, 0.05, 0.0),
        (0.053, 1.0, 1.0, 0.0),
        8,
        |ri, s| {
            let a = s as f32 * std::f32::consts::FRAC_PI_4;
            let elong = 1.24 * a.cos().powi(2) + 0.82 * a.sin().powi(2);
            let facet = 1.0 + 0.13 * ((s as f32 * 2.3 + ri as f32 * 0.6).sin());
            let dy = 0.006 * ((s as f32 * 1.9 + ri as f32).cos());
            (elong * facet, dy)
        },
    );
}

/// Broken stone: a slab split off along its bed, the chip that came off
/// beside it. Every face is flat and has its own light; nothing is round.
fn build_shard(b: &mut MeshBuilder) {
    // Each: its middle, then its outline (x, z, how high its rim stands) and
    // how far the top face is drawn in from that outline, corner by corner.
    type Corner = (f32, f32, f32, f32);
    let slab: [Corner; 6] = [
        (0.118, 0.012, 0.030, 0.10),
        (0.052, 0.082, 0.050, 0.26),
        (-0.046, 0.074, 0.066, 0.14),
        (-0.104, 0.008, 0.062, 0.32),
        (-0.058, -0.070, 0.044, 0.12),
        (0.064, -0.062, 0.028, 0.24),
    ];
    let chip: [Corner; 4] = [
        (0.044, 0.004, 0.030, 0.35),
        (-0.008, 0.036, 0.022, 0.15),
        (-0.036, -0.006, 0.012, 0.20),
        (0.010, -0.032, 0.020, 0.30),
    ];
    let parts: [(Vec3, &[Corner]); 2] =
        [(Vec3::ZERO, &slab), (Vec3::new(0.088, 0.0, 0.112), &chip)];
    for (at, outline) in parts {
        #[cfg(test)]
        let part_start = b.indices.len();
        let n = outline.len();
        let (under, over) = (-0.03, 0.4);
        let low = |i: usize| at + Vec3::new(outline[i % n].0, under, outline[i % n].1);
        let high = |i: usize| {
            let (x, z, y, inset) = outline[i % n];
            at + Vec3::new(x * (1.0 - inset), y, z * (1.0 - inset))
        };
        let mut face = |p: [Vec3; 3], shade: f32, light: f32| {
            let normal = (p[1] - p[0]).cross(p[2] - p[0]);
            let ids = p.map(|p| b.push_vert(p, normal, [shade, 0.0, light, 0.0]));
            b.push_tri(ids[0], ids[1], ids[2]);
        };
        let middle = |f: &dyn Fn(usize) -> Vec3| (0..n).map(f).sum::<Vec3>() / n as f32;
        let (top, bottom) = (middle(&high), middle(&low));
        for i in 0..n {
            // Old faces are darker than the ones the last frost made.
            let shade = 0.25 + 0.6 * ((i * 7 + n) % 5) as f32 / 4.0;
            face([low(i), high(i), low(i + 1)], shade, over);
            face([low(i + 1), high(i), high(i + 1)], shade, 0.75);
            face([high(i), top, high(i + 1)], 0.55, 1.0);
            face([low(i + 1), bottom, low(i)], shade, 0.1);
        }
        #[cfg(test)]
        b.closed_parts.push((part_start, b.indices.len()));
    }
}

fn build_twig(b: &mut MeshBuilder) {
    // Main crooked fallen branch resting on ground (length ~0.48 m).
    let spine = [
        Vec3::new(-0.025, 0.014, -0.24),
        Vec3::new(0.012, 0.022, -0.11),
        Vec3::new(-0.008, 0.028, 0.03),
        Vec3::new(0.024, 0.020, 0.15),
        Vec3::new(0.006, 0.012, 0.25),
    ];
    let radii = [0.015, 0.013, 0.011, 0.0085, 0.0055];
    b.add_closed_tube(&spine, &radii, 5, |t, s| {
        let bark = ((s as f32 * 0.37 + t * 1.3) % 1.0).clamp(0.0, 1.0);
        [bark, 0.0, 0.35 + 0.65 * (1.0 - (t - 0.5).abs()), 0.0]
    });
    // Short forked side shoot branching off near the middle.
    let fork = [
        Vec3::new(-0.005, 0.026, 0.02),
        Vec3::new(0.055, 0.036, 0.08),
        Vec3::new(0.115, 0.024, 0.14),
    ];
    let fork_r = [0.0085, 0.0065, 0.004];
    b.add_closed_tube(&fork, &fork_r, 4, |t, _| {
        [0.4 + 0.5 * t, 0.0, 0.6 + 0.35 * t, 0.0]
    });
}

fn build_leaf(b: &mut MeshBuilder) {
    // Pair of gently curled fallen leaves resting slightly above the soil.
    let leaves = [
        (
            0.0f32,
            Vec3::new(0.0, 0.012, -0.055),
            0.135f32,
            0.042f32,
            0.018f32,
        ),
        (2.25, Vec3::new(0.045, 0.014, 0.03), 0.105, 0.034, 0.014),
    ];
    for (yaw, origin, len, hw, curl) in leaves {
        b.add_arched_blade(yaw, len, curl, hw, 0.012, 0.28, origin, 0.55);
    }
}

fn build_mushroom(b: &mut MeshBuilder) {
    // Natural woodland pair: one main mushroom and a smaller leaning companion.
    let pair = [
        (Vec3::ZERO, 0.05f32, -0.04f32, 1.0f32),
        (Vec3::new(0.052, -0.004, 0.034), -0.14, 0.18, 0.62),
    ];
    for (off, tx, tz, s) in pair {
        // Tapered stem (material hint -1.0 -> warm pale cream-tan).
        let stem_rings = [
            (-0.012 * s, 0.016 * s, 0.1, 0.15, -1.0),
            (0.035 * s, 0.011 * s, 0.3, 0.55, -1.0),
            (0.082 * s, 0.010 * s, 0.4, 0.72, -1.0),
        ];
        b.add_closed_lathe(
            off,
            tx,
            tz,
            &stem_rings,
            (-0.022 * s, 0.0, 0.05, -1.0),
            (0.092 * s, 0.4, 0.70, -1.0),
            6,
            |_, _| (1.0, 0.0),
        );
        // Domed mushroom cap (color_a..color_b from crown to brim).
        let cap_rings = [
            (0.078 * s, 0.028 * s, 0.85, 0.55, -1.0),
            (0.086 * s, 0.058 * s, 0.90, 0.80, 0.0),
            (0.112 * s, 0.046 * s, 0.35, 0.94, 0.0),
        ];
        b.add_closed_lathe(
            off,
            tx,
            tz,
            &cap_rings,
            (0.072 * s, 0.9, 0.45, -1.0),
            (0.128 * s, 0.05, 1.0, 0.0),
            7,
            |ri, k| {
                let w = if ri == 1 {
                    1.0 + 0.06 * (k as f32 * 2.1).sin()
                } else {
                    1.0
                };
                (w, 0.0)
            },
        );
    }
}

fn build_fern(b: &mut MeshBuilder) {
    // 5 outer gracefully arching fronds + 3 steeper inner fronds in a layered rosette.
    for i in 0..5 {
        let fi = i as f32;
        b.add_frond(&Frond {
            yaw: fi * (std::f32::consts::TAU / 5.0) + 0.16 * (fi * 1.7).sin(),
            length: 0.40 + 0.07 * (fi * 2.3).cos(),
            height: 0.24 + 0.05 * (fi * 1.9).sin(),
            half_width: 0.092 + 0.012 * (fi * 1.3).cos(),
            droop: 0.36 + 0.08 * (fi * 2.1).sin(),
            foot_y: -0.01,
            translucency: 0.72,
        });
    }
    for i in 0..3 {
        let fi = i as f32;
        b.add_frond(&Frond {
            yaw: fi * (std::f32::consts::TAU / 3.0) + 0.55,
            length: 0.26 + 0.04 * (fi * 1.9).cos(),
            height: 0.29 + 0.04 * (fi * 2.1).sin(),
            half_width: 0.07,
            droop: 0.22,
            foot_y: -0.005,
            translucency: 0.78,
        });
    }
}

fn build_reed(b: &mut MeshBuilder) {
    // 5 tall slender arching reed blades.
    for i in 0..5 {
        let fi = i as f32;
        let yaw = fi * (std::f32::consts::TAU / 5.0) + 0.25 * (fi * 1.5).sin();
        let len = 0.16 + 0.08 * (fi * 2.1).cos().abs();
        let height = 0.78 + 0.22 * (fi * 1.7).sin();
        let hw = 0.022;
        let base = Vec3::new(yaw.cos() * 0.03, -0.02, yaw.sin() * 0.03);
        b.add_arched_blade(yaw, len, height, hw, 0.008, 0.12, base, 0.62);
    }
    // 2 slender upright cattail/bulrush stalks with russet seed heads.
    let stalks = [
        (
            Vec3::new(0.02, -0.02, 0.01),
            Vec3::new(0.04, 0.88, 0.02),
            0.76f32,
        ),
        (
            Vec3::new(-0.025, -0.02, -0.015),
            Vec3::new(-0.05, 0.72, -0.03),
            0.62,
        ),
    ];
    for (bot, top, head_y) in stalks {
        let mid = bot.lerp(top, 0.55);
        // Stalk blade (thin two-sided ribbon).
        let dir = (top - bot).normalize();
        let side = dir.cross(Vec3::Z).normalize_or_zero();
        let side = if side.length_squared() < 0.1 {
            Vec3::X
        } else {
            side
        };
        let nrm = side.cross(dir).normalize();
        let hw = 0.006;
        let v0 = b.push_vert(bot - side * hw, nrm, [0.1, 0.0, 0.2, 0.3]);
        let v1 = b.push_vert(bot + side * hw, nrm, [0.1, 0.0, 0.2, 0.3]);
        let v2 = b.push_vert(mid - side * hw, nrm, [0.5, 0.55, 0.65, 0.3]);
        let v3 = b.push_vert(mid + side * hw, nrm, [0.5, 0.55, 0.65, 0.3]);
        let v4 = b.push_vert(top, nrm, [0.9, 1.0, 1.0, 0.3]);
        b.push_tri(v0, v1, v2);
        b.push_tri(v1, v3, v2);
        b.push_tri(v2, v3, v4);

        // Cattail seed head (compact 4-sided diamond prism, material hint -0.3).
        let h_bot = bot.lerp(top, (head_y - 0.10) / top.y);
        let h_mid = bot.lerp(top, head_y / top.y);
        let h_top = bot.lerp(top, (head_y + 0.08) / top.y);
        let fwd = nrm;
        let r = 0.016;
        let p_bot = b.push_vert(h_bot, -dir, [0.9, 0.75, 0.8, -0.3]);
        let p_top = b.push_vert(h_top, dir, [1.0, 0.95, 1.0, -0.3]);
        let ring = [
            b.push_vert(h_mid + side * r, side, [0.95, 0.85, 0.9, -0.3]),
            b.push_vert(h_mid + fwd * r, fwd, [0.95, 0.85, 0.9, -0.3]),
            b.push_vert(h_mid - side * r, -side, [0.95, 0.85, 0.9, -0.3]),
            b.push_vert(h_mid - fwd * r, -fwd, [0.95, 0.85, 0.9, -0.3]),
        ];
        for s in 0..4 {
            let s1 = (s + 1) % 4;
            b.push_tri(ring[s], p_top, ring[s1]);
            b.push_tri(ring[s1], p_bot, ring[s]);
        }
    }
}

/// The top of a tussock's moss cushion at (x, z): a steep low dome, broken
/// into hummocks, whose rim runs into the ground.
fn cushion_height(x: f32, z: f32) -> f32 {
    let lumps = 0.018 * (x * 31.0 + 0.7).sin() * (z * 27.0 + 1.9).cos()
        + 0.011 * (x * 53.0 + z * 38.0 + 0.4).sin();
    let r = Vec2::new(x, z).length() / 0.2;
    0.135 * (1.0 - r * r * r) + lumps
}

/// The cushion a tussock grows out of: moss (the foot colour, `color_a`,
/// unmoved by wind), a little wider than the tuft, with sprigs that break up
/// its outline. Its rim goes on straight down (`SKIRT_M`): on a slope the
/// lower side stands clear of the ground, and one saw under it.
fn build_cushion(b: &mut MeshBuilder) {
    const MOSS: f32 = -0.6;
    const RINGS: usize = 5;
    const SEGS: usize = 18;
    const SKIRT_M: f32 = 0.2;
    let normal = |x: f32, z: f32| {
        let d = 0.012;
        let slope = |dx: f32, dz: f32| {
            (cushion_height(x + dx, z + dz) - cushion_height(x - dx, z - dz)) / (2.0 * d)
        };
        Vec3::new(-slope(d, 0.0), 1.0, -slope(0.0, d)).normalize()
    };
    let top = b.push_vert(
        Vec3::Y * cushion_height(0.0, 0.0),
        Vec3::Y,
        [0.0, 0.0, 0.5, MOSS],
    );
    let mut inner: Vec<u16> = vec![top; SEGS];
    for ring in 1..=RINGS + 1 {
        // Wound a little from ring to ring, so no spokes show.
        let skirt = ring > RINGS;
        let share = (ring as f32 / RINGS as f32).min(1.0).powf(0.8);
        let outer: Vec<u16> = (0..SEGS)
            .map(|k| {
                let a = (k as f32 + 0.5 * (ring % 2) as f32) / SEGS as f32 * std::f32::consts::TAU;
                let ragged = 1.0 + 0.13 * (a * 3.0 + 0.6).sin() + 0.07 * (a * 7.0 + 1.3).cos();
                let (x, z) = (
                    a.cos() * 0.225 * share * ragged,
                    a.sin() * 0.225 * share * ragged,
                );
                // Dark under the tuft and where it meets the ground.
                let light = 0.45 + 0.55 * (share * std::f32::consts::PI).sin();
                let down = if skirt { SKIRT_M } else { 0.0 };
                b.push_vert(
                    Vec3::new(x, cushion_height(x, z) - down, z),
                    normal(x, z),
                    [0.45 * share, 0.0, light, MOSS],
                )
            })
            .collect();
        for k in 0..SEGS {
            // The odd rings lie half a step ahead, the even ones back.
            let (a, b1) = (k, (k + 1) % SEGS);
            if ring == 1 {
                b.push_tri(top, outer[b1], outer[a]);
            } else if ring % 2 == 1 {
                b.push_tri(inner[a], inner[b1], outer[a]);
                b.push_tri(inner[b1], outer[b1], outer[a]);
            } else {
                b.push_tri(inner[a], outer[b1], outer[a]);
                b.push_tri(inner[a], inner[b1], outer[b1]);
            }
        }
        inner = outer;
    }
    for i in 0..46 {
        let fi = i as f32;
        let yaw = fi * 2.399 + 0.5 * (fi * 1.3).sin();
        let r = if i % 3 == 0 { 0.1 } else { 0.185 } + 0.022 * (fi * 2.1).sin();
        let (x, z) = (yaw.cos() * r, yaw.sin() * r);
        let base = Vec3::new(x, cushion_height(x, z) - 0.012, z);
        let (len, height) = (
            0.045 + 0.02 * (fi * 1.7).sin(),
            0.05 + 0.018 * (fi * 0.9).cos(),
        );
        b.add_arched_blade(
            yaw + 0.6 * (fi * 2.7).sin(),
            len,
            height,
            0.011,
            0.004,
            0.35,
            base,
            MOSS,
        );
    }
}

fn build_tussock(b: &mut MeshBuilder) {
    build_cushion(b);
    // The sedge: a fountain of narrow blades, the inner ones upright, the
    // outer ones flopped over (green at the foot to straw at the tips,
    // `color_b`).
    for i in 0..60 {
        let fi = i as f32;
        let outer = i % 2 == 0;
        let yaw = fi * 2.399 + 0.2 * (fi * 1.9).sin();
        let (len, height, droop) = if outer {
            (
                0.3 + 0.1 * (fi * 1.1).cos(),
                0.38 + 0.12 * (fi * 0.7).sin(),
                0.55 + 0.2 * (fi * 1.3).sin(),
            )
        } else {
            (
                0.13 + 0.09 * (fi * 1.7).cos(),
                0.55 + 0.19 * (fi * 0.9).sin(),
                0.14,
            )
        };
        let from = 0.03 + 0.04 * (fi * 3.1).sin().abs();
        let base = Vec3::new(yaw.cos() * from, 0.09, yaw.sin() * from);
        let wide = 0.0065 + 0.002 * (fi * 2.3).sin();
        // Little light through: sedge is tough and dull, not a glowing leaf.
        b.add_arched_blade(yaw, len, height, wide, 0.003, droop, base, 0.25);
    }
}

/// Build the combined procedural indexed meshes for all [`ScatterKind`]s.
pub(crate) fn build_scatter_meshes() -> (
    Vec<ScatterVertex>,
    Vec<u16>,
    [ScatterMeshRange; ScatterKind::COUNT],
) {
    let mut all_verts = Vec::new();
    let mut all_indices = Vec::new();
    let mut ranges = [ScatterMeshRange {
        first_index: 0,
        index_count: 0,
        base_vertex: 0,
        #[cfg(test)]
        vertex_count: 0,
        #[cfg(test)]
        bound_radius: 0.2,
    }; ScatterKind::COUNT];

    for kind in ScatterKind::ALL {
        let mut b = MeshBuilder::new();
        match kind {
            ScatterKind::Pebble => build_pebble(&mut b),
            ScatterKind::Twig => build_twig(&mut b),
            ScatterKind::Leaf => build_leaf(&mut b),
            ScatterKind::Mushroom => build_mushroom(&mut b),
            ScatterKind::Fern => build_fern(&mut b),
            ScatterKind::Reed => build_reed(&mut b),
            ScatterKind::Tussock => build_tussock(&mut b),
            ScatterKind::Shard => build_shard(&mut b),
        }
        let base_vertex = all_verts.len() as i32;
        let first_index = all_indices.len() as u32;
        let index_count = b.indices.len() as u32;
        #[cfg(test)]
        let vertex_count = b.verts.len() as u32;
        #[cfg(test)]
        let bound_radius = b
            .verts
            .iter()
            .map(|v| Vec3::from_array(v.pos).length())
            .fold(0.1f32, f32::max);
        all_verts.extend(b.verts);
        all_indices.extend(b.indices);
        ranges[kind.index()] = ScatterMeshRange {
            first_index,
            index_count,
            base_vertex,
            #[cfg(test)]
            vertex_count,
            #[cfg(test)]
            bound_radius,
        };
    }
    (all_verts, all_indices, ranges)
}

// ---------------------------------------------------------------------------
// WGSL Shaders (Compute Compaction + Early-Z Render)
// ---------------------------------------------------------------------------

const SCATTER_STRUCTS_WGSL: &str = r#"
struct ScatterRuleStatic {
    // x: kind (0..5), y: seed, zw: padding
    kind_seed: vec4<u32>,
    layer_mask: vec4<u32>,
    // x: min_layer_weight, y: density, z: spacing, w: base_reach
    dist: vec4<f32>,
    // x: scale_min, y: scale_max, z: max_slope, w: align_to_ground
    shape: vec4<f32>,
    // x: min_alt, y: max_alt, z: clump_inv_scale, w: clump_strength
    env: vec4<f32>,
    // rgb: linear color_a, w: roughness
    color_a: vec4<f32>,
    // rgb: linear color_b, w: wind
    color_b: vec4<f32>,
    // xy: least x and z, zw: most x and z it may grow at
    within: vec4<f32>,
};

struct ScatterRules {
    count: vec4<u32>,
    rules: array<ScatterRuleStatic, 16>,
};

struct ScatterDispatch {
    planes: array<vec4<f32>, 6>,
    // x: active rule count, y: total cells, z: instance buf cap, w: 0
    counts: vec4<u32>,
    // x: y_min, y: y_max, z: time, w: world wind
    frame_info: vec4<f32>,
    // Per rule: x=base_x, y=base_z, z=grid_n, w=cell_offset
    grids: array<vec4<i32>, 16>,
    // Per rule effective reach (4 per vec4).
    reaches: array<vec4<f32>, 4>,
    // Per kind output slice offset and capacity in scatter_instances.
    slice_offsets: array<vec4<u32>, 2>,
    slice_caps: array<vec4<u32>, 2>,
};

struct ScatterInstance {
    // xyz: world base position, w: uniform scale
    pos_scale: vec4<f32>,
    // xyz: up normal (unit), w: yaw (radians)
    up_yaw: vec4<f32>,
    // rgb: primary linear albedo, w: roughness below the point, and before it
    // how much of the land's snow lies here (0..31)
    color_a_rough: vec4<f32>,
    // rgb: secondary linear albedo, w: wind strength
    color_b_wind: vec4<f32>,
};
"#;

const SCATTER_COMPUTE_WGSL: &str = r#"
@group(0) @binding(3) var<uniform> grass: GrassParams;

@group(1) @binding(0) var<uniform> sc_rules: ScatterRules;
@group(1) @binding(1) var<uniform> sc_dispatch: ScatterDispatch;
@group(1) @binding(2) var<storage, read_write> sc_instances: array<ScatterInstance>;
@group(1) @binding(3) var<storage, read_write> sc_indirect: array<atomic<u32>>;

@group(3) @binding(0) var sc_ground_map: texture_2d<f32>;
@group(3) @binding(2) var sc_gp_near: texture_2d<u32>;
@group(3) @binding(5) var<uniform> sc_gpg: GroundPaint;
@group(3) @binding(6) var sc_gp_far: texture_2d<u32>;

struct GrassParams {
    origin0: vec2<f32>,
    origin1: vec2<f32>,
    n0: u32,
    n1: u32,
    spacing: f32,
    inner: f32,
    outer: f32,
    height: f32,
    time: f32,
    wind: f32,
    map_origin: vec2<f32>,
    map_cell: f32,
    map_n: u32,
    dry: vec4<f32>,
    extra: vec4<f32>,
};

fn sc_ground_map_at(xz: vec2<f32>) -> vec4<f32> {
    let f = (xz - grass.map_origin) / grass.map_cell;
    let top = f32(grass.map_n - 1u);
    if f.x < 0.0 || f.y < 0.0 || f.x > top || f.y > top {
        return vec4<f32>(0.0);
    }
    let i = vec2<i32>(min(floor(f), vec2<f32>(top - 1.0)));
    let t = f - vec2<f32>(i);
    let a = textureLoad(sc_ground_map, i, 0).rgb;
    let b = textureLoad(sc_ground_map, i + vec2<i32>(1, 0), 0).rgb;
    let c = textureLoad(sc_ground_map, i + vec2<i32>(0, 1), 0).rgb;
    let d = textureLoad(sc_ground_map, i + vec2<i32>(1, 1), 0).rgb;
    return vec4<f32>(mix(mix(a, b, t.x), mix(c, d, t.x), t.y), 1.0);
}

fn sc_aabb_in_frustum(c: vec3<f32>, e: vec3<f32>) -> bool {
    for (var i = 0u; i < 6u; i++) {
        let p = sc_dispatch.planes[i];
        let r = dot(e, abs(p.xyz));
        if dot(p.xyz, c) + p.w < -r {
            return false;
        }
    }
    return true;
}

fn sc_sphere_in_frustum(c: vec3<f32>, r: f32) -> bool {
    for (var i = 0u; i < 6u; i++) {
        let p = sc_dispatch.planes[i];
        if dot(p.xyz, c) + p.w < -r {
            return false;
        }
    }
    return sc_dispatch.counts.w == 0u || may_show(c-vec3<f32>(r),c+vec3<f32>(r));
}

fn sc_kind_radius(kind: u32) -> f32 {
    switch kind {
        case 0u: { return 0.14; } // Pebble
        case 1u: { return 0.28; } // Twig
        case 2u: { return 0.14; } // Leaf
        case 3u: { return 0.18; } // Mushroom
        case 4u: { return 0.52; } // Fern
        case 5u: { return 0.95; } // Reed
        case 6u: { return 0.6; } // Tussock
        default: { return 0.17; } // Shard
    }
}

fn sc_slice_offset(kind: u32) -> u32 {
    return sc_dispatch.slice_offsets[kind / 4u][kind % 4u];
}

fn sc_slice_cap(kind: u32) -> u32 {
    return sc_dispatch.slice_caps[kind / 4u][kind % 4u];
}

fn sc_rule_reach(r: u32) -> f32 {
    return sc_dispatch.reaches[r / 4u][r % 4u];
}

struct ScLayers {
    // The rule's layers here: their mean colour times their weight, and their weight.
    own: vec4<f32>,
    // The same of all that is painted here.
    all: vec4<f32>,
}

fn sc_layers_at(xz: vec2<f32>, mask: vec4<u32>) -> ScLayers {
    var out = ScLayers(vec4<f32>(0.0), vec4<f32>(0.0));
    let count = i32(sc_gpg.info.x);
    if count <= 0 {
        return out;
    }
    var wt: GpWeights;
    var sampled = false;
    let mn = sc_gpg.near;
    if mn.w >= 2.0 {
        let span = mn.z * (mn.w - 1.0);
        let dm = min(xz - mn.xy, mn.xy + vec2<f32>(span) - xz);
        if min(dm.x, dm.y) > 0.0 {
            gp_map_add(&wt, sc_gp_near, mn, xz, 1.0, count);
            sampled = true;
        }
    }
    if !sampled {
        let mf = sc_gpg.far;
        if mf.w >= 2.0 {
            let span = mf.z * (mf.w - 1.0);
            let dm = min(xz - mf.xy, mf.xy + vec2<f32>(span) - xz);
            if min(dm.x, dm.y) > 0.0 {
                gp_map_add(&wt, sc_gp_far, mf, xz, 1.0, count);
                sampled = true;
            }
        }
    }
    if !sampled {
        return out;
    }
    for (var j = 0; j < wt.n; j++) {
        let id = u32(wt.id[j]);
        let here = vec4<f32>(sc_gpg.mean_rgb[id].rgb, 1.0) * wt.w[j];
        out.all += here;
        if (mask[id >> 5u] & (1u << (id & 31u))) != 0u {
            out.own += here;
        }
    }
    return out;
}

@compute @workgroup_size(64)
fn cs_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ii = gid.x;
    if ii >= sc_dispatch.counts.y {
        return;
    }
    let rule_count = sc_dispatch.counts.x;
    var r_idx = 0u;
    var found = false;
    var g_info = vec4<i32>(0);
    for (var r = 0u; r < rule_count; r++) {
        let g = sc_dispatch.grids[r];
        let n = u32(max(g.z, 0));
        let off = u32(max(g.w, 0));
        if n > 0u && ii >= off && ii < off + n * n {
            r_idx = r;
            g_info = g;
            found = true;
            break;
        }
    }
    if !found {
        return;
    }

    let rule = sc_rules.rules[r_idx];
    let kind = rule.kind_seed.x;
    let seed = rule.kind_seed.y;
    let spacing = rule.dist.z;
    let eff_reach = sc_rule_reach(r_idx);
    if eff_reach < 1.0 {
        return;
    }

    let n = u32(g_info.z);
    let local = ii - u32(g_info.w);
    let cell = vec2<i32>(g_info.x + i32(local % n), g_info.y + i32(local / n));

    let r0 = hash21(cell.x, cell.y, seed ^ 0x1111u);
    let r1 = hash21(cell.x, cell.y, seed ^ 0x2222u);
    let r2 = hash21(cell.x, cell.y, seed ^ 0x3333u);
    let r3 = hash21(cell.x, cell.y, seed ^ 0x4444u);
    let r4 = hash21(cell.x, cell.y, seed ^ 0x5555u);
    let r5 = hash21(cell.x, cell.y, seed ^ 0x6666u);
    let r6 = hash21(cell.x, cell.y, seed ^ 0x7777u);

    let xz = (vec2<f32>(cell) + vec2<f32>(0.12 + 0.76 * r0, 0.12 + 0.76 * r1)) * spacing;
    let dist = length(xz - frame.eye.xz);
    if dist > eff_reach || any(xz < rule.within.xy) || any(xz > rule.within.zw) {
        return;
    }

    // Frustum-cull the vertical column BEFORE paint map, clumping noise, and height lookups.
    let y_mid = 0.5 * (sc_dispatch.frame_info.x + sc_dispatch.frame_info.y);
    let y_half = 0.5 * (sc_dispatch.frame_info.y - sc_dispatch.frame_info.x) + 2.5;
    let xz_margin = sc_kind_radius(kind) * rule.shape.y + 0.35;
    if !sc_aabb_in_frustum(vec3<f32>(xz.x, y_mid, xz.y), vec3<f32>(xz_margin, y_half, xz_margin)) {
        return;
    }

    // Painted ground layer weight check.
    let min_w = rule.dist.x;
    let painted = sc_layers_at(xz, rule.layer_mask);
    let layers = painted.own;
    let layer_w = layers.w;
    if layer_w < min_w {
        return;
    }

    // Organic patch clumping via GPU value noise.
    var clump_mul = 1.0;
    let clump_strength = rule.env.w;
    if clump_strength > 0.0 {
        let cn = value_noise(xz * rule.env.z, seed ^ 0xC10Du) * 0.5 + 0.5;
        clump_mul = mix(1.0, smoothstep(0.28, 0.78, cn) * 1.85, clump_strength);
    }
    let edge_w = smoothstep(min_w, min(min_w + 0.25, 1.0), layer_w);
    let prob = rule.dist.y * clump_mul * select(1.0, edge_w, min_w > 0.0);
    if r2 > prob {
        return;
    }

    // Terrain height and normal.
    var ground_h = 0.0;
    var ground_n = vec3<f32>(0.0, 1.0, 0.0);
    var map_edge_fade = 1.0;
    if grass.dry.w > 0.5 {
        let g = sc_ground_map_at(xz);
        if g.w < 0.5 {
            return;
        }
        let e = grass.map_cell;
        let gx = sc_ground_map_at(xz + vec2<f32>(e, 0.0)).x;
        let gz = sc_ground_map_at(xz + vec2<f32>(0.0, e)).x;
        ground_h = g.x;
        ground_n = normalize(vec3<f32>(g.x - gx, e, g.x - gz));
        let f = (xz - grass.map_origin) / grass.map_cell;
        let top = f32(grass.map_n - 1u);
        let inside = min(min(f.x, f.y), min(top - f.x, top - f.y)) * grass.map_cell;
        map_edge_fade = smoothstep(0.0, 6.0, inside);
    } else {
        let hf = sample_field(xz);
        if hf.water > 0.5 {
            return;
        }
        let e = 0.5;
        let gx = sample_field(xz + vec2<f32>(e, 0.0)).ground;
        let gz = sample_field(xz + vec2<f32>(0.0, e)).ground;
        ground_h = hf.ground;
        ground_n = normalize(vec3<f32>(hf.ground - gx, e, hf.ground - gz));
    }

    // Altitude band and slope cutoff.
    if ground_h < rule.env.x || ground_h > rule.env.y {
        return;
    }
    let slope = length(ground_n.xz) / max(ground_n.y, 1e-4);
    if slope > rule.shape.z {
        return;
    }

    // Smooth scale-down fade at far edge -> zero popping.
    let dist_fade = 1.0 - smoothstep(eff_reach * 0.72, eff_reach, dist);
    let fade = min(dist_fade, map_edge_fade);
    let scale = mix(rule.shape.x, rule.shape.y, r3) * fade;
    if scale < 0.03 {
        return;
    }

    // Tight 3D frustum sphere test.
    let bound_r = sc_kind_radius(kind) * scale + 0.12;
    let centre = vec3<f32>(xz.x, ground_h + bound_r * 0.4, xz.y);
    if !sc_sphere_in_frustum(centre, bound_r) {
        return;
    }

    let up = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), ground_n, rule.shape.w));
    let yaw = r4 * 6.2831853;
    let tone = 0.84 + 0.34 * r6;
    // Loose stone wears the ground's colour, a little lighter than the
    // ground, which is in the shade of its own grain.
    let like = bitcast<f32>(rule.kind_seed.z);
    let ground_c = layers.rgb / max(layers.w, 1e-3) * 1.2;
    let rule_a = mix(rule.color_a.rgb, ground_c * 1.12, like);
    let rule_b = mix(rule.color_b.rgb, ground_c * 0.8, like);
    let ca = mix(rule_a, rule_b, r5 * 0.55) * tone;
    let cb = mix(rule_a, rule_b, 0.45 + r5 * 0.55) * tone;

    var inst: ScatterInstance;
    inst.pos_scale = vec4<f32>(xz.x, ground_h, xz.y, scale);
    inst.up_yaw = vec4<f32>(up, yaw);
    let snowed = gp_snowed(painted.all.rgb / max(painted.all.w, 1e-3));
    inst.color_a_rough = vec4<f32>(ca, floor(snowed * 31.0) + clamp(rule.color_a.w, 0.0, 0.99));
    inst.color_b_wind = vec4<f32>(cb, rule.color_b.w);

    let cap = sc_slice_cap(kind);
    let off = sc_slice_offset(kind);
    let slot = atomicAdd(&sc_indirect[kind * 5u + 1u], 1u);
    if slot < cap {
        sc_instances[off + slot] = inst;
    }
}
"#;

/// The grain of small stones and other solid litter, shared by the scatter
/// and the loose stones: pits and blotches near the eye.
pub(crate) const STONE_GRAIN_WGSL: &str = r#"
// Smooth noise over the world, 0..1, for the grain of stone and bark.
fn sc_grain(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = p - i;
    let w = f * f * (3.0 - 2.0 * f);
    let c = vec3<i32>(i);
    let up = u32(c.y) * 0x9E3779B9u;
    let low = mix(mix(hash21(c.x, c.z, up), hash21(c.x + 1, c.z, up), w.x),
        mix(hash21(c.x, c.z + 1, up), hash21(c.x + 1, c.z + 1, up), w.x), w.z);
    let over = up + 0x9E3779B9u;
    let high = mix(mix(hash21(c.x, c.z, over), hash21(c.x + 1, c.z, over), w.x),
        mix(hash21(c.x, c.z + 1, over), hash21(c.x + 1, c.z + 1, over), w.x), w.z);
    return mix(low, high, w.y);
}

// The normal with the pits worked in (xyz) and the colour's grain (w).
// Call it outside any branch: it takes the slope from the pixels beside.
fn stone_grain(p: vec3<f32>, seen_p: vec3<f32>, n: vec3<f32>, dist: f32) -> vec4<f32> {
    let near = 1.0 - smoothstep(5.0, 13.0, dist);
    var pits = 0.5;
    if near > 0.0 {
        let fine = sc_grain(p * 118.0 + vec3<f32>(7.0, 2.0, 5.0));
        pits = mix(0.5, sc_grain(p * 34.0) * 0.62 + fine * 0.38, near);
    }
    let dx = dpdx(seen_p);
    let dy = dpdy(seen_p);
    let across = cross(dy, n);
    let along = cross(n, dx);
    let area = dot(dx, across);
    let slope = (across * dpdx(pits) + along * dpdy(pits)) * sign(area);
    let bumped = normalize(max(abs(area), 1e-12) * n - slope * 0.006);
    return vec4<f32>(bumped, 0.62 + 0.76 * pits);
}
"#;

const SCATTER_RENDER_WGSL: &str = r#"
struct ScatterSlice {
    offset: u32,
    cap: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(3) @binding(0) var<uniform> sc_dispatch: ScatterDispatch;
@group(3) @binding(1) var<storage, read> sc_instances: array<ScatterInstance>;
@group(3) @binding(2) var<uniform> sc_slice: ScatterSlice;

struct ScatterVsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) attr: vec4<f32>,
};

struct ScatterVsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) seen_p: vec3<f32>, // from the eye (see pipeline.rs)
    @location(1) n: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) ao_t: f32,
    // Roughness, light through it (-1: moss) and its share of the land's snow.
    @location(4) rough_trans: vec3<f32>,
};

fn scatter_none() -> ScatterVsOut {
    var out: ScatterVsOut;
    out.clip = vec4<f32>(0.0, 0.0, -2.0, 1.0);
    out.seen_p = vec3<f32>(0.0);
    out.n = vec3<f32>(0.0, 1.0, 0.0);
    out.color = vec3<f32>(0.0);
    out.ao_t = 1.0;
    out.rough_trans = vec3<f32>(0.8, 0.0, 0.0);
    return out;
}

@vertex
fn vs_scatter(v: ScatterVsIn, @builtin(instance_index) ii: u32) -> ScatterVsOut {
    if ii >= sc_slice.cap {
        return scatter_none();
    }
    let inst = sc_instances[sc_slice.offset + ii];
    let base = inst.pos_scale.xyz;
    let scale = inst.pos_scale.w;
    let up = normalize(inst.up_yaw.xyz);
    let yaw = inst.up_yaw.w;

    let cy = cos(yaw);
    let sy = sin(yaw);
    let side = normalize(cross(up, vec3<f32>(sy, 0.0, cy)));
    let fwd = cross(side, up);

    var local_p = v.pos * scale;
    let world_n = normalize(side * v.normal.x + up * v.normal.y + fwd * v.normal.z);
    var p = base + side * local_p.x + up * local_p.y + fwd * local_p.z;

    // Gentle wind sway synchronized with the grass wind direction.
    let wind_k = inst.color_b_wind.w * sc_dispatch.frame_info.w;
    let bend_w = v.attr.y;
    if wind_k > 0.0 && bend_w > 0.0 {
        let time = sc_dispatch.frame_info.z;
        let wind_dir = vec3<f32>(0.9216, 0.0, 0.3871);
        let wave = sin(dot(base.xz, wind_dir.xz) * 0.18 - time * 1.7 + value_noise(base.xz * 0.05, terrain.seed) * 2.0);
        let flutter = sin(time * 3.9 + yaw * 4.7 + dot(base.xz, vec2<f32>(0.7, 0.5)));
        let gust = wind_k * (0.10 + 0.14 * (wave * 0.5 + 0.5) + 0.03 * flutter);
        let bend = gust * bend_w * bend_w * scale;
        p += wind_dir * bend - vec3<f32>(0.0, abs(bend) * 0.22, 0.0);
    }

    var col = mix(inst.color_a_rough.rgb, inst.color_b_wind.rgb, v.attr.x);
    var trans = max(v.attr.w, 0.0);
    if v.attr.w <= -0.75 {
        // Pale cream-tan mushroom stem / gill underside.
        col = mix(vec3<f32>(0.58, 0.50, 0.36), inst.color_a_rough.rgb, 0.22);
        trans = 0.0;
    } else if v.attr.w <= -0.45 {
        // Moss cushion under a tussock: the foot colour, darker and duller,
        // no light through it. Not much darker: its rim is shaded as well,
        // and on light ground it read as a clod of tar.
        col = mix(col, inst.color_a_rough.rgb, 0.5) * vec3<f32>(0.76, 0.92, 0.6);
        trans = -1.0;
    } else if v.attr.w < -0.1 {
        // Dark russet-brown cattail seed head.
        col = mix(vec3<f32>(0.18, 0.09, 0.035), inst.color_b_wind.rgb, 0.25);
        trans = 0.0;
    }

    var out: ScatterVsOut;
    out.clip = frame.view_proj * vec4<f32>(land_bend(p, frame.eye, frame.land_curve), 1.0);
    out.seen_p = p - frame.eye;
    out.n = world_n;
    out.color = col;
    out.ao_t = v.attr.z;
    out.rough_trans = vec3<f32>(fract(inst.color_a_rough.w), trans, floor(inst.color_a_rough.w) / 31.0);
    return out;
}

// Closed solid archetypes (Pebble, Twig, Mushroom): single-sided, back-face culled, zero discard -> Early-Z.
@fragment
fn fs_scatter_solid(in: ScatterVsOut) -> @location(0) vec4<f32> {
    let world_p = in.seen_p + frame.eye;
    let to_eye = -in.seen_p;
    let v = normalize(to_eye);
    var n = normalize(in.n);
    // Nothing broken or grown is smooth.
    let grained = stone_grain(world_p, in.seen_p, n, length(to_eye));
    n = grained.xyz;
    let l = normalize(frame.light_dir);
    let ndl = max(dot(n, l), 0.0);
    let vis = sun_visibility(world_p, n, frame.eye);
    let sun_diffuse = ndl / max(1.0 - frame.ambient, 0.05);
    var light = frame_light();
    let ao_raw = screen_ao_sample(in.clip.xy, frame.sky_up.w);
    light.ao = mix(1.0, ao_raw.x, frame.sky_up.w) * mix(0.45, 1.0, in.ao_t);
    light.gi = gi_irradiance(world_p, n);
    var albedo = in.color * mix(0.62, 1.0, in.ao_t) * grained.w;
    albedo = mix(albedo, snow_colour(world_p, 0.0), snow_lies(snow_here(world_p.xz) * in.rough_trans.z, in.n.y, world_p, 0.0));
    let rough = in.rough_trans.x;
    var lit = pbr_shade(albedo, n, v, light, rough, 0.0, vis, sun_diffuse);
    lit += albedo * torch_light(world_p, n);
    lit += lamp_light(albedo, n, v, world_p, rough, 0.0);
    return vec4<f32>(hdr_safe(haze(lit, world_p)), 1.0);
}

struct Moss {
    normal: vec3<f32>,
    tone: vec3<f32>,
}

// Moss is a crowd of tiny stars: light tips over dark gaps, browner in
// patches. What is no moss comes back as it was.
fn moss_tufts(p: vec3<f32>, n: vec3<f32>, dist: f32, on: bool) -> Moss {
    if !on {
        return Moss(n, vec3<f32>(1.0));
    }
    let near = 1.0 - smoothstep(6.0, 16.0, dist);
    // The grain's slope is measured in the world, not from the pixels
    // beside: this runs for moss alone.
    let e = 0.004;
    let here = moss_grain(p);
    let slope = vec3<f32>(
        moss_grain(p + vec3<f32>(e, 0.0, 0.0)) - here,
        moss_grain(p + vec3<f32>(0.0, e, 0.0)) - here,
        moss_grain(p + vec3<f32>(0.0, 0.0, e)) - here,
    ) / e;
    let across = slope - n * dot(slope, n);
    let bumped = normalize(n - across * 0.012 * near);
    let patches = smoothstep(0.5, 0.85, sc_grain(p * 9.0));
    let tint = mix(vec3<f32>(1.0), vec3<f32>(1.16, 1.0, 0.76), patches);
    return Moss(bumped, tint * mix(1.0, 0.45 + 1.15 * here, near));
}

fn moss_grain(p: vec3<f32>) -> f32 {
    return sc_grain(p * 62.0) * 0.6 + sc_grain(p * 171.0 + vec3<f32>(3.0, 9.0, 1.0)) * 0.4;
}

// Thin foliage archetypes (Leaf, Fern, Reed): two-sided lighting & translucency, zero discard -> Early-Z.
@fragment
fn fs_scatter_foliage(in: ScatterVsOut) -> @location(0) vec4<f32> {
    let world_p = in.seen_p + frame.eye;
    let v = normalize(-in.seen_p);
    var n = normalize(in.n);
    // Seen from below, the normal is mirrored toward the eye as the grass does
    // it, never turned round: turned, it points into the ground, and half a
    // leaf goes pitch black along a sharp line.
    if dot(n, v) < 0.0 {
        n = normalize(n - v * (2.0 * dot(n, v)));
    }
    let moss = moss_tufts(world_p, n, length(in.seen_p), in.rough_trans.y < -0.5);
    n = moss.normal;
    let l = normalize(frame.light_dir);
    let ndl = max(dot(n, l), 0.0);
    let wrap = ndl * 0.62 + 0.38;
    let vis = sun_visibility(world_p, n, frame.eye);
    let sun_diffuse = wrap * wrap / max(1.0 - frame.ambient, 0.05);
    var light = frame_light();
    let ao_raw = screen_ao_sample(in.clip.xy, frame.sky_up.w);
    light.ao = mix(1.0, ao_raw.x, frame.sky_up.w) * mix(0.48, 1.0, in.ao_t);
    light.gi = gi_irradiance(world_p, n);
    var albedo = in.color * mix(0.62, 1.15, in.ao_t) * moss.tone;
    // (Its own normal, not the one turned to the eye: snow lies on the upper side.)
    albedo = mix(albedo, snow_colour(world_p, 0.0), snow_lies(snow_here(world_p.xz) * in.rough_trans.z, in.n.y, world_p, 0.0) * 0.92);
    let rough = in.rough_trans.x;
    var lit = pbr_shade(albedo, n, v, light, rough, 0.0, vis, sun_diffuse);
    let through = pow(max(dot(-v, l), 0.0), 3.0) * vis * max(in.rough_trans.y, 0.0);
    lit += albedo * frame.light_color * (1.0 - frame.ambient) * through * 0.45;
    lit += albedo * torch_light(world_p, n);
    lit += lamp_light_two_sided(albedo, n, v, world_p, rough, 0.0, 0.6);
    return vec4<f32>(hdr_safe(haze(lit, world_p)), 1.0);
}
"#;

pub(crate) fn scatter_compute_source() -> String {
    format!(
        "{}{}{}{SCATTER_STRUCTS_WGSL}{SCATTER_COMPUTE_WGSL}",
        super::clipmap::TERRAIN_COMMON_WGSL,
        super::ground_paint::ground_paint_wgsl(),
        super::clipmap::ground_depth_source(),
    )
}

pub(crate) fn scatter_render_source() -> String {
    format!(
        "{}{}{}{}{}{}{}{}{SCATTER_STRUCTS_WGSL}{STONE_GRAIN_WGSL}{}{SCATTER_RENDER_WGSL}",
        super::clipmap::clipmap_air_wgsl(),
        super::pipeline::LIGHTING_WGSL,
        super::clipmap::TERRAIN_COMMON_WGSL,
        super::clipmap::FRAME_LIGHT_WGSL,
        super::shadow::SHADOW_UNIFORMS_WGSL,
        super::shadow::CLIPMAP_SHADOW_WGSL,
        super::shadow::SHADOW_EVAL_WGSL,
        super::lights::LAMP_EVAL_WGSL,
        super::snow_wgsl::snow_wgsl("frame", "sc_grain"),
    )
}

// ---------------------------------------------------------------------------
// GPU Pipelines & Per-Renderer State
// ---------------------------------------------------------------------------

pub(crate) struct ScatterPipelines {
    cull_pipeline: wgpu::ComputePipeline,
    solid_pipeline: wgpu::RenderPipeline,
    foliage_pipeline: wgpu::RenderPipeline,
    cull_layout: wgpu::BindGroupLayout,
    render_layout: wgpu::BindGroupLayout,
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    indirect_template: wgpu::Buffer,
}

impl ScatterPipelines {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        bind_layout: &wgpu::BindGroupLayout,
        shadow_layout: &wgpu::BindGroupLayout,
        layer_layout: &wgpu::BindGroupLayout,
        ground_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scatter-compute-shader"),
            source: wgpu::ShaderSource::Wgsl(scatter_compute_source().into()),
        });
        let render_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scatter-render-shader"),
            source: wgpu::ShaderSource::Wgsl(scatter_render_source().into()),
        });

        let cull_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scatter-cull-layout"),
            entries: &[
                kit::uniform(0, wgpu::ShaderStages::COMPUTE),
                kit::uniform(1, wgpu::ShaderStages::COMPUTE),
                kit::storage(2, wgpu::ShaderStages::COMPUTE, false),
                kit::storage(3, wgpu::ShaderStages::COMPUTE, false),
                kit::uniform(4, wgpu::ShaderStages::COMPUTE),
                kit::texture_of(
                    5,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::TextureSampleType::Float { filterable: false },
                    wgpu::TextureViewDimension::D2,
                ),
            ],
        });

        let render_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scatter-render-layout"),
            entries: &[
                kit::uniform(0, wgpu::ShaderStages::VERTEX),
                kit::storage(1, wgpu::ShaderStages::VERTEX, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                            ScatterSliceUniform,
                        >() as u64),
                    },
                    count: None,
                },
            ],
        });

        let compute_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scatter-compute-pipeline-layout"),
            bind_group_layouts: &[bind_layout, &cull_layout, layer_layout, ground_layout],
            push_constant_ranges: &[],
        });
        let cull_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("scatter-cull"),
            layout: Some(&compute_layout),
            module: &compute_shader,
            entry_point: Some("cs_scatter"),
            compilation_options: Default::default(),
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        });

        let render_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scatter-render-pipeline-layout"),
            bind_group_layouts: &[bind_layout, shadow_layout, layer_layout, &render_layout],
            push_constant_ranges: &[],
        });

        let vertex_attrs = [
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 12,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: 24,
                shader_location: 2,
            },
        ];

        let make_render = |label: &str, fs_entry: &str, cull_mode: Option<wgpu::Face>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&render_pipe_layout),
                vertex: wgpu::VertexState {
                    module: &render_shader,
                    entry_point: Some("vs_scatter"),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<ScatterVertex>() as wgpu::BufferAddress,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &vertex_attrs,
                    }],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &render_shader,
                    entry_point: Some(fs_entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: Some(super::stencil::scene_depth_stencil_unmasked()),
                multisample: super::stencil::scene_multisample(false),
                multiview: None,
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            })
        };

        let solid_pipeline =
            make_render("scatter-solid", "fs_scatter_solid", Some(wgpu::Face::Back));
        let foliage_pipeline = make_render("scatter-foliage", "fs_scatter_foliage", None);

        let (verts, indices, ranges) = build_scatter_meshes();
        let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scatter-vertices"),
            contents: bytemuck::cast_slice(&verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scatter-indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let mut template = [0u32; (INDIRECT_BYTES / 4) as usize];
        for (k, range) in ranges.iter().enumerate() {
            template[k * 5] = range.index_count;
            template[k * 5 + 1] = 0; // instance_count
            template[k * 5 + 2] = range.first_index;
            template[k * 5 + 3] = range.base_vertex as u32;
            template[k * 5 + 4] = 0; // first_instance (always 0 for universal portability)
        }
        let indirect_template = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scatter-indirect-template"),
            contents: bytemuck::cast_slice(&template),
            usage: wgpu::BufferUsages::COPY_SRC,
        });

        Self {
            cull_pipeline,
            solid_pipeline,
            foliage_pipeline,
            cull_layout,
            render_layout,
            vertex_buf,
            index_buf,
            indirect_template,
        }
    }
}

pub(crate) struct ScatterGpu {
    rules_buf: wgpu::Buffer,
    /// Last [`GroundLayers::rev`] uploaded to `rules_buf` (0 = none/empty).
    rules_rev: u64,
    active_rules: Vec<ActiveRule>,
    dispatch_buf: wgpu::Buffer,
    slice_buf: wgpu::Buffer,
    last_slices: [([u32; ScatterKind::COUNT], [u32; ScatterKind::COUNT]); 1],
    slices_written: bool,
    instances_buf: wgpu::Buffer,
    instance_cap: u32,
    indirect_buf: wgpu::Buffer,
    cull_bind: super::clipmap::GroundCullBind,
    render_bind: wgpu::BindGroup,
    plan: ScatterFramePlan,
    time: f32,
    wind: f32,
    culled: bool,
}

impl ScatterGpu {
    pub fn new(device: &wgpu::Device, pipes: &ScatterPipelines) -> Self {
        let rules_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scatter-rules"),
            contents: bytemuck::bytes_of(&ScatterRulesUniform::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let dispatch_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scatter-dispatch"),
            contents: bytemuck::bytes_of(&ScatterDispatchUniform::default()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let slice_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter-slices"),
            size: SLICE_STRIDE_BYTES * ScatterKind::COUNT as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let instance_cap = 1u32;
        let instances_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter-instances"),
            size: u64::from(instance_cap) * SCATTER_INSTANCE_BYTES,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let indirect_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scatter-indirect"),
            size: INDIRECT_BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cull_bind = super::clipmap::GroundCullBind::default();
        let render_bind =
            Self::render_bind(device, pipes, &dispatch_buf, &slice_buf, &instances_buf);
        Self {
            rules_buf,
            rules_rev: 0,
            active_rules: Vec::new(),
            dispatch_buf,
            slice_buf,
            last_slices: [([0; ScatterKind::COUNT], [0; ScatterKind::COUNT])],
            slices_written: false,
            instances_buf,
            instance_cap,
            indirect_buf,
            cull_bind,
            render_bind,
            plan: ScatterFramePlan::default(),
            time: 0.0,
            wind: 0.0,
            culled: false,
        }
    }

    fn render_bind(
        device: &wgpu::Device,
        pipes: &ScatterPipelines,
        dispatch_buf: &wgpu::Buffer,
        slice_buf: &wgpu::Buffer,
        instances_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scatter-render-bg"),
            layout: &pipes.render_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: dispatch_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: instances_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: slice_buf,
                        offset: 0,
                        size: wgpu::BufferSize::new(
                            std::mem::size_of::<ScatterSliceUniform>() as u64
                        ),
                    }),
                },
            ],
        })
    }

    /// Dirty-gated upload of scatter rules from [`GroundLayers`].
    /// Does zero work when [`GroundLayers::rev`] is unchanged.
    pub fn sync_rules(
        &mut self,
        queue: &wgpu::Queue,
        layers: Option<&std::sync::Arc<GroundLayers>>,
    ) {
        let rev = layers.map_or(0, |l| l.rev());
        if rev == self.rules_rev {
            return;
        }
        self.rules_rev = rev;
        self.active_rules.clear();
        let Some(layers) = layers else {
            return;
        };
        if !layers.has_scatter() {
            return;
        }
        let mut uniform = ScatterRulesUniform::default();
        for rule in layers.scatter().iter().filter(|r| r.is_active()) {
            let i = self.active_rules.len();
            if i >= MAX_SCATTER_RULES {
                break;
            }
            uniform.rules[i] = pack_rule_static(rule);
            self.active_rules.push(ActiveRule {
                kind: rule.kind,
                spacing: rule.spacing,
                reach: rule.reach,
            });
        }
        uniform.count[0] = self.active_rules.len() as u32;
        if !self.active_rules.is_empty() {
            queue.write_buffer(&self.rules_buf, 0, bytemuck::bytes_of(&uniform));
        }
    }

    /// True when at least one active scatter rule is configured.
    pub fn is_active(&self) -> bool {
        !self.active_rules.is_empty()
    }

    /// True when this frame has cells to cull and draw.
    pub fn has_work(&self) -> bool {
        self.plan.total_cells > 0
    }

    /// Plan this frame's grid anchors and per-kind output slices.
    pub fn prepare(&mut self, eye: Vec3, scale: f32, time: f32, wind: f32) {
        self.culled = false;
        self.time = time;
        self.wind = wind;
        if self.active_rules.is_empty() || scale <= 0.0 {
            self.plan.total_cells = 0;
            return;
        }
        self.plan = ScatterFramePlan::build(&self.active_rules, eye, scale);
    }

    /// Run `cs_scatter` compute compaction. Skips completely when `total_cells == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_cull(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pipes: &ScatterPipelines,
        ring_bind: &wgpu::BindGroup,
        layer_bind: &wgpu::BindGroup,
        ground_bind: &wgpu::BindGroup,
        frustum: &Frustum,
        y_bounds: [f32; 2],
        depth: (&wgpu::Buffer, &wgpu::TextureView),
        occluding: bool,
    ) {
        self.culled = false;
        if self.plan.total_cells == 0 || self.plan.total_instance_cap == 0 {
            return;
        }
        if self.plan.total_instance_cap > self.instance_cap {
            self.instance_cap = self.plan.total_instance_cap.next_power_of_two();
            self.instances_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("scatter-instances"),
                size: u64::from(self.instance_cap) * SCATTER_INSTANCE_BYTES,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            self.cull_bind = super::clipmap::GroundCullBind::default();
            self.render_bind = Self::render_bind(
                device,
                pipes,
                &self.dispatch_buf,
                &self.slice_buf,
                &self.instances_buf,
            );
        }

        let slices_key = (self.plan.slice_offsets, self.plan.slice_caps);
        if !self.slices_written || self.last_slices[0] != slices_key {
            let mut raw = vec![0u8; (SLICE_STRIDE_BYTES * ScatterKind::COUNT as u64) as usize];
            for k in 0..ScatterKind::COUNT {
                let u = ScatterSliceUniform {
                    offset: self.plan.slice_offsets[k],
                    cap: self.plan.slice_caps[k],
                    _pad: [0; 2],
                };
                let start = k * SLICE_STRIDE_BYTES as usize;
                let bytes = bytemuck::bytes_of(&u);
                raw[start..start + bytes.len()].copy_from_slice(bytes);
            }
            queue.write_buffer(&self.slice_buf, 0, &raw);
            self.last_slices[0] = slices_key;
            self.slices_written = true;
        }

        let mut slice_offsets = [[0u32; 4]; 2];
        let mut slice_caps = [[0u32; 4]; 2];
        for k in 0..ScatterKind::COUNT {
            slice_offsets[k / 4][k % 4] = self.plan.slice_offsets[k];
            slice_caps[k / 4][k % 4] = self.plan.slice_caps[k];
        }
        let dispatch = ScatterDispatchUniform {
            planes: frustum.near_planes().map(|p| p.to_array()),
            counts: [
                self.active_rules.len() as u32,
                self.plan.total_cells,
                self.instance_cap,
                u32::from(occluding),
            ],
            frame_info: [y_bounds[0], y_bounds[1], self.time, self.wind],
            grids: self.plan.grids,
            reaches: self.plan.reaches,
            slice_offsets,
            slice_caps,
        };
        queue.write_buffer(&self.dispatch_buf, 0, bytemuck::bytes_of(&dispatch));

        encoder.copy_buffer_to_buffer(
            &pipes.indirect_template,
            0,
            &self.indirect_buf,
            0,
            INDIRECT_BYTES,
        );

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("scatter-cull"),
            timestamp_writes: None,
        });
        cpass.set_bind_group(0, ring_bind, &[]);
        let bind = self.cull_bind.get(
            device,
            &pipes.cull_layout,
            [
                &self.rules_buf,
                &self.dispatch_buf,
                &self.instances_buf,
                &self.indirect_buf,
            ],
            depth,
        );
        cpass.set_bind_group(1, bind, &[]);
        cpass.set_bind_group(2, layer_bind, &[]);
        cpass.set_bind_group(3, ground_bind, &[]);
        cpass.set_pipeline(&pipes.cull_pipeline);
        cpass.dispatch_workgroups(self.plan.total_cells.div_ceil(64), 1, 1);
        self.culled = true;
    }

    /// Issue indirect indexed draws for every active [`ScatterKind`].
    /// Does zero work when no scatter rules are active or culled.
    pub fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        pipes: &ScatterPipelines,
        ring_bind: &wgpu::BindGroup,
        shadow_bind: &wgpu::BindGroup,
        layer_bind: &wgpu::BindGroup,
    ) {
        if !self.culled || self.plan.total_cells == 0 {
            return;
        }
        pass.set_bind_group(0, ring_bind, &[]);
        pass.set_bind_group(1, shadow_bind, &[]);
        pass.set_bind_group(2, layer_bind, &[]);
        pass.set_vertex_buffer(0, pipes.vertex_buf.slice(..));
        pass.set_index_buffer(pipes.index_buf.slice(..), wgpu::IndexFormat::Uint16);

        let any_solid = ScatterKind::ALL
            .iter()
            .any(|k| !k.is_foliage() && self.plan.slice_caps[k.index()] > 0);
        if any_solid {
            pass.set_pipeline(&pipes.solid_pipeline);
            for kind in ScatterKind::ALL.iter().filter(|k| !k.is_foliage()) {
                let k = kind.index();
                if self.plan.slice_caps[k] == 0 {
                    continue;
                }
                pass.set_bind_group(
                    3,
                    &self.render_bind,
                    &[(k as u32) * SLICE_STRIDE_BYTES as u32],
                );
                pass.draw_indexed_indirect(&self.indirect_buf, (k * 20) as u64);
            }
        }

        let any_foliage = ScatterKind::ALL
            .iter()
            .any(|k| k.is_foliage() && self.plan.slice_caps[k.index()] > 0);
        if any_foliage {
            pass.set_pipeline(&pipes.foliage_pipeline);
            for kind in ScatterKind::ALL.iter().filter(|k| k.is_foliage()) {
                let k = kind.index();
                if self.plan.slice_caps[k] == 0 {
                    continue;
                }
                pass.set_bind_group(
                    3,
                    &self.render_bind,
                    &[(k as u32) * SLICE_STRIDE_BYTES as u32],
                );
                pass.draw_indexed_indirect(&self.indirect_buf, (k * 20) as u64);
            }
        }
    }
}

fn pack_rule_static(rule: &ScatterRule) -> ScatterRuleStatic {
    ScatterRuleStatic {
        meta: [
            rule.kind.index() as u32,
            rule.seed,
            rule.like_ground.to_bits(),
            0,
        ],
        layer_mask: std::array::from_fn(|i| (rule.layer_mask >> (32 * i)) as u32),
        dist: [
            rule.min_layer_weight,
            rule.density,
            rule.spacing,
            rule.reach,
        ],
        shape: [
            rule.scale.0,
            rule.scale.1,
            rule.max_slope,
            rule.kind.align_to_ground(),
        ],
        env: [
            rule.altitude.0,
            rule.altitude.1,
            1.0 / rule.clump_scale.max(0.05),
            rule.clump_strength,
        ],
        color_a: [
            rule.color_a.r,
            rule.color_a.g,
            rule.color_a.b,
            rule.roughness,
        ],
        color_b: [rule.color_b.r, rule.color_b.g, rule.color_b.b, rule.wind],
        within: [
            rule.within.0.x,
            rule.within.0.y,
            rule.within.1.x,
            rule.within.1.y,
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On a slope of 0.6 one saw under the lower rim of the moss: the
    /// tussock stood on it as on legs.
    #[test]
    fn a_tussocks_cushion_reaches_into_the_ground_on_a_slope() {
        let mut b = MeshBuilder::new();
        build_cushion(&mut b);
        for k in 0..36 {
            let down = Vec2::from_angle((k as f32 * 10.0).to_radians());
            let foot = b
                .verts
                .iter()
                .filter(|v| Vec2::new(v.pos[0], v.pos[2]).normalize_or_zero().dot(down) > 0.97)
                .map(|v| v.pos[1] + 0.6 * Vec2::new(v.pos[0], v.pos[2]).length())
                .fold(f32::MAX, f32::min);
            assert!(foot < -0.03, "{} degrees: {foot}", k * 10);
        }
    }

    #[test]
    fn all_six_scatter_meshes_have_valid_geometry_and_outward_winding() {
        let (verts, indices, ranges) = build_scatter_meshes();
        assert!(!verts.is_empty());
        assert!(!indices.is_empty());

        for kind in ScatterKind::ALL {
            let r = ranges[kind.index()];
            assert!(r.vertex_count > 0, "{kind:?} has no vertices");
            assert!(
                r.index_count > 0 && r.index_count.is_multiple_of(3),
                "{kind:?} index_count {} invalid",
                r.index_count
            );
            assert!(
                r.bound_radius > 0.05 && r.bound_radius < 2.0,
                "{kind:?} unexpected bound_radius {}",
                r.bound_radius
            );

            let v_start = r.base_vertex as usize;
            let v_end = v_start + r.vertex_count as usize;
            let local_verts = &verts[v_start..v_end];
            for (vi, v) in local_verts.iter().enumerate() {
                let p = Vec3::from_array(v.pos);
                let n = Vec3::from_array(v.normal);
                assert!(p.is_finite(), "{kind:?} vert {vi} non-finite pos");
                assert!(
                    n.is_finite() && (n.length() - 1.0).abs() < 1e-3,
                    "{kind:?} vert {vi} non-unit normal {:?}",
                    v.normal
                );
            }

            let i_start = r.first_index as usize;
            let i_end = i_start + r.index_count as usize;
            for (ti, tri) in indices[i_start..i_end]
                .as_chunks::<3>()
                .0
                .iter()
                .enumerate()
            {
                for &idx in tri {
                    assert!(
                        u32::from(idx) < r.vertex_count,
                        "{kind:?} tri {ti} OOB index {idx} >= {}",
                        r.vertex_count
                    );
                }
                let p0 = Vec3::from_array(local_verts[tri[0] as usize].pos);
                let p1 = Vec3::from_array(local_verts[tri[1] as usize].pos);
                let p2 = Vec3::from_array(local_verts[tri[2] as usize].pos);
                let cross = (p1 - p0).cross(p2 - p0);
                assert!(
                    cross.length_squared() > 1e-12,
                    "{kind:?} tri {ti} is degenerate"
                );
            }
        }

        // Verify closed back-face-culled archetypes have strictly positive
        // signed volume and outward face normals on every sub-part.
        for kind in [
            ScatterKind::Pebble,
            ScatterKind::Twig,
            ScatterKind::Mushroom,
            ScatterKind::Shard,
        ] {
            let mut b = MeshBuilder::new();
            match kind {
                ScatterKind::Pebble => build_pebble(&mut b),
                ScatterKind::Twig => build_twig(&mut b),
                ScatterKind::Mushroom => build_mushroom(&mut b),
                ScatterKind::Shard => build_shard(&mut b),
                _ => unreachable!(),
            }
            assert!(
                !b.closed_parts.is_empty(),
                "{kind:?} should record closed sub-parts"
            );
            for (pi, &(start, end)) in b.closed_parts.iter().enumerate() {
                let mut signed_vol6 = 0.0f32;
                for (ti, tri) in b.indices[start..end].as_chunks::<3>().0.iter().enumerate() {
                    let p0 = Vec3::from_array(b.verts[tri[0] as usize].pos);
                    let p1 = Vec3::from_array(b.verts[tri[1] as usize].pos);
                    let p2 = Vec3::from_array(b.verts[tri[2] as usize].pos);
                    let n = (p1 - p0).cross(p2 - p0);
                    signed_vol6 += p0.dot(p1.cross(p2));
                    let avg_vn = (Vec3::from_array(b.verts[tri[0] as usize].normal)
                        + Vec3::from_array(b.verts[tri[1] as usize].normal)
                        + Vec3::from_array(b.verts[tri[2] as usize].normal))
                    .normalize();
                    assert!(
                        n.dot(avg_vn) > 0.0,
                        "{kind:?} part {pi} tri {ti} has inward winding (n={n:?}, avg_vn={avg_vn:?})"
                    );
                }
                assert!(
                    signed_vol6 > 0.0,
                    "{kind:?} part {pi} has non-positive signed volume {signed_vol6}"
                );
            }
        }
    }

    #[test]
    fn frame_plan_snaps_to_world_cells_and_respects_budget_and_zero_when_off() {
        let rules = [
            ActiveRule {
                kind: ScatterKind::Pebble,
                spacing: 0.5,
                reach: 20.0,
            },
            ActiveRule {
                kind: ScatterKind::Fern,
                spacing: 1.0,
                reach: 36.0,
            },
        ];
        // Off when empty or scale == 0.
        assert_eq!(ScatterFramePlan::build(&[], Vec3::ZERO, 1.0).total_cells, 0);
        assert_eq!(
            ScatterFramePlan::build(&rules, Vec3::ZERO, 0.0).total_cells,
            0
        );

        // World-cell snapping: tiny camera jitter keeps exact same integer base cell.
        let p0 = ScatterFramePlan::build(&rules, Vec3::new(10.1, 0.0, -5.1), 1.0);
        let p1 = ScatterFramePlan::build(&rules, Vec3::new(10.12, 0.0, -5.09), 1.0);
        assert_eq!(p0.grids[0][0], p1.grids[0][0]);
        assert_eq!(p0.grids[0][1], p1.grids[0][1]);
        assert!(p0.total_cells > 0 && p0.total_cells <= MAX_SCATTER_CELLS);
        assert!(p0.slice_caps[ScatterKind::Pebble.index()] > 0);
        assert!(p0.slice_caps[ScatterKind::Fern.index()] > 0);
        assert_eq!(p0.slice_caps[ScatterKind::Reed.index()], 0);

        // Huge dense rule set stays safely within MAX_SCATTER_CELLS.
        let huge = [ActiveRule {
            kind: ScatterKind::Leaf,
            spacing: 0.15,
            reach: 160.0,
        }; 16];
        let p_huge = ScatterFramePlan::build(&huge, Vec3::ZERO, 1.0);
        assert!(p_huge.total_cells <= MAX_SCATTER_CELLS);
        assert!(p_huge.total_cells > 0);
    }

    #[test]
    fn scatter_packs_all_four_layer_mask_words() {
        let rule = ScatterRule::new(ScatterKind::Twig)
            .on_layers(&[0, 33, 66, 127])
            .seed(123);
        let packed = pack_rule_static(&rule);
        assert_eq!(packed.layer_mask, [1, 2, 4, 1 << 31]);
        assert_eq!(packed.meta[1], 123);
    }

    #[test]
    fn scatter_compute_shader_validates() {
        crate::render::assert_valid_wgsl(&scatter_compute_source());
    }

    // Over budget: full scatter render WGSL includes lighting, CSM shadows and lamps for naga validation.
    #[test]
    fn scatter_render_shader_validates() {
        crate::render::assert_valid_wgsl(&scatter_render_source());
    }
}
