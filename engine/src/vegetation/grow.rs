//! Tree and shrub geometry: species-shaped branching wood, leaf-card crowns
//! with baked crown occlusion, and far crowns of a few crossed cards. A port of
//! AssetGenerator's `packages/vegetation/src/trees.ts`.
//!
//! Every branch is grown inside a species crown envelope, so silhouettes read
//! as the real species. Leaves are alpha-tested cards carrying whole twig
//! clusters from the leaf atlas, with crown-ellipsoid normals for soft canopy
//! lighting.

use super::rng::{noise2, smoothstep, Rng};
use super::species::{species_cfg, CardMode, Kind, LenRef, SpeciesCfg};
use crate::rng::{hash2i, unit_of_u32};
use crate::srgb::to_linear as srgb_to_linear;
use glam::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

const DEG: f32 = PI / 180.0;
const UP: Vec3 = Vec3::Y;

/// One vertex of a vegetation part, before it becomes a [`crate::mesh::Mesh`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct VegVertex {
    pub p: Vec3,
    pub n: Vec3,
    /// Bark: `strip * 16 + u` around the branch and `v` along it. Leaves:
    /// leaf-atlas uv. Far: unused.
    pub uv: [f32; 2],
    /// Sway weight: 0 at the root, 1 at the outermost twigs.
    pub wind: f32,
    /// Per-tuft random 0..1 (leaf tint variation, flutter phase).
    pub tint: f32,
    /// Baked crown occlusion: 0 in the open, 1 deep inside.
    pub occ: f32,
    /// Linear colour (far levels; white elsewhere).
    pub color: [f32; 3],
    /// Linear autumn colour (plain far parts).
    pub autumn: [f32; 3],
    /// Far levels: 0 bark, 0.5 palm frond ribbon, 1 foliage. Leaves: unused.
    pub kind: f32,
    /// Far levels: 1 for deciduous canopies (turn in autumn).
    pub deciduous: f32,
}

#[derive(Default, Clone, Debug)]
pub(crate) struct Part {
    pub verts: Vec<VegVertex>,
    pub tris: Vec<[u32; 3]>,
}

impl Part {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn vert(
        &mut self,
        p: Vec3,
        n: Vec3,
        uv: [f32; 2],
        wind: f32,
        tint: f32,
        occ: f32,
    ) -> u32 {
        self.verts.push(VegVertex {
            p,
            n,
            uv,
            wind,
            tint,
            occ,
            color: [1.0; 3],
            autumn: [1.0; 3],
            kind: 0.0,
            deciduous: 0.0,
        });
        (self.verts.len() - 1) as u32
    }
    pub(super) fn tri(&mut self, a: u32, b: u32, c: u32) {
        self.tris.push([a, b, c]);
    }
    pub fn max_y(&self) -> f32 {
        self.verts.iter().map(|v| v.p.y).fold(0.0, f32::max)
    }
}

/// Wood, leaves and far level of one tree or shrub.
#[derive(Clone, Debug)]
pub(crate) struct Grown {
    pub wood: Part,
    pub leaves: Part,
    /// The far tree's trunk and limbs (a palm's whole head).
    pub far: Part,
    /// The far tree's crown: cards that each show a whole mass of foliage.
    pub far_crown: Part,
    pub height: f32,
    pub trunk_radius: f32,
    pub crown_radius: f32,
}

fn perp_basis(t: Vec3) -> (Vec3, Vec3) {
    let r = if t.y.abs() < 0.92 { UP } else { Vec3::X };
    let p1 = t.cross(r).normalize();
    let p2 = t.cross(p1).normalize();
    (p1, p2)
}

fn lin3(c: [f32; 3]) -> [f32; 3] {
    [
        srgb_to_linear(c[0]),
        srgb_to_linear(c[1]),
        srgb_to_linear(c[2]),
    ]
}

// -------------------------------------------------------------------------
// Crown envelope
// -------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Envelope {
    base: f32,
    top: f32,
    rx: f32,
    rz: f32,
    prof: fn(f32) -> f32,
    cx: f32,
    cz: f32,
}

impl Envelope {
    fn cy(&self) -> f32 {
        (self.base + self.top) * 0.5
    }
    fn ry(&self) -> f32 {
        (self.top - self.base) * 0.5
    }
    fn centre(&self) -> Vec3 {
        Vec3::new(self.cx, self.cy(), self.cz)
    }
    /// Normalised radius: about 1 on the envelope surface.
    fn rel(&self, p: Vec3) -> f32 {
        let t = (p.y - self.base) / (self.top - self.base);
        if t > 1.0 {
            return 1.0 + (t - 1.0) * 4.0;
        }
        let f = (self.prof)(t.clamp(0.0, 1.0)).max(0.02);
        let dx = (p.x - self.cx) / (self.rx * f);
        let dz = (p.z - self.cz) / (self.rz * f);
        let r = (dx * dx + dz * dz).sqrt();
        if t < 0.0 {
            r.max(1.0 - t * 3.0)
        } else {
            r
        }
    }
    fn inside(&self, p: Vec3) -> bool {
        self.rel(p) <= 1.0
    }
    /// Ellipsoid normal and depth (0 centre, 1 surface) for lighting.
    fn shade(&self, p: Vec3) -> (Vec3, f32) {
        let o = Vec3::new(
            (p.x - self.cx) / self.rx,
            (p.y - self.cy()) / self.ry(),
            (p.z - self.cz) / self.rz,
        );
        let d = o.length();
        if d < 1e-4 {
            (UP, d)
        } else {
            (o / d, d)
        }
    }
}

// -------------------------------------------------------------------------
// Branch growth
// -------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Branch {
    pts: Vec<Vec3>,
    rad: Vec<f32>,
    arc: Vec<f32>,
    level: usize,
    /// Path distance from the root at the branch base.
    d0: f32,
    children: usize,
    /// Index in Skeleton::branches, set when build_skeleton spawns a limb.
    parent: usize,
}

impl Branch {
    fn new(pts: Vec<Vec3>, r0: f32, r_tip: f32, level: usize, d0: f32, taper: f32) -> Self {
        let mut arc = vec![0.0];
        for i in 1..pts.len() {
            arc.push(arc[i - 1] + pts[i].distance(pts[i - 1]));
        }
        let total = arc.last().copied().filter(|t| *t > 0.0).unwrap_or(1.0);
        let rad = arc
            .iter()
            .map(|a| r_tip + (r0 - r_tip) * (1.0 - a / total).max(0.0).powf(taper))
            .collect();
        Self {
            pts,
            rad,
            arc,
            level,
            d0,
            children: 0,
            parent: 0,
        }
    }
    fn len(&self) -> f32 {
        *self.arc.last().unwrap_or(&0.0)
    }
    /// Point, tangent and radius at fraction `t` along the branch.
    fn sample(&self, t: f32) -> (Vec3, Vec3, f32) {
        let total = self.len();
        let s = t.clamp(0.0, 1.0) * total;
        let mut i = 1;
        while i < self.arc.len() - 1 && self.arc[i] < s {
            i += 1;
        }
        let (a0, a1) = (self.arc[i - 1], self.arc[i]);
        let f = if a1 > a0 { (s - a0) / (a1 - a0) } else { 0.0 };
        let p = self.pts[i - 1].lerp(self.pts[i], f);
        let tan = (self.pts[i] - self.pts[i - 1]).normalize_or(UP);
        (
            p,
            tan,
            self.rad[i - 1] + (self.rad[i] - self.rad[i - 1]) * f,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn grow_path(
    rng: &mut Rng,
    start: Vec3,
    dir: Vec3,
    len: f32,
    segs: u32,
    up: f32,
    curve: f32,
    env: Option<&Envelope>,
    min_len: f32,
) -> Vec<Vec3> {
    let mut pts = vec![start];
    let mut d = dir.normalize();
    let mut p = start;
    let seg_l = len / segs as f32;
    let mut acc = 0.0;
    for i in 0..segs {
        if i > 0 {
            d += UP * (up * seg_l);
            d += rng.on_sphere() * (curve * seg_l.sqrt() * 0.45);
            d = d.normalize();
        }
        let np = p + d * seg_l;
        if let Some(env) = env {
            if acc + seg_l > min_len && !env.inside(np) {
                // Bisect to the envelope boundary.
                let (mut lo, mut hi) = (0.0f32, 1.0f32);
                for _ in 0..6 {
                    let m = (lo + hi) / 2.0;
                    if env.inside(p + d * (seg_l * m)) {
                        lo = m;
                    } else {
                        hi = m;
                    }
                }
                if lo * seg_l > 0.08 {
                    pts.push(p + d * (seg_l * lo));
                }
                break;
            }
        }
        p = np;
        acc += seg_l;
        pts.push(p);
    }
    pts
}

struct Skeleton {
    branches: Vec<Branch>,
    env: Envelope,
    height: f32,
    max_path: f32,
}

fn build_skeleton(cfg: &SpeciesCfg, rng: &mut Rng) -> Skeleton {
    let h = rng.range(cfg.height.0, cfg.height.1);
    let w_scale = rng.range(0.88, 1.12);
    let mut branches: Vec<Branch> = Vec::new();

    // Trunk.
    let mut lean_dir = rng.on_sphere();
    lean_dir.y = 0.0;
    let lean_dir = lean_dir.normalize_or(Vec3::X);
    let trunk_dir = (UP + lean_dir * (cfg.lean * rng.range(0.4, 1.2))).normalize();
    let trunk_len = (h * cfg.trunk_top).max(0.05);
    let trunk_segs = if trunk_len < 0.5 {
        1
    } else {
        ((trunk_len / 0.7).round() as u32).max(6)
    };
    let t_pts = grow_path(
        rng,
        Vec3::new(0.0, -0.15, 0.0),
        trunk_dir,
        trunk_len + 0.15,
        trunk_segs,
        cfg.trunk_up,
        cfg.trunk_curve,
        None,
        0.0,
    );
    let excurrent = cfg.trunk_top > 0.8;
    let trunk_r = cfg.trunk_r * rng.range(0.9, 1.1);
    let top = *t_pts.last().expect("trunk has points");
    branches.push(Branch::new(
        t_pts,
        trunk_r * 1.05,
        if excurrent { 0.02 } else { trunk_r * 0.78 },
        0,
        0.0,
        if excurrent { 0.9 } else { 1.0 },
    ));

    let rx = cfg.width * w_scale * rng.range(0.92, 1.08);
    let rz = cfg.width * w_scale * rng.range(0.92, 1.08);
    let cx = if excurrent {
        top.x * 0.4 + rng.range(-0.2, 0.2)
    } else {
        top.x + rng.range(-0.3, 0.3)
    };
    let cz = if excurrent {
        top.z * 0.4 + rng.range(-0.2, 0.2)
    } else {
        top.z + rng.range(-0.3, 0.3)
    };
    let env = Envelope {
        base: h * cfg.crown_base,
        top: h,
        rx,
        rz,
        prof: cfg.prof,
        cx,
        cz,
    };

    // Depth-first like the original, so branch order (and wind paths) match.
    fn spawn(
        cfg: &SpeciesCfg,
        env: &Envelope,
        rng: &mut Rng,
        branches: &mut Vec<Branch>,
        parent: usize,
        li: usize,
    ) {
        let Some(lv) = cfg.levels.get(li).copied() else {
            return;
        };
        let nodes = rng.int(lv.n.0, lv.n.1);
        let per_node = match lv.whorl {
            Some(w) if lv.start < 1.0 => w,
            _ => 1,
        };
        let is_top = lv.start >= 1.0;
        let mut az = rng.range(0.0, TAU);
        let p_len = branches[parent].len();
        for k in 0..nodes {
            let t = if is_top {
                1.0
            } else {
                lv.start
                    + (lv.end - lv.start)
                        * ((k as f32 + 0.5 + rng.range(-0.35, 0.35)) / nodes as f32)
            };
            let (p, tan, pr) = branches[parent].sample(t);
            for w in 0..per_node {
                let mut a = az
                    + if per_node > 1 {
                        (w as f32 / per_node as f32) * TAU + rng.range(-0.25, 0.25)
                    } else {
                        0.0
                    };
                if is_top {
                    a = az + (k as f32 / nodes as f32) * TAU + rng.range(-0.3, 0.3);
                }
                let ang = (lv.angle + rng.range(-lv.angle_var, lv.angle_var)) * DEG;
                let (p1, p2) = perp_basis(tan);
                let mk = |aa: f32| {
                    let radial = p1 * aa.cos() + p2 * aa.sin();
                    (tan * ang.cos() + radial * ang.sin()).normalize()
                };
                let mut dir = mk(a);
                if dir.y < -0.3 && li > 0 {
                    dir = mk(a + PI);
                }
                let mut len = match lv.len_ref {
                    LenRef::Width => lv.len * env.rx,
                    LenRef::Parent => lv.len * p_len * (1.0 - t * 0.45),
                };
                len *= rng.range(0.75, 1.1);
                let segs = lv.segs.max(1);
                let min_len = len.min(match lv.len_ref {
                    LenRef::Width => 0.8,
                    LenRef::Parent => 0.25,
                });
                let pts = grow_path(rng, p, dir, len, segs, lv.up, lv.curve, Some(env), min_len);
                if pts.len() < 2 {
                    continue;
                }
                let r0 = (pr * lv.rr * rng.range(0.85, 1.05)).max(0.008);
                let d0 = branches[parent].d0 + t * p_len;
                branches.push(Branch::new(
                    pts,
                    r0,
                    (r0 * 0.18).max(0.004),
                    li + 1,
                    d0,
                    1.0,
                ));
                branches[parent].children += 1;
                let me = branches.len() - 1;
                branches[me].parent = parent;
                spawn(cfg, env, rng, branches, me, li + 1);
            }
            az += lv.phyllo * DEG + rng.range(-0.3, 0.3);
        }
    }
    spawn(cfg, &env, rng, &mut branches, 0, 0);

    let mut max_path: f32 = 1.0;
    let mut max_y: f32 = 0.0;
    for b in &branches {
        max_path = max_path.max(b.d0 + b.len());
        for p in &b.pts {
            max_y = max_y.max(p.y);
        }
    }
    Skeleton {
        branches,
        env,
        height: h.max(max_y),
        max_path,
    }
}

// -------------------------------------------------------------------------
// Wood
// -------------------------------------------------------------------------

/// Bark texture strips in the bark atlas (wood `uv.x = strip * 16 + u`):
/// [`BARK_COLS`] across, two rows.
pub const BARK_STRIPS: u32 = 16;
/// Bark strips side by side in one row of the bark atlas.
pub const BARK_COLS: u32 = 8;

pub(super) fn branch_frames(pts: &[Vec3]) -> Vec<(Vec3, Vec3)> {
    let n = pts.len();
    // Parallel-transport frames.
    let tans: Vec<Vec3> = (0..n)
        .map(|i| (pts[(i + 1).min(n - 1)] - pts[i.saturating_sub(1)]).normalize_or(UP))
        .collect();
    let (mut nx, mut ny) = perp_basis(tans[0]);
    let mut frames = Vec::with_capacity(n);
    for i in 0..n {
        if i > 0 {
            let q = Quat::from_rotation_arc(tans[i - 1], tans[i]);
            nx = q * nx;
            ny = tans[i].cross(nx).normalize();
            nx = ny.cross(tans[i]).normalize();
        }
        frames.push((nx, ny));
    }
    frames
}

/// How high the roots climb the foot of a trunk (m, e-folding).
const ROOT_M: f32 = 0.22;

/// A trunk with rings close together at its foot, for the roots to spread
/// from, and one under the ground, so that no root hangs over a slope.
fn rooted(b: &Branch) -> Branch {
    let mut b = b.clone();
    for (k, s) in [0.12, 0.3, 0.6, 1.0].into_iter().enumerate() {
        let (i, whole) = (k + 1, b.arc[k + 1]);
        if whole < s + 0.15 {
            break;
        }
        let t = (s - b.arc[k]) / (whole - b.arc[k]);
        b.pts.insert(i, b.pts[k].lerp(b.pts[i], t));
        b.rad.insert(i, b.rad[k] + (b.rad[i] - b.rad[k]) * t);
        b.arc.insert(i, s);
    }
    b.pts.insert(0, b.pts[0] - UP * 0.5);
    b.rad.insert(0, b.rad[0]);
    b.arc.insert(0, b.arc[0]);
    b
}

/// A trunk that ends where it parts into limbs, closed by a knuckle they
/// grow out of: its last ring alone was an open rim round them.
fn rounded(b: &Branch) -> Branch {
    let mut b = b.clone();
    let n = b.pts.len();
    let (top, r) = (b.pts[n - 1], b.rad[n - 1]);
    let up = (top - b.pts[n - 2]).normalize_or(UP);
    for (along, wide) in [(0.4, 0.92), (0.8, 0.6), (1.0, 0.05)] {
        b.pts.push(top + up * r * along);
        b.rad.push(r * wide);
        b.arc.push(b.arc[n - 1]);
    }
    b
}

/// How far the roots push the bark out at place `j` of the `radial` round a
/// trunk's foot (of its radius): every other place (every fourth round a
/// fine tube) is a root, each of its own strength.
fn root_push(t: &SpeciesCfg, j: u32, radial: u32, y: f32, seed: u32) -> f32 {
    let j = j % radial;
    // A fine tube takes two more places to run each root out.
    let (root, beside) = if radial >= 20 {
        (
            (j + 1) / 4 * 4 % radial,
            [0.0, 0.45, 1.0, 0.45][(j % 4) as usize],
        )
    } else {
        (j, (j % 2) as f32)
    };
    let own = unit_of_u32(hash2i(seed ^ 0x2007, root as i32, 7));
    let push = (0.5 + 1.1 * own) * (1.0 - beside) + 0.12 * beside;
    t.roots * push * (-y.max(0.0) / ROOT_M).exp()
}

#[allow(clippy::too_many_arguments)]
fn tube(
    part: &mut Part,
    b: &Branch,
    radial: u32,
    strip: u32,
    max_path: f32,
    env: Option<&Envelope>,
    trunk: Option<&SpeciesCfg>,
    seed: u32,
) {
    let n = b.pts.len();
    if n < 2 {
        return;
    }
    let frames = branch_frames(&b.pts);
    let r0 = b.rad[0];
    let wraps = ((TAU * r0) / 0.55).round().max(1.0);
    let wrap_width = (TAU * r0.max(0.02)) / wraps;
    let base = part.verts.len() as u32;
    let mut v = (seed % 97) as f32 * 0.173;
    for (i, &(fx, fy)) in frames.iter().enumerate() {
        if i > 0 {
            v += b.pts[i].distance(b.pts[i - 1]) / (wrap_width * 4.0 * (b.rad[i] / r0).max(0.35));
        }
        let c = b.pts[i];
        let mut r = b.rad[i];
        let y = c.y;
        if let Some(t) = trunk {
            r *= 1.0 + t.flare * (-y.max(0.0) / t.flare_m).exp();
        }
        let w = (b.d0 + b.arc[i]) / max_path;
        let mut occ = 0.0;
        if let Some(env) = env {
            let (_, d) = env.shade(c);
            if d < 1.05 {
                occ = 0.55 * (1.0 - smoothstep(0.2, 1.05, d));
            }
        }
        occ = occ.max(0.5 * (-y.max(0.0) / 0.35).exp());
        for j in 0..=radial {
            let a = (j as f32 / radial as f32) * TAU;
            let (sa, ca) = a.sin_cos();
            let nn = fx * ca + fy * sa;
            let mut rr = r;
            if let Some(t) = trunk.filter(|t| t.lobes > 0.0) {
                let k = noise2(0x7ee5, ca * 1.3 + seed as f32 * 0.01, y * 0.35) * 0.6
                    + noise2(0x7ee5, sa * 2.1, y * 0.9 + 4.2) * 0.4;
                rr *= 1.0
                    + t.lobes * k * (1.0 + 1.5 * (-y.max(0.0) / (0.8 * t.flare_m / 0.45)).exp());
            }
            let mut n = nn;
            if let Some(t) = trunk.filter(|t| t.roots > 0.0) {
                let push = root_push(t, j, radial, y, seed);
                rr += r * push;
                n = (nn + UP * push).normalize();
            }
            part.vert(
                c + nn * rr,
                n,
                [strip as f32 * 16.0 + (j as f32 / radial as f32) * wraps, v],
                w,
                0.0,
                occ,
            );
        }
    }
    let rs = radial + 1;
    for i in 0..(n as u32 - 1) {
        for j in 0..radial {
            let a = base + i * rs + j;
            let b2 = a + rs;
            part.tri(a, a + 1, b2);
            part.tri(a + 1, b2 + 1, b2);
        }
    }
}

/// A bark tube through `pts` tapering from `r0` to `r1` (stems of shrubs
/// and hedges), swaying by `wind` at its far end.
pub(super) fn tube_along(
    part: &mut Part,
    pts: &[Vec3],
    r0: f32,
    r1: f32,
    strip: u32,
    radial: u32,
    wind: f32,
) {
    let b = Branch::new(pts.to_vec(), r0, r1, 1, 0.0, 1.0);
    let max_path = b.len().max(1e-3) / wind.max(1e-3);
    let seed = (pts[0].x * 97.0).abs() as u32;
    tube(part, &b, radial, strip, max_path, None, None, seed);
}

fn build_wood(cfg: &SpeciesCfg, sk: &Skeleton, seed: u32, max_level: usize) -> Part {
    let mut part = Part::default();
    for (i, b) in sk.branches.iter().enumerate() {
        if b.level > max_level {
            continue;
        }
        let radial = if b.level == 0 {
            if cfg.trunk_r > 0.1 {
                10
            } else {
                6
            }
        } else {
            cfg.levels[b.level - 1].radial
        };
        let (env, trunk) = if b.level == 0 {
            (None, Some(cfg))
        } else {
            (Some(&sk.env), None)
        };
        let mut whole = std::borrow::Cow::Borrowed(b);
        if trunk.is_some_and(|t| t.roots > 0.0) {
            whole = std::borrow::Cow::Owned(rooted(&whole));
        }
        if trunk.is_some() && b.rad.last().is_some_and(|r| *r > 0.05) {
            whole = std::borrow::Cow::Owned(rounded(&whole));
        }
        tube(
            &mut part,
            &whole,
            radial,
            cfg.bark,
            sk.max_path,
            env,
            trunk,
            seed + i as u32 * 7,
        );
    }
    part
}

// -------------------------------------------------------------------------
// Leaf cards
// -------------------------------------------------------------------------

const ATLAS_GRID: u32 = 4;

/// Leaf-atlas uv for a cell: (u, v) in 0..1, v = 0 at the card base.
fn cell_uv(cell: u32, u: f32, v: f32, wide_cells: f32) -> [f32; 2] {
    let (cx, cy) = ((cell % ATLAS_GRID) as f32, (cell / ATLAS_GRID) as f32);
    let m = 0.006;
    [
        (cx + m + u * (wide_cells - 2.0 * m)) / ATLAS_GRID as f32,
        (cy + 1.0 - m - v * (1.0 - 2.0 * m)) / super::atlas::LEAF_ROWS as f32,
    ]
}

/// How far a leaf card's normals lean outwards at its edges.
const CARD_BULGE: f32 = 0.7;
/// How much more a leaf card's foot is shaded than its tips.
const CARD_FOOT_OCC: f32 = 0.45;

#[allow(clippy::too_many_arguments)]
pub(super) fn add_card(
    part: &mut Part,
    base: Vec3,
    axis: Vec3,
    side: Vec3,
    w: f32,
    h: f32,
    cell: u32,
    sph_n: Vec3,
    card_n: Vec3,
    wind: f32,
    tint: f32,
    occ: f32,
    flip: bool,
) {
    let s = if card_n.dot(sph_n) >= 0.0 { 1.0 } else { -1.0 };
    let flat = sph_n * 0.78 + card_n * (0.22 * s);
    // A tuft's foot stands deeper in the crown than its tips: from afar, where
    // its leaves blur into one, this keeps tuft apart from tuft. (Hanging
    // strands have no such foot.)
    let foot = if axis.y < -0.6 { 0.0 } else { CARD_FOOT_OCC };
    let i0 = part.verts.len() as u32;
    for (a, b) in [(-0.5, 0.0), (0.5, 0.0), (0.5, 1.0), (-0.5, 1.0)] {
        // Bulging a little, so no card catches the light as a flat plate.
        let n = (flat + side * (a * CARD_BULGE) + axis * ((b - 0.5) * CARD_BULGE)).normalize();
        let p = base + side * (a * w) + axis * (b * h);
        let u = if flip { 0.5 - a } else { a + 0.5 };
        part.vert(
            p,
            n,
            cell_uv(super::atlas::spray(cell, tint), u, b, 1.0),
            (wind + b * 0.12).min(1.0),
            tint,
            (occ + foot * (1.0 - b)).min(1.0),
        );
    }
    // Both faces: cards are seen from either side.
    part.tri(i0, i0 + 1, i0 + 2);
    part.tri(i0, i0 + 2, i0 + 3);
    part.tri(i0, i0 + 2, i0 + 1);
    part.tri(i0, i0 + 3, i0 + 2);
}

/// `keep`: fraction of tufts kept (coarser levels), each grown to hold the leaf area.
/// `tuft`: their size, 1 for a full crown.
fn build_leaves(
    cfg: &SpeciesCfg,
    sk: &Skeleton,
    rng: &mut Rng,
    keep: f32,
    anchor_level: Option<usize>,
    tuft: f32,
) -> Part {
    if cfg.card_mode == CardMode::Hang {
        return build_curtains(cfg, sk, rng, keep);
    }
    let mut part = Part::default();
    let env = sk.env;
    let leaf_levels = cfg
        .leaf_levels
        .clone()
        .unwrap_or_else(|| vec![cfg.levels.len()]);
    let max_level = cfg.levels.len();
    let grow = tuft * if keep < 1.0 { keep.powf(-0.4) } else { 1.0 };

    type TwigRoot = Option<(Vec3, f32)>;
    let mut place_card =
        |rng: &mut Rng, pt: Vec3, tan: Vec3, w_path: f32, scale: f32, root: TwigRoot| {
            // Draw every random number whether or not the card is kept, so all
            // levels place their cards in the same spots.
            let kept = rng.float() < keep;
            let mut pt = pt;
            let size = cfg.leaf_size * 1.3 * scale * rng.range(0.8, 1.2) * grow;
            if cfg.card_mode != CardMode::Flat {
                // Unmodelled twigs: scatter the tuft round the branch, biased outwards.
                let (q1, q2) = perp_basis(tan);
                let a = rng.range(0.0, TAU);
                let mut off = q1 * a.cos() + q2 * a.sin();
                let to_out = (pt - env.centre()).normalize_or(UP);
                if off.dot(to_out) < 0.0 {
                    off *= -0.6;
                }
                pt += off * rng.range(0.0, cfg.leaf_size * 0.8);
            }
            let (sph, d) = env.shade(pt);
            let mut outward = Vec3::new(pt.x - env.cx, 0.0, pt.z - env.cz);
            if outward.length_squared() < 1e-4 {
                outward = rng.on_sphere();
                outward.y = 0.0;
            }
            let outward = outward.normalize_or(Vec3::X);
            let (axis, mut nrm0) = match cfg.card_mode {
                CardMode::Flat => {
                    let side_dir = tan.cross(UP).normalize_or(Vec3::X) * rng.sign();
                    let axis = (tan + side_dir * rng.range(0.3, 1.0) + UP * rng.range(-0.45, 0.35))
                        .normalize();
                    pt.y += rng.range(-0.25, 0.2);
                    (axis, UP + rng.on_sphere() * 0.25)
                }
                CardMode::Up => {
                    let axis = (UP * 1.2 + outward * rng.range(0.2, 0.7) + rng.on_sphere() * 0.35)
                        .normalize();
                    (axis, outward + rng.on_sphere() * 0.6)
                }
                CardMode::Tuft => {
                    let axis =
                        (UP * 0.9 + tan * 0.6 + outward * 0.3 + rng.on_sphere() * 0.45).normalize();
                    (axis, rng.on_sphere())
                }
                CardMode::Cluster | CardMode::Hang => {
                    let rnd = rng.on_sphere();
                    let axis = (tan * 0.55 + outward * 0.5 + rnd * 0.75 + UP * 0.25).normalize();
                    (axis, UP * 0.7 + sph * 0.5 + rng.on_sphere() * 0.8)
                }
            };
            nrm0 -= axis * nrm0.dot(axis);
            if nrm0.length_squared() < 1e-4 {
                nrm0 = perp_basis(axis).0;
            }
            let nrm0 = nrm0.normalize();
            let side = axis.cross(nrm0).normalize();
            let occ = (0.8 * (1.0 - smoothstep(0.25, 1.0, d)) + 0.25 * (-sph.y).clamp(0.0, 1.0))
                .clamp(0.0, 1.0);
            let tint = rng.float();
            let base = pt - axis * (size * 0.08);
            // The twig in the atlas starts at bottom centre. Root it on
            // surviving wood, turning its fan toward the original tip so
            // different twigs on one pruned limb still spread apart.
            let (base, axis, side, nrm0, w_path) = if let Some((root, wind)) = root.filter(|_| kept)
            {
                let aim = (base + axis * size - root).normalize_or(axis);
                let turn = Quat::from_rotation_arc(axis, aim);
                (root, aim, turn * side, turn * nrm0, wind)
            } else {
                (base, axis, side, nrm0, w_path)
            };
            let n_cross = cfg.cross.max(1);
            for c in 0..n_cross {
                let (mut sd, mut nr) = (side, nrm0);
                if c > 0 {
                    let q = Quat::from_axis_angle(axis, (PI / n_cross as f32) * c as f32);
                    sd = q * side;
                    nr = q * nrm0;
                }
                let flip = rng.chance(0.5);
                if kept {
                    add_card(
                        &mut part,
                        base,
                        axis,
                        sd,
                        size,
                        size,
                        cfg.leaf_cell,
                        sph,
                        nr,
                        w_path,
                        tint,
                        occ,
                        flip,
                    );
                }
            }
        };

    let mut density = cfg.density;
    if let Some(cards) = cfg.cards {
        let (mut total, mut n) = (0.0, 0);
        for b in sk
            .branches
            .iter()
            .filter(|b| leaf_levels.contains(&b.level))
        {
            let terminal = b.level == max_level || b.children == 0;
            let start = if terminal {
                cfg.leaf_start
            } else {
                cfg.leaf_start.max(0.55)
            };
            total += b.len() * (1.0 - start);
            n += 1;
        }
        density = ((cards as f32 - n as f32) / total.max(1.0)).max(0.5);
    }
    for b in sk
        .branches
        .iter()
        .filter(|b| leaf_levels.contains(&b.level))
    {
        let len = b.len();
        let terminal = b.level == max_level || b.children == 0;
        let start = if terminal {
            cfg.leaf_start
        } else {
            cfg.leaf_start.max(0.55)
        };
        // A sparse crown cannot hide the gap left when a twig is
        // omitted from this LOD. Its first missing ancestor starts on
        // the retained limb and has that limb's exact wind distance.
        let anchor = |p, w| {
            anchor_level.map(|level| {
                let mut limb = b;
                if limb.level <= level {
                    return (p, w);
                }
                while limb.level > level + 1 {
                    limb = &sk.branches[limb.parent];
                }
                (limb.pts[0], limb.d0 / sk.max_path)
            })
        };
        let count = ((len * (1.0 - start) * density * rng.range(0.85, 1.15)).round() as u32).max(1);
        for i in 0..count {
            let t = start + (1.0 - start) * ((i as f32 + rng.range(0.1, 0.9)) / count as f32);
            let (p, tan, _) = b.sample(t);
            let w = (b.d0 + t * len) / sk.max_path;
            place_card(rng, p, tan, w.max(0.35), 1.0, anchor(p, w));
        }
        // Tip card.
        let (p, tan, _) = b.sample(1.0);
        place_card(
            rng,
            p,
            tan,
            ((b.d0 + len) / sk.max_path).max(0.4),
            1.1,
            anchor(p, (b.d0 + len) / sk.max_path),
        );
    }

    if let Some(per_m) = cfg.trunk_leaves {
        let trunk = &sk.branches[0];
        let tl = trunk.len();
        let s0 = ((env.base - trunk.pts[0].y) / tl).max(0.02);
        let count = (tl * (1.0 - s0) * per_m).round() as u32;
        for i in 0..count {
            let t = s0 + (1.0 - s0) * ((i as f32 + rng.float()) / count as f32);
            let (mut p, tan, _) = trunk.sample(t);
            let mut out = rng.on_sphere();
            out.y = 0.0;
            let out = out.normalize_or(Vec3::X);
            let r = env.rx
                * (cfg.prof)(((p.y - env.base) / (env.top - env.base)).clamp(0.0, 1.0))
                * rng.range(0.1, 0.6);
            let root = p;
            p += out * r;
            let dir = if cfg.card_mode == CardMode::Flat {
                out
            } else {
                tan
            };
            place_card(
                rng,
                p,
                dir,
                (t * tl / sk.max_path).max(0.3),
                0.95,
                anchor_level.map(|_| (root, t * tl / sk.max_path)),
            );
        }
    }
    part
}

/// A weeping crown: from the leafy branches hang tresses, each a bunch of
/// chains of tall cards (strands drawn base up in the cell, so a card's
/// top is where it hangs from), the first card leaning out over the dome,
/// the rest falling nearly straight. Each tress has its own hem, lower on
/// the outside (0.3 m) than near the trunk (3 m), its middle strands
/// longest, so the hem is ragged and the trunk shows between tresses.
/// About `cfg.cards` cards in all; `keep` < 1 keeps that share of the
/// chains, each wider, and every chain draws the same random numbers either
/// way, so the coarser levels hang in the same places.
fn build_curtains(cfg: &SpeciesCfg, sk: &Skeleton, rng: &mut Rng, keep: f32) -> Part {
    let mut part = Part::default();
    let env = sk.env;
    let leaf_levels = cfg
        .leaf_levels
        .clone()
        .unwrap_or_else(|| vec![cfg.levels.len()]);
    let leafy = cfg.leaf_cell == super::atlas::WILLOW;
    let card_w = cfg.leaf_size * 0.95;
    // How long a card is, and where on it the next one of its chain begins.
    // A moss card's strands thin out from a third of the way down: lapped
    // like the willow's full ones, a beard falls apart into tufts that hang
    // in the air.
    let (card_h, lap) = if leafy {
        (cfg.leaf_size * 2.0, 0.82)
    } else {
        (cfg.leaf_size * 4.9, 0.33)
    };
    let step = card_h * lap;
    let horiz = |p: Vec3| Vec3::new(p.x - env.cx, 0.0, p.z - env.cz);
    // The tresses: one per leafy branch, from its outer part, about seven
    // strands to a metre.
    struct Tress {
        from: Vec<(Vec3, f32, f32)>,
        hem: f32,
        bare: bool,
        /// Where its first tassel begins (strands).
        tassel: f32,
    }
    /// Strands in one tassel: a tress parts into tassels with slits between
    /// them. In one unbroken row it reads as a green slab.
    const TASSEL: f32 = 6.0;
    let mut tresses: Vec<Tress> = Vec::new();
    for b in sk
        .branches
        .iter()
        .filter(|b| leaf_levels.contains(&b.level))
    {
        let len = b.len();
        let start = cfg.leaf_start.max(if b.children > 0 { 0.55 } else { 0.0 });
        let n = ((len * (1.0 - start) * 7.0).ceil() as u32).max(1);
        let mut from = Vec::new();
        for i in 0..n {
            let t = start + (1.0 - start) * ((i as f32 + 0.5) / n as f32);
            let (p, _, _) = b.sample(t);
            let along = (i as f32 + 0.5) / n as f32;
            from.push((p, ((b.d0 + t * len) / sk.max_path).max(0.35), along));
        }
        let (tip, _, _) = b.sample(1.0);
        let dist = (horiz(tip).length() / env.rx.max(0.1)).clamp(0.0, 1.0);
        let hem = cfg.hem_m + 0.3 + 2.7 * (1.0 - dist).powf(1.5) + rng.range(0.0, 0.9);
        // A few tresses never formed: gaps to see the trunk through.
        let bare = rng.chance(0.14) || (dist < 0.35 && rng.chance(0.7));
        tresses.push(Tress {
            from,
            hem,
            bare,
            tassel: rng.range(0.0, TASSEL),
        });
    }
    let cards_of = |y: f32, hem: f32| ((y - hem) / step).ceil().max(1.0);
    let total: f32 = tresses
        .iter()
        .filter(|t| !t.bare)
        .flat_map(|t| t.from.iter().map(move |(p, _, _)| cards_of(p.y, t.hem)))
        .sum();
    let share = (cfg.cards.unwrap_or(2000) as f32 / total.max(1.0)).min(1.0);
    let grow = (1.0 / keep).powf(0.5);
    for (row, tress) in tresses.iter().enumerate() {
        for (i, &(p0, w0, along)) in tress.from.iter().enumerate() {
            let place = (i as f32 + tress.tassel) / TASSEL;
            // The tassel's own look: how far it hangs, how dark it lies.
            let own = |salt: u32| unit_of_u32(hash2i(salt, place as i32, row as i32));
            let across = place.fract();
            let slit = across < 0.25;
            // Leaves spring up from their branch and fall over in a mound of
            // its own height: hung from the bare branch, a tress has a top as
            // straight as a curtain rail. (Moss hangs under its limb.)
            let mound = if leafy {
                4.0 * across * (1.0 - across) * (0.15 + 0.85 * own(0x7A58))
            } else {
                0.0
            };
            let hangs = !tress.bare && !slit && rng.float() < share;
            let kept = rng.float() < keep;
            // The middle of a tress hangs longest.
            let hem = tress.hem
                + 0.9 * (2.0 * along - 1.0).powi(2)
                + rng.range(-0.25, 0.35)
                + if leafy { 1.9 } else { 1.3 } * own(0x7A55);
            // Every other tassel or so hangs behind the front ones, in their
            // shade: under a grey sky nothing else tells them apart.
            let behind = own(0x7A57) < 0.45;
            let depth = 0.35 * own(0x7A56) + if behind { 0.6 } else { 0.0 };
            let jitter = rng.on_sphere() * 0.1;
            let tint = rng.float();
            let flip = rng.chance(0.5);
            let turn = rng.range(-0.6, 0.6);
            let reach = rng.range(0.0, 0.3);
            let mut out = horiz(p0);
            let dist = out.length() / env.rx.max(0.1);
            out = out.normalize_or(Vec3::X);
            let side = Quat::from_axis_angle(UP, turn) * out.cross(UP);
            // Outer strands lean out first, inner ones fall straight.
            let mut arch = 0.85 * dist.clamp(0.2, 1.0);
            let mut q = p0 + UP * mound + out * (reach - if behind { 0.5 } else { 0.0 });
            let mut k = 0;
            while q.y > hem && k < 14 {
                let h = card_h * rng.range(0.85, 1.15) * if keep < 1.0 { grow.sqrt() } else { 1.0 };
                let down = (-UP * (1.0 - arch) + out * arch + jitter).normalize();
                let (env_n, d) = env.shade(q);
                let sph = (out * 0.8 + UP * 0.25 + env_n * 0.4).normalize();
                let occ = (0.7 * (1.0 - smoothstep(0.25, 1.0, d.max(dist)))
                    + 0.2 * (1.0 - (q.y / env.base.max(1.0)).clamp(0.0, 1.0))
                    + depth)
                    .clamp(0.0, 1.0);
                if hangs && kept {
                    add_card(
                        &mut part,
                        q,
                        down,
                        side,
                        // (Half the strands: hardly wider, or the slits close.)
                        card_w
                            * match keep {
                                k if k >= 1.0 => 1.0,
                                k if k >= 0.5 => grow.sqrt(),
                                _ => grow.min(1.8),
                            },
                        h,
                        cfg.leaf_cell,
                        sph,
                        out,
                        (w0 + k as f32 * 0.12).min(1.0),
                        tint,
                        occ,
                        flip,
                    );
                }
                q += down * h * lap;
                arch *= 0.45;
                k += 1;
            }
        }
    }
    part
}

// -------------------------------------------------------------------------
// Far level
// -------------------------------------------------------------------------

const BARK_FAR: [[f32; 3]; 8] = [
    [0.33, 0.29, 0.25],
    [0.3, 0.26, 0.22],
    [0.82, 0.8, 0.76],
    [0.55, 0.53, 0.43],
    [0.45, 0.3, 0.22],
    [0.47, 0.42, 0.35],
    [0.4, 0.29, 0.22],
    [0.38, 0.35, 0.31],
];

#[allow(clippy::too_many_arguments)]
pub(super) fn far_push(
    part: &mut Part,
    p: Vec3,
    n: Vec3,
    kind: f32,
    deciduous: f32,
    col: [f32; 3],
    aut: [f32; 3],
    w: f32,
) -> u32 {
    part.verts.push(VegVertex {
        p,
        n,
        uv: [0.0, 0.0],
        wind: w,
        tint: 0.0,
        occ: 0.0,
        color: lin3(col),
        autumn: lin3(aut),
        kind,
        deciduous,
    });
    (part.verts.len() - 1) as u32
}

/// A tapered prism of bark from `base` to `top`, shaded and swaying per end.
#[allow(clippy::too_many_arguments)]
fn far_trunk(
    part: &mut Part,
    base: Vec3,
    top: Vec3,
    r: f32,
    bark: u32,
    sides: u32,
    r_top: f32,
    shade: [f32; 2],
    w: [f32; 2],
) {
    let c = BARK_FAR[bark as usize % BARK_FAR.len()];
    let cols = [c.map(|v| v * shade[0]), c.map(|v| v * shade[1])];
    let axis = (top - base).normalize_or(UP);
    let a = if axis.y.abs() < 0.9 { UP } else { Vec3::X };
    let u = axis.cross(a).normalize();
    let v = u.cross(axis);
    for i in 0..sides {
        let a0 = (i as f32 / sides as f32) * TAU + 0.4;
        let a1 = ((i + 1) as f32 / sides as f32) * TAU + 0.4;
        let q = |ang: f32, c: Vec3, rr: f32| c + u * (ang.cos() * rr) + v * (ang.sin() * rr);
        let am = (a0 + a1) / 2.0;
        let n = u * am.cos() + v * am.sin();
        let quad = [
            q(a0, base, r),
            q(a1, base, r),
            q(a1, top, r_top),
            q(a0, top, r_top),
        ];
        let idx: Vec<u32> = (0..4)
            .map(|k| {
                let end = usize::from(k >= 2);
                far_push(part, quad[k], n, 0.0, 0.0, cols[end], cols[end], w[end])
            })
            .collect();
        part.tri(idx[0], idx[2], idx[1]);
        part.tri(idx[0], idx[3], idx[2]);
    }
}

pub(super) fn icosahedron() -> (Vec<Vec3>, [[u32; 3]; 20]) {
    let t = (1.0 + 5f32.sqrt()) / 2.0;
    let v: Vec<Vec3> = [
        (-1.0, t, 0.0),
        (1.0, t, 0.0),
        (-1.0, -t, 0.0),
        (1.0, -t, 0.0),
        (0.0, -1.0, t),
        (0.0, 1.0, t),
        (0.0, -1.0, -t),
        (0.0, 1.0, -t),
        (t, 0.0, -1.0),
        (t, 0.0, 1.0),
        (-t, 0.0, -1.0),
        (-t, 0.0, 1.0),
    ]
    .iter()
    .map(|&(x, y, z)| Vec3::new(x, y, z).normalize())
    .collect();
    let faces: [[u32; 3]; 20] = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    (v, faces)
}

/// How many of the trunk's biggest limbs a far tree shows, and how thick
/// (of the trunk) a limb must be to count.
const FAR_LIMBS: usize = 4;
const FAR_LIMB_MIN: f32 = 0.3;

fn build_far(cfg: &SpeciesCfg, sk: &Skeleton) -> Part {
    let mut part = Part::default();
    let env = sk.env;
    let trunk = &sk.branches[0];
    let y0 = trunk.pts[0].y;
    let y_end = trunk.pts.last().expect("trunk").y;
    let at = |y: f32| trunk.sample(((y - y0) / (y_end - y0).max(1e-3)).clamp(0.0, 1.0));
    let (fork, _, r_fork) = at(env.base);
    let (mut mid, _, _) = at(env.cy());
    mid.y = mid.y.max(env.cy());
    let r0 = cfg.trunk_r * 1.1;
    // The trunk reaches into the middle of the crown, so its end never shows
    // below the lowest foliage.
    far_trunk(
        &mut part,
        Vec3::new(0.0, -0.1, 0.0),
        fork,
        r0,
        cfg.bark,
        5,
        r_fork.max(r0 * 0.55),
        [0.8, 0.6],
        [0.0, 0.2],
    );
    far_trunk(
        &mut part,
        fork,
        mid,
        r_fork.max(r0 * 0.55),
        cfg.bark,
        4,
        r0 * 0.25,
        [0.6, 0.45],
        [0.2, 0.4],
    );
    // The main limbs, part way out into the crown, so a far tree forks.
    let mut limbs: Vec<&Branch> = sk
        .branches
        .iter()
        .filter(|b| b.level == 1 && b.rad[0] >= cfg.trunk_r * FAR_LIMB_MIN)
        .collect();
    limbs.sort_by(|a, b| b.rad[0].total_cmp(&a.rad[0]));
    for b in limbs.into_iter().take(FAR_LIMBS) {
        let (end, _, _) = b.sample(0.6);
        far_trunk(
            &mut part,
            b.pts[0],
            end,
            b.rad[0] * 1.1,
            cfg.bark,
            3,
            b.rad[0] * 0.4,
            [0.6, 0.45],
            [0.2, 0.5],
        );
    }
    part
}

/// The far crown, as the leaves actually lie: the tufts in clumps, each
/// clump a few crossed cards with a picture of a whole mass of foliage, as
/// wide and as high as its own tufts reach. So a far oak keeps its lumps and
/// gaps, a cypress its spindle, an umbrella pine its flat top.
fn build_far_crown(cfg: &SpeciesCfg, sk: &Skeleton, leaves: &Part, rng: &mut Rng) -> Part {
    let mut part = Part::default();
    let env = sk.env;
    let tone = lin3(super::atlas::CLUMP_TONE);
    let color = lin3(cfg.far_color);
    let color = [0, 1, 2].map(|i| color[i] / tone[i]);
    let decid = if cfg.evergreen { 0.0 } else { 1.0 };
    let tiered = cfg.far_cell() == super::atlas::CLUMP_SPRUCE;
    let cards = leaf_cards(leaves);
    let clumps = if tiered {
        leaf_tiers(cards)
    } else {
        let most = (cards.len() / 40).clamp(3, FAR_CLUMPS);
        clumps(cards, most)
    };
    let look = Masses {
        cell: cfg.far_cell(),
        color,
        decid,
        tiered,
    };
    crossed(&mut part, clumps, &env, &look, rng);
    part
}

/// A far crown from its clusters of leaves (centre, radius): `most` masses of
/// foliage, green that turns in autumn unless the mesh is in bloom.
pub(super) fn far_masses(part: &mut Part, clusters: &[(Vec3, f32)], most: usize, rng: &mut Rng) {
    let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
    for (p, r) in clusters {
        lo = lo.min(*p - *r);
        hi = hi.max(*p + *r);
    }
    let env = Envelope {
        base: lo.y,
        top: hi.y,
        rx: (hi.x - lo.x) * 0.5,
        rz: (hi.z - lo.z) * 0.5,
        prof: |_| 1.0,
        cx: (lo.x + hi.x) * 0.5,
        cz: (lo.z + hi.z) * 0.5,
    };
    let tone = lin3(super::atlas::CLUMP_TONE);
    let color = lin3([0.36, 0.47, 0.2]);
    let look = Masses {
        cell: super::atlas::CLUMP_LEAF,
        color: [0, 1, 2].map(|i| color[i] / tone[i]),
        decid: 1.0,
        tiered: false,
    };
    crossed(part, clumps(clusters.to_vec(), most), &env, &look, rng);
}

/// The look of the masses of foliage in a far crown.
struct Masses {
    /// The picture on their cards.
    cell: u32,
    /// Linear, over the picture's own tone.
    color: [f32; 3],
    decid: f32,
    /// Tiers of a spruce, not clumps.
    tiered: bool,
}

/// Each clump (its centre and its tufts) as [`FAR_CROSS`] crossed cards.
fn crossed(
    part: &mut Part,
    clumps: Vec<(Vec3, Vec<(Vec3, f32)>)>,
    env: &Envelope,
    look: &Masses,
    rng: &mut Rng,
) {
    for (c, tufts) in clumps {
        // Nearly as far as the clump's outermost tufts, the odd one aside.
        let reach = |of: &dyn Fn(Vec3) -> f32| {
            let mut r: Vec<f32> = tufts.iter().map(|(p, r)| of(*p - c) + r * 0.45).collect();
            r.sort_by(f32::total_cmp);
            r[(r.len() - 1) * 9 / 10]
        };
        let wide = reach(&|d| Vec3::new(d.x, 0.0, d.z).length()) * 1.1;
        let high = reach(&|d| d.y.abs()) * 1.1;
        // A tier reaches up into the one above it, so no gap shows the trunk.
        let high = if look.tiered {
            high.max(wide * 0.45)
        } else {
            high
        };
        let (_, rel) = env.shade(c);
        // A far crown stands in its own shade as the near one does.
        let occ = 0.3 + 0.4 * (1.0 - smoothstep(0.25, 0.9, rel));
        let turn = rng.range(0.0, PI);
        for k in 0..FAR_CROSS {
            let a = turn + PI / FAR_CROSS as f32 * k as f32;
            let side = Vec3::new(a.cos(), 0.0, a.sin());
            // Leaning, so the clump is closed from above as well.
            let face = side.cross(UP);
            let axis = (UP + face * rng.range(-0.45, 0.45)).normalize();
            let tint = rng.float();
            let flip = rng.chance(0.5);
            let i0 = part.verts.len() as u32;
            for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0f32)] {
                let p = c + side * (x * wide) + axis * (y * high);
                // Round, as the clump is, on the round of the crown.
                let (sph, _) = env.shade(p);
                let n = (sph * 0.6 + (p - c).normalize_or(sph) * 0.55).normalize_or(sph);
                let u = if flip { 0.5 - x * 0.5 } else { 0.5 + x * 0.5 };
                let uv = cell_uv(look.cell, u, 0.5 + y * 0.5, 1.0);
                let v = part.vert(p, n, uv, 0.75, tint, occ) as usize;
                let shade = 0.85 + 0.15 * y;
                part.verts[v].color = look.color.map(|c| c * shade);
                part.verts[v].kind = 1.0;
                part.verts[v].deciduous = look.decid;
            }
            part.tri(i0, i0 + 1, i0 + 2);
            part.tri(i0, i0 + 2, i0 + 3);
            part.tri(i0, i0 + 2, i0 + 1);
            part.tri(i0, i0 + 3, i0 + 2);
        }
    }
}

/// Crossed cards to a far clump.
const FAR_CROSS: usize = 3;
/// Most clumps a far crown is made of.
const FAR_CLUMPS: usize = 18;

/// The leaf cards' centres and half sizes (a card is four corners, see `add_card`).
fn leaf_cards(leaves: &Part) -> Vec<(Vec3, f32)> {
    (leaves.verts.chunks_exact(4))
        .map(|q| {
            let c = (q[0].p + q[1].p + q[2].p + q[3].p) * 0.25;
            (c, (q[0].p - q[2].p).length() * 0.5)
        })
        .collect()
}

/// The leaf cards of a spruce or a fir in tiers from the top down: (centre,
/// points). Each goes right round the trunk and is about as high as half its
/// width, so the slim top has more of them than the broad foot. In clumps
/// beside each other such a crown is a bundle of upright fingers.
fn leaf_tiers(mut cards: Vec<(Vec3, f32)>) -> Vec<(Vec3, Vec<(Vec3, f32)>)> {
    cards.sort_by(|a, b| b.0.y.total_cmp(&a.0.y));
    let (Some(top), Some(foot)) = (cards.first(), cards.last()) else {
        return vec![];
    };
    let least = ((top.0.y - foot.0.y) / FAR_TIERS as f32).max(0.1);
    let mut tiers: Vec<(Vec3, Vec<(Vec3, f32)>)> = vec![];
    let mut tier: Vec<(Vec3, f32)> = vec![];
    let mut wide = 0.0f32;
    for card in cards {
        let deep = tier.first().map_or(0.0, |t| t.0.y - card.0.y);
        if deep > least.max(wide * 0.5) {
            tiers.push((Vec3::ZERO, std::mem::take(&mut tier)));
            wide = 0.0;
        }
        wide = wide.max(Vec3::new(card.0.x, 0.0, card.0.z).length());
        tier.push(card);
    }
    tiers.push((Vec3::ZERO, tier));
    for (c, cards) in &mut tiers {
        *c = cards.iter().map(|(p, _)| *p).sum::<Vec3>() / cards.len() as f32;
    }
    tiers
}

/// Most tiers a far spruce is made of.
const FAR_TIERS: usize = 12;

/// Leaf cards (centre, half size) gathered into `k` clumps (k-means,
/// seeded deterministically from the top down): (centre, points).
fn clumps(cards: Vec<(Vec3, f32)>, k: usize) -> Vec<(Vec3, Vec<(Vec3, f32)>)> {
    if cards.len() < 12 {
        return vec![];
    }
    // Farthest-point start: the highest tuft, then the one farthest from all chosen.
    let mut centres = vec![cards
        .iter()
        .map(|c| c.0)
        .fold(Vec3::splat(f32::MIN), |a, p| if p.y > a.y { p } else { a })];
    while centres.len() < k {
        let far = cards
            .iter()
            .map(|c| c.0)
            .max_by(|a, b| {
                let da = centres
                    .iter()
                    .map(|q| q.distance_squared(*a))
                    .fold(f32::MAX, f32::min);
                let db = centres
                    .iter()
                    .map(|q| q.distance_squared(*b))
                    .fold(f32::MAX, f32::min);
                da.total_cmp(&db)
            })
            .expect("cards");
        centres.push(far);
    }
    let mut owner = vec![0usize; cards.len()];
    for _ in 0..8 {
        for (i, c) in cards.iter().enumerate() {
            owner[i] = (0..k)
                .min_by(|&a, &b| {
                    centres[a]
                        .distance_squared(c.0)
                        .total_cmp(&centres[b].distance_squared(c.0))
                })
                .unwrap_or(0);
        }
        for (j, centre) in centres.iter_mut().enumerate() {
            let (sum, n) = cards
                .iter()
                .zip(&owner)
                .filter(|(_, &o)| o == j)
                .fold((Vec3::ZERO, 0), |(s, n), (c, _)| (s + c.0, n + 1));
            if n > 0 {
                *centre = sum / n as f32;
            }
        }
    }
    (0..k)
        .map(|j| {
            (
                centres[j],
                cards
                    .iter()
                    .zip(&owner)
                    .filter(|(_, &o)| o == j)
                    .map(|(c, _)| *c)
                    .collect::<Vec<_>>(),
            )
        })
        .filter(|(_, pts)| pts.len() >= 3)
        .collect()
}

// -------------------------------------------------------------------------
// Palm
// -------------------------------------------------------------------------

fn build_palm(variant: u32) -> (Grown, Part) {
    let mut rng = Rng::from(&["tree", "palm"], variant);
    let h = rng.range(8.5, 11.5);
    let mut wood = Part::default();
    let mut leaves = Part::default();
    let mut lean_dir = rng.on_sphere();
    lean_dir.y = 0.0;
    let lean_dir = lean_dir.normalize_or(Vec3::X);
    let lean = rng.range(0.25, 0.5);
    // Curved trunk: leans out at the base and turns up again.
    let mut pts = vec![Vec3::new(0.0, -0.15, 0.0)];
    let mut d = (UP + lean_dir * lean).normalize();
    let segs = 16;
    let seg_l = h / segs as f32;
    let mut p = pts[0];
    for i in 0..segs {
        p += d * seg_l;
        pts.push(p);
        d += UP * (0.05 + 0.02 * (i as f32 / segs as f32));
        d += rng.on_sphere() * 0.015;
        d = d.normalize();
    }
    let mut trunk = Branch::new(pts.clone(), 0.22, 0.2, 0, 0.0, 1.0);
    for (i, (r, p)) in trunk.rad.iter_mut().zip(&pts).enumerate() {
        let y = p.y;
        *r = 0.2 + 0.12 * (-y.max(0.0) / 0.6).exp() + if i >= segs - 1 { 0.03 } else { 0.0 };
    }
    let trunk_len = trunk.len();
    let max_path = trunk_len + 4.5;
    tube(&mut wood, &trunk, 9, 5, max_path, None, None, variant * 31);
    let top = pts[pts.len() - 1];
    let t_tan = (top - pts[pts.len() - 2]).normalize();
    let crown_c = top + Vec3::new(0.0, 0.4, 0.0);

    // Leaf-base "boots" knob under the crown.
    let boot = Branch::new(
        vec![top - t_tan * 0.7, top + t_tan * 0.25],
        0.27,
        0.16,
        1,
        trunk_len - 0.7,
        1.0,
    );
    tube(&mut wood, &boot, 9, 5, max_path, None, None, 5);

    let frond = |rng: &mut Rng,
                 wood: &mut Part,
                 leaves: &mut Part,
                 az: f32,
                 elev: f32,
                 len: f32,
                 dead: bool| {
        let dir0 = Vec3::new(az.cos() * elev.cos(), elev.sin(), az.sin() * elev.cos());
        let start = top + dir0 * 0.12;
        let pet_len = if dead { 0.4 } else { 0.55 };
        let pet = Branch::new(
            vec![start, start + dir0 * pet_len],
            0.045,
            0.03,
            2,
            trunk_len,
            1.0,
        );
        tube(wood, &pet, 4, 5, max_path, None, None, 3);
        // Leaflet strip with a V fold.
        let fs = 11;
        let mut fd = dir0;
        let mut c = pet.pts[1];
        let half_w = if dead { 0.42 } else { 0.62 };
        let cell = if dead { 14 } else { 12 };
        let tint = rng.float();
        let base = leaves.verts.len() as u32;
        let sl = (len - pet_len) / fs as f32;
        for i in 0..=fs {
            let t = i as f32 / fs as f32;
            if i > 0 {
                let droop = if dead {
                    -0.5 * sl
                } else {
                    -(0.12 + 0.25 * t) * sl * 1.6
                };
                fd = (fd + UP * droop).normalize();
                c += fd * sl;
            }
            let mut side = fd.cross(UP);
            if side.length_squared() < 1e-4 {
                side = Vec3::new(az.sin(), 0.0, -az.cos());
            }
            let side = side.normalize();
            let up_p = side.cross(fd).normalize();
            let w = half_w * if i == fs { 0.35 } else { 1.0 } * if dead { 0.8 } else { 1.0 };
            let fold = if dead { -0.5 } else { 0.38 };
            let wind = ((trunk_len + pet_len + t * len) / max_path).clamp(0.5, 1.0);
            let sph = (c - crown_c).normalize();
            let occ = if dead { 0.35 } else { 0.15 * (1.0 - t) };
            let n_l = (sph * 0.55 + up_p * 0.45).normalize();
            let [u0, v_l] = cell_uv(cell, t, 1.0, 2.0);
            let [_, v_c] = cell_uv(cell, t, 0.5, 2.0);
            let [_, v_r] = cell_uv(cell, t, 0.0, 2.0);
            leaves.vert(
                c - side * w + up_p * (w * fold),
                n_l,
                [u0, v_l],
                wind,
                tint,
                occ,
            );
            leaves.vert(c - up_p * 0.02, n_l, [u0, v_c], wind, tint, occ);
            leaves.vert(
                c + side * w + up_p * (w * fold),
                n_l,
                [u0, v_r],
                wind,
                tint,
                occ,
            );
        }
        for i in 0..fs as u32 {
            let a = base + i * 3;
            let b = a + 3;
            for [x, y, z] in [
                [a, b, a + 1],
                [a + 1, b, b + 1],
                [a + 1, b + 1, a + 2],
                [a + 2, b + 1, b + 2],
            ] {
                leaves.tri(x, y, z);
                leaves.tri(x, z, y);
            }
        }
    };
    let n_fronds = rng.int(18, 23);
    let mut az = rng.range(0.0, TAU);
    for i in 0..n_fronds {
        let f = i as f32 / (n_fronds - 1) as f32;
        let elev = (70.0 - f * 95.0 + rng.range(-8.0, 8.0)) * DEG;
        let len = rng.range(3.4, 4.4) * if f < 0.15 { 0.8 } else { 1.0 };
        frond(&mut rng, &mut wood, &mut leaves, az, elev, len, false);
        az += 137.5 * DEG + rng.range(-0.15, 0.15);
    }
    let n_dead = rng.int(3, 6);
    for _ in 0..n_dead {
        let (a, e, l) = (
            rng.range(0.0, TAU),
            rng.range(-82.0, -65.0) * DEG,
            rng.range(2.2, 2.9),
        );
        frond(&mut rng, &mut wood, &mut leaves, a, e, l, true);
    }

    // Far: trunk plus 9 frond ribbons.
    let mut far = Part::default();
    far_trunk(
        &mut far,
        Vec3::new(0.0, -0.1, 0.0),
        top,
        0.24,
        5,
        4,
        0.24 * 0.6,
        [1.0, 1.0],
        [0.0, 0.3],
    );
    let green = [0.3, 0.42, 0.18];
    for i in 0..9 {
        let a = (i as f32 / 9.0) * TAU + 0.3;
        let elev = match i % 3 {
            0 => 30.0,
            1 => 0.0,
            _ => -25.0,
        } * DEG;
        let dir = Vec3::new(a.cos() * elev.cos(), elev.sin(), a.sin() * elev.cos());
        let side = Vec3::new(-a.sin(), 0.0, a.cos());
        let mid = top + dir * 2.0 + Vec3::new(0.0, -0.2, 0.0);
        let tip = top + dir * 3.8 + Vec3::new(0.0, -1.2, 0.0);
        let q = [
            top + side * 0.15,
            mid + side * 0.55,
            tip,
            mid - side * 0.55,
            top - side * 0.15,
        ];
        let idx: Vec<u32> = q
            .iter()
            .map(|p| far_push(&mut far, *p, UP, 0.5, 0.0, green, green, 0.8))
            .collect();
        for [x, y, z] in [[0, 1, 4], [1, 3, 4], [1, 2, 3]] {
            far.tri(idx[x], idx[y], idx[z]);
            far.tri(idx[x], idx[z], idx[y]);
        }
    }
    let height = top.y + 2.2;
    // The palm's mid level keeps the fronds (they are already cheap) and the
    // trunk without the frond stalks.
    let mid_wood = {
        let mut w = Part::default();
        tube(&mut w, &trunk, 6, 5, max_path, None, None, variant * 31);
        w
    };
    (
        Grown {
            wood,
            leaves,
            far,
            far_crown: Part::default(),
            height,
            trunk_radius: 0.22,
            crown_radius: 4.2,
        },
        mid_wood,
    )
}

// -------------------------------------------------------------------------
// Public entry points
// -------------------------------------------------------------------------

/// Full-detail and mid-detail parts of one tree or shrub.
pub(crate) struct GrownLods {
    pub near: Grown,
    /// Coarser wood (trunk and main limbs) and every other leaf tuft, larger.
    pub mid_wood: Part,
    pub mid_leaves: Part,
    /// Weeping crowns: the far level is a few wide curtain cards on the
    /// trunk, not round clumps, so a far willow still weeps.
    pub far_curtains: Option<(Part, Part)>,
    /// Hanging moss on the limbs (near, mid, far), when asked for.
    pub moss: Option<(Part, Part, Part)>,
}

/// `moss`: how much hanging moss the limbs carry (0 none .. 1 shrouded).
pub(crate) fn grow(kind: Kind, variant: u32, moss: f32, sparse: f32) -> GrownLods {
    if kind == Kind::Tree(super::TreeSpecies::Palm) {
        let (near, mid_wood) = build_palm(variant);
        let mid_leaves = near.leaves.clone();
        return GrownLods {
            near,
            mid_wood,
            mid_leaves,
            far_curtains: None,
            moss: None,
        };
    }
    let mut cfg = species_cfg(kind, variant);
    let rng = Rng::from(&["tree", kind.name()], variant);
    let sk = build_skeleton(&cfg, &mut rng.fork("skeleton"));
    let seed = variant * 131 + 7;
    // A tuft that stands alone against the sky shows its outline: a full
    // crown's dense one reads as a giant leaf. So a thin crown's are smaller
    // (`thin_cards` leaves more of them), and broad leaves sit on worn twigs.
    let tuft = 1.0 - 0.35 * sparse;
    if sparse >= 0.4 && matches!(cfg.leaf_cell, 0..=3 | 5) {
        cfg.leaf_cell = super::atlas::WORN_TWIG;
    }
    // Wood and the clusters it supports always use the same cutoff.
    let level = |depth: usize, keep: f32, tuft: f32| {
        let anchored = sparse > 0.0 && cfg.card_mode == CardMode::Cluster;
        (
            build_wood(&cfg, &sk, seed, depth),
            build_leaves(
                &cfg,
                &sk,
                &mut rng.fork("leaves"),
                keep,
                anchored.then_some(depth),
                tuft,
            ),
        )
    };
    let (wood, leaves) = level(cfg.levels.len(), 1.0, tuft);
    let far = build_far(&cfg, &sk);
    let far_crown = build_far_crown(&cfg, &sk, &leaves, &mut rng.fork("far crown"));
    let (mid_wood, mid_leaves) = level(cfg.levels.len().saturating_sub(1).max(1), 0.5, tuft);
    // Far off, a weeping crown and a worn (mossed) one are a few cards on
    // the bare limbs, not clumps: those read as round and healthy.
    let hanging = cfg.card_mode == CardMode::Hang;
    // (A mossed tree in full leaf is round and healthy: clumps, a tenth of
    // the triangles. Its beards are too thin to see from there.)
    let worn = moss > 0.0 && sparse >= 0.2;
    // (Never a few huge ones: against the sky such tufts are black cut-outs,
    // and such tresses stand like planks round the trunk.)
    // So is a bush: it is too small for clumps.
    let bush = kind == Kind::Shrub;
    let (limbs, keep) = if hanging {
        // As many tresses as a far tree may cost.
        (0, (850.0 / leaves.tris.len().max(1) as f32).min(0.2))
    } else if worn {
        (1, 0.25)
    } else {
        // No stem of a bush is as wide as a pixel from there: leaves alone.
        (0, 0.13)
    };
    // On bare limbs alone, full tufts would close to one thick band.
    let far_tuft = tuft * (1.0 - 0.45 * sparse);
    let far_curtains = (hanging || bush || worn).then(|| level(limbs, keep, far_tuft));
    let moss = (moss > 0.0).then(|| {
        (
            build_moss(&sk, moss, &mut rng.fork("moss"), 1.0),
            build_moss(&sk, moss, &mut rng.fork("moss"), 0.5),
            build_moss(&sk, moss, &mut rng.fork("moss"), 0.15),
        )
    });
    let height = sk.height.max(leaves.max_y());
    GrownLods {
        near: Grown {
            wood,
            leaves,
            far,
            far_crown,
            height,
            trunk_radius: cfg.trunk_r,
            crown_radius: sk.env.rx.max(sk.env.rz),
        },
        mid_wood,
        mid_leaves,
        far_curtains,
        moss,
    }
}

/// The leaf cell of hanging moss.
pub(super) const CELL_MOSS: u32 = 20;
/// The dense moss cell for far cards.
pub(super) const CELL_MOSS_FAR: u32 = 21;

/// Hanging moss (old man's beard): weathered grey-olive beards hanging
/// mainly from the lower limbs (`level <= 1` and lower half of the crown),
/// ~0.7 to 2.2 m long, sparser at low-to-moderate `amount`. `keep` as for leaves.
fn build_moss(sk: &Skeleton, amount: f32, rng: &mut Rng, keep: f32) -> Part {
    let mut part = Part::default();
    let env = sk.env;
    let a = amount.clamp(0.0, 1.0);
    // Sparser at low-to-moderate moss (0.2..0.5), full shrouded look near 1.0.
    let density = a * (0.45 + 0.55 * a);
    let crown_h = (env.top - env.base).max(1.0);
    let grow = (1.0 / keep).powf(0.5);
    for b in sk.branches.iter() {
        let per_m = match b.level {
            0 => 0.35,
            1 => 2.6,
            // (Far off this branch is not drawn: its beard would hang on air.)
            2 if keep >= 0.5 => 0.45,
            _ => 0.0,
        };
        if per_m <= 0.0 {
            continue;
        }
        let len = b.len();
        let want = len * density * per_m;
        let mut n = want.floor() as u32;
        if rng.float() < want.fract() {
            n += 1;
        }
        for _ in 0..n {
            let t = rng.range(if b.level == 0 { 0.45 } else { 0.12 }, 0.92);
            let (p, tan, r) = b.sample(t);
            let rel_y = ((p.y - env.base) / crown_h).clamp(0.0, 1.0);
            // Strongly favour lower limbs and the shaded lower half of the canopy.
            let low_bias = 1.0 - smoothstep(0.35, 0.72, rel_y);
            let place_prob = if b.level <= 1 {
                low_bias * 0.92 + 0.08 * a
            } else {
                low_bias * 0.65
            };
            // Draw both rolls unconditionally so LODs place beards in the same spots.
            let keep_lod = rng.float() < keep;
            let keep_low = rng.float() < place_prob;
            let kept = keep_lod && keep_low;
            let mut out = Vec3::new(p.x - env.cx, 0.0, p.z - env.cz);
            let dist = out.length() / env.rx.max(0.1);
            out = out.normalize_or(Vec3::X);
            let side = tan.cross(UP).normalize_or(out.cross(UP));
            // Narrow beards, two cards crossed so a beard has body from
            // every side and never reads as a flat flag.
            // (Far cards stay wide, with the dense cell.)
            let w = if keep < 0.5 {
                rng.range(0.45, 0.85) * grow.min(1.6)
            } else {
                rng.range(0.24, 0.44) * if keep < 1.0 { grow } else { 1.0 }
            };
            let jitter = rng.on_sphere() * 0.12;
            // Keep tint <= 0.48 so the leaf shader never applies its warm
            // yellow-green sunlit tint boost to hanging moss.
            let tint = rng.range(0.10, 0.48);
            let flip = rng.chance(0.5);
            let q = p - UP * r;
            let w0 = ((b.d0 + t * len) / sk.max_path).max(0.4);
            // Natural beard lengths (0.7..2.2 m), cut short above the ground.
            let max_h = if b.level <= 1 {
                1.3 + 0.9 * a * (0.5 + 0.5 * low_bias)
            } else {
                0.95 + 0.55 * a
            };
            let h = rng.range(0.7, max_h.max(0.85)).min(q.y - 0.35);
            let down = (-UP + jitter).normalize();
            let across = down.cross(side).normalize_or(out);
            let occ = 0.28 + 0.22 * (1.0 - dist.clamp(0.0, 1.0));
            if kept && h > 0.45 {
                // Far off one card is left: the one along its limb. The other
                // sticks out from it, a flat top in the air.
                let (first, n) = if keep < 0.5 { (across, 1) } else { (side, 2) };
                for (k, card_side) in [first, across].into_iter().enumerate().take(n) {
                    // The crossed card a little narrower and shorter.
                    let s = 1.0 - 0.2 * k as f32;
                    add_card(
                        &mut part,
                        q,
                        down,
                        card_side,
                        w * s,
                        h * s,
                        if keep < 0.5 { CELL_MOSS_FAR } else { CELL_MOSS },
                        (out + UP * 0.3).normalize(),
                        out,
                        w0,
                        tint,
                        occ,
                        flip ^ (k == 1),
                    );
                }
            }
        }
    }
    part
}

// -------------------------------------------------------------------------
// Fern
// -------------------------------------------------------------------------

/// A fern: a rosette of arching fronds from the ground (the palm's frond
/// leaf cell, small), near/mid parts and a far level; height and spread.
pub(crate) fn build_fern(variant: u32) -> ([Part; 3], f32, f32) {
    let mut rng = Rng::from(&["fern", "bracken"], variant);
    let size = rng.range(0.75, 1.25);
    let n = rng.int(12, 18);
    let mut leaves = Part::default();
    let mut mid = Part::default();
    let mut far = Part::default();
    let mut az = rng.range(0.0, TAU);
    let mut top: f32 = 0.0;
    let mut reach: f32 = 0.0;
    for i in 0..n {
        let elev = rng.range(30.0, 58.0) * DEG;
        let len = rng.range(0.6, 1.05) * size;
        let dir0 = Vec3::new(az.cos() * elev.cos(), elev.sin(), az.sin() * elev.cos());
        let fs = 7;
        let sl = len / fs as f32;
        let mut fd = dir0;
        let mut c = Vec3::new(0.0, 0.02, 0.0) + dir0 * 0.04;
        let half_w = 0.26 * len;
        let tint = rng.float();
        let mut ring = Vec::with_capacity(fs + 1);
        for k in 0..=fs {
            let t = k as f32 / fs as f32;
            if k > 0 {
                // Arching: rises, then bows over towards the tip.
                fd = (fd + UP * (-(0.15 + 0.7 * t) * sl * 2.6)).normalize();
                c += fd * sl;
            }
            let mut side = fd.cross(UP);
            if side.length_squared() < 1e-4 {
                side = Vec3::new(az.sin(), 0.0, -az.cos());
            }
            let side = side.normalize();
            let up_p = side.cross(fd).normalize();
            // The picture tapers the frond.
            let w = half_w;
            ring.push((c, side, up_p, w, t));
            top = top.max(c.y);
            reach = reach.max(Vec2::new(c.x, c.z).length());
        }
        let add = |part: &mut Part| {
            let base = part.verts.len() as u32;
            for &(c, side, up_p, w, t) in &ring {
                let n_l = (up_p * 0.6 + UP * 0.4).normalize();
                let wind = 0.25 + 0.45 * t;
                let occ = 0.45 * (1.0 - t);
                // The frond stands upright in its cell and fills this much of it.
                let across = |s: f32| cell_uv(super::atlas::FERN, 0.5 + s * 0.22, t, 1.0);
                part.vert(
                    c - side * w + up_p * (w * 0.3),
                    n_l,
                    across(-1.0),
                    wind,
                    tint,
                    occ,
                );
                part.vert(c - up_p * 0.01, n_l, across(0.0), wind, tint, occ);
                part.vert(
                    c + side * w + up_p * (w * 0.3),
                    n_l,
                    across(1.0),
                    wind,
                    tint,
                    occ,
                );
            }
            for k in 0..fs as u32 {
                let a = base + k * 3;
                let b = a + 3;
                for [x, y, z] in [
                    [a, b, a + 1],
                    [a + 1, b, b + 1],
                    [a + 1, b + 1, a + 2],
                    [a + 2, b + 1, b + 2],
                ] {
                    part.tri(x, y, z);
                    part.tri(x, z, y);
                }
            }
        };
        add(&mut leaves);
        if i % 2 == 0 {
            add(&mut mid);
        }
        // Far: a flat ribbon bent once per frond, every other frond, with
        // the same picture. (Plain dark diamonds stood on a sunny slope as
        // black scraps, beside light green ferns nearer by.)
        if i % 2 == 0 {
            let base = far.verts.len() as u32;
            for (c, side, up_p, w, t) in [ring[0], ring[fs / 2], ring[fs]] {
                let n_l = (up_p * 0.6 + UP * 0.4).normalize();
                for s in [-1.0, 1.0] {
                    let uv = cell_uv(super::atlas::FERN, 0.5 + s * 0.22, t, 1.0);
                    let (wind, occ) = (0.25 + 0.45 * t, 0.45 * (1.0 - t));
                    far.vert(c + side * (s * w), n_l, uv, wind, tint, occ);
                }
            }
            for a in [base, base + 2] {
                for [x, y, z] in [[a, a + 2, a + 1], [a + 1, a + 2, a + 3]] {
                    far.tri(x, y, z);
                    far.tri(x, z, y);
                }
            }
        }
        az += 137.5 * DEG + rng.range(-0.2, 0.2);
    }
    ([leaves, mid, far], top, reach)
}

// -------------------------------------------------------------------------
// Reeds
// -------------------------------------------------------------------------

/// A clump of reeds for the edge of still water: tall tapering blades that
/// lean out and bow at the tips, green below and straw at the ends, with a
/// few brown seed heads (bulrush) on stiff stems. Plain coloured geometry
/// (plain colour, no leaf picture), swaying in the wind; near, mid and
/// far parts thin out the blades. Returns the parts, height and spread.
pub(crate) fn build_reeds(variant: u32) -> ([Part; 3], f32, f32) {
    let mut rng = Rng::from(&["reeds", "bulrush"], variant);
    let size = rng.range(0.8, 1.2);
    let blades = rng.int(48, 72);
    let heads = rng.int(1, 4);
    let mut parts = [Part::default(), Part::default(), Part::default()];
    let mut top: f32 = 0.0;
    let mut reach: f32 = 0.0;
    let green = [0.30, 0.36, 0.13];
    let dark = [0.14, 0.18, 0.07];
    let straw = [0.52, 0.46, 0.25];
    let brown = [0.17, 0.10, 0.05];
    let mix3 = |a: [f32; 3], b: [f32; 3], t: f32| {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
    };
    // One tapered ribbon (both faces) through `pts`, width `w` at the root.
    let ribbon = |part: &mut Part, pts: &[Vec3], side: Vec3, w: f32, tip: [f32; 3], dry: f32| {
        let n = pts.len();
        let mut idx = Vec::with_capacity(n * 2);
        for (k, &c) in pts.iter().enumerate() {
            let t = k as f32 / (n - 1) as f32;
            let fd = if k + 1 < n {
                pts[k + 1] - c
            } else {
                c - pts[k - 1]
            }
            .normalize();
            let nrm = side.cross(fd).normalize();
            let half = w * (1.0 - t * 0.92);
            let col = mix3(
                mix3(dark, green, (t * 2.0).min(1.0)),
                tip,
                smoothstep(0.55, 1.0, t) * dry,
            );
            let wind = 0.15 + 0.7 * t * t;
            idx.push(far_push(
                part,
                c - side * half,
                nrm,
                0.0,
                0.0,
                col,
                col,
                wind,
            ));
            idx.push(far_push(
                part,
                c + side * half,
                nrm,
                0.0,
                0.0,
                col,
                col,
                wind,
            ));
        }
        for k in 0..n - 1 {
            let (a, b, c, d) = (idx[k * 2], idx[k * 2 + 1], idx[k * 2 + 2], idx[k * 2 + 3]);
            for [x, y, z] in [[a, c, b], [b, c, d]] {
                part.tri(x, y, z);
                part.tri(x, z, y);
            }
        }
    };
    for i in 0..blades {
        // Roots in a loose tuft; blades lean outwards, more for the short ones.
        let az = rng.range(0.0, TAU);
        let r0 = rng.range(0.0, 0.22) * size;
        let root = Vec3::new(az.cos() * r0, -0.05, az.sin() * r0);
        let len = rng.range(0.9, 1.9) * size;
        let lean = rng.range(4.0, 16.0) * DEG + (1.9 - len) * 0.12;
        let out = Vec3::new(az.cos(), 0.0, az.sin());
        let dir0 = (UP * lean.cos() + out * lean.sin()).normalize();
        let bow = rng.range(0.1, 0.45);
        let segs = 5;
        let mut pts = Vec::with_capacity(segs + 1);
        let mut c = root;
        let mut fd = dir0;
        for k in 0..=segs {
            if k > 0 {
                // Bows over in its top third.
                let t = k as f32 / segs as f32;
                fd = (fd + out * bow * t * t * 0.9 - UP * bow * t * t * 0.5).normalize();
                c += fd * (len / segs as f32);
            }
            pts.push(c);
            top = top.max(c.y);
            reach = reach.max(Vec2::new(c.x, c.z).length());
        }
        // The flat of the blade faces round the clump, not all one way.
        let side = Vec3::new(
            -(az + rng.range(-0.6, 0.6)).sin(),
            0.0,
            (az + rng.range(-0.6, 0.6)).cos(),
        )
        .normalize();
        let w = rng.range(0.016, 0.03) * size;
        let dry = rng.range(0.3, 1.0);
        ribbon(&mut parts[0], &pts, side, w, straw, dry);
        if i % 2 == 0 {
            ribbon(
                &mut parts[1],
                &[pts[0], pts[2], pts[4], pts[5]],
                side,
                w * 1.4,
                straw,
                dry,
            );
        }
        if i % 5 == 0 {
            ribbon(
                &mut parts[2],
                &[pts[0], pts[3], pts[5]],
                side,
                w * 2.2,
                straw,
                dry,
            );
        }
    }
    for _ in 0..heads {
        // A stiff stem and a brown seed head two thirds of the way up.
        let az = rng.range(0.0, TAU);
        let r0 = rng.range(0.0, 0.15) * size;
        let root = Vec3::new(az.cos() * r0, -0.05, az.sin() * r0);
        let h = rng.range(1.3, 2.0) * size;
        let lean = Vec3::new(az.cos(), 0.0, az.sin()) * rng.range(0.03, 0.1);
        let tip = root + (UP + lean).normalize() * h;
        let side = Vec3::new(-az.sin(), 0.0, az.cos());
        // Stem, seed head and the bare spike over it are one skin, so the
        // head never leaves its stem, in the wind or seen edge-on. How far
        // up, how thick, what colour:
        for (p, sides, stem, head) in [
            (0usize, 6, 0.005, 0.02),
            (1, 4, 0.007, 0.024),
            (2, 3, 0.009, 0.03),
        ] {
            let whole = [
                (0.0, stem * 1.3, dark),
                (0.4, stem * 1.1, green),
                (0.757, stem, green),
                (0.76, head * 0.6, brown),
                (0.775, head, brown),
                (0.865, head, brown),
                (0.88, head * 0.5, brown),
                (0.883, stem * 0.6, straw),
                (1.0, stem * 0.2, straw),
            ];
            let rings: Vec<_> = match p {
                0 => whole.to_vec(),
                1 => [0, 2, 3, 4, 5, 6, 8].map(|i| whole[i]).to_vec(),
                _ => [0, 2, 4, 6].map(|i| whole[i]).to_vec(),
            };
            let up = (tip - root).normalize();
            let across = up.cross(side).normalize();
            let mut last: Vec<u32> = vec![];
            for (t, r, col) in rings {
                let c = root.lerp(tip, t);
                let ring: Vec<u32> = (0..sides)
                    .map(|k| {
                        let (s, co) = (TAU * k as f32 / sides as f32).sin_cos();
                        let n = side * co + across * s;
                        let wind = 0.15 + 0.6 * t * t;
                        far_push(&mut parts[p], c + n * r * size, n, 0.0, 0.0, col, col, wind)
                    })
                    .collect();
                for k in 0..last.len() {
                    let j = (k + 1) % sides;
                    parts[p].tri(last[k], last[j], ring[j]);
                    parts[p].tri(last[k], ring[j], ring[k]);
                }
                last = ring;
            }
        }
        top = top.max(tip.y);
    }
    (parts, top, reach)
}

// -------------------------------------------------------------------------
// Deadwood: stumps and fallen logs
// -------------------------------------------------------------------------

/// The bark atlas strip that holds alligator-charred bark for heavily burnt
/// deadwood.
pub(crate) const CHAR_BARK_STRIP: u32 = 14;

/// The bark atlas strip that holds cut wood (end grain with growth rings),
/// mapped as a disc: u 0..1 across, v 0..0.25 down (the strip is four times
/// as tall as it is wide).
pub(crate) const END_GRAIN_STRIP: u32 = 15;

/// Switch every bark vertex (everything except cut end-grain) to `strip`,
/// preserving its wrap coordinate around the branch or log.
pub(crate) fn retarget_bark_strip(part: &mut Part, strip: u32) {
    for v in &mut part.verts {
        let old = (v.uv[0] / 16.0).floor().max(0.0) as u32;
        if old != END_GRAIN_STRIP {
            let u_local = v.uv[0] - old as f32 * 16.0;
            v.uv[0] = strip as f32 * 16.0 + u_local;
        }
    }
}

/// A cut end over the bark ring `rim` (its vertices in `part`), facing `n`:
/// it reaches the bark whatever roots and lobes have pushed that out.
fn end_grain(part: &mut Part, rim: std::ops::Range<usize>, n: Vec3, seed: u32) {
    let rim: Vec<Vec3> = part.verts[rim].iter().map(|v| v.p).collect();
    let radial = rim.len() as u32 - 1;
    let c = rim[1..].iter().sum::<Vec3>() / radial as f32;
    let strip = END_GRAIN_STRIP as f32 * 16.0;
    let tilt = (seed * 73 % 360) as f32 * DEG;
    // Four pictures of cut wood stand one above the other in the strip.
    let cut = (seed % 4) as f32;
    let uv = |a: f32, k: f32| {
        let (sa, ca) = (a + tilt).sin_cos();
        [
            strip + 0.5 + 0.48 * k * ca,
            (cut + 0.5 + 0.48 * k * sa) * 0.25,
        ]
    };
    let centre = part.vert(c, n, uv(0.0, 0.0), 0.0, 0.0, 0.0);
    let first = part.verts.len() as u32;
    for (j, &p) in rim.iter().enumerate() {
        let a = j as f32 / radial as f32 * TAU;
        part.vert(p, n, uv(a, 1.0), 0.0, 0.0, 0.0);
    }
    for j in 0..radial {
        // Counter-clockwise seen from outside (along n).
        let (a, b) = (first + j, first + j + 1);
        let cross = (part.verts[a as usize].p - c).cross(part.verts[b as usize].p - c);
        if cross.dot(n) >= 0.0 {
            part.tri(centre, a, b);
        } else {
            part.tri(centre, b, a);
        }
    }
}

/// Wood of a stump or a fallen log of `kind`, at three levels of detail
/// (radial segments 12, 7, 5), with its height and radius.
pub(crate) fn grow_deadwood(kind: Kind, variant: u32, log: bool) -> ([Part; 3], f32, f32) {
    let cfg = species_cfg(kind, variant);
    let what = if log { "log" } else { "stump" };
    let mut rng = Rng::from(&["deadwood", what], variant);
    let r = (cfg.trunk_r.max(0.12) * rng.range(0.7, 1.1)).min(0.42);
    let parts = [24u32, 9, 5].map(|radial| {
        let mut part = Part::default();
        let mut rng = Rng::from(&["deadwood", what], variant);
        let _ = rng.range(0.7, 1.1);
        if log {
            // Lying along +x, sunk a little, bowed and a little thinner
            // towards the top end.
            let len = rng.range(2.8, 6.5);
            let steps = 8;
            let bow = rng.range(-0.25, 0.25);
            let rise = rng.range(-0.05, 0.12);
            let pts: Vec<Vec3> = (0..=steps)
                .map(|i| {
                    let t = i as f32 / steps as f32;
                    let x = (t - 0.5) * len;
                    let z = bow * (1.0 - (2.0 * t - 1.0).powi(2));
                    Vec3::new(x, r * 0.8 + rise * t, z)
                })
                .collect();
            let b = Branch::new(pts.clone(), r, r * 0.72, 0, 0.0, 1.0);
            tube(&mut part, &b, radial, cfg.bark, len, None, None, variant);
            let d = (pts[steps] - pts[0]).normalize();
            let (ring, bark) = (radial as usize + 1, part.verts.len());
            end_grain(&mut part, 0..ring, -d, variant);
            end_grain(&mut part, bark - ring..bark, d, variant + 1);
        } else {
            // Upright, flared at the foot like the living trunk, cut a
            // little aslant.
            let h = rng.range(0.35, 0.9);
            let lean = Vec3::new(rng.range(-0.04, 0.04), 1.0, rng.range(-0.04, 0.04)).normalize();
            let pts: Vec<Vec3> = (0..=4)
                .map(|i| lean * (h * i as f32 / 4.0) - Vec3::Y * 0.15)
                .collect();
            let b = Branch::new(pts.clone(), r * 1.05, r, 0, 0.0, 1.0);
            let b = rooted(&b);
            tube(
                &mut part,
                &b,
                radial,
                cfg.bark,
                h,
                None,
                Some(&cfg),
                variant,
            );
            let cut =
                (lean + Vec3::new(rng.range(-0.12, 0.12), 0.0, rng.range(-0.12, 0.12))).normalize();
            let bark = part.verts.len();
            let ring = bark - (radial as usize + 1)..bark;
            for v in &mut part.verts[ring.clone()] {
                let out = v.p - pts[4];
                v.p.y -= (out.x * cut.x + out.z * cut.z) / cut.y;
            }
            end_grain(&mut part, ring, cut, variant);
        }
        // Dead wood stands still in the wind.
        for v in &mut part.verts {
            v.wind = 0.0;
        }
        part
    });
    let height = parts[0].max_y();
    (parts, height, r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn a_cut_reaches_the_bark_all_round() {
        use super::super::TreeSpecies;
        for (kind, seed) in [
            (TreeSpecies::Oak, 1),
            (TreeSpecies::Pine, 5),
            (TreeSpecies::Maple, 9),
        ] {
            for log in [false, true] {
                let (parts, ..) = grow_deadwood(Kind::Tree(kind), seed, log);
                for part in &parts {
                    // An edge that one face alone has is a gap, but where a stump ends in the ground.
                    let at = |i: u32| part.verts[i as usize].p;
                    let key = |p: Vec3| (p * 1000.0).round().as_ivec3();
                    let mut edges = crate::fast_map::HashMap::default();
                    for t in &part.tris {
                        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                            let (a, b) = (key(at(a)), key(at(b)));
                            *edges
                                .entry((a.min(b).to_array(), a.max(b).to_array()))
                                .or_insert(0) += 1;
                        }
                    }
                    for ((a, b), n) in edges {
                        let buried = a[1] < -400 && b[1] < -400;
                        assert!(
                            n == 2 || buried,
                            "{kind:?} {seed} log {log}: a gap at {a:?} to {b:?}"
                        );
                    }
                }
            }
        }
    }

    // Check every candidate, even cards that thin_cards happens to hide
    // on one seed. An attachment has to meet the wood in wind as well.
    #[test]
    #[ignore = "full"]
    fn sparse_oak_clusters_follow_retained_limbs() {
        let kind = Kind::Tree(super::super::TreeSpecies::Oak);
        let decay = super::super::Decay::fen();
        for seed in 9..=11 {
            let cfg = species_cfg(kind, seed);
            let rng = Rng::from(&["tree", kind.name()], seed);
            let sk = build_skeleton(&cfg, &mut rng.fork("skeleton"));
            let tree = grow(kind, seed, decay.moss, decay.sparse);
            let (_, far) = tree.far_curtains.as_ref().expect("mossed oak");
            for (depth, leaves) in [(3, &tree.near.leaves), (2, &tree.mid_leaves), (1, far)] {
                assert!(!leaves.verts.is_empty());
                for card in leaves.verts.chunks_exact(4) {
                    let root = (card[0].p + card[1].p) * 0.5;
                    let path = card[0].wind * sk.max_path;
                    let attached = sk.branches.iter().filter(|b| b.level <= depth).any(|b| {
                        let t = (path - b.d0) / b.len();
                        (-0.001..=1.001).contains(&t) && b.sample(t).0.distance(root) < 0.001
                    });
                    assert!(
                        attached,
                        "oak {seed}, wood level {depth}, loose cluster at {root:?}"
                    );
                }
            }
            // Before the crown is thinned (`thin_cards`), which leaves a
            // quarter of these.
            let (far, mid) = (far.tris.len(), tree.mid_leaves.tris.len());
            assert!(far < mid * 2 / 3, "oak {seed}: {far} far, {mid} mid");
        }
    }

    #[test]
    #[ignore = "full"]
    fn far_moss_hangs_only_from_limbs_that_are_drawn() {
        let kind = Kind::Tree(crate::vegetation::TreeSpecies::Oak);
        let cfg = species_cfg(kind, 9);
        for seed in 0..12 {
            let rng = Rng::from(&["far moss"], seed);
            let sk = build_skeleton(&cfg, &mut rng.fork("skeleton"));
            let far = build_moss(&sk, 1.0, &mut rng.fork("moss"), 0.15);
            for card in far.verts.chunks(4) {
                let top = (card[0].p + card[1].p) * 0.5;
                let held = sk.branches.iter().filter(|b| b.level <= 1).any(|b| {
                    (0..=100).any(|i| {
                        let (p, _, r) = b.sample(i as f32 / 100.0);
                        p.distance(top) < r + 0.15
                    })
                });
                assert!(held, "a beard hangs on air at {top}");
            }
        }
    }

    #[test]
    fn hanging_moss_concentrates_on_lower_limbs_with_natural_lengths() {
        let cfg = species_cfg(Kind::Tree(super::super::TreeSpecies::Oak), 3);
        let rng = Rng::from(&["tree", "oak"], 3);
        let sk = build_skeleton(&cfg, &mut rng.fork("skeleton"));
        let heavy = build_moss(&sk, 0.8, &mut rng.fork("moss"), 1.0);
        let light = build_moss(&sk, 0.3, &mut rng.fork("moss"), 1.0);

        assert!(heavy.verts.len() >= 16, "fen oak carries moss beards");
        assert!(
            light.verts.len() * 3 < heavy.verts.len(),
            "moderate moss (0.3) stays sparser than heavy moss (0.8): {} vs {}",
            light.verts.len(),
            heavy.verts.len()
        );

        // Each card is 4 verts: [0],[1] are the top attachment, [2],[3] the hanging tip.
        let crown_mid = 0.5 * (sk.env.base + sk.env.top);
        let mut lower_half = 0usize;
        let mut total_cards = 0usize;
        let mut max_len = 0.0f32;
        for card in heavy.verts.chunks_exact(4) {
            let top = 0.5 * (card[0].p + card[1].p);
            let bot = 0.5 * (card[2].p + card[3].p);
            let len = top.distance(bot);
            max_len = max_len.max(len);
            if top.y <= crown_mid {
                lower_half += 1;
            }
            total_cards += 1;
            for v in card {
                assert!(
                    v.tint <= 0.5,
                    "moss tint should stay <= 0.5 to avoid yellow sun boost, got {}",
                    v.tint
                );
            }
        }
        assert!(
            max_len <= 2.25,
            "moss beard length should stay natural (<=2.2 m), got {max_len:.2} m"
        );
        let lower_share = lower_half as f32 / total_cards.max(1) as f32;
        assert!(
            lower_share >= 0.7,
            "moss should concentrate on lower limbs (got {:.0}% below crown midpoint)",
            lower_share * 100.0
        );
    }
}
