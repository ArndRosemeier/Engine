//! Hedgerows: continuous hedges along field edges and lanes, built as
//! sections that join end to end.
//!
//! A section is a dense, dark core (what shows between the leaves, so a
//! hedge never reads as a row of bushes one sees through) wrapped in leaf
//! cards of hawthorn and hazel sprays laid over its whole face, with bare
//! stems at the foot. A [`HedgeStyle::Trimmed`] hedge is clipped: flat
//! faces, a rounded top, a level line. A [`HedgeStyle::Wild`] hedge is a
//! laid field hedge grown out: taller, rounder, its top rising and falling,
//! shoots standing out of it and slanting stems at the foot. Either may
//! stand on an earth bank ([`Hedge::bank`]) with grass and weeds on its
//! sides, and may blossom ([`Hedge::bloom`]: hawthorn white, dog rose pink).
//!
//! The section runs along x, centred on the origin, its foot at `y = 0` and
//! its faces towards ±z, like a dry-stone wall section
//! ([`crate::walls::drystone_wall`]). Its core and leaves reach a little past
//! both ends, so sections placed end to end (stretched along x to fit) close
//! up without a seam: [`HedgeModel::place_between`] places one between two
//! points, [`HedgeModel::places_along`] fills a whole line.
//!
//! ```no_run
//! use engine::prelude::*;
//! # fn demo(world: &mut World) -> EngineResult<()> {
//! let hedge = hedge_model(&Hedge::trimmed(), 3)?;
//! let line = [Vec3::new(0.0, 0.0, 0.0), Vec3::new(40.0, 0.0, 0.0), Vec3::new(40.0, 0.0, 30.0)];
//! let places = hedge.places_along(&line, |_x, _z| 0.0);
//! let id = world.spawn_lod(hedge.lod_levels())?;
//! world.set_lod_places(id, &places)?;
//! # Ok(()) }
//! ```

use super::grow::{add_card, tube_along, Part, VegVertex};
use super::rng::{noise2, smoothstep, Rng};
use super::Bloom;
use crate::error::{EngineError, EngineResult};
use crate::lod::LodLevel;
use crate::mesh::Mesh;
use crate::place::Place;
use crate::solids::Solid;
use crate::srgb::to_linear as lin;
use glam::Vec3;
use std::f32::consts::TAU;

/// How a hedge is kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HedgeStyle {
    /// Clipped: flat faces, a rounded top, a level line, bare stems at the
    /// foot. Garden, lane and village hedges.
    Trimmed,
    /// A laid field hedge grown out: rounder and taller, the top rising and
    /// falling, shoots standing out, slanting stems at the foot.
    Wild,
}

/// The shape of one hedge section (metres).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hedge {
    pub style: HedgeStyle,
    /// Length of a section along x (sections are stretched to fit a line).
    pub length: f32,
    /// Height of the hedge above its foot (above the bank's top with a bank).
    pub height: f32,
    /// Thickness through the hedge.
    pub width: f32,
    /// An earth bank under the hedge: its height (0: none).
    pub bank: f32,
    /// Blossom on part of the leaves, all year.
    pub bloom: Option<Bloom>,
}

impl Hedge {
    /// A clipped hedge, 1.5 m high and 1.1 m thick.
    pub fn trimmed() -> Self {
        Self {
            style: HedgeStyle::Trimmed,
            length: 4.0,
            height: 1.5,
            width: 1.1,
            bank: 0.0,
            bloom: None,
        }
    }

    /// A grown-out field hedge, 2.1 m high and 1.6 m thick.
    pub fn wild() -> Self {
        Self {
            style: HedgeStyle::Wild,
            length: 4.0,
            height: 2.1,
            width: 1.6,
            bank: 0.0,
            bloom: None,
        }
    }

    pub fn height(mut self, h: f32) -> Self {
        self.height = h;
        self
    }

    pub fn width(mut self, w: f32) -> Self {
        self.width = w;
        self
    }

    pub fn length(mut self, l: f32) -> Self {
        self.length = l;
        self
    }

    /// Stand the hedge on an earth bank `h` metres high (0.4 to 0.9 reads
    /// well), grassed and weedy on its sides.
    pub fn bank(mut self, h: f32) -> Self {
        self.bank = h;
        self
    }

    /// Blossom: `Bloom::new(rgb(245, 240, 225), 0.35)` is hawthorn in May.
    pub fn bloom(mut self, bloom: Bloom) -> Self {
        self.bloom = Some(bloom);
        self
    }

    fn check(&self) -> EngineResult<()> {
        let ok = |v: f32, lo: f32, hi: f32| v.is_finite() && (lo..=hi).contains(&v);
        if !ok(self.length, 1.0, 12.0)
            || !ok(self.height, 0.4, 5.0)
            || !ok(self.width, 0.3, 4.0)
            || !ok(self.bank, 0.0, 2.0)
        {
            return Err(EngineError::InvalidValue(format!(
                "hedge: length 1..12, height 0.4..5, width 0.3..4 and bank 0..2 m (got {} {} {} {})",
                self.length, self.height, self.width, self.bank
            )));
        }
        Ok(())
    }
}

impl Default for Hedge {
    fn default() -> Self {
        Self::trimmed()
    }
}

/// A hedge section at three details.
#[derive(Clone, Debug)]
pub struct HedgeModel {
    /// Stems, every leaf card and the core.
    pub near: Mesh,
    /// Half the leaf cards (larger) and the core.
    pub mid: Mesh,
    /// The outer shape only, its top edge ragged.
    pub far: Mesh,
    /// Length along x at scale 1 (the section's nominal length).
    pub length: f32,
    /// Top of the hedge above the foot, bank included.
    pub height: f32,
    /// Thickness at the foot, bank included.
    pub width: f32,
}

impl HedgeModel {
    /// LOD levels: leaves to 45 m, half the leaves to 130 m, the shape to 700 m.
    pub fn lod_levels(&self) -> Vec<LodLevel> {
        self.lod_levels_at(45.0, 130.0, 700.0)
    }

    /// LOD levels ending at the given distances (metres).
    pub fn lod_levels_at(&self, near_m: f32, mid_m: f32, far_m: f32) -> Vec<LodLevel> {
        vec![
            LodLevel::new(self.near.clone(), near_m),
            LodLevel::new(self.mid.clone(), mid_m),
            LodLevel::new(self.far.clone(), far_m),
        ]
    }

    /// The place of a section reaching from `from` to `to` (feet on the
    /// ground at both ends): turned along the line, stretched to its length
    /// and tilted to the slope between the two heights.
    pub fn place_between(&self, from: Vec3, to: Vec3) -> Place {
        Self::place_along(from, to, self.length)
    }

    /// [`HedgeModel::place_between`] for a section `length` long at scale 1
    /// (when only its size was kept).
    pub fn place_along(from: Vec3, to: Vec3, length: f32) -> Place {
        let d = to - from;
        let flat = d.x.hypot(d.z).max(1e-3);
        let mid = (from + to) * 0.5;
        Place::new(mid.x, mid.y, mid.z)
            .with_yaw_deg((-d.z).atan2(d.x).to_degrees())
            .with_roll_deg(d.y.atan2(flat).to_degrees())
            .with_stretch(Vec3::new(d.length() / length.max(0.1), 1.0, 1.0))
    }

    /// Sections along a line (corner points; their heights are ignored),
    /// each leg cut into pieces of about the section's length, every end
    /// set on `ground(x, z)`.
    pub fn places_along(&self, line: &[Vec3], ground: impl Fn(f32, f32) -> f32) -> Vec<Place> {
        let mut out = Vec::new();
        for leg in line.windows(2) {
            let (a, b) = (leg[0], leg[1]);
            let len = (b - a).with_y(0.0).length();
            if len < 0.05 {
                continue;
            }
            let n = (len / self.length).round().max(1.0) as usize;
            for i in 0..n {
                let p = |t: f32| {
                    let q = a.lerp(b, t);
                    Vec3::new(q.x, ground(q.x, q.z), q.z)
                };
                out.push(self.place_between(p(i as f32 / n as f32), p((i + 1) as f32 / n as f32)));
            }
        }
        out
    }

    /// What stops a walker at a section placed at `place`: a box through
    /// the hedge (and its bank) along the section's line.
    pub fn solid(&self, place: &Place) -> Solid {
        let s = place.stretch * place.scale;
        let half = Vec3::new(
            self.length * 0.5 * s.x,
            self.height * 0.5 * s.y,
            self.width * 0.42 * s.z,
        );
        Solid::cuboid(place.position + Vec3::Y * half.y, half, place.yaw_degrees)
    }
}

/// A hedge section of `hedge` and `variant` (any number; the same pair
/// gives the same section). Use a few variants along a line.
pub fn hedge_model(hedge: &Hedge, variant: u32) -> EngineResult<HedgeModel> {
    hedge.check()?;
    let g = grow_hedge(hedge, variant);
    let bloom = hedge.bloom;
    Ok(HedgeModel {
        near: super::hedge_mesh(&g.wood, &g.leaves, &g.core, bloom)?,
        mid: super::hedge_mesh(&Part::default(), &g.mid_leaves, &g.core, bloom)?,
        far: super::far_mesh(&g.far)?,
        length: hedge.length,
        height: hedge.bank + g.top,
        width: if hedge.bank > 0.0 {
            hedge.width.max(hedge.bank * 2.6 + hedge.width * 0.5)
        } else {
            hedge.width
        },
    })
}

struct GrownHedge {
    wood: Part,
    leaves: Part,
    mid_leaves: Part,
    core: Part,
    far: Part,
    /// Highest point of the hedge above the bank.
    top: f32,
}

/// Leaf cells: hawthorn sprays, hazel and maple, bank herbs.
const CELL_THORN: u32 = 17;
const CELL_HAZEL: u32 = 18;
const CELL_HERBS: u32 = 19;
/// Bark strip of the stems (the shrub's grey).
const STRIP_STEM: u32 = 7;

/// The kind of a surface that wears leaves from the sheet (`veg_inner_leaves`).
const INNER: f32 = 0.7;

/// Colours (sRGB): the dark inside of a hedge, its far shape, the bank.
const CORE: [f32; 3] = [0.22, 0.33, 0.13];
const FAR: [f32; 3] = [0.2, 0.3, 0.1];
const BANK: [f32; 3] = [0.2, 0.27, 0.1];
const AUTUMN_FAR: [f32; 3] = [0.5, 0.32, 0.12];

/// The section's cross-section: rings of points round the hedge at slices
/// along x. `inset` pulls the surface in (the core sits inside the leaves).
struct Body {
    xs: Vec<f32>,
    rings: Vec<Vec<Vec3>>,
}

fn vertex(p: Vec3, n: Vec3, kind: f32, col: [f32; 3], wind: f32) -> VegVertex {
    VegVertex {
        p,
        n,
        uv: [0.0, 0.0],
        wind,
        tint: 0.0,
        occ: 0.0,
        color: col.map(lin),
        autumn: AUTUMN_FAR.map(lin),
        kind,
        deciduous: 1.0,
    }
}

/// Points round the ring (from the foot on one side over the top to the
/// foot on the other and under, closed).
const RING: usize = 22;

fn body(h: &Hedge, seed: u32, inset: f32, lift: f32) -> Body {
    let wild = h.style == HedgeStyle::Wild;
    let half_l = h.length * 0.5 + 0.14;
    let n = ((h.length / 0.33).ceil() as usize).max(4);
    let xs: Vec<f32> = (0..=n)
        .map(|i| -half_l + 2.0 * half_l * i as f32 / n as f32)
        .collect();
    // Superellipse: boxy when clipped, rounder grown out.
    let e = if wild { 2.6 } else { 5.0 };
    let below = 0.3;
    let rings = xs
        .iter()
        .map(|&x| {
            // The top line: level when clipped, rising and falling grown out.
            let top = h.height
                * (1.0
                    + if wild {
                        0.13 * noise2(seed ^ 0x70, x * 0.45, 0.5)
                            + 0.06 * noise2(seed ^ 0x71, x * 1.3, 2.5)
                    } else {
                        0.012 * noise2(seed ^ 0x72, x * 0.8, 0.5)
                    });
            let half_w = h.width
                * 0.5
                * (1.0
                    + if wild {
                        0.1 * noise2(seed ^ 0x73, x * 0.6, 4.5)
                    } else {
                        0.015 * noise2(seed ^ 0x74, x * 0.9, 4.5)
                    });
            // Tapered at the ends a little: a hedge's open end (a gateway)
            // closes over rather than showing a cut.
            let end = 1.0 - 0.12 * smoothstep(half_l - 0.3, half_l, x.abs());
            let cy = (top - below) * 0.5;
            let (a, b) = (half_w * end - inset, (top + below) * 0.5 * end - inset);
            (0..RING)
                .map(|j| {
                    let t = j as f32 / RING as f32 * TAU;
                    let (s, c) = t.sin_cos();
                    let sp = |v: f32| v.signum() * v.abs().powf(2.0 / e);
                    let mut z = a * sp(c);
                    let mut y = cy + b * sp(s);
                    // Clipped hedges are bare and narrower at the foot.
                    if !wild {
                        z *= 0.82 + 0.18 * smoothstep(0.0, 0.45, y);
                        z *= 1.0 - 0.06 * (y / h.height).clamp(0.0, 1.0);
                    }
                    let k = if wild { 0.09 } else { 0.025 };
                    let bump = 1.0 + k * noise2(seed ^ 0x75, x * 1.7 + 9.0, t * 2.2);
                    z *= bump;
                    y = cy + (y - cy) * bump;
                    Vec3::new(x, y + lift, z)
                })
                .collect()
        })
        .collect();
    Body { xs, rings }
}

/// Ring point normal from its neighbours.
fn normal_at(b: &Body, i: usize, j: usize) -> Vec3 {
    let r = &b.rings;
    let (i0, i1) = (i.saturating_sub(1), (i + 1).min(r.len() - 1));
    let along = r[i1][j] - r[i0][j];
    let round = r[i][(j + 1) % RING] - r[i][(j + RING - 1) % RING];
    let n = round.cross(along).normalize_or(Vec3::Y);
    // Outward: away from the slice's middle.
    let mid = r[i].iter().copied().sum::<Vec3>() / RING as f32;
    if n.dot(r[i][j] - mid) < 0.0 {
        -n
    } else {
        n
    }
}

/// The body as a closed mesh (with end caps).
fn push_body(part: &mut Part, b: &Body, kind: f32, col: [f32; 3], wind_top: f32) {
    let base = part.verts.len() as u32;
    for i in 0..b.xs.len() {
        for j in 0..RING {
            let p = b.rings[i][j];
            let shade = 0.8 + 0.2 * (normal_at(b, i, j).y * 0.5 + 0.5);
            let w = wind_top * (p.y / 2.0).clamp(0.0, 1.0);
            part.verts.push(vertex(
                p,
                normal_at(b, i, j),
                kind,
                col.map(|c| c * shade),
                w,
            ));
        }
    }
    let rs = RING as u32;
    for i in 0..(b.xs.len() as u32 - 1) {
        for j in 0..rs {
            let a = base + i * rs + j;
            let a1 = base + i * rs + (j + 1) % rs;
            let b0 = a + rs;
            let b1 = a1 + rs;
            part.tri(a, b1, a1);
            part.tri(a, b0, b1);
        }
    }
    // End caps: fans to each end's middle.
    for (i, sign) in [(0usize, -1.0f32), (b.xs.len() - 1, 1.0)] {
        let mid = b.rings[i].iter().copied().sum::<Vec3>() / RING as f32;
        let c = part.verts.len() as u32;
        part.verts.push(vertex(mid, Vec3::X * sign, kind, col, 0.0));
        let ring0 = base + i as u32 * rs;
        for j in 0..rs {
            let (p, q) = (ring0 + j, ring0 + (j + 1) % rs);
            if sign > 0.0 {
                part.tri(c, q, p);
            } else {
                part.tri(c, p, q);
            }
        }
    }
}

/// An earth bank under the hedge: a rounded trapezoid along x.
fn bank_body(h: &Hedge, seed: u32) -> Body {
    let half_l = h.length * 0.5 + 0.14;
    let n = ((h.length / 0.5).ceil() as usize).max(4);
    let xs: Vec<f32> = (0..=n)
        .map(|i| -half_l + 2.0 * half_l * i as f32 / n as f32)
        .collect();
    let foot = h.width * 0.5 + h.bank * 1.3;
    let top = h.width * 0.5 + 0.12;
    let rings = xs
        .iter()
        .map(|&x| {
            let k = 1.0 + 0.06 * noise2(seed ^ 0xBA, x * 0.7, 1.5);
            (0..RING)
                .map(|j| {
                    let t = j as f32 / RING as f32 * TAU;
                    let (s, c) = t.sin_cos();
                    // Up from -0.3 to the top, with rounded shoulders.
                    let y = if s > 0.0 {
                        h.bank * k * s.powf(0.35)
                    } else {
                        -0.3 * -s
                    };
                    let w = top + (foot - top) * (1.0 - (y / h.bank).clamp(0.0, 1.0)).powf(1.4);
                    Vec3::new(x, y, c.signum() * c.abs().powf(0.5) * w)
                })
                .collect()
        })
        .collect();
    Body { xs, rings }
}

fn grow_hedge(h: &Hedge, variant: u32) -> GrownHedge {
    let wild = h.style == HedgeStyle::Wild;
    let mut rng = Rng::from(&["hedge", if wild { "wild" } else { "trimmed" }], variant);
    let seed = variant.wrapping_mul(7919) ^ 0x4ED6;
    let lift = (h.bank - 0.08).max(0.0);
    let outer = body(h, seed, 0.0, lift);
    let inner = body(h, seed, if wild { 0.32 } else { 0.2 }, lift);
    let mut core = Part::default();
    push_body(&mut core, &inner, INNER, CORE, 0.12);
    let mut far = Part::default();
    push_body(&mut far, &body(h, seed, 0.06, lift), 1.0, FAR, 0.15);
    let bank = (h.bank > 0.0).then(|| bank_body(h, seed));
    if let Some(bk) = &bank {
        push_body(&mut core, bk, INNER, BANK, 0.0);
        push_body(&mut far, bk, 0.5, BANK, 0.0);
    }

    // Leaf cards over the whole face of the outer body, a few cm under it
    // to a little proud of it, cards facing out.
    let mut leaves = Part::default();
    let mut mid_leaves = Part::default();
    let size = if wild { 0.78 } else { 0.58 };
    let per_m2 = if wild { 9.0 } else { 14.0 };
    let top_y = h.height + lift;
    let mut place =
        |rng: &mut Rng, p: Vec3, n: Vec3, cell: u32, size: f32, up_k: f32, depth: f32| {
            let keep_mid = rng.chance(0.5);
            let axis = (Vec3::Y * up_k + n * 0.5 + rng.on_sphere() * 0.55).normalize();
            let mut nrm = n + rng.on_sphere() * 0.5;
            nrm -= axis * nrm.dot(axis);
            let nrm = nrm.normalize_or(Vec3::Z);
            let side = axis.cross(nrm).normalize_or(Vec3::X);
            let s = size * rng.range(0.8, 1.2);
            let base = p - axis * (s * 0.45);
            let occ =
                (0.15 + depth * 1.2 + 0.35 * (1.0 - ((p.y - lift) / h.height).clamp(0.0, 1.0)))
                    .clamp(0.0, 0.85);
            let wind = 0.2 + 0.3 * ((p.y - lift) / h.height).clamp(0.0, 1.0);
            let tint = rng.float();
            let flip = rng.chance(0.5);
            add_card(
                &mut leaves,
                base,
                axis,
                side,
                s,
                s,
                cell,
                n,
                nrm,
                wind,
                tint,
                occ,
                flip,
            );
            if keep_mid {
                let s = s * 1.35;
                add_card(
                    &mut mid_leaves,
                    p - axis * (s * 0.45),
                    axis,
                    side,
                    s,
                    s,
                    cell,
                    n,
                    nrm,
                    wind,
                    tint,
                    occ,
                    flip,
                );
            }
        };
    for i in 0..outer.xs.len() - 1 {
        for j in 0..RING {
            let jn = (j + 1) % RING;
            let q = [
                outer.rings[i][j],
                outer.rings[i + 1][j],
                outer.rings[i + 1][jn],
                outer.rings[i][jn],
            ];
            let mid_y = (q[0].y + q[2].y) * 0.5 - lift;
            if mid_y < 0.0 {
                continue;
            }
            let area = (q[1] - q[0]).cross(q[3] - q[0]).length();
            // Clipped hedges thin out at the bare foot.
            let foot = if wild {
                0.75 + 0.25 * smoothstep(0.0, 0.3, mid_y)
            } else {
                0.25 + 0.75 * smoothstep(0.15, 0.5, mid_y)
            };
            let want = area * per_m2 * foot;
            let mut count = want.floor() as u32;
            if rng.float() < want.fract() {
                count += 1;
            }
            let n = normal_at(&outer, i, j);
            for _ in 0..count {
                let (u, v) = (rng.float(), rng.float());
                let p = q[0].lerp(q[1], u).lerp(q[3].lerp(q[2], u), v);
                let depth = rng.range(0.0, if wild { 0.22 } else { 0.12 });
                let cell = if rng.chance(0.68) {
                    CELL_THORN
                } else {
                    CELL_HAZEL
                };
                place(
                    &mut rng,
                    p - n * depth + n * 0.04,
                    n,
                    cell,
                    size,
                    0.6,
                    depth,
                );
            }
        }
    }

    // The two ends: leaves over the caps too, so an open end (a gateway)
    // shows leaves, not the core.
    for (i, sign) in [(0usize, -1.0f32), (outer.xs.len() - 1, 1.0)] {
        let ring = &outer.rings[i];
        let mid = ring.iter().copied().sum::<Vec3>() / RING as f32;
        let area = (h.height * h.width).max(0.2);
        let count = (area * per_m2 * 0.8).round() as u32;
        for _ in 0..count {
            let j = rng.int(0, RING as u32 - 1) as usize;
            let p = mid.lerp(ring[j], rng.float().sqrt() * 0.95);
            if p.y < lift + 0.05 {
                continue;
            }
            let n = (Vec3::X * sign + (ring[j] - mid).normalize_or(Vec3::Y) * 0.4).normalize();
            let cell = if rng.chance(0.68) {
                CELL_THORN
            } else {
                CELL_HAZEL
            };
            place(
                &mut rng,
                p + Vec3::X * sign * 0.04,
                n,
                cell,
                size,
                0.6,
                0.05,
            );
        }
    }

    // Shoots out of a grown-out hedge's top: a stem with sprays along it.
    let mut wood = Part::default();
    if wild {
        let shoots = rng.int(2, 4);
        for _ in 0..shoots {
            let x = rng.range(-h.length * 0.45, h.length * 0.45);
            let from = Vec3::new(x, top_y * 0.6, rng.range(-0.2, 0.2));
            let lean = Vec3::new(rng.range(-0.4, 0.4), 1.0, rng.range(-0.35, 0.35)).normalize();
            let len = rng.range(0.9, 1.7);
            let to = from + lean * len;
            tube_along(
                &mut wood,
                &[from, from.lerp(to, 0.5), to],
                0.028,
                0.008,
                STRIP_STEM,
                4,
                0.6,
            );
            for k in 0..5 {
                let p = from.lerp(to, 0.45 + k as f32 * 0.12);
                let n = (Vec3::new(0.0, 0.3, p.z.signum()) + rng.on_sphere() * 0.6).normalize();
                place(&mut rng, p, n, CELL_HAZEL, size * 0.9, 1.0, 0.0);
            }
        }
    }
    // Stems at the foot: upright in a clipped hedge, slanting (the laid
    // pleachers) in a grown-out one.
    let stems = (h.length * if wild { 2.2 } else { 3.0 }).round() as u32;
    for _ in 0..stems {
        let x = rng.range(-h.length * 0.5, h.length * 0.5);
        let z = rng.range(-0.3, 0.3) * h.width;
        let foot = Vec3::new(x, lift - 0.08, z);
        let dir = if wild {
            Vec3::new(rng.sign() * rng.range(1.2, 2.2), 1.0, rng.range(-0.2, 0.2))
        } else {
            Vec3::new(rng.range(-0.3, 0.3), 1.0, rng.range(-0.15, 0.15))
        }
        .normalize();
        let len = rng.range(0.6, 1.0) * if wild { 1.4 } else { 0.8 };
        let top = foot + dir * len;
        let bend = foot.lerp(top, 0.5) + Vec3::new(0.0, 0.0, rng.range(-0.06, 0.06));
        tube_along(
            &mut wood,
            &[foot, bend, top],
            rng.range(0.025, 0.055),
            0.015,
            STRIP_STEM,
            5,
            0.1,
        );
    }

    // Grass and weeds on the bank's sides and along the hedge's foot.
    if let Some(bk) = &bank {
        for i in 0..bk.xs.len() - 1 {
            for j in 0..RING {
                let p = bk.rings[i][j];
                if p.y < 0.02 || p.y > h.bank * 0.97 {
                    continue;
                }
                let n = normal_at(bk, i, j);
                for _ in 0..rng.int(2, 4) {
                    let q = p + Vec3::new(rng.range(0.0, 0.5), 0.0, 0.0) - n * 0.05;
                    let s = rng.range(0.45, 0.75);
                    let axis = (Vec3::Y * 0.8 + n * 0.5 + rng.on_sphere() * 0.3).normalize();
                    let mut nrm = n;
                    nrm -= axis * nrm.dot(axis);
                    let nrm = nrm.normalize_or(Vec3::Z);
                    let side = axis.cross(nrm).normalize_or(Vec3::X);
                    let tint = rng.float();
                    add_card(
                        &mut leaves,
                        q,
                        axis,
                        side,
                        s,
                        s,
                        CELL_HERBS,
                        n,
                        nrm,
                        0.35,
                        tint,
                        0.2,
                        rng.chance(0.5),
                    );
                    if rng.chance(0.4) {
                        add_card(
                            &mut mid_leaves,
                            q,
                            axis,
                            side,
                            s * 1.3,
                            s * 1.3,
                            CELL_HERBS,
                            n,
                            nrm,
                            0.35,
                            tint,
                            0.2,
                            false,
                        );
                    }
                }
            }
        }
    }
    let top = outer
        .rings
        .iter()
        .flatten()
        .fold(0.0f32, |m, p| m.max(p.y))
        .max(leaves.max_y())
        - lift;
    GrownHedge {
        wood,
        leaves,
        mid_leaves,
        core,
        far,
        top,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn hedges_are_long_low_and_join_end_to_end() {
        for (hedge, v) in [
            (Hedge::trimmed(), 1),
            (Hedge::wild(), 2),
            (Hedge::wild().bank(0.6), 3),
        ] {
            let m = hedge_model(&hedge, v).expect("hedge");
            let (lo, hi) = m.near.bounds().expect("bounds");
            // It reaches past both ends (no seam between sections).
            assert!(
                lo.x < -hedge.length * 0.5 && hi.x > hedge.length * 0.5,
                "{lo} {hi}"
            );
            assert!(
                hi.y > hedge.height * 0.9 + hedge.bank
                    && hi.y < hedge.height * 1.6 + hedge.bank + 1.8,
                "{hi}"
            );
            assert!(lo.y < 0.0, "foot under the ground");
            assert!(
                hi.z - lo.z < hedge.width + hedge.bank * 3.0 + 1.2,
                "{lo} {hi}"
            );
            let (n, mid, far) = (m.near.face_count(), m.mid.face_count(), m.far.face_count());
            assert!(n > mid && mid > far, "{n} > {mid} > {far}");
            assert!(far < 1500, "far shape {far}");
        }
    }

    #[test]
    #[ignore = "full"]
    fn sections_follow_a_line() {
        let m = hedge_model(&Hedge::trimmed(), 0).expect("hedge");
        let line = [
            Vec3::ZERO,
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(10.0, 0.0, 9.0),
        ];
        let places = m.places_along(&line, |x, _| x * 0.1);
        assert_eq!(places.len(), 3 + 2);
        // The first runs along +x and climbs with the ground.
        let p = places[0];
        assert!(p.yaw_degrees.abs() < 1e-3 && p.roll_degrees > 0.0);
        // The last runs along +z.
        assert!((places[4].yaw_degrees + 90.0).abs() < 1e-3);
        assert!(m.solid(&p).is_valid());
        assert!(hedge_model(&Hedge::trimmed().height(-1.0), 0).is_err());
    }
}
