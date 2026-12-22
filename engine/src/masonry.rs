//! Cut-stone masonry: walls, piers, ledges and arches built from blocks in
//! relief, not a picture of blocks on a flat face.
//!
//! Every block is its own little solid: chamfered edges, a corner knocked off
//! here and there, standing a few millimetres proud of its neighbours or
//! sunk back, its own shade. The blocks are a shell over a dark core set back
//! by their depth, so the joints read deep and a missing block is a real
//! hole. Courses break joint, and the corners of a box interlock (each course
//! the other face's blocks run through the corner).
//!
//! - [`masonry_box`]: a block of masonry (a pier, a wall, a ledge, a channel),
//!   its foot at `y = 0`, centred on x and z.
//! - [`masonry_arch`]: a semicircular arch in a square frame, the springing
//!   at `y = 0`, the opening centred on x: a ring of wedge-shaped voussoirs
//!   with a keystone, and the spandrels in courses that follow the ring.
//! - [`Architecture::tower`]: a round, tapering tower or column of curved
//!   blocks (a lighthouse, a pillar, a spire), whole, sheared clean along a
//!   slanted plane, or snapped off with a ragged top ([`Tower`], [`Shear`]).
//!
//! About 50 triangles a block: give a big monument's pieces a plainer far
//! level (`World::spawn_lod`). Texture the result like any mesh (a plain
//! stone set triplanar, about a 1.5 m tile); [`crate::mesh::Growth`] ages it.
//!
//! ```no_run
//! use engine::prelude::*;
//! # fn demo(world: &mut World) -> EngineResult<()> {
//! let pier = masonry_box(Vec3::new(2.2, 12.0, 2.2), &Masonry::default(), 1)?;
//! world.spawn(pier);
//! let arch = masonry_arch(Vec3::new(6.0, 3.6, 2.2), &Masonry::default(), 2)?;
//! world.spawn(arch);
//! # Ok(()) }
//! ```

mod architecture;
mod tower;

pub use architecture::Architecture;
pub use tower::{Shear, Tower};

use glam::Vec3;

use crate::color::Color;
use crate::error::{EngineError, EngineResult};
use crate::mesh::{Mesh, SurfaceMaterial};
use crate::vegetation::rng::Rng;

/// How the blocks are cut and laid (metres).
#[derive(Clone, Debug, PartialEq)]
pub struct Masonry {
    /// Course heights, lowest to highest.
    pub course: [f32; 2],
    /// Block lengths along a course, shortest to longest.
    pub block: [f32; 2],
    /// How deep the blocks are: the core stands this far behind the face.
    pub depth: f32,
    /// Width of the joints between blocks.
    pub joint: f32,
    /// How far the edges are worn back.
    pub chamfer: f32,
    /// How far a block may stand proud of (or sink behind) the face.
    pub proud: f32,
    /// Share of the blocks with a corner broken off, 0 to 1.
    pub chipped: f32,
    /// Share of the face blocks that have fallen out, 0 to 1.
    pub missing: f32,
    /// How much the blocks differ in shade, 0 to 1.
    pub variation: f32,
    /// A ruined top, 0 to 1: the share of a box's top slabs and top-course
    /// blocks that have fallen (the course below loses a third as many), so
    /// the skyline is ragged.
    pub ruin: f32,
}

impl Default for Masonry {
    /// Roman-style ashlar, old: half-metre courses, worn edges, a block in
    /// a hundred gone.
    fn default() -> Self {
        Self {
            course: [0.42, 0.58],
            block: [0.7, 1.35],
            depth: 0.3,
            joint: 0.012,
            chamfer: 0.03,
            proud: 0.018,
            chipped: 0.3,
            missing: 0.012,
            variation: 0.3,
            ruin: 0.0,
        }
    }
}

impl Masonry {
    fn validate(&self) -> EngineResult<()> {
        let ok = self.course[0] >= 0.05
            && self.course[1] >= self.course[0]
            && self.block[0] >= 0.05
            && self.block[1] >= self.block[0]
            && self.depth >= 0.05
            && (0.0..0.1).contains(&self.joint)
            && (0.0..0.2).contains(&self.chamfer)
            && (0.0..0.2).contains(&self.proud)
            && (0.0..=1.0).contains(&self.chipped)
            && (0.0..=1.0).contains(&self.missing)
            && (0.0..=1.0).contains(&self.variation)
            && (0.0..=1.0).contains(&self.ruin);
        if ok {
            Ok(())
        } else {
            Err(EngineError::InvalidValue(format!("bad masonry: {self:?}")))
        }
    }
}

/// One block: eight corners (bit 0: along, bit 1: up, bit 2: out of the
/// face), its shade, which corner is broken, whether its back is hidden.
struct Block {
    c: [Vec3; 8],
    tint: f32,
    chip: Option<(usize, f32)>,
    back_hidden: bool,
}

struct Layer<'a> {
    m: &'a Masonry,
    rng: Rng,
    blocks: Vec<Block>,
}

impl Layer<'_> {
    fn block(&mut self, c: [Vec3; 8], back_hidden: bool) {
        let tint = 1.0 + self.rng.range(-0.5, 0.25) * self.m.variation;
        let chip = self.rng.chance(self.m.chipped).then(|| {
            // Front corners only: the back is out of sight.
            let k = [4usize, 5, 6, 7][self.rng.int(0, 3) as usize % 4];
            (k, self.rng.range(1.5, 4.0))
        });
        self.blocks.push(Block {
            c,
            tint,
            chip,
            back_hidden,
        });
    }

    /// Courses from `y0` to `y1`, each a height in the masonry's range, the
    /// last one evened out.
    fn courses(&mut self, y0: f32, y1: f32) -> Vec<(f32, f32)> {
        let mut out = vec![];
        let mut y = y0;
        let lo = self.m.course[0];
        while y < y1 - 1e-3 {
            let mut h = self.rng.range(self.m.course[0], self.m.course[1]);
            if y1 - (y + h) < lo * 0.6 {
                h = y1 - y;
            }
            out.push((y, (y + h).min(y1)));
            y += h;
        }
        out
    }

    /// Lengths along a course from `a` to `b`, starting at a random offset
    /// so courses break joint.
    fn runs(&mut self, a: f32, b: f32) -> Vec<(f32, f32)> {
        let mut out = vec![];
        let first = self.rng.range(self.m.block[0] * 0.4, self.m.block[1]);
        let mut x = a;
        let mut len = first;
        while x < b - 1e-3 {
            if b - (x + len) < self.m.block[0] * 0.45 {
                len = b - x;
            }
            out.push((x, (x + len).min(b)));
            x += len;
            len = self.rng.range(self.m.block[0], self.m.block[1]);
        }
        out
    }

    /// The blocks of one flat face: `origin` is the face's middle at y = 0,
    /// `along` and `out` unit vectors, `half` the half length along it;
    /// `lo`/`hi` how far the course runs each way (to the corners or short
    /// of them), `bottom(x)` where the masonry starts under the course at
    /// `x` along (an arch's extrados), for each course.
    #[allow(clippy::too_many_arguments)]
    fn face(
        &mut self,
        origin: Vec3,
        along: Vec3,
        out: Vec3,
        courses: &[(f32, f32)],
        span: impl Fn(usize) -> (f32, f32),
        bottom: impl Fn(f32) -> f32,
        holes: bool,
    ) {
        let j = self.m.joint * 0.5;
        for (ci, &(y0, y1)) in courses.iter().enumerate() {
            let (a, b) = span(ci);
            for (x0, x1) in self.runs(a, b) {
                let (b0, b1) = (bottom(x0 + j).max(y0), bottom(x1 - j).max(y0));
                if b0 >= y1 - 0.06 && b1 >= y1 - 0.06 {
                    continue;
                }
                if holes && ci > 0 && ci + 1 < courses.len() && self.rng.chance(self.m.missing) {
                    continue;
                }
                let proud = self.rng.range(-0.5, 1.0) * self.m.proud;
                let lift = |b: f32| (b + j).min(y1 - 0.06);
                let mut c = [Vec3::ZERO; 8];
                for (k, cc) in c.iter_mut().enumerate() {
                    let x = if k & 1 == 0 { x0 + j } else { x1 - j };
                    let y = if k & 2 == 0 {
                        lift(if k & 1 == 0 { b0 } else { b1 })
                    } else {
                        y1 - j
                    };
                    let d = if k & 4 == 0 { -self.m.depth } else { proud };
                    *cc = origin + along * x + Vec3::Y * y + out * d;
                }
                self.block(c, true);
            }
        }
    }
}

/// A box of masonry `size` across (x, y, z), foot at `y = 0`, centred on x
/// and z, with blocks on its four sides and its top.
pub fn masonry_box(size: Vec3, m: &Masonry, seed: u32) -> EngineResult<Mesh> {
    m.validate()?;
    if !(size.is_finite() && size.min_element() > 0.05) {
        return Err(EngineError::InvalidValue(format!(
            "masonry box size {size}"
        )));
    }
    let mut l = Layer {
        m,
        rng: Rng::from(&["masonry", "box"], seed),
        blocks: vec![],
    };
    let (hw, h, hd) = (size.x * 0.5, size.y, size.z * 0.5);
    let b = m.depth.min(hw * 0.9).min(hd * 0.9);
    let courses = l.courses(0.0, h);
    // Corners interlock: on even courses the x faces' blocks run through
    // the corners, on odd courses the z faces'.
    let through = |ci: usize, x_faces: bool| ci.is_multiple_of(2) == x_faces;
    for (out, along, half) in [
        (Vec3::Z, Vec3::X, hw),
        (-Vec3::Z, -Vec3::X, hw),
        (Vec3::X, -Vec3::Z, hd),
        (-Vec3::X, Vec3::Z, hd),
    ] {
        let x_faces = out.z != 0.0;
        l.face(
            out * if x_faces { hd } else { hw },
            along,
            out,
            &courses,
            |ci| {
                if through(ci, x_faces) {
                    (-half, half)
                } else {
                    (-half + b, half - b)
                }
            },
            |_| 0.0,
            true,
        );
    }
    // The top: slabs laid across.
    if h > m.course[0] * 0.5 {
        let rows = ((size.z / m.block[1]).ceil() as usize).max(1);
        for r in 0..rows {
            let z0 = -hd + size.z * r as f32 / rows as f32;
            let z1 = -hd + size.z * (r + 1) as f32 / rows as f32;
            for (x0, x1) in l.runs(-hw, hw) {
                let j = m.joint * 0.5;
                let proud = l.rng.range(-0.5, 1.0) * m.proud;
                let mut c = [Vec3::ZERO; 8];
                for (k, cc) in c.iter_mut().enumerate() {
                    let x = if k & 1 == 0 { x0 + j } else { x1 - j };
                    let z = if k & 2 == 0 { z1 - j } else { z0 + j };
                    let y = if k & 4 == 0 { h - b } else { h + proud };
                    *cc = Vec3::new(x, y, z);
                }
                l.block(c, true);
            }
        }
    }
    // A ruined top: the slabs and the top course fall first.
    if m.ruin > 0.0 && courses.len() > 1 {
        let top = courses[courses.len() - 1].0 - 1e-3;
        let below = courses[courses.len() - 2].0 - 1e-3;
        let mut rng = Rng::from(&["masonry", "ruin"], seed);
        l.blocks.retain(|blk| {
            let y = blk.c.iter().map(|c| c.y).fold(f32::MAX, f32::min);
            let p = if y >= top {
                m.ruin
            } else if y >= below {
                m.ruin * 0.35
            } else {
                0.0
            };
            !rng.chance(p)
        });
    }
    let mut mesh = Mesh::new();
    for blk in &l.blocks {
        add_block(&mut mesh, blk, m, f32::INFINITY)?;
    }
    add_core_box(&mut mesh, Vec3::new(hw - b, h - b, hd - b))?;
    // The corners stand outside the core: posts close them just behind the
    // joints, so no light shows through where two faces meet.
    let e = (m.chamfer * 2.0 + m.joint).min(b * 0.5);
    for sx in [-1.0f32, 1.0] {
        for sz in [-1.0f32, 1.0] {
            let (x0, x1) = (sx * (hw - b), sx * (hw - e));
            let (z0, z1) = (sz * (hd - b), sz * (hd - e));
            add_core_cuboid(
                &mut mesh,
                Vec3::new(x0.min(x1), 0.0, z0.min(z1)),
                Vec3::new(x0.max(x1), h - e, z0.max(z1)),
            )?;
        }
    }
    finish(&mut mesh, seed);
    Ok(mesh)
}

/// A semicircular arch: the opening `size.x` wide, springing at `y = 0`,
/// the frame `size.y` high (at least half the opening plus the ring) and
/// `size.z` deep. The voussoirs are as deep as the course height range
/// allows round the ring; the spandrels are coursed and follow it.
pub fn masonry_arch(size: Vec3, m: &Masonry, seed: u32) -> EngineResult<Mesh> {
    m.validate()?;
    let (hw, h, hd) = (size.x * 0.5, size.y, size.z * 0.5);
    if !(size.is_finite() && hw > 0.2 && hd > 0.05 && h > hw + 0.05) {
        return Err(EngineError::InvalidValue(format!(
            "masonry arch size {size}: the frame must stand higher than half the opening"
        )));
    }
    let mut l = Layer {
        m,
        rng: Rng::from(&["masonry", "arch"], seed),
        blocks: vec![],
    };
    let r = hw;
    let ring = (h - r).min(m.course[1] * 1.6).max(0.1) * 0.95;
    let outer = r + ring;
    // Voussoirs: an odd count, so a keystone stands at the crown, each split
    // in depth into staggered pieces like the courses of the soffit.
    let n = {
        let k = ((std::f32::consts::PI * r) / m.course[1].max(0.3)).round() as usize;
        k | 1
    };
    let pieces = ((size.z / m.block[1]).ceil() as usize).max(1);
    let j = m.joint * 0.5;
    for i in 0..n {
        let a0 = std::f32::consts::PI * (1.0 - i as f32 / n as f32);
        let a1 = std::f32::consts::PI * (1.0 - (i + 1) as f32 / n as f32);
        let key = i == n / 2;
        let rise = if key { ring * 0.12 } else { 0.0 };
        let shift = if i % 2 == 0 { 0.0 } else { 0.5 };
        let mut cuts = vec![-hd];
        for p in 1..pieces {
            cuts.push(-hd + size.z * ((p as f32 - shift).max(0.0) / pieces as f32));
        }
        cuts.push(hd);
        cuts.dedup_by(|a, b| (*a - *b).abs() < 0.05);
        for w in cuts.windows(2) {
            let (z0, z1) = (w[0], w[1]);
            let proud = l.rng.range(-0.3, 1.0) * m.proud;
            let mut c = [Vec3::ZERO; 8];
            for (k, cc) in c.iter_mut().enumerate() {
                // bit 0: around (a0 -> a1), bit 1: outwards (r -> outer), bit 2: z.
                let a = if k & 1 == 0 { a0 - j / r } else { a1 + j / r };
                let rr = if k & 2 == 0 { r - proud } else { outer + rise };
                let z = if k & 4 == 0 { z0 + j } else { z1 - j };
                // The face ends stand proud with the rest of the face.
                let z = if (z - hd).abs() < 0.05 {
                    z + proud
                } else if (z + hd).abs() < 0.05 {
                    z - proud
                } else {
                    z
                };
                // Where the ring springs, it meets the piers: clipped to the frame.
                *cc = Vec3::new((a.cos() * rr).clamp(-hw, hw), a.sin() * rr, z);
            }
            l.block(c, false);
        }
    }
    // Spandrels: coursed on both faces, starting on the extrados.
    let courses = l.courses(0.0, h);
    let extrados = move |x: f32| {
        if x.abs() < outer {
            (outer * outer - x * x).sqrt()
        } else {
            0.0
        }
    };
    for (out, along) in [(Vec3::Z, Vec3::X), (-Vec3::Z, -Vec3::X)] {
        let flip = along.x;
        l.face(
            out * hd,
            along,
            out,
            &courses,
            |_| (-hw, hw),
            move |x| extrados(x * flip),
            false,
        );
    }
    let mut mesh = Mesh::new();
    for blk in &l.blocks {
        add_block(&mut mesh, blk, m, f32::INFINITY)?;
    }
    let core = hd - m.depth.min(hd * 0.9);
    add_core_arch(&mut mesh, hw, h, core, outer)?;
    // Its ends lie behind the stones' own, never in one plane with them.
    add_core_fill(&mut mesh, hw - 0.05, h, core, (outer + ring * 0.15).min(h))?;
    finish(&mut mesh, seed);
    Ok(mesh)
}

fn finish(mesh: &mut Mesh, seed: u32) {
    mesh.set_surface_material(SurfaceMaterial {
        strata_strength: 0.05,
        ..SurfaceMaterial::STONE.with_seed(31.0 + (seed % 991) as f32)
    });
}

/// Trilinear point of a block at (s, t, w) in 0..1.
fn tri(c: &[Vec3; 8], p: Vec3) -> Vec3 {
    let mut out = Vec3::ZERO;
    for (k, ck) in c.iter().enumerate() {
        let w = |bit: usize, a: f32| if k & bit != 0 { a } else { 1.0 - a };
        out += *ck * (w(1, p.x) * w(2, p.y) * w(4, p.z));
    }
    out
}

/// A block as six 2 x 2 faces, their edges worn back by the chamfer.
/// `sink`: how far a worn edge may fall back behind its face (m); a block set
/// in mortar keeps it shallower than the mortar's own set-back, or the mortar
/// shows over the stone.
fn add_block(mesh: &mut Mesh, b: &Block, m: &Masonry, sink: f32) -> EngineResult<()> {
    let n = 2usize;
    let centre = b.c.iter().copied().sum::<Vec3>() / 8.0;
    for axis in 0..3 {
        for side in 0..2 {
            if axis == 2 && side == 0 && b.back_hidden {
                continue;
            }
            let (ua, va) = ((axis + 1) % 3, (axis + 2) % 3);
            let mut mid = Vec3::splat(0.5);
            mid[axis] = side as f32;
            let out = (tri(&b.c, mid) - centre).normalize_or_zero();
            let mut pts = Vec::with_capacity((n + 1) * (n + 1));
            for jv in 0..=n {
                for iu in 0..=n {
                    let mut p = Vec3::ZERO;
                    p[axis] = side as f32;
                    p[ua] = iu as f32 / n as f32;
                    p[va] = jv as f32 / n as f32;
                    let mut q = tri(&b.c, p);
                    let border = (iu == 0 || iu == n) as u8 + (jv == 0 || jv == n) as u8;
                    if border > 0 {
                        let mut pull = m.chamfer * (border as f32).sqrt();
                        if let Some((k, extra)) = b.chip {
                            let corner = [p.x, p.y, p.z].iter().all(|v| *v == 0.0 || *v == 1.0);
                            let idx =
                                (p.x as usize) | ((p.y as usize) << 1) | ((p.z as usize) << 2);
                            if corner && idx == k {
                                pull *= extra;
                            }
                        }
                        let mut v = (centre - q).normalize_or_zero() * pull;
                        let back = -v.dot(out);
                        if back > sink {
                            v += out * (back - sink);
                        }
                        q += v;
                    }
                    pts.push(q);
                }
            }
            // Normals from the face itself; winding outwards whatever the
            // corners' handedness.
            let w = n + 1;
            let at = |i: usize, jv: usize| pts[jv * w + i];
            let face_mid = at(1, 1);
            let raw = (at(2, 1) - at(0, 1)).cross(at(1, 2) - at(1, 0));
            let flip = raw.dot(face_mid - centre) < 0.0;
            let mut ids = Vec::with_capacity(pts.len());
            for jv in 0..=n {
                for iu in 0..=n {
                    let du = at((iu + 1).min(n), jv) - at(iu.saturating_sub(1), jv);
                    let dv = at(iu, (jv + 1).min(n)) - at(iu, jv.saturating_sub(1));
                    let mut nrm = du.cross(dv).normalize_or(raw.normalize_or(Vec3::Y));
                    if flip {
                        nrm = -nrm;
                    }
                    let p = at(iu, jv);
                    let id = mesh.add_point(p)?;
                    mesh.set_point_normal(id, nrm)?;
                    let down = (-nrm.y).max(0.0);
                    let edge = ((iu == 0 || iu == n) || (jv == 0 || jv == n)) as u8 as f32;
                    let ao = b.tint * (1.0 - 0.3 * down) * (1.0 - 0.12 * edge);
                    mesh.set_point_color(
                        id,
                        Color {
                            r: ao,
                            g: ao,
                            b: ao,
                            a: 1.0,
                        },
                    )?;
                    ids.push(id);
                }
            }
            for jv in 0..n {
                for iu in 0..n {
                    let k = jv * w + iu;
                    let (a, bb, c, d) = (ids[k], ids[k + 1], ids[k + w + 1], ids[k + w]);
                    if flip {
                        mesh.add_triangle(a, c, bb)?;
                        mesh.add_triangle(a, d, c)?;
                    } else {
                        mesh.add_triangle(a, bb, c)?;
                        mesh.add_triangle(a, c, d)?;
                    }
                }
            }
        }
    }
    Ok(())
}

// Rubble fill in shade: dark enough that joints read deep, light enough
// that a fallen block is a recess, not a black window.
const CORE: Color = Color {
    r: 0.3,
    g: 0.28,
    b: 0.25,
    a: 1.0,
};

fn quad(mesh: &mut Mesh, p: [Vec3; 4]) -> EngineResult<()> {
    let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
    let mut ids = [None; 4];
    for (i, q) in p.iter().enumerate() {
        let id = mesh.add_point(*q)?;
        mesh.set_point_normal(id, n)?;
        mesh.set_point_color(id, CORE)?;
        ids[i] = Some(id);
    }
    let [a, b, c, d] = ids.map(|i| i.expect("set above"));
    mesh.add_triangle(a, b, c)?;
    mesh.add_triangle(a, c, d)
}

/// The dark core of a box: its four sides and top, `half` its half size
/// (and height), seen through the joints and the holes.
fn add_core_box(mesh: &mut Mesh, half: Vec3) -> EngineResult<()> {
    let (x, y, z) = (half.x.max(0.01), half.y.max(0.01), half.z.max(0.01));
    let c = Vec3::new;
    quad(mesh, [c(-x, 0.0, z), c(x, 0.0, z), c(x, y, z), c(-x, y, z)])?;
    quad(
        mesh,
        [c(x, 0.0, -z), c(-x, 0.0, -z), c(-x, y, -z), c(x, y, -z)],
    )?;
    quad(mesh, [c(x, 0.0, z), c(x, 0.0, -z), c(x, y, -z), c(x, y, z)])?;
    quad(
        mesh,
        [c(-x, 0.0, -z), c(-x, 0.0, z), c(-x, y, z), c(-x, y, -z)],
    )?;
    quad(mesh, [c(-x, y, z), c(x, y, z), c(x, y, -z), c(-x, y, -z)])
}

/// The dark core of an arch's spandrels: both faces, between the extrados
/// and the frame, `hd` in from the middle.
fn add_core_arch(mesh: &mut Mesh, hw: f32, h: f32, hd: f32, outer: f32) -> EngineResult<()> {
    let steps = 16;
    for i in 0..steps {
        let a0 = std::f32::consts::PI * (1.0 - i as f32 / steps as f32);
        let a1 = std::f32::consts::PI * (1.0 - (i + 1) as f32 / steps as f32);
        let p0 = Vec3::new(a0.cos() * outer, a0.sin() * outer, 0.0)
            .clamp(Vec3::new(-hw, 0.0, 0.0), Vec3::new(hw, h, 0.0));
        let p1 = Vec3::new(a1.cos() * outer, a1.sin() * outer, 0.0)
            .clamp(Vec3::new(-hw, 0.0, 0.0), Vec3::new(hw, h, 0.0));
        let (q0, q1) = (Vec3::new(p0.x, h, 0.0), Vec3::new(p1.x, h, 0.0));
        for (z, front) in [(hd, true), (-hd, false)] {
            let zz = Vec3::Z * z;
            if front {
                quad(mesh, [p0 + zz, p1 + zz, q1 + zz, q0 + zz])?;
            } else {
                quad(mesh, [p1 + zz, p0 + zz, q0 + zz, q1 + zz])?;
            }
        }
    }
    Ok(())
}

/// A dark box from `lo` to `hi` (no bottom), seen through joints.
fn add_core_cuboid(mesh: &mut Mesh, lo: Vec3, hi: Vec3) -> EngineResult<()> {
    let c = Vec3::new;
    let (a, b) = (lo, hi);
    quad(
        mesh,
        [
            c(a.x, a.y, b.z),
            c(b.x, a.y, b.z),
            c(b.x, b.y, b.z),
            c(a.x, b.y, b.z),
        ],
    )?;
    quad(
        mesh,
        [
            c(b.x, a.y, a.z),
            c(a.x, a.y, a.z),
            c(a.x, b.y, a.z),
            c(b.x, b.y, a.z),
        ],
    )?;
    quad(
        mesh,
        [
            c(b.x, a.y, b.z),
            c(b.x, a.y, a.z),
            c(b.x, b.y, a.z),
            c(b.x, b.y, b.z),
        ],
    )?;
    quad(
        mesh,
        [
            c(a.x, a.y, a.z),
            c(a.x, a.y, b.z),
            c(a.x, b.y, b.z),
            c(a.x, b.y, a.z),
        ],
    )?;
    quad(
        mesh,
        [
            c(a.x, b.y, b.z),
            c(b.x, b.y, b.z),
            c(b.x, b.y, a.z),
            c(a.x, b.y, a.z),
        ],
    )
}

/// The inside of an arch between its two spandrel cores: a vault over the
/// ring (seen from below through the voussoir joints), the top and the
/// two ends, so no sky shows through the ring.
fn add_core_fill(mesh: &mut Mesh, hw: f32, h: f32, hd: f32, over: f32) -> EngineResult<()> {
    let steps = 16;
    let at = |a: f32| Vec3::new((a.cos() * over).clamp(-hw, hw), a.sin() * over, 0.0);
    for i in 0..steps {
        let a0 = std::f32::consts::PI * (1.0 - i as f32 / steps as f32);
        let a1 = std::f32::consts::PI * (1.0 - (i + 1) as f32 / steps as f32);
        let (p0, p1) = (at(a0), at(a1));
        // Facing the opening (down and in).
        quad(
            mesh,
            [
                p0 - Vec3::Z * hd,
                p1 - Vec3::Z * hd,
                p1 + Vec3::Z * hd,
                p0 + Vec3::Z * hd,
            ],
        )?;
    }
    let c = Vec3::new;
    quad(
        mesh,
        [c(-hw, h, hd), c(hw, h, hd), c(hw, h, -hd), c(-hw, h, -hd)],
    )?;
    quad(
        mesh,
        [c(hw, 0.0, hd), c(hw, 0.0, -hd), c(hw, h, -hd), c(hw, h, hd)],
    )?;
    quad(
        mesh,
        [
            c(-hw, 0.0, -hd),
            c(-hw, 0.0, hd),
            c(-hw, h, hd),
            c(-hw, h, -hd),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn masonry_is_blocks_within_the_outline() {
        let m = Masonry::default();
        let pier = masonry_box(Vec3::new(2.2, 6.0, 2.2), &m, 3).unwrap();
        let again = masonry_box(Vec3::new(2.2, 6.0, 2.2), &m, 3).unwrap();
        assert_eq!(pier.face_count(), again.face_count());
        assert!(pier.face_count() > 1000, "{}", pier.face_count());
        let (lo, hi) = pier.bounds().unwrap();
        assert!(lo.y > -0.05 && hi.y < 6.05, "{lo} {hi}");
        assert!(hi.x < 1.1 + 0.05 && lo.z > -1.1 - 0.05, "{lo} {hi}");
        let arch = masonry_arch(Vec3::new(6.0, 3.6, 2.2), &m, 3).unwrap();
        let (lo, hi) = arch.bounds().unwrap();
        assert!(lo.x > -3.05 && hi.x < 3.05 && hi.y < 3.75, "{lo} {hi}");
        assert!(masonry_arch(Vec3::new(6.0, 2.0, 2.2), &m, 3).is_err());
        // A ruined top has fewer blocks, and none above the outline.
        let ruined = masonry_box(
            Vec3::new(2.2, 6.0, 2.2),
            &Masonry {
                ruin: 0.6,
                ..m.clone()
            },
            3,
        )
        .unwrap();
        assert!(ruined.face_count() < pier.face_count());
        assert!(ruined.bounds().unwrap().1.y < 6.05);
    }
}
