//! What grows on the tops of old walls: moss in cushions that creep over the
//! lip and hang down the face a little, and tufts of grass rooted along the
//! edge, so a ledge, a parapet or a ruined deck shows a soft green rim from
//! below and a ragged fringe against the sky.
//!
//! Build one [`LedgeGrowth`] per piece in the piece's own frame: add the
//! top edges it grows along ([`LedgeGrowth::edge`]), root it on the piece's
//! own mesh ([`LedgeGrowth::settle_on`], so nothing floats over a missing
//! block), then [`LedgeGrowth::build`] gives near and far meshes for
//! [`crate::world::World::spawn_lod`] at the piece's place.
//!
//! ```no_run
//! use engine::prelude::*;
//! # fn demo(world: &mut World) -> EngineResult<()> {
//! // An impost ledge 2.8 m square at 9 m: moss and grass along its front.
//! let stone = masonry_box(Vec3::new(2.8, 0.4, 2.8), &Masonry::default(), 3)?;
//! let mut ledge = LedgeGrowth::new(Ledge::default(), 7);
//! ledge.edge(&[Vec3::new(-1.4, 0.4, 1.4), Vec3::new(1.4, 0.4, 1.4)], Vec3::Z, 0.6);
//! ledge.settle_on(&stone);
//! let place = Place::new(0.0, 9.0, 0.0);
//! world.spawn_lod_at(ledge.build()?.lod_levels(), &[place])?;
//! # Ok(()) }
//! ```

use crate::ease::smoothstep as smooth;
use glam::Vec3;

use super::rng::{noise2, Rng};
use crate::color::Color;
use crate::error::{EngineError, EngineResult};
use crate::lod::LodLevel;
use crate::mesh::{Mesh, SurfaceMaterial};

/// How the ledge grows (metres).
#[derive(Clone, Debug, PartialEq)]
pub struct Ledge {
    /// Moss cushions per metre of edge, where the moss grows.
    pub moss_per_m: f32,
    /// Longest cushion along the edge.
    pub moss_size: f32,
    /// How far the moss hangs down over the lip.
    pub drape: f32,
    /// Grass tufts per metre of edge, where the grass grows.
    pub tufts_per_m: f32,
    /// Tallest tuft.
    pub tuft_height: f32,
    /// 0 to 1: how much of the edge is grown (moss and grass grow in
    /// drifts, with bare stone between).
    pub cover: f32,
    /// The moss's colour (sRGB).
    pub moss: Color,
    /// The grass's colour (sRGB); tips and some blades go to straw.
    pub grass: Color,
}

impl Default for Ledge {
    fn default() -> Self {
        Self {
            moss_per_m: 5.0,
            moss_size: 0.32,
            drape: 0.12,
            tufts_per_m: 3.5,
            tuft_height: 0.6,
            cover: 0.6,
            moss: Color::rgb(82, 98, 36),
            grass: Color::rgb(104, 122, 52),
        }
    }
}

/// The growth on a ledge: every cushion and tuft near, a lighter far level.
#[derive(Clone, Debug)]
pub struct LedgeModel {
    pub near: Mesh,
    pub far: Mesh,
}

impl LedgeModel {
    /// LOD levels: everything to 60 m, the far level to 400 m (a fringe on
    /// the skyline still shows from there); past that it is gone.
    pub fn lod_levels(&self) -> Vec<LodLevel> {
        self.lod_levels_at(60.0, 400.0)
    }

    pub fn lod_levels_at(&self, near_m: f32, far_m: f32) -> Vec<LodLevel> {
        vec![
            LodLevel::new(self.near.clone(), near_m),
            LodLevel::new(self.far.clone(), far_m),
        ]
    }
}

#[derive(Clone, Debug)]
struct Cushion {
    /// Middle of its foot, on the top.
    at: Vec3,
    /// The lip it hangs over: a point on it and the outward direction.
    lip: Vec3,
    along: Vec3,
    out: Vec3,
    /// Half-sizes along and across, and height.
    ra: f32,
    ro: f32,
    h: f32,
    shade: f32,
}

#[derive(Clone, Debug)]
struct Tuft {
    at: Vec3,
    out: Vec3,
    height: f32,
    blades: u32,
    seed: u32,
    dry: f32,
}

/// Growth being added along the top edges of one piece (see the module docs).
pub struct LedgeGrowth {
    ledge: Ledge,
    rng: Rng,
    seed: u32,
    cushions: Vec<Cushion>,
    tufts: Vec<Tuft>,
}

impl LedgeGrowth {
    pub fn new(ledge: Ledge, seed: u32) -> Self {
        Self {
            ledge,
            rng: Rng::from(&["ledge"], seed),
            seed,
            cushions: vec![],
            tufts: vec![],
        }
    }

    /// Growth along a top edge: `edge` the outer lip of the top (a
    /// polyline), `out` the horizontal outward direction off it, `depth`
    /// how far the top runs back from the lip (moss keeps near the lip,
    /// grass roots a little further in).
    pub fn edge(&mut self, edge: &[Vec3], out: Vec3, depth: f32) -> &mut Self {
        let out = Vec3::new(out.x, 0.0, out.z).normalize_or(Vec3::Z);
        let depth = depth.max(0.05);
        let l = self.ledge.clone();
        let mut run = 0.0;
        for w in edge.windows(2) {
            let len = (w[1] - w[0]).length();
            if len < 1e-3 {
                continue;
            }
            let along = (w[1] - w[0]) / len;
            // Drifts: where the noise along the edge is high, it grows.
            let grows = |s: f32| {
                // Noise in 0..1.
                let n = 0.5
                    + 0.5
                        * (noise2(self.seed ^ 0x51ED, s * 0.45, 0.5) * 0.7
                            + noise2(self.seed ^ 0x2B, s * 1.7, 2.5) * 0.3);
                let c = l.cover.clamp(0.0, 1.0);
                smooth(1.0 - c - 0.12, 1.0 - c + 0.12, n)
            };
            let n = (len * l.moss_per_m).round() as usize;
            for _ in 0..n {
                let ra = l.moss_size * 0.5 * self.rng.range(0.45, 1.0);
                // Inside the edge's ends: past them it would hang in the air.
                let end = ((ra * 1.25) / len).min(0.5);
                let t = self.rng.range(end, 1.0 - end);
                if !self.rng.chance(grows(run + t * len)) {
                    continue;
                }
                let lip = w[0].lerp(w[1], t);
                let ro = ra * self.rng.range(0.55, 0.9);
                // Most straddle the lip, so they show from below; some sit
                // further back on the top.
                let inset = if self.rng.chance(0.75) {
                    self.rng.range(-0.5, 0.4) * ro
                } else {
                    self.rng.range(0.3, 1.0) * (depth * 0.4).min(0.6)
                };
                self.cushions.push(Cushion {
                    at: lip - out * inset.min(depth * 0.8),
                    lip,
                    along,
                    out,
                    ra,
                    ro,
                    h: ra * self.rng.range(0.25, 0.45),
                    shade: self.rng.float(),
                });
            }
            let n = (len * l.tufts_per_m).round() as usize;
            for _ in 0..n {
                let t = self.rng.float();
                if !self.rng.chance(grows(run + t * len) * 0.9) {
                    continue;
                }
                let back = self.rng.range(0.04, (depth * 0.7).clamp(0.05, 0.8));
                self.tufts.push(Tuft {
                    at: w[0].lerp(w[1], t) - out * back,
                    out,
                    height: l.tuft_height * self.rng.range(0.35, 1.0),
                    blades: self.rng.int(9, 18),
                    seed: self.rng.int(0, 1 << 20),
                    dry: self.rng.float(),
                });
            }
            run += len;
        }
        self
    }

    /// Roots every cushion and tuft on the highest upward face of `mesh`
    /// under it (the piece's own stone, in the same frame), from a course
    /// below the edge (35 cm) to a little above it; those with nothing
    /// there (a missing block) are dropped.
    pub fn settle_on(&mut self, mesh: &Mesh) -> &mut Self {
        let tops = TopFaces::new(mesh);
        self.cushions.retain_mut(|c| {
            // Measured on the stone just inside the lip when the cushion's
            // middle hangs past it.
            let past = (c.at - c.lip).dot(c.out);
            let probe = c.at - c.out * (past + 0.03).max(0.0);
            match tops.height(probe, 0.3, 0.35) {
                Some(y) => {
                    let dy = y - c.at.y;
                    c.at.y = y;
                    c.lip.y += dy;
                    true
                }
                None => false,
            }
        });
        self.tufts
            .retain_mut(|t| match tops.height(t.at, 0.3, 0.35) {
                Some(y) => {
                    t.at.y = y;
                    true
                }
                None => false,
            });
        self
    }

    /// The near and far meshes. Errors when nothing grows.
    pub fn build(&self) -> EngineResult<LedgeModel> {
        if self.cushions.is_empty() && self.tufts.is_empty() {
            return Err(EngineError::InvalidValue(
                "ledge: nothing grows (no edge, or no cover)".into(),
            ));
        }
        let level = |far: bool| -> EngineResult<Mesh> {
            let mut m = Mesh::new();
            for (i, c) in self.cushions.iter().enumerate() {
                // Far off the small cushions vanish; the big ones carry it.
                if far && (c.ra < self.ledge.moss_size * 0.3 || i % 3 == 2) {
                    continue;
                }
                cushion(&mut m, c, &self.ledge, far)?;
            }
            for t in &self.tufts {
                tuft(&mut m, t, &self.ledge, far)?;
            }
            m.set_surface_material(SurfaceMaterial {
                roughness: 0.95,
                ..SurfaceMaterial::DEFAULT
            });
            Ok(m)
        };
        Ok(LedgeModel {
            near: level(false)?,
            far: level(true)?,
        })
    }
}

fn scaled(c: Color, k: f32) -> Color {
    Color::rgb01_unchecked(
        (c.r * k).clamp(0.0, 1.0),
        (c.g * k).clamp(0.0, 1.0),
        (c.b * k).clamp(0.0, 1.0),
    )
}

/// A lumpy dome of moss; what lies past the lip bends down over it.
fn cushion(m: &mut Mesh, c: &Cushion, l: &Ledge, far: bool) -> EngineResult<()> {
    let (rings, segs) = if far { (2, 6) } else { (4, 11) };
    let gold = Color::rgb(118, 112, 44);
    let base = l.moss.lerp(gold, (c.shade - 0.6).max(0.0) * 1.2);
    let seed = (c.shade * 65_536.0) as u32;
    let mut ids = Vec::with_capacity(rings * segs + 1);
    let point = |r: f32, a: f32| -> (Vec3, Vec3) {
        // Lumps: the radius wanders round the rim.
        let wob = 1.0 + 0.22 * (noise2(seed, a * 1.3, r * 2.0));
        let (sa, ca) = a.sin_cos();
        let x = ca * r * c.ra * wob;
        let z = sa * r * c.ro * wob;
        let y = c.h * (1.0 - r * r).max(0.0).sqrt() * (1.0 + 0.2 * noise2(seed ^ 7, a, r * 3.0));
        let mut p = c.at + c.along * x + c.out * z + Vec3::Y * y;
        let mut n = (c.along * (ca * r / c.ra.max(1e-3)) + c.out * (sa * r / c.ro.max(1e-3))) * c.h
            + Vec3::Y * (1.0 - r * 0.6);
        // Past the lip the cushion folds down the face.
        let past = (p - c.lip).dot(c.out);
        if past > 0.0 {
            let fold = (past / (c.ro * 1.2).max(1e-3)).min(1.0);
            p -= c.out * past * (0.65 * fold);
            p -= Vec3::Y * (l.drape * fold + past * 0.6);
            n += c.out * fold;
        }
        // The rim tucks into the stone so no edge of it shows.
        if r >= 0.999 {
            p -= Vec3::Y * 0.006;
        }
        (p, n.normalize_or(Vec3::Y))
    };
    let colour = |r: f32, a: f32| {
        let k = 0.95 + 0.22 * noise2(seed ^ 0x33, a * 2.0, r * 4.0) - 0.25 * r;
        scaled(base, k)
    };
    let (top, n) = point(0.0, 0.0);
    let apex = m.add_point(top)?;
    m.set_point_normal(apex, n)?;
    m.set_point_color(apex, colour(0.0, 0.0))?;
    ids.push(apex);
    for i in 1..=rings {
        let r = i as f32 / rings as f32;
        for j in 0..segs {
            let a = j as f32 / segs as f32 * std::f32::consts::TAU;
            let (p, n) = point(r, a);
            let id = m.add_point(p)?;
            m.set_point_normal(id, n)?;
            m.set_point_color(id, colour(r, a))?;
            ids.push(id);
        }
    }
    let ring = |i: usize, j: usize| ids[1 + (i - 1) * segs + (j % segs)];
    // Counter-clockwise seen from above: the angle runs from along to out,
    // which is clockwise from above when along x out points down.
    let flip = c.along.cross(c.out).y < 0.0;
    let tri = |m: &mut Mesh, a, b, cc| {
        if flip {
            m.add_triangle(a, cc, b)
        } else {
            m.add_triangle(a, b, cc)
        }
    };
    for j in 0..segs {
        tri(m, apex, ring(1, j), ring(1, j + 1))?;
    }
    for i in 1..rings {
        for j in 0..segs {
            tri(m, ring(i, j), ring(i + 1, j), ring(i + 1, j + 1))?;
            tri(m, ring(i, j), ring(i + 1, j + 1), ring(i, j + 1))?;
        }
    }
    Ok(())
}

/// A tuft of grass blades, both faces, leaning out a little and every way.
fn tuft(m: &mut Mesh, t: &Tuft, l: &Ledge, far: bool) -> EngineResult<()> {
    let mut rng = Rng::from(&["ledge-tuft"], t.seed);
    let straw = Color::rgb(168, 150, 86);
    // Far off a tuft is a few broad blades: thin ones would be lost
    // under a pixel and leave the skyline bare.
    let blades = if far { t.blades / 3 + 2 } else { t.blades };
    let segs = if far { 1 } else { 3 };
    for _ in 0..blades {
        let a = rng.range(0.0, std::f32::consts::TAU);
        let spread = Vec3::new(a.cos(), 0.0, a.sin());
        let root = t.at + spread * rng.range(0.0, 0.05);
        // Lean out over the edge more than back from it.
        let lean = (spread + t.out * 0.6).normalize_or(spread) * rng.range(0.15, 0.6);
        let h = t.height * rng.range(0.45, 1.0);
        let w = if far {
            rng.range(0.035, 0.07)
        } else {
            rng.range(0.008, 0.016)
        };
        let side = Vec3::Y.cross(lean).normalize_or(Vec3::X);
        let face_n =
            (side.cross(Vec3::Y + lean).normalize_or(Vec3::Z) * 0.35 + Vec3::Y * 0.65).normalize();
        let dry = (t.dry - 0.55).max(0.0) * 2.0;
        let blade = l.grass.lerp(straw, (dry + rng.range(0.0, 0.25)).min(1.0));
        let mut ring = vec![];
        for k in 0..=segs {
            let s = k as f32 / segs as f32;
            // Rises, then bends over under its own weight.
            let p = root + Vec3::Y * (h * s) + lean * (h * s * s);
            let half = w * (1.0 - s * 0.9) * 0.5;
            let col = scaled(blade.lerp(straw, s * s * 0.5), 0.55 + 0.55 * s);
            let a = m.add_point(p - side * half)?;
            let b = m.add_point(p + side * half)?;
            for id in [a, b] {
                m.set_point_normal(id, face_n)?;
                m.set_point_color(id, col)?;
            }
            ring.push((a, b));
        }
        for k in 0..segs {
            let ((a0, b0), (a1, b1)) = (ring[k], ring[k + 1]);
            m.add_quad(a0, b0, b1, a1)?;
            m.add_quad(a0, a1, b1, b0)?;
        }
    }
    Ok(())
}

/// The upward faces of a mesh, bucketed on a grid in x and z, to find the
/// top under a point.
struct TopFaces {
    tris: Vec<[Vec3; 3]>,
    cell: f32,
    grid: crate::fast_map::HashMap<(i32, i32), Vec<u32>>,
}

impl TopFaces {
    fn new(mesh: &Mesh) -> Self {
        let cell = 0.25;
        let mut tris = vec![];
        let mut grid: crate::fast_map::HashMap<(i32, i32), Vec<u32>> = Default::default();
        for [a, b, c] in mesh.triangles() {
            let n = (b - a).cross(c - a);
            if n.length_squared() < 1e-12 || n.normalize().y < 0.5 {
                continue;
            }
            let i = tris.len() as u32;
            tris.push([a, b, c]);
            let lo = a.min(b).min(c);
            let hi = a.max(b).max(c);
            for x in (lo.x / cell).floor() as i32..=(hi.x / cell).floor() as i32 {
                for z in (lo.z / cell).floor() as i32..=(hi.z / cell).floor() as i32 {
                    grid.entry((x, z)).or_default().push(i);
                }
            }
        }
        Self { tris, cell, grid }
    }

    /// The highest top under `p` from `above` over it to `below` under it.
    fn height(&self, p: Vec3, above: f32, below: f32) -> Option<f32> {
        let key = (
            (p.x / self.cell).floor() as i32,
            (p.z / self.cell).floor() as i32,
        );
        let mut best: Option<f32> = None;
        for &i in self.grid.get(&key)? {
            let [a, b, c] = self.tris[i as usize];
            if let Some(y) = height_in(a, b, c, p.x, p.z) {
                if y <= p.y + above && y >= p.y - below && best.is_none_or(|b| y > b) {
                    best = Some(y);
                }
            }
        }
        best
    }
}

/// Height of triangle `abc` over (x, z), if it lies over it.
fn height_in(a: Vec3, b: Vec3, c: Vec3, x: f32, z: f32) -> Option<f32> {
    let d = (b.x - a.x) * (c.z - a.z) - (c.x - a.x) * (b.z - a.z);
    if d.abs() < 1e-9 {
        return None;
    }
    let u = ((x - a.x) * (c.z - a.z) - (c.x - a.x) * (z - a.z)) / d;
    let v = ((b.x - a.x) * (z - a.z) - (x - a.x) * (b.z - a.z)) / d;
    if u < -1e-4 || v < -1e-4 || u + v > 1.0 + 1e-4 {
        return None;
    }
    Some(a.y + u * (b.y - a.y) + v * (c.y - a.y))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::masonry::{masonry_box, Masonry};

    #[test]
    #[ignore = "full"]
    fn ledge_growth_sits_on_the_stone_and_hangs_over_its_lip() {
        let size = Vec3::new(3.0, 0.4, 1.2);
        let stone = masonry_box(size, &Masonry::default(), 5).unwrap();
        let mut g = LedgeGrowth::new(
            Ledge {
                cover: 1.0,
                ..Ledge::default()
            },
            2,
        );
        g.edge(
            &[Vec3::new(-1.5, 0.4, 0.6), Vec3::new(1.5, 0.4, 0.6)],
            Vec3::Z,
            1.2,
        );
        g.settle_on(&stone);
        let m = g.build().unwrap();
        let (lo, hi) = m.near.bounds().unwrap();
        // On the top, over the front lip a little, never far off it.
        // (A tuft may root a course down where a block is missing.)
        assert!(hi.y < 0.4 + 0.65 && lo.y > 0.4 - 0.36, "{lo} {hi}");
        assert!(hi.z < 0.6 + 0.35 && lo.z > -0.6 - 0.1, "{lo} {hi}");
        assert!(lo.x > -1.75 && hi.x < 1.75, "{lo} {hi}");
        // The moss is seen from above, whichever way the edge runs.
        for mesh in [&m.near, &m.far] {
            let turned = crate::turned_over::turned_over(&mesh.build(), glam::Mat4::IDENTITY);
            assert!(turned.is_empty(), "{} cushions look down", turned.len());
        }
        // Some moss hangs below the top, past the lip.
        assert!(lo.y < 0.4 - 0.02, "nothing drapes: {lo}");
        assert!(
            m.near.face_count() > 2 * m.far.face_count(),
            "far is lighter"
        );
        // Nothing to stand on: nothing grows.
        let mut air = LedgeGrowth::new(Ledge::default(), 2);
        air.edge(
            &[Vec3::new(-1.5, 3.0, 0.6), Vec3::new(1.5, 3.0, 0.6)],
            Vec3::Z,
            1.2,
        );
        air.settle_on(&stone);
        assert!(air.build().is_err());
    }
}
