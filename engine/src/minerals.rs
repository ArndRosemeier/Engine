//! Strange minerals for caves and ruins: glowing veins that branch across a
//! rock face like frozen lightning with a pulse running along them, geodes
//! broken open on the floor, and clusters of crystal points.
//!
//! Veins follow whatever surface the game has: [`grow_veins`] walks over it
//! through a `surface` function that projects a point onto the nearest rock
//! (a cave's carved field, a wall's plane, a ray against the world), so the
//! same call dresses a voxel cave, a masonry crypt or a cliff. The pulse is
//! one shared material, [`vein_material`]: the mesh's `uv.x` is the distance
//! along the vein from its root, so a light travels out from the root along
//! every branch.
//!
//! Everything here is plain mesh building with no world: call it on a
//! background thread and spawn the results.
//!
//! ```no_run
//! use engine::prelude::*;
//!
//! fn setup(world: &mut World) -> EngineResult<()> {
//!     // A wall: the plane z = 0, facing +z.
//!     let wall = |p: Vec3| Some((Vec3::new(p.x, p.y, 0.0), Vec3::Z));
//!     let look = VeinLook::default();
//!     let mesh = grow_veins(Vec3::new(0.0, 1.0, 0.0), Vec3::Y, &look, 3, &wall)?;
//!     let pulse = world.add_material(vein_material(&look))?;
//!     let veins = world.spawn(mesh);
//!     world.set_custom_material(veins, pulse)?;
//!     Ok(())
//! }
//! ```

use crate::color::{rgb, rgba, Color};
use crate::custom_material::CustomMaterial;
use crate::error::{EngineError, EngineResult};
use crate::mesh::{Mesh, PointId, SurfaceMaterial};
use glam::Vec3;
use std::f32::consts::TAU;

/// How a vein looks and grows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VeinLook {
    /// The braid's two colours (strands alternate).
    pub colors: [Color; 2],
    /// Width of the main vein, m (branches thin out from it).
    pub width_m: f32,
    /// Length of the main vein, m.
    pub length_m: f32,
    /// How often it forks, per metre.
    pub forks_per_m: f32,
    /// How far branches may fork again (0: no branches).
    pub depth: u32,
    /// Emission between pulses (linear) and the pulse's speed (m/s) and
    /// spacing (m).
    pub glow: f32,
    pub pulse_speed: f32,
    pub pulse_every_m: f32,
}

impl Default for VeinLook {
    /// Braided copper-green and violet, a few metres long.
    fn default() -> Self {
        Self {
            colors: [rgb(70, 220, 120), rgb(170, 90, 255)],
            width_m: 0.14,
            length_m: 9.0,
            forks_per_m: 0.9,
            depth: 3,
            glow: 0.35,
            pulse_speed: 1.6,
            pulse_every_m: 5.0,
        }
    }
}

impl VeinLook {
    fn validate(&self) -> EngineResult<()> {
        let ok = |v: f32, lo: f32, hi: f32| v.is_finite() && (lo..=hi).contains(&v);
        if !ok(self.width_m, 0.005, 2.0)
            || !ok(self.length_m, 0.1, 200.0)
            || !ok(self.forks_per_m, 0.0, 10.0)
            || self.depth > 5
            || !ok(self.glow, 0.0, 50.0)
            || !ok(self.pulse_speed, 0.0, 50.0)
            || !ok(self.pulse_every_m, 0.1, 500.0)
        {
            return Err(EngineError::InvalidValue(format!(
                "vein look out of range: {self:?}"
            )));
        }
        Ok(())
    }
}

const VEIN_WGSL: &str = r#"
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let glow = m.params[0].x;
    let speed = m.params[0].y;
    let every = max(m.params[0].z, 0.1);
    // A band of light running out from the root along every branch.
    let wave = fract((m.uv.x - m.time * speed) / every);
    let band = smoothstep(0.0, 0.06, wave) * (1.0 - smoothstep(0.06, 0.3, wave));
    // Thin twigs (uv.y = how often it forked) glow a little less.
    let thin = 1.0 / (1.0 + 0.35 * m.uv.y);
    let breathe = 0.85 + 0.15 * sin(m.time * 0.6 + m.world_pos.x * 0.4 + m.world_pos.z * 0.3);
    o.emission = base.color.rgb * glow * thin * (0.45 * breathe + 1.8 * band);
    o.roughness = 0.22;
    o.metallic = 0.35;
    return o;
}
"#;

/// The veins' shared pulse (see the module doc). Add it once per look with
/// `World::add_material`; `params[0]` is (glow, pulse speed, pulse spacing, 0).
pub fn vein_material(look: &VeinLook) -> CustomMaterial {
    CustomMaterial::new("engine_vein_pulse", VEIN_WGSL)
        .param(0, [look.glow, look.pulse_speed, look.pulse_every_m, 0.0])
}

/// One stretch of vein to draw: points on the rock with their normals, the
/// distance from the root at the first point, and how often it forked.
struct Run {
    points: Vec<(Vec3, Vec3)>,
    start_m: f32,
    depth: u32,
    width: f32,
}

/// Grows a branching, braided vein over the surface from `start`, heading
/// along `dir` (projected onto the rock). `surface(p)` gives the rock point
/// nearest `p` and its normal (pointing out into the air), or None where
/// there is no rock near (the vein stops there).
pub fn grow_veins(
    start: Vec3,
    dir: Vec3,
    look: &VeinLook,
    seed: u64,
    surface: &dyn Fn(Vec3) -> Option<(Vec3, Vec3)>,
) -> EngineResult<Mesh> {
    look.validate()?;
    if !start.is_finite() || !dir.is_finite() {
        return Err(EngineError::InvalidValue(
            "vein start and dir must be finite".into(),
        ));
    }
    let mut rng = Rng::new(seed);
    let mut runs = vec![];
    let Some((p0, n0)) = surface(start) else {
        return Err(EngineError::InvalidValue(format!(
            "no rock near the vein's start {start:?}"
        )));
    };
    // (start point, normal, direction, length, distance so far, depth, width)
    let mut todo = vec![(p0, n0, dir, look.length_m, 0.0f32, 0u32, look.width_m)];
    let step = 0.22f32;
    while let Some((p, n, d, len, start_m, depth, width)) = todo.pop() {
        if runs.len() > 400 {
            break;
        }
        let mut run = Run {
            points: vec![(p, n)],
            start_m,
            depth,
            width,
        };
        let (mut p, mut n) = (p, n);
        let mut d = tangent(d, n);
        if d == Vec3::ZERO {
            continue;
        }
        let steps = (len / step).ceil() as usize;
        for i in 0..steps {
            // Lightning: mostly a gentle wander, now and then a kink.
            let kink = if rng.f() < 0.12 { 0.9 } else { 0.25 };
            d = turn(d, n, rng.range(-kink, kink));
            let Some((q, m)) = surface(p + d * step) else {
                break;
            };
            if q.distance(p) < step * 0.3 {
                break; // stuck in a corner
            }
            d = tangent(q - p, m).normalize_or(d);
            p = q;
            n = m;
            run.points.push((p, n));
            let walked = start_m + (i + 1) as f32 * step;
            if depth < look.depth && rng.f() < look.forks_per_m * step {
                let side = if rng.f() < 0.5 { 1.0 } else { -1.0 };
                let bd = turn(d, n, side * rng.range(0.45, 0.95));
                let left = len - (i + 1) as f32 * step;
                todo.push((
                    p,
                    n,
                    bd,
                    (left * rng.range(0.35, 0.7)).max(0.4),
                    walked,
                    depth + 1,
                    width * 0.55,
                ));
            }
        }
        if run.points.len() >= 2 {
            runs.push(run);
        }
    }
    let mut m = Mesh::new();
    for run in &runs {
        // The main vein and its first forks are a braid of three strands;
        // thinner twigs are one strand.
        let strands = if run.depth <= 1 { 3 } else { 1 };
        for k in 0..strands {
            let color = look.colors[k % 2];
            let mut path = Vec::with_capacity(run.points.len());
            let mut along = run.start_m;
            for (i, &(p, n)) in run.points.iter().enumerate() {
                if i > 0 {
                    along += p.distance(run.points[i - 1].0);
                }
                let d = if i + 1 < run.points.len() {
                    run.points[i + 1].0 - p
                } else {
                    p - run.points[i - 1].0
                };
                let side = d.cross(n).normalize_or_zero();
                let off = if strands > 1 {
                    let a = along * 4.0 + k as f32 / 3.0 * TAU;
                    side * a.cos() * run.width * 0.7 + n * (a.sin() * 0.5 + 0.6) * run.width * 0.5
                } else {
                    n * run.width * 0.3
                };
                // Thinning to a point at the end of a twig.
                let t = i as f32 / (run.points.len() - 1) as f32;
                let w = run.width * if strands > 1 { 0.45 } else { 0.6 } * (1.0 - 0.75 * t);
                path.push((p + off, n, side, w.max(0.004), along));
            }
            strand_tube(&mut m, &path, color, run.depth)?;
        }
    }
    if m.point_count() == 0 {
        return Err(EngineError::InvalidValue(
            "the vein found no rock to grow over".into(),
        ));
    }
    m.set_surface_material(SurfaceMaterial {
        emission: look.glow,
        roughness: 0.25,
        ..SurfaceMaterial::DEFAULT
    });
    Ok(m)
}

/// A low three-sided tube hugging the rock along `path` (point, normal,
/// side, half width, distance from the root).
fn strand_tube(
    m: &mut Mesh,
    path: &[(Vec3, Vec3, Vec3, f32, f32)],
    color: Color,
    depth: u32,
) -> EngineResult<()> {
    let ring = |&(p, n, side, w, _): &(Vec3, Vec3, Vec3, f32, f32)| {
        [
            p + side * w - n * w * 0.3,
            p + n * w * 0.8,
            p - side * w - n * w * 0.3,
        ]
    };
    for i in 0..path.len() - 1 {
        let (a, b) = (ring(&path[i]), ring(&path[i + 1]));
        let (ua, ub) = (path[i].4, path[i + 1].4);
        for k in 0..2 {
            let ids = [
                uv_point(m, a[k], color, [ua, depth as f32])?,
                uv_point(m, b[k], color, [ub, depth as f32])?,
                uv_point(m, b[k + 1], color, [ub, depth as f32])?,
                uv_point(m, a[k + 1], color, [ua, depth as f32])?,
            ];
            // Wound to face out of the rock.
            let face = (b[k] - a[k]).cross(a[k + 1] - a[k]);
            let out = path[i].1 + (a[k] + a[k + 1]) * 0.5 - path[i].0;
            if face.dot(out) > 0.0 {
                m.add_quad(ids[0], ids[1], ids[2], ids[3])?;
            } else {
                m.add_quad(ids[0], ids[3], ids[2], ids[1])?;
            }
        }
    }
    Ok(())
}

fn uv_point(m: &mut Mesh, p: Vec3, c: Color, uv: [f32; 2]) -> EngineResult<PointId> {
    let id = m.add_point(p)?;
    m.set_point_color(id, c)?;
    m.set_point_uv(id, uv)?;
    Ok(id)
}

fn tangent(d: Vec3, n: Vec3) -> Vec3 {
    (d - n * d.dot(n)).normalize_or_zero()
}

/// Turns `d` about `n` by `a` radians.
fn turn(d: Vec3, n: Vec3, a: f32) -> Vec3 {
    let side = n.cross(d);
    (d * a.cos() + side * a.sin()).normalize_or(d)
}

/// How a geode or crystal cluster looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrystalLook {
    /// The crystals (alpha below 255 makes them see-through).
    pub crystal: Color,
    /// A geode's rind.
    pub rind: Color,
    /// Size across, m.
    pub size_m: f32,
    /// Emission of the crystals (linear; 0 for crystals that only catch light).
    pub glow: f32,
}

impl Default for CrystalLook {
    /// Lilac amethyst in a grey rind, half a metre across.
    fn default() -> Self {
        Self {
            crystal: rgba(190, 150, 255, 225),
            rind: rgb(92, 88, 84),
            size_m: 0.5,
            glow: 0.6,
        }
    }
}

/// A geode broken open: its rind (stone) and its lining of crystal points
/// (to spawn with the crystals' glow), as two meshes. The open side faces
/// +y: tilt and place it as it lies.
pub struct Geode {
    pub rind: Mesh,
    pub crystals: Mesh,
}

/// Builds a half geode (see [`Geode`]).
pub fn geode(look: &CrystalLook, seed: u64) -> EngineResult<Geode> {
    if !(look.size_m.is_finite() && (0.05..=20.0).contains(&look.size_m)) {
        return Err(EngineError::InvalidValue("geode size 0.05..20 m".into()));
    }
    let mut rng = Rng::new(seed);
    let r = look.size_m * 0.5;
    let inner = r * 0.78;
    let (rings, segs) = (6usize, 16usize);
    let mut rind = Mesh::new();
    // A bumpy bowl: the outside, the broken lip, the inside.
    let bump: Vec<f32> = (0..(rings + 1) * segs)
        .map(|_| rng.range(0.92, 1.08))
        .collect();
    let at = |j: usize, k: usize, rad: f32| {
        let t = j as f32 / rings as f32 * std::f32::consts::FRAC_PI_2;
        let a = k as f32 / segs as f32 * TAU;
        let b = bump[j * segs + k % segs];
        Vec3::new(a.cos() * t.cos(), -t.sin(), a.sin() * t.cos()) * rad * b
    };
    for j in 0..rings {
        for k in 0..segs {
            for (rad, out) in [(r, true), (inner, false)] {
                let q = [
                    at(j, k, rad),
                    at(j, k + 1, rad),
                    at(j + 1, k + 1, rad),
                    at(j + 1, k, rad),
                ];
                let ids = [
                    plain(&mut rind, q[0], look.rind)?,
                    plain(&mut rind, q[1], look.rind)?,
                    plain(&mut rind, q[2], look.rind)?,
                    plain(&mut rind, q[3], look.rind)?,
                ];
                if out {
                    rind.add_quad(ids[0], ids[1], ids[2], ids[3])?;
                } else {
                    rind.add_quad(ids[0], ids[3], ids[2], ids[1])?;
                }
            }
        }
    }
    // The lip between outside and inside, a paler broken edge.
    let lip = look.rind.lerp(rgb(200, 195, 185), 0.4);
    for k in 0..segs {
        let q = [
            at(0, k, r),
            at(0, k, inner),
            at(0, k + 1, inner),
            at(0, k + 1, r),
        ];
        let ids = [
            plain(&mut rind, q[0], lip)?,
            plain(&mut rind, q[1], lip)?,
            plain(&mut rind, q[2], lip)?,
            plain(&mut rind, q[3], lip)?,
        ];
        rind.add_quad(ids[0], ids[1], ids[2], ids[3])?;
    }
    rind.set_surface_material(SurfaceMaterial {
        roughness: 0.85,
        ..SurfaceMaterial::DEFAULT
    });
    // Crystal points all over the inside, pointing to the middle.
    let mut crystals = Mesh::new();
    let n = 70;
    for _ in 0..n {
        let t = rng.range(0.05, 1.0) * std::f32::consts::FRAC_PI_2;
        let a = rng.f() * TAU;
        let dir = Vec3::new(a.cos() * t.cos(), -t.sin(), a.sin() * t.cos());
        let base = dir * inner * 0.99;
        let len = r * rng.range(0.12, 0.32);
        let shade = look.crystal.lerp(rgb(255, 255, 255), rng.range(0.0, 0.3));
        point_crystal(&mut crystals, base, -dir, len, len * 0.28, shade)?;
    }
    crystals.set_surface_material(SurfaceMaterial {
        emission: look.glow,
        roughness: 0.08,
        ..SurfaceMaterial::DEFAULT
    });
    Ok(Geode { rind, crystals })
}

/// A cluster of crystal points growing up (+y) from one root, `size_m`
/// tall at most.
pub fn crystal_cluster(look: &CrystalLook, count: u32, seed: u64) -> EngineResult<Mesh> {
    if !(look.size_m.is_finite() && (0.05..=40.0).contains(&look.size_m))
        || count == 0
        || count > 200
    {
        return Err(EngineError::InvalidValue(
            "crystal cluster: size 0.05..40 m, 1 to 200 points".into(),
        ));
    }
    let mut rng = Rng::new(seed);
    let mut m = Mesh::new();
    for i in 0..count {
        // The first is the tallest and straightest.
        let lean = if i == 0 { 0.1 } else { rng.range(0.25, 0.9) };
        let a = rng.f() * TAU;
        let dir = Vec3::new(a.cos() * lean, 1.0, a.sin() * lean).normalize();
        let len = look.size_m * if i == 0 { 1.0 } else { rng.range(0.3, 0.8) };
        let (dx, dz) = rng.disc();
        let base = Vec3::new(dx, 0.0, dz) * look.size_m * 0.18 - Vec3::Y * len * 0.08;
        let shade = look.crystal.lerp(rgb(255, 255, 255), rng.range(0.0, 0.25));
        point_crystal(&mut m, base, dir, len, len * rng.range(0.1, 0.16), shade)?;
    }
    m.set_surface_material(SurfaceMaterial {
        emission: look.glow,
        roughness: 0.06,
        ..SurfaceMaterial::DEFAULT
    });
    Ok(m)
}

/// A six-sided crystal: a prism with a pointed tip.
fn point_crystal(
    m: &mut Mesh,
    base: Vec3,
    dir: Vec3,
    len: f32,
    radius: f32,
    c: Color,
) -> EngineResult<()> {
    let up = dir.normalize_or(Vec3::Y);
    let side = if up.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let u = up.cross(side).normalize();
    let v = up.cross(u);
    let ring = |h: f32, r: f32| -> Vec<Vec3> {
        (0..6)
            .map(|k| {
                let a = k as f32 / 6.0 * TAU;
                base + up * h + (u * a.cos() + v * a.sin()) * r
            })
            .collect()
    };
    let bottom = ring(0.0, radius);
    let shoulder = ring(len * 0.72, radius);
    let tip = base + up * len;
    // A little darker at the root.
    let root = c.lerp(rgb(30, 20, 40), 0.35);
    for k in 0..6 {
        let k2 = (k + 1) % 6;
        let ids = [
            plain(m, bottom[k], root)?,
            plain(m, bottom[k2], root)?,
            plain(m, shoulder[k2], c)?,
            plain(m, shoulder[k], c)?,
        ];
        m.add_quad(ids[0], ids[3], ids[2], ids[1])?;
        let t = [
            plain(m, shoulder[k], c)?,
            plain(m, shoulder[k2], c)?,
            plain(m, tip, c)?,
        ];
        m.add_triangle(t[0], t[2], t[1])?;
    }
    Ok(())
}

fn plain(m: &mut Mesh, p: Vec3, c: Color) -> EngineResult<PointId> {
    let id = m.add_point(p)?;
    m.set_point_color(id, c)?;
    Ok(id)
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0xA076_1D64_78BD_642F)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f()
    }
    fn disc(&mut self) -> (f32, f32) {
        let a = self.f() * TAU;
        let r = self.f().sqrt();
        (a.cos() * r, a.sin() * r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A vein stays on the rock it grows over and branches.
    #[test]
    #[ignore = "full"]
    fn veins_hug_the_rock() {
        // A round cave wall: a cylinder of radius 4 about y.
        let wall = |p: Vec3| {
            let h = Vec3::new(p.x, 0.0, p.z);
            let n = -h.normalize_or(Vec3::X);
            (p.y > -1.0 && p.y < 6.0).then(|| (Vec3::new(0.0, p.y, 0.0) - n * 4.0, n))
        };
        let look = VeinLook::default();
        let m = grow_veins(Vec3::new(4.0, 1.0, 0.0), Vec3::Y, &look, 5, &wall).unwrap();
        assert!(m.point_count() > 200);
        let (lo, hi) = m.bounds().unwrap();
        assert!(
            lo.x >= -4.25 && lo.z >= -4.25 && hi.x <= 4.25 && hi.z <= 4.25,
            "vein off the wall"
        );
        vein_material(&look).check().unwrap();
        let g = geode(&CrystalLook::default(), 2).unwrap();
        assert!(g.crystals.point_count() > 0 && g.rind.point_count() > 0);
        assert!(
            crystal_cluster(&CrystalLook::default(), 9, 1)
                .unwrap()
                .point_count()
                > 0
        );
    }
}
