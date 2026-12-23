//! Roots that burst out of the ground and wind round a body: the meshes of
//! the `roots` effect layer (a druid's root spell, grasping vines).
//!
//! [`root_mesh`] builds one root as a tapered, winding tube with a few
//! rootlets, its base at the mesh origin, so scaling the entity about its
//! place grows the root out of the soil towards the body.

use crate::{Color, EngineError, EngineResult, Mesh, PointId, SurfaceMaterial};
use glam::Vec3;
use std::f32::consts::TAU;

/// One root, around a body standing on the origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootSpec {
    /// Where around the body it comes out of the ground (radians, 0 = +X).
    pub angle: f32,
    /// How far from the body's axis it comes out, metres.
    pub reach: f32,
    /// The body's radius: the root ends this close to its axis, metres.
    pub hug: f32,
    /// How high it climbs, metres.
    pub rise: f32,
    /// How far it winds round the body, radians (negative: the other way).
    pub wrap: f32,
    /// Thickness at the ground, metres.
    pub thickness: f32,
    pub color: Color,
    pub seed: u32,
}

impl RootSpec {
    /// Where the root leaves the ground, relative to the body's feet.
    pub fn base(&self) -> Vec3 {
        Vec3::new(self.angle.cos(), 0.0, self.angle.sin()) * self.reach
    }
}

/// A hash of `seed` and `i`, 0..1.
pub(crate) fn hash01(seed: u32, i: u32) -> f32 {
    let mut x = seed.wrapping_mul(0x9e37_79b9) ^ i.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 15;
    x = x.wrapping_mul(0x2c1b_3c6d);
    x ^= x >> 12;
    (x & 0xffff) as f32 / 65535.0
}

/// Smooth noise over `x` (-1..1), for bends and swellings along a root.
fn sway(seed: u32, x: f32) -> f32 {
    let i = x.floor();
    let t = crate::ease::ease(x - i);
    let at = |k: f32| hash01(seed, (i + k) as i32 as u32) * 2.0 - 1.0;
    at(0.0) * (1.0 - t) + at(1.0) * t
}

/// A point on the root's path, `t` 0 (in the ground) to 1 (the tip),
/// relative to the body's feet.
fn path(s: &RootSpec, t: f32) -> Vec3 {
    // Out of the ground steeply, humping over the soil towards the body,
    // then coiling up round it.
    let inward = crate::ease::ease(t / 0.5);
    let coil = ((t - 0.25) / 0.75).clamp(0.0, 1.0).powf(1.2);
    let kink = |n: u32, f: f32| sway(s.seed ^ n, t * f) * (1.0 - t * 0.6);
    let a = s.angle + s.wrap * coil + kink(0x11, 6.0) * 0.16;
    let r = s.reach + (s.hug - s.reach) * inward + kink(0x22, 7.0) * 0.05;
    let deep = 0.12 + s.thickness * 2.0;
    let out = (t / 0.16).min(1.0);
    let hump = (t / 0.5).min(1.0) * std::f32::consts::PI;
    let y = -deep * (1.0 - out) * (1.0 - out)
        + s.rise * t.powf(1.15)
        + s.thickness * hump.sin() * 0.9
        + kink(0x33, 8.0) * s.thickness * 0.5 * out;
    Vec3::new(a.cos() * r, y, a.sin() * r)
}

/// How far the bark stands out at `a` round and `d` metres along a root of
/// radius about 1, -1 (the bottom of a furrow) to 1: cords that wind along
/// it and part and join, broken across by cracks.
fn bark(seed: u32, a: f32, d: f32) -> f32 {
    let s = seed as f32;
    let wind = a + d * 1.9 + 0.55 * (d * 7.0 + s).sin();
    let cords = (wind * 4.0 + 1.3 * (d * 11.0 + a * 2.0 + s * 0.7).sin()).sin();
    let fine = (wind * 9.0 - d * 23.0 + s * 1.9 + 1.7 * (a * 3.0 + d * 17.0).sin()).sin();
    let cord = 1.0 - 2.0 * (1.0 - cords.abs()).powi(2);
    let crack = (d * 46.0 + 2.2 * (a * 3.0 + s).sin())
        .sin()
        .max(0.0)
        .powi(6);
    (0.7 * cord + 0.3 * fine - 0.8 * crack).clamp(-1.0, 1.0)
}

/// Adds a tube of bark along `pts` (radius `rad[i]`) to `mesh`, offset by
/// `-origin`.
fn tube(
    mesh: &mut Mesh,
    (pts, rad): (&[Vec3], &[f32]),
    sides: usize,
    origin: Vec3,
    base: Vec3,
    seed: u32,
) -> EngineResult<()> {
    let n = pts.len();
    if n < 2 {
        return Ok(());
    }
    let tans: Vec<Vec3> = (0..n)
        .map(|i| (pts[(i + 1).min(n - 1)] - pts[i.saturating_sub(1)]).normalize_or(Vec3::Y))
        .collect();
    let mut nx = tans[0].any_orthonormal_vector();
    let mut along = 0.0;
    let mut skin: Vec<(Vec3, f32)> = Vec::with_capacity(n * sides);
    for i in 0..n {
        if i > 0 {
            nx = (glam::Quat::from_rotation_arc(tans[i - 1], tans[i]) * nx).normalize();
            along += pts[i].distance(pts[i - 1]);
        }
        let ny = tans[i].cross(nx).normalize();
        // Knots, where a rootlet once left it.
        let knot = sway(seed ^ 0x77, along * 9.0).max(0.0).powi(3) * 0.45;
        for j in 0..sides {
            let a = j as f32 / sides as f32 * TAU;
            let b = bark(seed, a, along);
            let flat = 1.0 + 0.16 * (a * 2.0 + along * 3.0).sin();
            let r = rad[i] * (flat + knot * (0.5 + 0.5 * (a - along).cos()) + 0.17 * b);
            skin.push((pts[i] + (nx * a.cos() + ny * a.sin()) * r - origin, b));
        }
    }
    let at = |i: usize, j: usize| skin[i * sides + j % sides].0;
    let mut ids: Vec<PointId> = Vec::with_capacity(skin.len());
    for i in 0..n {
        let t = i as f32 / (n - 1) as f32;
        // Dark and earthy where it comes out of the soil, paler at the tip.
        let soil = (1.0 - ((pts[i].y + 0.02) / 0.2).clamp(0.0, 1.0)) * 0.6;
        for j in 0..sides {
            let (p, b) = skin[i * sides + j];
            let id = mesh.add_point(p)?;
            let round = at(i, j + 1) - at(i, j + sides - 1);
            let on = at((i + 1).min(n - 1), j) - at(i.saturating_sub(1), j);
            mesh.set_point_normal(id, round.cross(on).normalize_or(tans[i]))?;
            // Furrows hold dirt, the crests are rubbed pale.
            let high = (b * 0.5 + 0.5).powf(1.4);
            let c = base * (0.28 + 1.05 * high) * (0.8 + 0.4 * t * t);
            let c = (c * (1.0 - soil) + Vec3::new(0.03, 0.02, 0.012) * soil).min(Vec3::ONE);
            mesh.set_point_color(id, Color::rgb01(c.x, c.y, c.z)?)?;
            ids.push(id);
        }
    }
    for i in 0..n - 1 {
        for j in 0..sides {
            let k = (j + 1) % sides;
            let (a, b) = (i * sides, (i + 1) * sides);
            mesh.add_quad(ids[a + j], ids[a + k], ids[b + k], ids[b + j])?;
        }
    }
    // A point closes the tip.
    let tip = mesh.add_point(pts[n - 1] + tans[n - 1] * rad[n - 1] * 2.5 - origin)?;
    mesh.set_point_normal(tip, tans[n - 1])?;
    let pale = base.min(Vec3::ONE);
    mesh.set_point_color(tip, Color::rgb01(pale.x, pale.y, pale.z)?)?;
    let last = (n - 1) * sides;
    for j in 0..sides {
        mesh.add_triangle(ids[last + j], ids[last + (j + 1) % sides], tip)?;
    }
    Ok(())
}

/// One root as a mesh, its base (where it leaves the ground) at the origin.
/// Place it at the body's feet + [`RootSpec::base`] and scale it from 0 to
/// 1 to grow it out of the soil.
pub fn root_mesh(spec: &RootSpec) -> EngineResult<Mesh> {
    let ok = |v: f32| v.is_finite();
    if !(ok(spec.angle)
        && ok(spec.wrap)
        && spec.reach > 0.0
        && spec.hug >= 0.0
        && spec.rise > 0.0
        && spec.thickness > 0.0)
    {
        return Err(EngineError::InvalidValue(
            "root_mesh: reach, rise and thickness must be above 0, hug 0 or more".into(),
        ));
    }
    let origin = spec.base();
    let mut mesh = Mesh::new();
    let base = Vec3::new(spec.color.r, spec.color.g, spec.color.b);
    const N: usize = 48;
    let pts: Vec<Vec3> = (0..N)
        .map(|i| path(spec, i as f32 / (N - 1) as f32))
        .collect();
    let rad: Vec<f32> = (0..N)
        .map(|i| {
            let t = i as f32 / (N - 1) as f32;
            spec.thickness * (1.0 - 0.88 * t.powf(0.8))
        })
        .collect();
    tube(&mut mesh, (&pts, &rad), 16, origin, base, spec.seed)?;
    // Rootlets all along it: off sideways, over the soil and down into it.
    for r in 0..6u32 {
        let roll = |k: u32| hash01(spec.seed, k * 100 + r);
        let t0 = 0.14 + 0.11 * r as f32 + 0.08 * roll(1);
        let i0 = (t0 * (N - 1) as f32) as usize;
        let from = pts[i0];
        let along = (pts[i0 + 1] - from).normalize_or(Vec3::X);
        let turn = if (r + spec.seed).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        let side = Vec3::Y.cross(along).normalize_or(Vec3::X) * turn;
        let len = 0.16 + spec.thickness * (1.5 + 2.5 * roll(3));
        let dir = (side + along * (roll(4) * 1.4 - 0.2)).normalize_or(side);
        let m = 9;
        let lp: Vec<Vec3> = (0..m)
            .map(|k| {
                let u = k as f32 / (m - 1) as f32;
                let curl = side.cross(Vec3::Y) * sway(spec.seed ^ (r + 40), u * 3.0) * len * 0.25;
                // Falls to the soil and goes in.
                let fall = -(from.y + 0.05) * u * u + (u * (1.0 - u)) * len * 0.35;
                from + dir * len * u + curl * u + Vec3::Y * fall
            })
            .collect();
        let lr: Vec<f32> = (0..m)
            .map(|k| rad[i0] * 0.42 * (1.0 - 0.8 * k as f32 / (m - 1) as f32))
            .collect();
        let seed = spec.seed ^ ((r + 1) * 977);
        tube(&mut mesh, (&lp, &lr), 7, origin, base, seed)?;
    }
    mesh.set_surface_material(SurfaceMaterial {
        roughness: 0.9,
        detail_scale: 9.0,
        warp_strength: 0.35,
        noise_gain: 0.7,
        seed: (spec.seed % 1000) as f32,
        ..SurfaceMaterial::DEFAULT
    });
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn a_root_starts_in_the_ground_and_ends_by_the_body() {
        let s = RootSpec {
            angle: 0.7,
            reach: 0.6,
            hug: 0.15,
            rise: 0.8,
            wrap: 1.5,
            thickness: 0.05,
            color: Color::rgb(70, 50, 34),
            seed: 3,
        };
        let m = root_mesh(&s).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        // Base at the origin: the root dips into the soil and climbs.
        assert!(lo.y < -0.05 && hi.y > 0.7, "{lo} {hi}");
        let tip = path(&s, 1.0);
        assert!(Vec3::new(tip.x, 0.0, tip.z).length() < 0.2);
        assert!(root_mesh(&RootSpec { rise: 0.0, ..s }).is_err());
    }
}
