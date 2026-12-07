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

/// A point on the root's path, `t` 0 (in the ground) to 1 (the tip),
/// relative to the body's feet.
fn path(s: &RootSpec, t: f32) -> Vec3 {
    // Out of the ground steeply and in towards the body, then coiling up
    // round it.
    let inward = {
        let u = (t / 0.45).clamp(0.0, 1.0);
        u * u * (3.0 - 2.0 * u)
    };
    let coil = ((t - 0.25) / 0.75).clamp(0.0, 1.0).powf(1.2);
    let a = s.angle + s.wrap * coil;
    let r = s.reach + (s.hug - s.reach) * inward;
    let y = -0.12 + (s.rise + 0.12) * t.powf(0.8);
    let wob = (t * 9.0 + s.seed as f32 * 0.37).sin() * 0.03 * (1.0 - t * 0.5);
    Vec3::new(a.cos() * (r + wob), y, a.sin() * (r + wob))
}

/// Adds a tube along `pts` (radius `rad[i]`) to `mesh`, offset by `-origin`.
fn tube(
    mesh: &mut Mesh,
    pts: &[Vec3],
    rad: &[f32],
    origin: Vec3,
    color: Color,
    seed: u32,
) -> EngineResult<()> {
    let n = pts.len();
    if n < 2 {
        return Ok(());
    }
    const SIDES: usize = 9;
    let tans: Vec<Vec3> = (0..n)
        .map(|i| (pts[(i + 1).min(n - 1)] - pts[i.saturating_sub(1)]).normalize_or(Vec3::Y))
        .collect();
    let mut nx = tans[0].any_orthonormal_vector();
    let mut rings: Vec<Vec<PointId>> = Vec::with_capacity(n);
    let lin = |c: Color| Vec3::new(c.r, c.g, c.b);
    let base = lin(color);
    for i in 0..n {
        if i > 0 {
            let q = glam::Quat::from_rotation_arc(tans[i - 1], tans[i]);
            nx = (q * nx).normalize();
        }
        let ny = tans[i].cross(nx).normalize();
        let t = i as f32 / (n - 1) as f32;
        // Darker and earthy where it comes out of the soil, paler at the tip.
        let soil = (1.0 - ((pts[i].y + 0.05) / 0.25).clamp(0.0, 1.0)) * 0.55;
        let tip = t.powf(2.0) * 0.6;
        let mut ring = Vec::with_capacity(SIDES);
        for j in 0..SIDES {
            let a = j as f32 / SIDES as f32 * TAU;
            // Gnarled: the section is not quite round.
            let bump = 1.0 + 0.18 * hash01(seed, (i * 31 + j) as u32) - 0.09;
            let nn = nx * a.cos() + ny * a.sin();
            let p = pts[i] + nn * rad[i] * bump - origin;
            let id = mesh.add_point(p)?;
            mesh.set_point_normal(id, nn)?;
            let streak = 0.75 + 0.5 * hash01(seed ^ 0x51, (i / 2 * 7 + j) as u32);
            let c = base * streak * (1.0 - soil) + Vec3::new(0.05, 0.035, 0.02) * soil;
            let c = (c + (base * 1.35 - c) * tip).min(Vec3::ONE);
            mesh.set_point_color(id, Color::rgb01(c.x, c.y, c.z)?)?;
            ring.push(id);
        }
        rings.push(ring);
    }
    for i in 0..n - 1 {
        for j in 0..SIDES {
            let k = (j + 1) % SIDES;
            mesh.add_quad(rings[i][j], rings[i][k], rings[i + 1][k], rings[i + 1][j])?;
        }
    }
    // A point closes the tip.
    let end = pts[n - 1] + tans[n - 1] * rad[n - 1] * 1.5 - origin;
    let tip = mesh.add_point(end)?;
    mesh.set_point_normal(tip, tans[n - 1])?;
    let pale = (base * 1.35).min(Vec3::ONE);
    mesh.set_point_color(tip, Color::rgb01(pale.x, pale.y, pale.z)?)?;
    for j in 0..SIDES {
        let k = (j + 1) % SIDES;
        mesh.add_triangle(rings[n - 1][j], rings[n - 1][k], tip)?;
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
    const N: usize = 26;
    let pts: Vec<Vec3> = (0..N)
        .map(|i| path(spec, i as f32 / (N - 1) as f32))
        .collect();
    let rad: Vec<f32> = (0..N)
        .map(|i| {
            let t = i as f32 / (N - 1) as f32;
            spec.thickness * (1.0 - 0.85 * t.powf(0.9))
        })
        .collect();
    tube(&mut mesh, &pts, &rad, origin, spec.color, spec.seed)?;
    // Rootlets off the lower half, reaching out and down into the soil.
    for r in 0..3u32 {
        let t0 = 0.12 + 0.3 * hash01(spec.seed, 100 + r);
        let i0 = (t0 * (N - 1) as f32) as usize;
        let from = pts[i0];
        let out = Vec3::new(from.x, 0.0, from.z).normalize_or(Vec3::X);
        let side = Vec3::Y.cross(out) * (hash01(spec.seed, 200 + r) - 0.5) * 1.6;
        let len = spec.thickness * (4.0 + 5.0 * hash01(spec.seed, 300 + r));
        let dir =
            (out * 0.8 + side - Vec3::Y * (0.3 + 0.5 * hash01(spec.seed, 400 + r))).normalize();
        let m = 6;
        let lp: Vec<Vec3> = (0..m)
            .map(|k| {
                let u = k as f32 / (m - 1) as f32;
                from + dir * len * u + Vec3::Y * (u * (1.0 - u)) * len * 0.5
            })
            .collect();
        let lr: Vec<f32> = (0..m)
            .map(|k| rad[i0] * 0.45 * (1.0 - 0.8 * k as f32 / (m - 1) as f32))
            .collect();
        tube(
            &mut mesh,
            &lp,
            &lr,
            origin,
            spec.color,
            spec.seed ^ ((r + 1) * 977),
        )?;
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
