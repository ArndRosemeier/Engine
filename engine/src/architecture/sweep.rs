use super::invalid;
use crate::{Color, EngineResult, Mesh, PointId};
use glam::{Quat, Vec2, Vec3};

/// Centre and independent profile scale at one sample of a 3D path.
#[derive(Clone, Copy, Debug)]
pub struct Section {
    pub center: Vec3,
    pub scale: Vec2,
}

pub(super) struct Frame {
    pub center: Vec3,
    pub right: Vec3,
    pub up: Vec3,
}

impl Frame {
    fn point(&self, p: Vec2) -> Vec3 {
        self.center + self.right * p.x + self.up * p.y
    }
}

/// Carry a strictly convex counterclockwise profile down an open 3D path.
/// Supply each corner once, with no closing duplicate. The first section's
/// vertical follows the projection of `up` onto its plane (an arbitrary
/// perpendicular if parallel). Subsequent sections follow the shortest
/// rotation between tangents, including through vertical. Both ends are capped.
/// Use bends wider than the profile. This does not resolve self-intersections.
pub fn sweep(profile: &[Vec2], path: &[Section], up: Vec3, color: Color) -> EngineResult<Mesh> {
    validate_profile(profile)?;
    let tangents = directions(path.iter().map(|s| s.center))?;
    let mut previous = tangents[0];
    let up = up
        .try_normalize()
        .ok_or_else(|| invalid("invalid sweep up"))?;
    let mut right = up
        .cross(previous)
        .try_normalize()
        .unwrap_or_else(|| previous.any_orthonormal_vector());
    let mut frames = Vec::with_capacity(path.len());
    for (i, section) in path.iter().enumerate() {
        if !section.scale.is_finite() || section.scale.min_element() <= 0. {
            return Err(invalid("sweep scale must be finite and positive"));
        }
        let tangent = bisect(&tangents, i)?;
        if previous.dot(tangent) < -0.9999 {
            return Err(invalid("sweep turns back on itself"));
        }
        let rotated = Quat::from_rotation_arc(previous, tangent) * right;
        let vertical = tangent.cross(rotated).normalize();
        right = vertical.cross(tangent);
        frames.push(Frame {
            center: section.center,
            right: right * section.scale.x,
            up: vertical * section.scale.y,
        });
        previous = tangent;
    }
    loft(profile, &frames, color)
}

pub(super) fn directions(points: impl Iterator<Item = Vec3>) -> EngineResult<Vec<Vec3>> {
    let mut last = None;
    let mut dirs = Vec::new();
    for p in points {
        if let Some(q) = last.replace(p) {
            dirs.push(
                (p - q)
                    .try_normalize()
                    .ok_or_else(|| invalid("invalid or coincident path samples"))?,
            );
        }
    }
    if dirs.is_empty() {
        return Err(invalid("need at least two path samples"));
    }
    Ok(dirs)
}

pub(super) fn bisect(dirs: &[Vec3], i: usize) -> EngineResult<Vec3> {
    let before = dirs[i.saturating_sub(1)];
    let after = dirs[i.min(dirs.len() - 1)];
    (before + after)
        .try_normalize()
        .ok_or_else(|| invalid("path reverses direction"))
}

fn validate_profile(points: &[Vec2]) -> EngineResult<()> {
    if points.len() < 3 || points.iter().any(|p| !p.is_finite()) {
        return Err(invalid("need at least three finite profile corners"));
    }
    // Every other corner must be strictly left of each directed edge.
    // Checking only adjacent turns would also accept stars.
    for (i, &a) in points.iter().enumerate() {
        let j = (i + 1) % points.len();
        let edge = points[j] - a;
        for (k, &p) in points.iter().enumerate() {
            if k != i && k != j && edge.perp_dot(p - a) <= 0. {
                return Err(invalid("profile must be convex and counterclockwise"));
            }
        }
    }
    Ok(())
}

pub(super) fn loft(profile: &[Vec2], frames: &[Frame], color: Color) -> EngineResult<Mesh> {
    let mut mesh = Mesh::new();
    let mut previous: Vec<PointId> = Vec::new();
    let mut length = 0.;
    let n = profile.len();
    for (i, frame) in frames.iter().enumerate() {
        if i > 0 {
            length += frame.center.distance(frames[i - 1].center);
        }
        let mut ring = Vec::with_capacity(n + 1);
        let mut u = 0.;
        // Duplicate the texture seam. U measures metres on the first ring.
        for j in 0..=n {
            let p = profile[j % n];
            if j > 0 {
                u += frames[0].point(p).distance(frames[0].point(profile[j - 1]));
            }
            let id = mesh.add_point(frame.point(p))?;
            mesh.set_point_color(id, color)?;
            mesh.set_point_uv(id, [u, length])?;
            ring.push(id);
        }
        if i > 0 {
            for j in 0..n {
                mesh.add_quad(previous[j], previous[j + 1], ring[j + 1], ring[j])?;
            }
        }
        if i == 0 || i + 1 == frames.len() {
            cap(&mut mesh, frame, profile, color, i == 0)?;
        }
        previous = ring;
    }
    Ok(mesh)
}

fn cap(
    mesh: &mut Mesh,
    frame: &Frame,
    profile: &[Vec2],
    color: Color,
    start: bool,
) -> EngineResult<()> {
    let mut ids = Vec::with_capacity(profile.len());
    for &p in profile {
        let id = mesh.add_point(frame.point(p))?;
        mesh.set_point_color(id, color)?;
        mesh.set_point_uv(id, p.to_array())?;
        ids.push(id);
    }
    if start {
        ids.reverse();
    }
    for pair in ids[1..].windows(2) {
        mesh.add_triangle(ids[0], pair[0], pair[1])?;
    }
    Ok(())
}
