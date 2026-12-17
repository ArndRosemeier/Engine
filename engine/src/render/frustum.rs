//! View frustum test, for skipping draws the camera cannot see.
//!
//! With a horizon-scale view distance a scene is hundreds of chunk meshes, and
//! most of them are behind the player. Submitting them all is CPU work that
//! buys nothing.

use glam::{Mat4, Vec3, Vec4};

/// World-space sphere enclosing everything a mesh draws, instances included.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub centre: Vec3,
    pub radius: f32,
}

impl Bounds {
    /// A sphere around `points`, or `None` when there are none.
    pub fn around(points: &[Vec3]) -> Option<Self> {
        let (mut min, mut max) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for p in points {
            min = min.min(*p);
            max = max.max(*p);
        }
        if points.is_empty() {
            return None;
        }
        let centre = 0.5 * (min + max);
        Some(Self {
            centre,
            radius: (max - centre).length(),
        })
    }

    /// This sphere moved and scaled by `transform`.
    pub fn transformed(self, transform: Mat4) -> Self {
        // Any of the basis vectors may be the longest, and a sphere has to
        // survive the worst of them or a rotated mesh clips its own corner off.
        let scale = transform
            .x_axis
            .truncate()
            .length()
            .max(transform.y_axis.truncate().length())
            .max(transform.z_axis.truncate().length());
        Self {
            centre: transform.transform_point3(self.centre),
            radius: self.radius * scale,
        }
    }

    /// The smallest sphere containing both.
    pub fn union(self, other: Self) -> Self {
        let between = other.centre - self.centre;
        let distance = between.length();
        if distance + other.radius <= self.radius {
            return self;
        }
        if distance + self.radius <= other.radius {
            return other;
        }
        let radius = 0.5 * (distance + self.radius + other.radius);
        let towards = if distance > 1e-6 {
            between / distance
        } else {
            Vec3::ZERO
        };
        Self {
            centre: self.centre + towards * (radius - self.radius),
            radius,
        }
    }
}

/// World-space box around everything a mesh draws, for occlusion tests
/// (tighter than [`Bounds`] for tall or flat things like buildings and roads).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    /// The box around `points`, or `None` when there are none.
    pub fn around(points: &[Vec3]) -> Option<Self> {
        let first = *points.first()?;
        let (min, max) = points
            .iter()
            .fold((first, first), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
        Some(Self { min, max })
    }

    /// The box around this one moved, turned and scaled by `transform`.
    pub fn transformed(self, transform: Mat4) -> Self {
        let centre = transform.transform_point3(0.5 * (self.min + self.max));
        let half = 0.5 * (self.max - self.min);
        let m = glam::Mat3::from_mat4(transform);
        let reach = Vec3::new(
            m.row(0).abs().dot(half),
            m.row(1).abs().dot(half),
            m.row(2).abs().dot(half),
        );
        Self {
            min: centre - reach,
            max: centre + reach,
        }
    }

    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }
}

/// The six clip planes of a view-projection, pointing inward.
#[derive(Clone, Copy, Debug)]
pub struct Frustum {
    pub min_radius: f32,
    planes: [Vec4; 6],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Visibility {
    Outside,
    Intersecting,
    Inside,
}

impl Frustum {
    /// Extract the planes from `vp`.
    ///
    /// Works for reversed depth as well as conventional: the two depth planes
    /// come out of `0 <= z <= w`, which holds either way round.
    pub fn from_view_projection(vp: Mat4) -> Self {
        let row = |i: usize| Vec4::new(vp.x_axis[i], vp.y_axis[i], vp.z_axis[i], vp.w_axis[i]);
        let (x, y, z, w) = (row(0), row(1), row(2), row(3));
        let planes = [w + x, w - x, w + y, w - y, z, w - z].map(normalize_plane);
        Self {
            planes,
            min_radius: 0.,
        }
    }

    /// Orthographic shadow views only. A diameter below half a texel
    /// on both axes makes an unreliable subpixel caster. Perspective lamp
    /// views and the camera deliberately keep the ordinary frustum.
    pub fn sun(vp: Mat4, resolution: u32) -> Self {
        let mut f = Self::from_view_projection(vp);
        let scale = vp
            .row(0)
            .truncate()
            .length()
            .max(vp.row(1).truncate().length());
        if scale > 0. && resolution > 0 {
            f.min_radius = 0.5 / (resolution as f32 * scale);
        }
        f
    }

    /// Nothing outside is drawn; something merely close to the edge still is.
    pub fn intersects_sphere(&self, centre: Vec3, radius: f32) -> bool {
        radius >= self.min_radius
            && self
                .planes
                .iter()
                .all(|p| p.truncate().dot(centre) + p.w >= -radius)
    }

    pub fn intersects(&self, bounds: Bounds) -> bool {
        self.intersects_sphere(bounds.centre, bounds.radius)
    }

    /// Conservative axis-aligned box test: returns false only when the entire
    /// box lies strictly outside at least one frustum plane.
    pub fn intersects_aabb(&self, min: Vec3, max: Vec3) -> bool {
        self.planes.iter().all(|p| {
            let px = if p.x >= 0.0 { max.x } else { min.x };
            let py = if p.y >= 0.0 { max.y } else { min.y };
            let pz = if p.z >= 0.0 { max.z } else { min.z };
            p.x * px + p.y * py + p.z * pz + p.w >= 0.0
        })
    }

    /// Classify a sphere without confusing "visible" with "needs fine culling".
    pub fn classify(&self, bounds: Bounds) -> Visibility {
        if bounds.radius < self.min_radius {
            return Visibility::Outside;
        }
        let mut visibility = Visibility::Inside;
        for plane in &self.planes {
            let distance = plane.truncate().dot(bounds.centre) + plane.w;
            if distance < -bounds.radius {
                return Visibility::Outside;
            }
            if distance < bounds.radius {
                visibility = Visibility::Intersecting;
            }
        }
        visibility
    }

    pub(crate) fn planes(self) -> [Vec4; 6] {
        self.planes
    }
}

impl Default for Frustum {
    /// Sees everything, for a renderer that has not drawn a frame yet.
    fn default() -> Self {
        Self {
            min_radius: 0.,
            planes: [Vec4::new(0.0, 0.0, 0.0, f32::MAX); 6],
        }
    }
}

fn normalize_plane(p: Vec4) -> Vec4 {
    let length = p.truncate().length();
    if length > 1e-9 {
        p / length
    } else {
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;

    #[test]
    fn only_subpixel_casters_leave_the_coarse_sun_view() {
        let vp = glam::camera::rh::proj::directx::orthographic(-512., 512., -512., 512., 1., 100.);
        let at = Vec3::new(0., 0., -5.);
        let sun = Frustum::sun(vp, 1024);
        assert!(Frustum::from_view_projection(vp).intersects_sphere(at, 0.2));
        assert!(sun.intersects_sphere(at, 0.25));
        assert!(!sun.intersects_sphere(at, 0.2));
        assert!(Frustum::sun(vp, 2048).intersects_sphere(at, 0.2));
    }

    fn looking_down_negative_z() -> Frustum {
        let camera = Camera::from_parts(
            Vec3::ZERO,
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::Y,
            55.0,
            0.1,
            1_000.0,
        );
        Frustum::from_view_projection(camera.view_projection(16.0 / 9.0))
    }

    #[test]
    fn what_is_ahead_is_kept_and_what_is_behind_is_not() {
        let frustum = looking_down_negative_z();
        assert!(frustum.intersects_sphere(Vec3::new(0.0, 0.0, -100.0), 1.0));
        assert!(!frustum.intersects_sphere(Vec3::new(0.0, 0.0, 100.0), 1.0));
        assert!(!frustum.intersects_sphere(Vec3::new(400.0, 0.0, -100.0), 1.0));
        // Beyond the far plane, and far off to the side but big enough to reach in.
        assert!(!frustum.intersects_sphere(Vec3::new(0.0, 0.0, -5_000.0), 10.0));
        assert!(frustum.intersects_sphere(Vec3::new(400.0, 0.0, -100.0), 350.0));
    }

    #[test]
    fn a_chunk_straddling_the_edge_is_never_dropped() {
        // The failure this guards against looks like terrain blinking out at the
        // side of the screen as the player turns.
        let frustum = looking_down_negative_z();
        let corner = Bounds::around(&[Vec3::new(-100.0, 0.0, -100.0), Vec3::new(0.0, 20.0, 0.0)])
            .expect("bounds");
        assert!(frustum.intersects(corner));
    }

    #[test]
    fn instances_widen_the_bounds_they_are_drawn_with() {
        let local = Bounds::around(&[Vec3::ZERO, Vec3::new(1.0, 1.0, 1.0)]).expect("bounds");
        let near = local.transformed(Mat4::from_translation(Vec3::ZERO));
        let far = local.transformed(Mat4::from_translation(Vec3::new(100.0, 0.0, 0.0)));
        let both = near.union(far);
        assert!(both.radius >= 50.0);
        assert!(both.centre.x > 40.0 && both.centre.x < 60.0);
        // Containment, the property culling actually depends on.
        for probe in [near, far] {
            assert!((probe.centre - both.centre).length() + probe.radius <= both.radius + 1e-3);
        }
    }

    #[test]
    fn spheres_are_classified_outside_intersecting_or_inside() {
        let frustum = looking_down_negative_z();
        assert_eq!(
            frustum.classify(Bounds {
                centre: Vec3::new(0.0, 0.0, 100.0),
                radius: 1.0,
            }),
            Visibility::Outside
        );
        assert_eq!(
            frustum.classify(Bounds {
                centre: Vec3::new(0.0, 0.0, -100.0),
                radius: 1.0,
            }),
            Visibility::Inside
        );
        assert_eq!(
            frustum.classify(Bounds {
                centre: Vec3::new(400.0, 0.0, -100.0),
                radius: 350.0,
            }),
            Visibility::Intersecting
        );
    }

    #[test]
    fn aabb_frustum_culling_keeps_visible_boxes_and_drops_outside_ones() {
        let frustum = looking_down_negative_z();
        assert!(frustum.intersects_aabb(Vec3::new(-5.0, -5.0, -50.0), Vec3::new(5.0, 5.0, -40.0)));
        assert!(!frustum.intersects_aabb(Vec3::new(-5.0, -5.0, 10.0), Vec3::new(5.0, 5.0, 20.0)));
        assert!(!frustum.intersects_aabb(
            Vec3::new(-50.0, 200.0, -100.0),
            Vec3::new(50.0, 210.0, -50.0)
        ));
        // A wide horizontal water sheet passing underneath the view still intersects ahead.
        assert!(frustum.intersects_aabb(
            Vec3::new(-1000.0, -5.0, -1000.0),
            Vec3::new(1000.0, -4.0, 1000.0)
        ));
    }
}
