//! View frustum test, for skipping draws the camera cannot see.
//!
//! With a horizon-scale view distance a scene is hundreds of chunk meshes, and
//! most of them are behind the player. Submitting them all is CPU work that
//! buys nothing.

use crate::flat;
use crate::land_curve::LandCurve;
use crate::place::largest_scale;
use crate::stream::far_relief::Relief;
use glam::{Mat4, Vec3, Vec4};

/// World-space sphere enclosing everything a mesh draws, instances included,
/// and the box round the same.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub centre: Vec3,
    pub radius: f32,
    /// What a light's view asks (see [`Frustum::lamp`] and [`Frustum::sun`]):
    /// the ball round a wide, flat thing, such as a street, holds much air
    /// above it.
    pub space: Aabb,
}

impl Bounds {
    /// Of something known by its ball alone.
    pub fn ball(centre: Vec3, radius: f32) -> Self {
        let space = Aabb {
            min: centre - radius,
            max: centre + radius,
        };
        Self {
            centre,
            radius,
            space,
        }
    }

    /// The ball round a box.
    pub fn of_box(space: Aabb) -> Self {
        let centre = 0.5 * (space.min + space.max);
        Self {
            centre,
            radius: (space.max - centre).length(),
            space,
        }
    }

    /// A sphere around `points`, or `None` when there are none.
    pub fn around(points: &[Vec3]) -> Option<Self> {
        Aabb::around(points).map(Self::of_box)
    }

    /// This sphere moved and scaled by `transform`.
    pub fn transformed(self, transform: Mat4) -> Self {
        Self {
            centre: transform.transform_point3(self.centre),
            radius: self.radius * largest_scale(&transform),
            space: self.space.transformed(transform),
        }
    }

    /// The smallest sphere containing both.
    pub fn union(self, other: Self) -> Self {
        let between = other.centre - self.centre;
        let distance = between.length();
        let space = self.space.union(other.space);
        if distance + other.radius <= self.radius {
            return Self { space, ..self };
        }
        if distance + self.radius <= other.radius {
            return Self { space, ..other };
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
            space,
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

    pub fn meets(self, other: Self) -> bool {
        !self.misses(other)
    }

    fn misses(self, other: Self) -> bool {
        self.min.cmpgt(other.max).any() || other.min.cmpgt(self.max).any()
    }
}

/// How far something may sway out of its box, in metres.
pub(super) const SWAY_ROOM_M: f32 = 1.0;

/// The six clip planes of a view-projection, pointing inward.
#[derive(Clone, Copy, Debug)]
pub struct Frustum {
    pub min_radius: f32,
    planes: [Vec4; 6],
    /// The box round a light's view; none of any other. A caster's box has to
    /// reach into the view, not only its ball.
    reach: Option<Aabb>,
    lamp: bool,
    /// The camera of a view whose land curves: what is asked about lies on
    /// the flat land and is bent before it is tested.
    curve: Option<(LandCurve, Vec3)>,
    /// Where the eye is, and the least a thing's radius may be of its
    /// distance ([`Frustum::without_specks`]).
    specks: Option<(Vec3, f32)>,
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
            reach: None,
            lamp: false,
            curve: None,
            specks: None,
        }
    }

    /// The view of a lamp, a few metres long. Planes alone let a ball in that
    /// is far wider than the view itself: the ground and the buildings under
    /// a ship would then cast into every cabin. So here the box round a
    /// caster has to meet the box round the view too.
    pub fn lamp(vp: Mat4) -> Self {
        Self {
            lamp: true,
            ..Self::light(vp)
        }
    }

    /// A light's view, which asks for a caster's box.
    fn light(vp: Mat4) -> Self {
        let back = vp.inverse();
        let corners = [-1.0, 1.0].map(|x| {
            [-1.0, 1.0].map(|y| [0.0, 1.0].map(|z| back.project_point3(Vec3::new(x, y, z))))
        });
        let corners = corners.as_flattened().as_flattened();
        Self {
            reach: Aabb::around(corners).filter(|b| b.min.is_finite() && b.max.is_finite()),
            ..Self::from_view_projection(vp)
        }
    }

    pub fn is_lamp(&self) -> bool {
        self.lamp
    }

    /// The box a caster has to meet: all of space but for a light.
    pub(crate) fn reach(&self) -> Aabb {
        self.reach.unwrap_or(Aabb {
            min: Vec3::splat(f32::MIN),
            max: Vec3::splat(f32::MAX),
        })
    }

    fn reaches(&self, bounds: &Bounds) -> bool {
        self.reach.is_none_or(|r| self.holds_box(r, bounds.space))
    }

    /// Whether a box reaches in, where it stands or bent with the land: as
    /// [`Self::intersects_sphere`] asks of a ball. `outside` in the shadow
    /// scene's shader is the same.
    fn holds_box(&self, reach: Aabb, space: Aabb) -> bool {
        let (centre, half) = (0.5 * (space.min + space.max), 0.5 * (space.max - space.min));
        let holds = |centre: Vec3, room: f32| {
            let wide = half + room;
            let around = Aabb {
                min: centre - wide,
                max: centre + wide,
            };
            // Put so that a box without end, whose sums are no numbers, stays in.
            let past = (self.planes.iter()).any(|p| {
                let n = p.truncate();
                n.dot(centre) + p.w < -(n.abs().dot(half) + room)
            });
            !past && !reach.misses(around)
        };
        holds(centre, SWAY_ROOM_M)
            || self.curve.is_some_and(|(curve, eye)| {
                let r = half.length();
                let (bent, wide) = curve.bend_ball(eye, centre, r);
                // The bend also turns it, by the way along the curve.
                let turned = r * flat::dist(eye, centre) / curve.radius_m.abs();
                holds(bent, SWAY_ROOM_M + wide - r + turned)
            })
    }

    /// Orthographic shadow views only. A diameter below half a texel
    /// on both axes makes an unreliable subpixel caster. Perspective lamp
    /// views and the camera deliberately keep the ordinary frustum.
    ///
    /// The near cascades are long and thin. A caster's box has to reach into
    /// them: the ball round a city quarter does from far below, and each then
    /// drew a million triangles that shade nothing.
    pub fn sun(vp: Mat4, resolution: u32) -> Self {
        let mut f = Self::light(vp);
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

    /// The same view with nothing left out for being small.
    pub fn whole(mut self) -> Self {
        self.min_radius = 0.0;
        self
    }

    /// The same view of land that curves round an eye at `eye`.
    pub fn over(mut self, curve: Option<LandCurve>, eye: Vec3) -> Self {
        self.curve = curve.map(|c| (c, eye));
        self
    }

    /// The same view without what is smaller than a speck in it: whose radius
    /// is under `share` of its distance from the eye at `eye`.
    pub fn without_specks(mut self, eye: Vec3, share: f32) -> Self {
        self.specks = Some((eye, share));
        self
    }

    fn is_speck(&self, centre: Vec3, radius: f32) -> bool {
        self.specks
            .is_some_and(|(eye, share)| radius < share * centre.distance(eye))
    }

    fn holds(&self, centre: Vec3, radius: f32) -> bool {
        self.planes
            .iter()
            .all(|p| p.truncate().dot(centre) + p.w >= -radius)
    }

    /// Nothing outside is drawn; something merely close to the edge still is.
    /// Where the land curves this holds for the ball on the land and for the
    /// ball where it stands: the caller need not know which kind it has.
    pub fn intersects_sphere(&self, centre: Vec3, radius: f32) -> bool {
        radius >= self.min_radius
            && !self.is_speck(centre, radius)
            && (self.holds(centre, radius)
                || self.curve.is_some_and(|(curve, eye)| {
                    let (c, r) = curve.bend_ball(eye, centre, radius);
                    self.holds(c, r)
                }))
    }

    pub fn intersects(&self, bounds: Bounds) -> bool {
        self.reaches(&bounds) && self.intersects_sphere(bounds.centre, bounds.radius)
    }

    /// [`Self::intersects`], and a lamp's view asks `fine` too, which knows
    /// more of what `bounds` holds: whether any of it is in a box.
    pub fn intersects_fine(&self, bounds: Bounds, fine: impl FnOnce(Aabb) -> bool) -> bool {
        self.intersects(bounds) && (!self.lamp || fine(self.reach()))
    }

    /// The same for a piece of land.
    pub fn intersects_land(&self, bounds: Bounds, relief: Option<&Relief>) -> bool {
        self.intersects_fine(bounds, |lamp| {
            relief.is_none_or(|r| r.meets(lamp.min, lamp.max))
        })
    }

    /// Conservative axis-aligned box test: returns false only when the entire
    /// box lies strictly outside at least one frustum plane.
    pub fn intersects_aabb(&self, min: Vec3, max: Vec3) -> bool {
        if self.curve.is_some() {
            return self.intersects_sphere(0.5 * (min + max), 0.5 * (max - min).length());
        }
        self.planes.iter().all(|p| {
            let px = if p.x >= 0.0 { max.x } else { min.x };
            let py = if p.y >= 0.0 { max.y } else { min.y };
            let pz = if p.z >= 0.0 { max.z } else { min.z };
            p.x * px + p.y * py + p.z * pz + p.w >= 0.0
        })
    }

    /// Whether a box close to the eye may be in view. Unlike a ball it does
    /// not reach round an eye that stands before a wide, flat thing. So near
    /// no curve of the land counts.
    pub fn shows_box_near(mut self, space: Aabb) -> bool {
        self.curve = None;
        self.intersects_aabb(space.min, space.max)
    }

    /// Classify a sphere without confusing "visible" with "needs fine culling".
    pub fn classify(&self, bounds: Bounds) -> Visibility {
        if bounds.radius < self.min_radius || !self.reaches(&bounds) {
            return Visibility::Outside;
        }
        if self.curve.is_some() || self.specks.is_some() {
            // Each copy is tested on its own then.
            return if self.intersects(bounds) {
                Visibility::Intersecting
            } else {
                Visibility::Outside
            };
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

    /// The planes for what grows and lies round the eye, a few hundred
    /// metres of it: moved out by as much as curved land leaves the flat one
    /// there.
    pub(crate) fn near_planes(self) -> [Vec4; 6] {
        const REACH_M: f32 = 400.0;
        let out = self
            .curve
            .map_or(0.0, |(c, _)| REACH_M * REACH_M * 0.5 / c.radius_m.abs());
        self.planes.map(|p| p + Vec4::W * out.min(REACH_M))
    }

    /// The curve and the eye for a shader ([`LandCurve::raw`]).
    pub(crate) fn curve_raw(self) -> [[f32; 4]; 2] {
        let (speck_eye, share) = self.specks.unwrap_or_default();
        let (curve, eye) = match self.curve {
            Some((c, eye)) => (Some(c), eye),
            None => (None, speck_eye),
        };
        [LandCurve::raw(curve), eye.extend(share).to_array()]
    }
}

impl Default for Frustum {
    /// Sees everything, for a renderer that has not drawn a frame yet.
    fn default() -> Self {
        Self {
            min_radius: 0.,
            planes: [Vec4::new(0.0, 0.0, 0.0, f32::MAX); 6],
            reach: None,
            lamp: false,
            curve: None,
            specks: None,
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
    fn a_street_far_below_casts_into_no_lamp_of_a_ship() {
        let lamp = Mat4::from_translation(Vec3::new(0.0, 400.0, 0.0));
        let view = glam::camera::rh::view::look_to_mat4(Vec3::Y * 400.0, Vec3::X, Vec3::Y);
        let proj = glam::camera::rh::proj::directx::perspective(1.6, 1.0, 0.05, 12.0);
        let side = Frustum::lamp(proj * view);
        let town = Bounds::of_box(Aabb {
            min: Vec3::new(-500.0, 0.0, -500.0),
            max: Vec3::new(500.0, 300.0, 500.0),
        });
        // Its ball holds the whole ship.
        assert!(Frustum::from_view_projection(proj * view).intersects(town));
        assert!(!side.intersects(town));
        assert_eq!(side.classify(town), Visibility::Outside);
        let wall = Bounds::of_box(Aabb {
            min: Vec3::new(3.0, -2.0, -4.0),
            max: Vec3::new(3.2, 2.0, 4.0),
        });
        assert!(side.intersects(wall.transformed(lamp)));
        assert!(!side.intersects(wall.transformed(lamp * Mat4::from_rotation_y(3.1))));
    }

    #[test]
    fn a_quarter_far_below_casts_into_no_near_cascade() {
        let eye = Vec3::new(900.0, 450.0, -300.0);
        let light = Vec3::new(0.5, 0.6, 0.3).normalize();
        let vp = crate::render::shadow::cascade_view_proj(eye, light, 40.0, 2048, 300.0);
        let quarter = Bounds::of_box(Aabb {
            min: eye + Vec3::new(-250.0, -450.0, -250.0),
            max: eye + Vec3::new(250.0, -300.0, 250.0),
        });
        // A mast up the light, as thin as it is.
        let foot = eye + light * 200.0;
        let mast = Bounds::of_box(Aabb {
            min: foot - Vec3::new(1.0, 60.0, 1.0),
            max: foot + Vec3::new(1.0, 30.0, 1.0),
        });
        for curve in [
            None,
            Some(LandCurve::planet(6.0e6)),
            Some(LandCurve::ring(3.0e3)),
        ] {
            let sun = Frustum::sun(vp, 2048).over(curve, eye);
            assert!(sun.intersects_sphere(quarter.centre, quarter.radius));
            assert!(!sun.intersects(quarter), "{curve:?}");
            assert_eq!(sun.classify(quarter), Visibility::Outside);
            assert!(sun.intersects(mast), "{curve:?}");
        }
        // Something without an end is never left out.
        let all = Bounds::of_box(Aabb {
            min: Vec3::splat(f32::MIN),
            max: Vec3::splat(f32::MAX),
        });
        assert!(Frustum::sun(vp, 2048).reaches(&all));
    }

    #[test]
    fn a_wide_screen_behind_the_eye_is_not_in_view() {
        // A screen 6 m wide, 2 m before the eye: its ball holds the eye.
        let screen = Bounds::of_box(Aabb {
            min: Vec3::new(-3.0, 1.0, 2.0),
            max: Vec3::new(3.0, 2.0, 2.2),
        });
        let eye = Vec3::Y * 1.6;
        let view = |z: f32| {
            let camera = Camera::look_at(eye, eye + Vec3::Z * z).with_lens(60.0, 0.1, 1.0e4);
            Frustum::from_view_projection(camera.view_projection(1.8))
                .over(Some(LandCurve::planet(6.0e6)), eye)
        };
        assert!(view(1.0).shows_box_near(screen.space));
        assert!(view(-1.0).intersects(screen) && !view(-1.0).shows_box_near(screen.space));
    }

    #[test]
    fn a_ring_overhead_is_in_view_and_a_flat_far_plain_is_not() {
        let eye = Vec3::new(40.0, 2.0, 0.0);
        let up = Camera::look_at(eye, eye + Vec3::new(0.1, 1.0, 0.0)).with_lens(60.0, 0.1, 1.0e4);
        let flat = Frustum::from_view_projection(up.view_projection(1.6));
        let ring = flat.over(Some(LandCurve::ring(2_000.0)), eye);
        // A quarter and nearly half of the way round.
        for x in [3_100.0, 6_000.0] {
            let at = Vec3::new(x, 0.0, 0.0);
            assert!(!flat.intersects_sphere(at, 40.0));
            assert_eq!(ring.intersects_sphere(at, 40.0), x > 4_000.0);
        }
        // What stands outside the curve is still found where it stands.
        assert!(ring.intersects_sphere(eye + Vec3::Y * 1_900.0, 40.0));
    }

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

    #[test]
    fn a_small_picture_leaves_out_what_is_a_speck_in_it() {
        let all = looking_down_negative_z();
        let some = all.without_specks(Vec3::ZERO, 0.01);
        let at = Vec3::new(0.0, 0.0, -500.0);
        assert!(all.intersects_sphere(at, 4.0) && !some.intersects_sphere(at, 4.0));
        assert!(some.intersects_sphere(at, 6.0) && some.intersects_sphere(at * 0.5, 4.0));
        // A batch in full view is still sorted copy by copy.
        let batch = Bounds::ball(at, 20.0);
        assert_eq!(all.classify(batch), Visibility::Inside);
        assert_eq!(some.classify(batch), Visibility::Intersecting);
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
            frustum.classify(Bounds::ball(Vec3::new(0.0, 0.0, 100.0), 1.0)),
            Visibility::Outside
        );
        assert_eq!(
            frustum.classify(Bounds::ball(Vec3::new(0.0, 0.0, -100.0), 1.0)),
            Visibility::Inside
        );
        assert_eq!(
            frustum.classify(Bounds::ball(Vec3::new(400.0, 0.0, -100.0), 350.0)),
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
