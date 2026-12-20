//! A view into another space drawn in a rectangle of the screen: a window
//! in a dialog that shows a small scene of its own (a training ground, a
//! character on a plinth, a map table) while the world goes on behind it.
//!
//! Part of `impl World`, split from `world.rs` by topic.
//!
//! It is a doorway ([`World::create_portal`], view only) that the engine
//! keeps glued in front of the camera, just past the near plane, cut to the
//! rectangle: everything a doorway's far side draws is drawn in it (meshes,
//! animated bodies, lamps, particles and spell effects of that space), from
//! the camera the game names. The view's angle is the camera's over the
//! rectangle: a rectangle half the screen high sees half the camera's
//! angle, so stand the eye off as far as the scene needs.
//!
//! ```no_run
//! # use engine::prelude::*;
//! # fn f(world: &mut World) -> EngineResult<()> {
//! let dojo = world.space("dojo")?;
//! // ... spawn the dojo's floor, lamps and figures into `dojo` ...
//! world.set_screen_view(Some(ScreenView {
//!     space: dojo,
//!     rect: [0.55, 0.2, 0.4, 0.6], // right of the middle, in shares of the window
//!     eye: Vec3::new(0.0, 2.0, -7.0),
//!     target: Vec3::new(0.0, 1.0, 0.0),
//! }))?;
//! // Each frame: where a point of the dojo shows on the screen (a health bar, a number).
//! let at = world.screen_view_point(Vec3::new(0.0, 2.0, 0.0), 1920.0, 1080.0);
//! # Ok(()) }
//! ```

use super::*;
use crate::portal::PortalSettings;
use glam::{Mat3, Quat};

/// How far in front of the camera the glued opening stands, metres: past
/// [`crate::portal::PORTAL_CLOSE_VIEW_DIST`], so its far side is drawn from
/// the plain camera (no threshold blend), and close enough that nothing of
/// the world comes between.
const GLUE_M: f32 = 0.4;

/// A view into `space` drawn in `rect` of the screen (see the module).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenView {
    /// The space shown (made with [`World::space`]).
    pub space: SpaceId,
    /// Left, top, width and height in shares of the window (0..1, from the
    /// top left).
    pub rect: [f32; 4],
    /// Where the view looks from and at, in that space.
    pub eye: Vec3,
    pub target: Vec3,
}

impl ScreenView {
    fn check(&self) -> EngineResult<()> {
        let [x, y, w, h] = self.rect;
        let finite = self.rect.iter().all(|v| v.is_finite());
        if !finite || w <= 0.0 || h <= 0.0 || x < 0.0 || y < 0.0 || x + w > 1.0001 || y + h > 1.0001
        {
            return Err(EngineError::InvalidValue(format!(
                "screen view rect must lie in the window (shares 0..1), got {:?}",
                self.rect
            )));
        }
        if !self.eye.is_finite()
            || !self.target.is_finite()
            || self.eye.distance(self.target) < 1e-4
        {
            return Err(EngineError::InvalidValue(
                "screen view needs a finite eye and a target apart from it".into(),
            ));
        }
        Ok(())
    }
}

/// The glued doorway behind a [`ScreenView`].
#[derive(Debug)]
pub(crate) struct Glued {
    view: Option<ScreenView>,
    here: EntityId,
    there: EntityId,
    portal: PortalId,
    /// The camera the far side was drawn with last (for [`World::screen_view_point`]).
    camera: Option<Camera>,
    /// The aspect it was glued for.
    aspect: f32,
}

impl World {
    /// Show `view` in its rectangle of the screen, or nothing (`None`). One
    /// screen view at a time; changing it every frame is cheap (a moving
    /// camera, a resized dialog).
    pub fn set_screen_view(&mut self, view: Option<ScreenView>) -> EngineResult<()> {
        if let Some(v) = &view {
            v.check()?;
            self.require_space(v.space)?;
        }
        if self.screen_view.is_none() {
            let Some(v) = view else {
                return Ok(());
            };
            let here = self.place_in(
                self.live_space,
                Mesh::opening(1.0, 1.0)?,
                Place::new(0.0, -1e5, 0.0),
            )?;
            let there = self.place_in(
                v.space,
                Mesh::opening(1.0, 1.0)?,
                Place::new(0.0, -1e5, 0.0),
            )?;
            self.set_casts_shadow(here, false)?;
            self.set_casts_shadow(there, false)?;
            let portal = self.create_portal(here, there, PortalSettings::VIEW_ONLY)?;
            self.set_portal_enabled(portal, false)?;
            self.screen_view = Some(Glued {
                view: None,
                here,
                there,
                portal,
                camera: None,
                aspect: 0.0,
            });
        }
        let glued = self.screen_view.as_mut().expect("made above");
        let (portal, there, was) = (glued.portal, glued.there, glued.view);
        glued.view = view;
        match view {
            None => {
                glued.camera = None;
                self.set_portal_enabled(portal, false)?;
            }
            Some(v) if was.map(|w| w.space) != Some(v.space) => self.set_space(there, v.space)?,
            Some(_) => {}
        }
        Ok(())
    }

    /// The screen view shown, if any.
    pub fn screen_view(&self) -> Option<ScreenView> {
        self.screen_view.as_ref().and_then(|g| g.view)
    }

    /// The camera the screen view's space is drawn with (the camera's lens
    /// turned to look from `eye` at `target` through the rectangle), once a
    /// frame has been glued.
    pub fn screen_view_camera(&self) -> Option<Camera> {
        self.screen_view.as_ref().and_then(|g| g.camera.clone())
    }

    /// Where the point `at` of the screen view's space shows on a `width` x
    /// `height` window, in the same units (pixels from the top left); `None`
    /// when there is no screen view or the point is behind its eye. The
    /// point may fall outside the rectangle: the game clips.
    pub fn screen_view_point(&self, at: impl Into<Vec3>, width: f32, height: f32) -> Option<Vec2> {
        let cam = self.screen_view_camera()?;
        let (w, h) = (width.max(1.0), height.max(1.0));
        let clip = cam.view_projection(w / h) * at.into().extend(1.0);
        if clip.w <= 1e-4 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        Some(Vec2::new((ndc.x + 1.0) * 0.5 * w, (1.0 - ndc.y) * 0.5 * h))
    }

    /// The screen view as this frame draws it, once glued.
    pub(crate) fn screen_view_frame(&self) -> Option<crate::view::ScreenViewFrame> {
        let g = self.screen_view.as_ref()?;
        g.camera.as_ref()?;
        Some(crate::view::ScreenViewFrame {
            space: g.view?.space,
            rect: g.view?.rect,
            opening: g.here,
        })
    }

    /// The doorway that carries the screen view, so the far views and the
    /// streaming leave it alone.
    pub(crate) fn screen_view_portal(&self) -> Option<PortalId> {
        self.screen_view.as_ref().map(|g| g.portal)
    }

    /// Glue the screen view's doorway to this frame's camera, for a window of
    /// `aspect` (width over height). Called once a frame, after the game and
    /// before the renderer takes the frame's view.
    pub(crate) fn glue_screen_view(&mut self, aspect: f32) -> EngineResult<()> {
        let Some(g) = self.screen_view.as_ref() else {
            return Ok(());
        };
        let Some(view) = g.view else {
            return Ok(());
        };
        let (here, there, portal) = (g.here, g.there, g.portal);
        let Some(glue) = glue(&self.camera, aspect, &view) else {
            self.set_portal_enabled(portal, false)?;
            return Ok(());
        };
        if self
            .entities
            .get(&here)
            .is_some_and(|e| e.space != self.live_space)
        {
            self.set_space(here, self.live_space)?;
        }
        self.set_matrix(here, glue.here)?;
        self.set_matrix(there, glue.there)?;
        self.set_portal_enabled(portal, true)?;
        let g = self.screen_view.as_mut().expect("checked above");
        g.camera = Some(glue.camera);
        g.aspect = aspect;
        Ok(())
    }
}

/// Where the glued openings go and the camera their far side is seen with.
#[derive(Clone, Debug)]
struct Glue {
    here: Mat4,
    there: Mat4,
    camera: Camera,
}

/// The rotation turning `from` onto `to` (both unit vectors), the shortest way.
fn turn(from: Vec3, to: Vec3) -> Quat {
    Quat::from_rotation_arc(from.normalize(), to.normalize())
}

/// The openings for `view` seen by `cam` on a window of `aspect`; `None`
/// when the camera or the window cannot carry one.
fn glue(cam: &Camera, aspect: f32, view: &ScreenView) -> Option<Glue> {
    if !(aspect.is_finite() && aspect > 0.0) {
        return None;
    }
    let look = cam.target() - cam.eye();
    if look.length_squared() <= 0.0 {
        return None;
    }
    // The camera's own frame: columns right, up, back (it looks down -Z).
    let back = -look.normalize();
    let right = cam.up().cross(back);
    if right.length_squared() <= 1e-8 {
        return None;
    }
    let right = right.normalize();
    let up = back.cross(right);
    let cam_rot = Quat::from_mat3(&Mat3::from_cols(right, up, back));
    let ty = (cam.fov_y_degrees().to_radians() * 0.5).tan();
    let tx = ty * aspect;
    let [x, y, w, h] = view.rect;
    let cx = (x + w * 0.5) * 2.0 - 1.0;
    let cy = 1.0 - (y + h * 0.5) * 2.0;
    // Towards the rectangle's middle, in the camera's frame (z = -1).
    let middle = Vec3::new(cx * tx, cy * ty, -1.0);
    let nudge = crate::portal::PORTAL_STENCIL_NUDGE_M;
    let d = GLUE_M.max(cam.near() + nudge + 0.05);
    // The doorway's stencil is drawn `nudge` nearer than the opening (along
    // its +Z, towards the camera): the opening is cut to the rectangle as
    // seen at that depth, so the stencil covers the rectangle exactly.
    let s = d - nudge;
    let size = Vec3::new(w * 2.0 * s * tx, h * 2.0 * s * ty, 1.0);
    let centre = Vec3::new(middle.x * s, middle.y * s, -d);
    // The opening faces the camera (+Z towards it), square to the screen.
    let here = Mat4::from_scale_rotation_translation(size, cam_rot, cam.eye() + cam_rot * centre);
    // The camera of the far side: its look through the rectangle's middle
    // runs from `eye` at `target`, its up as near the world's as that lets.
    let ahead = view.target - view.eye;
    let forward = ahead.normalize();
    let side = forward.cross(pick_up(ahead)).normalize();
    let aim_rot = Quat::from_mat3(&Mat3::from_cols(side, side.cross(forward), -forward));
    let far_rot = aim_rot * turn(middle, -Vec3::Z);
    // From the camera's frame to the far camera's: the portal's matrix.
    let carry = Mat4::from_rotation_translation(far_rot, view.eye)
        * Mat4::from_rotation_translation(cam_rot, cam.eye()).inverse();
    // `portal_matrix(here, there) = there * Ry(pi) * here^-1` must be `carry`.
    let there = carry * here * Mat4::from_rotation_y(std::f32::consts::PI);
    let camera = Camera::from_parts(
        carry.transform_point3(cam.eye()),
        carry.transform_point3(cam.target()),
        carry.transform_vector3(cam.up()),
        cam.fov_y_degrees(),
        cam.near(),
        cam.far(),
    );
    Some(Glue {
        here,
        there,
        camera,
    })
}

/// An up for a look along `ahead`: the world's, or +Z for a look straight down or up.
fn pick_up(ahead: Vec3) -> Vec3 {
    if ahead.normalize_or_zero().y.abs() > 0.999 {
        Vec3::Z
    } else {
        Vec3::Y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(rect: [f32; 4]) -> ScreenView {
        ScreenView {
            space: SpaceId::DEFAULT,
            rect,
            eye: Vec3::new(10.0, 2.0, -7.0),
            target: Vec3::new(10.0, 1.0, 0.0),
        }
    }

    #[test]
    fn the_far_camera_looks_through_the_middle_of_the_rectangle_at_the_target() {
        let cam = Camera::look_at(Vec3::new(3.0, 5.0, 2.0), Vec3::new(-4.0, 1.0, 9.0));
        let aspect = 16.0 / 9.0;
        let v = view([0.55, 0.15, 0.4, 0.6]);
        let g = glue(&cam, aspect, &v).unwrap();
        // The portal's own matrix carries the camera to the far camera.
        let m = crate::portal::portal_matrix(g.here, g.there);
        assert!(m.transform_point3(cam.eye()).distance(v.eye) < 1e-3);
        assert!(g.camera.eye().distance(v.eye) < 1e-3);
        // The target lands in the middle of the rectangle.
        let clip = g.camera.view_projection(aspect) * v.target.extend(1.0);
        let ndc = clip.truncate() / clip.w;
        let (sx, sy) = ((ndc.x + 1.0) * 0.5, (1.0 - ndc.y) * 0.5);
        assert!(
            (sx - 0.75).abs() < 1e-3 && (sy - 0.45).abs() < 1e-3,
            "{sx} {sy}"
        );
        // The opening covers exactly the rectangle and faces the camera.
        let vp = cam.view_projection(aspect);
        // The stencil is drawn nudged towards the camera: that is what must fit.
        let nudge = crate::portal::PORTAL_STENCIL_NUDGE_M;
        let corner = |x: f32, y: f32| {
            let c = vp * g.here.transform_point3(Vec3::new(x, y, nudge)).extend(1.0);
            let n = c.truncate() / c.w;
            ((n.x + 1.0) * 0.5, (1.0 - n.y) * 0.5)
        };
        let (l, t) = corner(-0.5, 0.5);
        let (r, b) = corner(0.5, -0.5);
        assert!(
            (l - 0.55).abs() < 1e-3 && (t - 0.15).abs() < 1e-3,
            "{l} {t}"
        );
        assert!(
            (r - 0.95).abs() < 1e-3 && (b - 0.75).abs() < 1e-3,
            "{r} {b}"
        );
        let plane = crate::portal::PortalPlane::from_transform(g.here, 0.5, 0.5);
        assert!(plane.signed_distance(cam.eye()) > 0.3);
    }
}
