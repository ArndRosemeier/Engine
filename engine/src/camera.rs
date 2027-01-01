use glam::{Mat4, Vec3};

/// How far a first-person view may tilt before the look direction would fold
/// onto the up axis.
pub const MAX_PITCH_DEGREES: f32 = 89.0;

/// Simple perspective camera. Y-up, angles in degrees where helpers use degrees.
#[derive(Clone, Debug)]
pub struct Camera {
    eye: Vec3,
    target: Vec3,
    up: Vec3,
    fov_y_degrees: f32,
    near: f32,
    far: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            eye: Vec3::new(8.0, 6.0, 10.0),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_degrees: 55.0,
            near: 0.1,
            far: 500.0,
        }
    }
}

impl Camera {
    /// The same after what it stands on went `way`.
    pub(crate) fn carried(&self, way: glam::Mat4) -> Self {
        Self {
            eye: way.transform_point3(self.eye),
            target: way.transform_point3(self.target),
            up: way.transform_vector3(self.up).normalize(),
            ..self.clone()
        }
    }

    pub(crate) fn from_parts(
        eye: Vec3,
        target: Vec3,
        up: Vec3,
        fov_y_degrees: f32,
        near: f32,
        far: f32,
    ) -> Self {
        if !eye.is_finite() || !target.is_finite() || !up.is_finite() || up.length_squared() <= 0.0
        {
            panic!("camera parts must contain finite positions and a non-zero up vector");
        }
        if !(fov_y_degrees.is_finite() && fov_y_degrees > 0.0 && fov_y_degrees < 180.0) {
            panic!("camera field of view must be finite and in (0, 180), got {fov_y_degrees}");
        }
        if !(near.is_finite() && near > 0.0 && far.is_finite() && far > near) {
            panic!("camera clipping planes must be finite with 0 < near < far, got {near}, {far}");
        }
        Self {
            eye,
            target,
            up: up.normalize(),
            fov_y_degrees,
            near,
            far,
        }
    }

    pub fn eye(&self) -> Vec3 {
        self.eye
    }
    pub fn target(&self) -> Vec3 {
        self.target
    }
    pub fn up(&self) -> Vec3 {
        self.up
    }
    pub fn fov_y_degrees(&self) -> f32 {
        self.fov_y_degrees
    }
    pub fn near(&self) -> f32 {
        self.near
    }
    pub fn far(&self) -> f32 {
        self.far
    }

    pub(crate) fn with_lens(mut self, fov_y_degrees: f32, near: f32, far: f32) -> Self {
        let checked = Self::from_parts(self.eye, self.target, self.up, fov_y_degrees, near, far);
        self.fov_y_degrees = checked.fov_y_degrees;
        self.near = checked.near;
        self.far = checked.far;
        self
    }

    /// The same camera with another up direction (the default is +y), for
    /// worlds where down changes: a character standing on a wall sees the
    /// wall as its floor. Zero or non-finite `up` keeps the current one.
    pub fn with_up(mut self, up: impl Into<Vec3>) -> Self {
        let up = up.into();
        if up.is_finite() && up.length_squared() > 1e-12 {
            self.up = up.normalize();
        }
        self
    }

    pub fn look_at(eye: impl Into<Vec3>, target: impl Into<Vec3>) -> Self {
        Self {
            eye: eye.into(),
            target: target.into(),
            ..Self::default()
        }
    }

    /// Orbit around `target` at `distance`, with yaw/pitch in degrees.
    pub fn orbit(
        target: impl Into<Vec3>,
        distance: f32,
        yaw_degrees: f32,
        pitch_degrees: f32,
    ) -> Self {
        let target = target.into();
        // seam-ok: an orbit's angle, from +X towards +Z, not a heading.
        let yaw = yaw_degrees.to_radians();
        let pitch = pitch_degrees.to_radians();
        let eye = target
            + Vec3::new(
                distance * yaw.cos() * pitch.cos(),
                distance * pitch.sin(),
                distance * yaw.sin() * pitch.cos(),
            );
        Self {
            eye,
            target,
            ..Self::default()
        }
    }

    /// Third-person camera behind a walker.
    ///
    /// `yaw_degrees` is the walker's facing (0 = +Z). Camera sits behind and above.
    pub fn follow(target: impl Into<Vec3>, yaw_degrees: f32, distance: f32, height: f32) -> Self {
        let target = target.into();
        let forward = Self::facing_xz(yaw_degrees);
        let eye = target - forward * distance + Vec3::Y * height;
        let look = target + Vec3::Y * 1.4;
        Self {
            eye,
            target: look,
            far: 800.0,
            ..Self::default()
        }
    }

    /// First-person camera: the eye *is* the viewpoint, no offset.
    ///
    /// `yaw_degrees` is the facing (0 = +Z), `pitch_degrees` is positive
    /// looking up. Pitch is clamped short of straight up/down so the view
    /// direction never becomes parallel to `up`.
    pub fn first_person(eye: impl Into<Vec3>, yaw_degrees: f32, pitch_degrees: f32) -> Self {
        let eye = eye.into();
        Self {
            eye,
            target: eye + Self::direction(yaw_degrees, pitch_degrees),
            far: 800.0,
            ..Self::default()
        }
    }

    /// Unit look direction for a yaw/pitch pair in degrees.
    pub fn direction(yaw_degrees: f32, pitch_degrees: f32) -> Vec3 {
        let [x, z] = crate::flat::toward(yaw_degrees);
        let pitch = pitch_degrees
            .clamp(-MAX_PITCH_DEGREES, MAX_PITCH_DEGREES)
            .to_radians();
        let flat = pitch.cos();
        Vec3::new(x * flat, pitch.sin(), z * flat)
    }

    /// Unit facing vector on XZ for a yaw in degrees (0 = +Z).
    pub fn facing_xz(yaw_degrees: f32) -> Vec3 {
        let [x, z] = crate::flat::toward(yaw_degrees);
        Vec3::new(x, 0.0, z)
    }

    /// Screen-right strafe vector on XZ for a yaw in degrees.
    ///
    /// Matches glam/`look_at_rh` (forward × up): when facing +Z, that is −X, so
    /// pressing D moves toward the right edge of a third-person follow view.
    pub fn right_xz(yaw_degrees: f32) -> Vec3 {
        let forward = Self::facing_xz(yaw_degrees);
        Vec3::new(-forward.z, 0.0, forward.x)
    }

    pub fn view_matrix(&self) -> Mat4 {
        glam::camera::rh::view::look_at_mat4(self.eye, self.target, self.up)
    }

    /// Perspective projection with **reversed depth**: near maps to 1, far to 0.
    ///
    /// Swapping the planes is what makes a horizon-scale `far` usable. A
    /// conventional mapping spends almost all of a float's precision in the
    /// first few metres, so at `far = 40 km` distant hills z-fight into mush;
    /// reversed depth pairs the float's dense range near zero with the far
    /// distance and holds up over the whole view. The pipelines compare with
    /// [`wgpu::CompareFunction::Greater`] and the pass clears depth to 0 to
    /// match — all three have to agree or nothing draws.
    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        glam::camera::rh::proj::directx::perspective(
            self.fov_y_degrees.to_radians(),
            aspect,
            self.far,
            self.near,
        )
    }

    /// The four edges of the view as planes through the eye, pointing in.
    pub(crate) fn sides(&self, aspect: f32) -> [Vec3; 4] {
        let ahead = (self.target - self.eye).normalize_or(Vec3::NEG_Z);
        let right = ahead
            .cross(self.up)
            .normalize_or(ahead.any_orthonormal_vector());
        let up = right.cross(ahead);
        let (s, c) = (self.fov_y_degrees.to_radians() * 0.5).sin_cos();
        let wide = ((s / c) * aspect.max(0.01)).atan();
        let (ws, wc) = wide.sin_cos();
        [
            ahead * ws + right * wc,
            ahead * ws - right * wc,
            ahead * s + up * c,
            ahead * s - up * c,
        ]
    }

    pub fn view_projection(&self, aspect: f32) -> Mat4 {
        self.projection_matrix(aspect) * self.view_matrix()
    }

    /// The ray from the eye through pixel `(x, y)` of a `width` x `height`
    /// view (pixels from the top left): `(origin, unit direction)`.
    pub fn ray_through(&self, x: f32, y: f32, width: f32, height: f32) -> (Vec3, Vec3) {
        let (w, h) = (width.max(1.0), height.max(1.0));
        let ndc_x = (x / w) * 2.0 - 1.0;
        let ndc_y = 1.0 - (y / h) * 2.0;
        let inv = self.view_projection(w / h).inverse();
        // Reversed depth: 1 is the near plane; 0.5 is well inside the view.
        let near = inv.project_point3(Vec3::new(ndc_x, ndc_y, 1.0));
        let mid = inv.project_point3(Vec3::new(ndc_x, ndc_y, 0.5));
        let dir = (mid - near)
            .try_normalize()
            .unwrap_or_else(|| (self.target - self.eye).normalize_or(Vec3::Z));
        (self.eye, dir)
    }
}

#[cfg(test)]
mod ray_tests {
    use super::*;

    #[test]
    fn centre_ray_is_forward_and_corners_lean_out() {
        let cam = Camera::look_at((0.0, 2.0, 0.0), (0.0, 2.0, 10.0));
        let (o, d) = cam.ray_through(960.0, 540.0, 1920.0, 1080.0);
        assert!((o - Vec3::new(0.0, 2.0, 0.0)).length() < 1e-5);
        assert!(d.dot(Vec3::Z) > 0.9999, "{d}");
        // Top-right of the screen: up, and to the right (-X when facing +Z).
        let (_, d) = cam.ray_through(1919.0, 0.0, 1920.0, 1080.0);
        assert!(d.y > 0.1 && d.x < -0.1, "{d}");
    }
}
