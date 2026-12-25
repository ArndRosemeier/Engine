//! Looking round where there is no up: a view that turns about its own axes,
//! so one can loop and roll without end, and settles upright where a floor
//! is found again.

use crate::world::{EntityId, World};
use crate::EngineResult;
use glam::{Mat3, Quat, Vec2, Vec3};

/// A view direction with no fixed up. Turn it by the mouse and the roll
/// keys, fly towards [`FreeLook::direction`], and draw from behind the player
/// with [`FreeLook::follow`].
///
/// ```ignore
/// let (yaw, pitch) = frame.input.look_delta(0.1);
/// look.turn(yaw, pitch, frame.input.yaw_sign() * 60.0 * frame.dt);
/// let state = world.character(player).unwrap();
/// if !state.floating { look.settle(state.up, frame.dt); }
/// look.follow(world, player, 5.0)?;
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FreeLook {
    rotation: Quat,
}

impl Default for FreeLook {
    fn default() -> Self {
        Self::new(0.0, 0.0)
    }
}

/// How quickly a view settles upright (1/s), and how near straight up or
/// down it may look then.
const SETTLE: f32 = 5.0;
const STEEPEST: f32 = 0.98;

impl FreeLook {
    /// Upright in the world, by yaw and pitch in degrees as everywhere
    /// (yaw 0 looks along +z, pitch is positive looking up).
    pub fn new(yaw_deg: f32, pitch_deg: f32) -> Self {
        Self {
            rotation: Quat::from_rotation_y(yaw_deg.to_radians())
                * Quat::from_rotation_x(-pitch_deg.to_radians()),
        }
    }

    /// From an attitude (+z ahead, +y up).
    pub fn from_rotation(rotation: Quat) -> Self {
        Self {
            rotation: rotation.normalize(),
        }
    }

    /// The attitude of the view: what [`crate::physics::FloatMove::facing`]
    /// takes for a body that looks where the player looks.
    pub fn rotation(&self) -> Quat {
        self.rotation
    }
    pub fn forward(&self) -> Vec3 {
        self.rotation * Vec3::Z
    }
    pub fn up(&self) -> Vec3 {
        self.rotation * Vec3::Y
    }
    /// The right edge of the screen.
    pub fn right(&self) -> Vec3 {
        self.rotation * Vec3::NEG_X
    }

    /// Turn about the view's own axes, in degrees: `yaw` and `pitch` as
    /// [`crate::input::Input::look_delta`] gives them, `roll` clockwise.
    pub fn turn(&mut self, yaw: f32, pitch: f32, roll: f32) {
        let by = Quat::from_rotation_y(yaw.to_radians())
            * Quat::from_rotation_x(-pitch.to_radians())
            * Quat::from_rotation_z(roll.to_radians());
        self.rotation = (self.rotation * by).normalize();
    }

    /// Bring the view upright on a floor whose up is `up`, a little each
    /// frame. It keeps looking the same way as far as that can be.
    pub fn settle(&mut self, up: Vec3, dt: f32) {
        let Some(up) = up.try_normalize() else { return };
        let mut ahead = self.forward();
        let steep = ahead.dot(up);
        if steep.abs() > STEEPEST {
            // Looking along the new up: the top or the foot of the view
            // says which way is ahead.
            let flat = -self.up() * steep.signum();
            let flat = (flat - up * flat.dot(up)).normalize_or(up.any_orthonormal_vector());
            ahead = (up * STEEPEST * steep.signum() + flat * (1.0 - STEEPEST * STEEPEST).sqrt())
                .normalize();
        }
        let x = up.cross(ahead).normalize();
        let upright = Quat::from_mat3(&Mat3::from_cols(x, ahead.cross(x), ahead));
        let share = 1.0 - (-SETTLE * dt.max(0.0)).exp();
        self.rotation = self.rotation.slerp(upright, share).normalize();
    }

    /// A direction to fly in from the movement keys: `flat` as
    /// [`crate::input::Input::move_xz`] gives it (right, ahead) and `rise`
    /// towards the top of the view. At most 1 long.
    pub fn direction(&self, flat: Vec2, rise: f32) -> Vec3 {
        (self.right() * flat.x + self.forward() * flat.y + self.up() * rise).clamp_length_max(1.0)
    }

    /// Draw from `distance` behind an entity (a character: its middle),
    /// pulled in where something is in the way. Zero looks out of its eyes.
    pub fn follow(&self, world: &mut World, entity: EntityId, distance: f32) -> EngineResult<()> {
        let m = world.world_transform(entity)?;
        let feet = m.w_axis.truncate();
        let body_up = m.y_axis.truncate().normalize_or(Vec3::Y);
        if distance <= 0.0 {
            let eye = feet + body_up * 1.65;
            world.look_at_up(eye, eye + self.forward(), self.up());
            return Ok(());
        }
        // Over the shoulder's height, so the body does not hide the aim.
        let middle = feet + body_up * 1.0;
        let want = -self.forward() * distance + self.up() * (distance * 0.16);
        let length = want.length();
        let room = world
            .cast_sphere_ignoring(middle, want, 0.3, length, entity)
            .map_or(1.0, |hit| (hit.distance / length).clamp(0.05, 1.0));
        let eye = middle + want * room;
        let aim = middle + self.up() * (distance * 0.1 * room);
        world.look_at_up(eye, aim, self.up());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_view_loops_all_the_way_round_and_settles_on_a_wall() {
        let mut look = FreeLook::new(0.0, 0.0);
        assert!(look.right().distance(crate::Camera::right_xz(0.0)) < 1e-5);
        for _ in 0..36 {
            look.turn(0.0, 10.0, 0.0);
        }
        assert!(look.forward().distance(Vec3::Z) < 1e-3, "{look:?}");
        look.turn(0.0, 90.0, 0.0);
        assert!(look.forward().distance(Vec3::Y) < 1e-3);
        look = FreeLook::new(0.0, 0.0);
        look.turn(-90.0, 0.0, 0.0);
        assert!(look.forward().distance(Vec3::NEG_X) < 1e-3);
        // A floor whose up is +x: the view keeps its way and rolls.
        look = FreeLook::new(0.0, 0.0);
        for _ in 0..240 {
            look.settle(Vec3::X, 1.0 / 60.0);
        }
        assert!(look.up().distance(Vec3::X) < 1e-2);
        assert!(look.forward().distance(Vec3::Z) < 1e-2);
        // Straight down onto a floor stays defined.
        look = FreeLook::new(0.0, -90.0);
        for _ in 0..240 {
            look.settle(Vec3::Y, 1.0 / 60.0);
        }
        assert!(look.rotation().is_finite() && look.up().y > 0.0);
    }
}
