//! Where a city stands in the world: what moves in it is planned in the
//! city's own metres and shown where the city is.
use crate::place::Place;
use glam::{Quat, Vec2, Vec3};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Stand {
    at: Vec3,
    turn: Quat,
}

impl Default for Stand {
    fn default() -> Self {
        Self {
            at: Vec3::ZERO,
            turn: Quat::IDENTITY,
        }
    }
}

impl From<Place> for Stand {
    /// A city keeps its size: only the place and the turn count.
    fn from(p: Place) -> Self {
        let (_, turn, at) = p.to_matrix().to_scale_rotation_translation();
        Self { at, turn }
    }
}

impl Stand {
    /// A place of the world in the city's own metres.
    pub(super) fn back(&self, p: Vec3) -> Vec3 {
        self.turn.inverse() * (p - self.at)
    }
    /// The same seen on the city's plan.
    pub(super) fn on_plan(&self, p: Vec3) -> Vec2 {
        let p = self.back(p);
        Vec2::new(p.x, p.z)
    }
    /// A place of the city in the world.
    pub(super) fn out(&self, p: Vec3) -> Vec3 {
        self.at + self.turn * p
    }
    /// Something that stands in the city looking along `yaw_deg`.
    pub(super) fn place(&self, p: Vec3, yaw_deg: f32) -> Place {
        let p = self.out(p);
        let place = Place::new(p.x, p.y, p.z);
        if self.turn == Quat::IDENTITY {
            place.with_yaw_deg(yaw_deg)
        } else {
            place.with_rotation(self.turn * Quat::from_rotation_y(yaw_deg.to_radians()))
        }
    }
}
