//! The six faces of a cube blown up to a ball, each cut into patches: a
//! patch has four children, half as wide.

use glam::{DQuat, DVec3};
use std::f64::consts::FRAC_PI_4;

/// Cells along a patch's side.
pub(crate) const CELLS: usize = 32;
/// Texels along a patch's side, and those kept of its neighbours round it.
pub(crate) const TEXELS: usize = 128;
pub(crate) const BORDER: usize = 4;
/// One map of a patch, with its border.
pub(crate) const MAP: usize = TEXELS + 2 * BORDER;

/// The axes of each face: outwards, along u, along v. `u x v` points out.
pub(crate) const FACES: [[DVec3; 3]; 6] = [
    [DVec3::X, DVec3::NEG_Z, DVec3::Y],
    [DVec3::NEG_X, DVec3::Z, DVec3::Y],
    [DVec3::Y, DVec3::X, DVec3::NEG_Z],
    [DVec3::NEG_Y, DVec3::X, DVec3::Z],
    [DVec3::Z, DVec3::X, DVec3::Y],
    [DVec3::NEG_Z, DVec3::NEG_X, DVec3::Y],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct PatchKey {
    pub face: u8,
    pub level: u8,
    pub x: u32,
    pub y: u32,
}

impl PatchKey {
    pub fn roots() -> [Self; 6] {
        std::array::from_fn(|f| Self {
            face: f as u8,
            level: 0,
            x: 0,
            y: 0,
        })
    }

    pub fn children(self) -> [Self; 4] {
        std::array::from_fn(|i| Self {
            face: self.face,
            level: self.level + 1,
            x: self.x * 2 + (i as u32 & 1),
            y: self.y * 2 + (i as u32 >> 1),
        })
    }

    pub fn parent(self) -> Option<Self> {
        (self.level > 0).then(|| Self {
            face: self.face,
            level: self.level - 1,
            x: self.x / 2,
            y: self.y / 2,
        })
    }

    /// Metres along its side on a ball of `radius`, in the middle of a face.
    pub fn size(self, radius: f64) -> f64 {
        radius * 2.0 * FRAC_PI_4 / f64::from(1u32 << self.level)
    }

    /// The direction from the planet's middle at a share `(u, v)` of the
    /// patch (0 to 1, a little over goes on past its edge).
    pub fn direction(self, u: f64, v: f64) -> DVec3 {
        let [out, along_u, along_v] = FACES[self.face as usize];
        // Evenly spaced angles: the cells of a face are all nearly as large.
        let wide = f64::from(1u32 << self.level);
        let at = |i: u32, s: f64| (((f64::from(i) + s) / wide * 2.0 - 1.0) * FRAC_PI_4).tan();
        (out + along_u * at(self.x, u) + along_v * at(self.y, v)).normalize()
    }

    /// The patch of `level` that holds `direction`.
    #[cfg(test)]
    pub fn holding(direction: DVec3, level: u8) -> Self {
        let face = (0..6)
            .max_by(|&a, &b| {
                let d = |f: usize| FACES[f][0].dot(direction);
                d(a).total_cmp(&d(b))
            })
            .unwrap();
        let [out, u, v] = FACES[face];
        let wide = f64::from(1u32 << level);
        let at = |axis: DVec3| {
            let s = (axis.dot(direction) / out.dot(direction)).atan() / FRAC_PI_4;
            (((s + 1.0) * 0.5 * wide) as u32).min((1 << level) - 1)
        };
        Self {
            face: face as u8,
            level,
            x: at(u),
            y: at(v),
        }
    }
}

/// The ground's own axes at `direction`: along the face's u, and across it.
/// The shader works them out the same way (`globe.wgsl`).
pub(crate) fn ground_axes(face: u8, direction: DVec3) -> [DVec3; 2] {
    let u = FACES[face as usize][1];
    let along = (u - direction * u.dot(direction)).normalize();
    [along, direction.cross(along)]
}

/// The turn that takes the directions `up` and `ahead` (made square to it)
/// to +Y and +Z.
pub(crate) fn upright(up: DVec3, ahead: DVec3) -> DQuat {
    let z = (ahead - up * ahead.dot(up)).normalize();
    DQuat::from_mat3(&glam::DMat3::from_cols(up.cross(z), up, z)).conjugate()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faces_look_outwards_and_patches_meet() {
        for f in FACES {
            assert_eq!(f[1].cross(f[2]), f[0]);
        }
        for key in PatchKey::roots() {
            let [a, b, c, d] = key.children();
            assert!((a.direction(1.0, 0.3) - b.direction(0.0, 0.3)).length() < 1e-15);
            assert!((a.direction(0.2, 1.0) - c.direction(0.2, 0.0)).length() < 1e-15);
            assert_eq!(d.parent(), Some(key));
        }
        let to = DVec3::new(0.3, -0.5, 0.81).normalize();
        let key = PatchKey::holding(to, 18);
        assert!((key.direction(0.5, 0.5) - to).length() < 1.6 / f64::from(1 << 18));
    }
}
