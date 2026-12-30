//! Ground that goes up the walls and over the ceiling. A [`WalkSurface`] in
//! the world ([`crate::World::add_walk_surface`]) says which way is up at a
//! place, and every character on it stands, runs, jumps and falls by that,
//! with nothing to switch when somebody comes, leaves or is put down there.
//!
//! What a game reckons with a heading (a camera, a body to draw, a friend's
//! figure, a door on a wall) goes by the up as well: [`standing`],
//! [`carried`] and [`Upright`].

use crate::flat::yaw_of;
use crate::mesh::{Mesh, PreparedMesh};
use crate::{EngineError, EngineResult, Place};
use glam::{Mat3, Quat, Vec3};
use rapier3d::parry::query::point::PointQueryWithLocation;
use rapier3d::parry::shape::TriMesh;
use std::f32::consts::FRAC_PI_4;

/// Which way is up at a place, and how high over the ground it is (m).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Underfoot {
    pub up: Vec3,
    pub high: f32,
}

/// Names a surface the world holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WalkSurfaceId(pub(crate) u32);

/// Feet put on the ground stand this far over it (m).
const OVER_M: f32 = 0.05;

/// Ground with an up of its own at every place. [`RoundedRoom`] and
/// [`WalkMesh`] are two; a game writes its own for anything it can reckon.
///
/// The up must change gradually over the ground (round every corner off by a
/// metre or more): a character turns at up to 180 degrees a second. The ground
/// itself is a body like any other, drawn or not.
pub trait WalkSurface: Send + Sync + 'static {
    /// The up at `p` and how high it is over the ground there. `None` where
    /// the surface does not reach: the world's own up counts.
    fn underfoot(&self, p: Vec3) -> Option<Underfoot>;

    /// Free ground for somebody at `feet` who hangs in the air and cannot get
    /// away. `None` puts them where they last walked.
    fn way_on(&self, feet: Vec3) -> Option<Vec3> {
        let _ = feet;
        None
    }

    fn up_at(&self, p: Vec3) -> Option<Vec3> {
        self.underfoot(p).map(|u| u.up)
    }

    /// `p` put onto the ground where it is, a hair over it.
    fn on_the_ground(&self, p: Vec3) -> Option<Vec3> {
        self.underfoot(p).map(|u| p + u.up * (OVER_M - u.high))
    }

    /// So many metres on from `feet` along the heading there, over the
    /// curves: the place on the ground, its up, and the heading that leads
    /// on. `None` where the way leads out.
    fn along(&self, feet: Vec3, yaw_deg: f32, metres: f32) -> Option<(Vec3, Vec3, f32)> {
        const STEPS: usize = 32;
        // From a little over the ground: on a curve a step ends under it.
        const LIFT: f32 = 0.2;
        let here = self.underfoot(feet)?;
        let (mut up, mut yaw) = (here.up, yaw_deg);
        let mut at = feet - up * here.high;
        let step = metres / STEPS as f32;
        let mut left = metres.abs();
        // On a curve a step gets a little farther, or less far, than it is long.
        for _ in 0..STEPS * 4 {
            if left < metres.abs() * 1e-3 {
                break;
            }
            let stride = step.clamp(-left, left);
            let on = at + standing(up, yaw) * Vec3::Z * stride + up * LIFT;
            let next = self.underfoot(on)?;
            let to = on - next.up * next.high;
            left -= to.distance(at);
            at = to;
            yaw += carried(up, next.up);
            up = next.up;
        }
        Some((at, up, yaw.rem_euclid(360.0)))
    }

    /// Where a thing goes that stands on the ground at `p` with this heading.
    fn stand(&self, p: Vec3, yaw_deg: f32) -> Option<Place> {
        let u = self.underfoot(p)?;
        let at = p - u.up * u.high;
        Some(Place::new(at.x, at.y, at.z).with_rotation(standing(u.up, yaw_deg)))
    }
}

// ----------------------------------------------------------------- headings

/// No frame can follow every up without a place where it breaks. This one
/// breaks where the up points into a corner away from every axis, which no
/// floor, wall or ceiling does.
const BREAKS: Vec3 = Vec3::new(-1.0, -1.0, 1.0);
/// How fast a view may tip over (degrees a second), as a character does.
const TIPS: f32 = 180.0;

/// Turns a heading or a level velocity (`y` 0) onto the ground whose up this
/// is. On level ground it changes nothing.
pub fn walking_frame(up: Vec3) -> Quat {
    let calm = -BREAKS.normalize();
    Quat::from_rotation_arc(calm, up) * Quat::from_rotation_arc(Vec3::Y, calm)
}

/// How a body stands along `up` with this heading (+z ahead, +y to the head).
pub fn standing(up: Vec3, yaw_deg: f32) -> Quat {
    walking_frame(up) * Quat::from_rotation_y(yaw_deg.to_radians())
}

/// The heading of whoever stands along `up` and looks along `ahead`.
pub fn heading_of(up: Vec3, ahead: Vec3) -> f32 {
    yaw_of(walking_frame(up).inverse() * ahead)
}

/// How many degrees a heading changes when the up goes from one to the other
/// and whoever has it turns no more than that: straight on stays straight on.
pub fn carried(from: Vec3, to: Vec3) -> f32 {
    if from == to {
        return 0.0;
    }
    heading_of(
        to,
        Quat::from_rotation_arc(from, to) * (walking_frame(from) * Vec3::Z),
    )
}

/// The up somebody is seen with, frame by frame: the ground's own, never
/// tipping faster than a body does.
///
/// ```ignore
/// let feet = world.world_transform(player)?.w_axis.truncate();
/// yaw += upright.follow(world.walk_up_at(feet), frame.dt);
/// let stands = standing(upright.up(), yaw);
/// world.walk(player, stands * Vec3::Z * 5.0)?;
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Upright(Vec3);

impl Default for Upright {
    fn default() -> Self {
        Self(Vec3::Y)
    }
}

impl Upright {
    pub fn up(self) -> Vec3 {
        self.0
    }

    /// Put down here at once: headings are read against this ground already.
    pub fn put(&mut self, up: Vec3) {
        self.0 = up;
    }

    /// Follows the ground. What to add to every heading that is read against
    /// it. Off every surface (`None`) it is upright at once and headings stay:
    /// one walks out on level ground, or was put somewhere else.
    #[must_use]
    pub fn follow(&mut self, ground: Option<Vec3>, dt: f32) -> f32 {
        let before = self.0;
        let Some(up) = ground else {
            self.0 = Vec3::Y;
            return 0.0;
        };
        self.0 = crate::physics::turn_towards(before, up, TIPS.to_radians() * dt);
        carried(before, self.0)
    }
}

// ------------------------------------------------------------- a round room

/// One of a room's six floors: its up, and two ways along it, as somebody
/// standing there with `ahead` before them has it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoomSide {
    pub up: Vec3,
    pub right: Vec3,
    pub ahead: Vec3,
}

impl RoomSide {
    const fn new(up: Vec3, ahead: Vec3) -> Self {
        let right = Vec3::new(
            ahead.y * up.z - ahead.z * up.y,
            ahead.z * up.x - ahead.x * up.z,
            ahead.x * up.y - ahead.y * up.x,
        );
        Self { up, right, ahead }
    }
    pub const FLOOR: Self = Self::new(Vec3::Y, Vec3::NEG_Z);
    pub const CEILING: Self = Self::new(Vec3::NEG_Y, Vec3::NEG_Z);
    /// The walls are named by where they stand: this one at -z.
    pub const NORTH: Self = Self::new(Vec3::Z, Vec3::Y);
    pub const SOUTH: Self = Self::new(Vec3::NEG_Z, Vec3::Y);
    pub const WEST: Self = Self::new(Vec3::X, Vec3::Y);
    pub const EAST: Self = Self::new(Vec3::NEG_X, Vec3::Y);
    pub const ALL: [Self; 6] = [
        Self::FLOOR,
        Self::CEILING,
        Self::NORTH,
        Self::SOUTH,
        Self::WEST,
        Self::EAST,
    ];
}

/// The inside of a box with every edge and corner rounded off: a room one
/// lives in on all six sides. It stands along the world's axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundedRoom {
    pub middle: Vec3,
    /// From the middle to the floors (m).
    pub half: Vec3,
    /// The radius of every corner (m): 2 or more turn a runner gently.
    pub round: f32,
}

impl RoundedRoom {
    /// `size` from wall to wall, each at least twice `round`.
    pub fn new(middle: impl Into<Vec3>, size: impl Into<Vec3>, round: f32) -> EngineResult<Self> {
        let (middle, half) = (middle.into(), size.into() * 0.5);
        if !(middle.is_finite() && half.is_finite() && round > 0.0 && half.min_element() >= round) {
            return Err(EngineError::InvalidValue(format!(
                "a rounded room needs sides of at least twice its corners' radius, got {half} and {round}"
            )));
        }
        Ok(Self {
            middle,
            half,
            round,
        })
    }

    /// The box the corners are drawn round.
    fn level(&self) -> Vec3 {
        self.half - Vec3::splat(self.round)
    }

    /// Half of a floor's width and length, measured along the ground to the
    /// middle of its curves.
    pub fn reach(&self, side: RoomSide) -> (f32, f32) {
        let more = self.round * FRAC_PI_4;
        let level = self.level();
        (
            level.dot(side.right.abs()) + more,
            level.dot(side.ahead.abs()) + more,
        )
    }

    /// The ground `right` and `ahead` of a floor's middle, measured along it
    /// over the curves, and the up there.
    pub fn at(&self, side: RoomSide, right: f32, ahead: f32) -> (Vec3, Vec3) {
        let level = self.level();
        let bent = |v: f32, along: Vec3| {
            let most = level.dot(along.abs());
            let flat = v.clamp(-most, most);
            (flat, ((v - flat) / self.round).tan())
        };
        let ((u, a), (v, b)) = (bent(right, side.right), bent(ahead, side.ahead));
        let out = (side.right * a + side.ahead * b - side.up).normalize();
        let deep = level.dot(side.up.abs());
        let core = side.right * u + side.ahead * v - side.up * deep;
        (self.middle + core + out * self.round, -out)
    }

    /// Where a thing stands there: its front (+z) turned `yaw_deg` from
    /// `ahead` toward the left.
    pub fn place(&self, side: RoomSide, right: f32, ahead: f32, yaw_deg: f32) -> Place {
        let (at, up) = self.at(side, right, ahead);
        let level = Quat::from_mat3(&Mat3::from_cols(-side.right, side.up, side.ahead));
        let turn = Quat::from_rotation_arc(side.up, up)
            * level
            * Quat::from_rotation_y(yaw_deg.to_radians());
        Place::new(at.x, at.y, at.z).with_rotation(turn)
    }

    /// The ground of all six floors as one skin that looks inward, about its
    /// middle. `open` leaves out what it is true for (a doorway), asked at the
    /// middle of each piece, up to `piece_m` wide.
    pub fn ground(&self, piece_m: f32, open: impl Fn(Vec3) -> bool) -> EngineResult<Mesh> {
        if !(piece_m.is_finite() && piece_m > 0.0) {
            return Err(EngineError::InvalidValue(format!(
                "pieces of a room's ground must be > 0 m, got {piece_m}"
            )));
        }
        const FACETS: usize = 12;
        let level = self.level();
        let lines = |along: Vec3| -> Vec<f32> {
            let most = level.dot(along.abs());
            let curve = (0..=FACETS).map(|i| i as f32 / FACETS as f32 * self.round * FRAC_PI_4);
            let mut v: Vec<f32> = curve.clone().skip(1).map(|c| -most - c).collect();
            v.reverse();
            let n = (2.0 * most / piece_m).ceil() as usize;
            v.extend((0..n).map(|i| -most + 2.0 * most * i as f32 / n as f32));
            v.extend(curve.map(|c| most + c));
            v
        };
        let mut mesh = Mesh::new();
        for side in RoomSide::ALL {
            let (across, along) = (lines(side.right), lines(side.ahead));
            let mut last: Vec<crate::mesh::PointId> = Vec::new();
            for (j, &v) in along.iter().enumerate() {
                let mut row = Vec::with_capacity(across.len());
                for &u in &across {
                    let (p, up) = self.at(side, u, v);
                    let id = mesh.add_point(p - self.middle)?;
                    mesh.set_point_normal(id, up)?;
                    row.push(id);
                }
                for i in (1..across.len()).filter(|_| j > 0) {
                    let mid = self.at(
                        side,
                        (across[i - 1] + across[i]) * 0.5,
                        (along[j - 1] + v) * 0.5,
                    );
                    if !open(mid.0) {
                        mesh.add_quad(last[i - 1], last[i], row[i], row[i - 1])?;
                    }
                }
                last = row;
            }
        }
        Ok(mesh)
    }
}

impl WalkSurface for RoundedRoom {
    fn underfoot(&self, p: Vec3) -> Option<Underfoot> {
        let p = p - self.middle;
        let level = self.level();
        let out = p - p.clamp(-level, level);
        if let Some(dir) = out.try_normalize() {
            let deep = out.length();
            return (deep < self.round + 0.5).then_some(Underfoot {
                up: -dir,
                high: self.round - deep,
            });
        }
        // In the middle, over all furniture: the nearest floor.
        (RoomSide::ALL.into_iter())
            .map(|s| Underfoot {
                up: s.up,
                high: self.half.dot(s.up.abs()) + p.dot(s.up),
            })
            .min_by(|a, b| a.high.total_cmp(&b.high))
    }
}

// ------------------------------------------------------ any shape as a mesh

/// Ground of any shape, taken from the mesh one walks on: a bridge that
/// twists, the inside of a pipe, a knot. The up is the mesh's own normal,
/// smooth where its normals are, so give every point one
/// ([`Mesh::set_point_normal`], [`Mesh::smooth_normals`]).
pub struct WalkMesh {
    ground: TriMesh,
    normals: Vec<Vec3>,
    reach: f32,
}

impl WalkMesh {
    /// It counts up to `reach` metres over the mesh, on its front side. Sorting
    /// the triangles takes a while for a big mesh: make it on a worker. Points
    /// are the world's: `place` is where the mesh stands.
    pub fn new(mesh: &PreparedMesh, place: &Place, reach: f32) -> EngineResult<Self> {
        if !(reach.is_finite() && reach > 0.0) {
            return Err(EngineError::InvalidValue(format!(
                "a walk mesh needs a reach > 0 m, got {reach}"
            )));
        }
        let m = place.to_matrix();
        let turn = Mat3::from_mat4(m).inverse().transpose();
        let points = (mesh.built.positions.iter()).map(|p| m.transform_point3(*p));
        let ground = TriMesh::new(points.collect(), mesh.built.triangle_indices())
            .map_err(|e| EngineError::InvalidValue(format!("a walk mesh: {e}")))?;
        let normals = (mesh.built.normals.iter())
            .map(|n| (turn * *n).normalize_or(Vec3::Y))
            .collect();
        Ok(Self {
            ground,
            normals,
            reach,
        })
    }
}

impl WalkSurface for WalkMesh {
    fn underfoot(&self, p: Vec3) -> Option<Underfoot> {
        let (near, (tri, on)) = self
            .ground
            .project_local_point_and_get_location_with_max_dist(p, false, self.reach)?;
        let [a, b, c] = self.ground.indices()[tri as usize].map(|i| self.normals[i as usize]);
        let share = on.barycentric_coordinates()?;
        let up = (a * share[0] + b * share[1] + c * share[2]).try_normalize()?;
        let high = (p - near.point).dot(up);
        // From behind it is nobody's ground; a foot sinks in a little.
        (high > -0.5).then_some(Underfoot { up, high })
    }
}

#[cfg(test)]
#[path = "walk_surface_tests.rs"]
mod tests;
