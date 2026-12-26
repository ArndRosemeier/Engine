//! Bodies for what boxes laid by hand leave open.
//!
//! A wall, a floor or a stair wants one long smooth box laid by hand: nobody
//! catches on it. But what is drawn stands out of it here and there (a rib, a
//! beam, a stall's counter), and that part would let one through. [`Gaps`]
//! knows the boxes laid by hand and picks, of the boxes read off the drawn
//! mesh ([`fit`](super::fit::fit)), those that close what is left open.

use super::fit::FittedBox;
use super::Solid;
use crate::fast_map::HashMap;
use crate::place::Place;
use glam::{Mat4, Quat, Vec3};

/// What stands out of a box laid by hand by less than this is covered (m).
const PROUD_M: f32 = 0.15;
/// What lies this deep in the ground nobody meets (m).
const BURIED_M: f32 = 0.3;
/// What ends lower than this over the floor is stepped over (m).
const LOW_M: f32 = 0.3;
/// The boxes laid by hand are looked up by squares of this size (m).
const SQUARE_M: f32 = 4.0;

/// The boxes laid by hand, by where they stand, and the ground they stand on.
pub struct Gaps<'a> {
    boxes: Vec<(Mat4, Vec3)>,
    squares: HashMap<[i32; 2], Vec<u32>>,
    ground: &'a (dyn Fn(Vec3, f32) -> bool + Sync),
}

fn square(x: f32, z: f32) -> [i32; 2] {
    [x, z].map(|v| (v / SQUARE_M).floor() as i32)
}

impl<'a> Gaps<'a> {
    /// `laid`: the middle, turn and half size of each box laid by hand, as
    /// [`World::add_collider_box`](crate::world::World::add_collider_box)
    /// takes them. `ground` says whether a point lies so many metres deep in
    /// rock or earth.
    pub fn new(
        laid: impl IntoIterator<Item = (Place, Vec3)>,
        ground: &'a (dyn Fn(Vec3, f32) -> bool + Sync),
    ) -> Self {
        let mut squares: HashMap<_, Vec<u32>> = HashMap::default();
        let mut boxes = Vec::new();
        for (at, half) in laid {
            let m = at.to_matrix();
            let reach = m.x_axis.abs() * half.x + m.y_axis.abs() * half.y + m.z_axis.abs() * half.z;
            let [a, b] = [-1.0, 1.0].map(|s| {
                let p = at.position + s * (reach.truncate() + PROUD_M);
                square(p.x, p.z)
            });
            for x in a[0]..=b[0] {
                for z in a[1]..=b[1] {
                    let here = squares.entry([x, z]).or_default();
                    here.push(boxes.len() as u32);
                }
            }
            boxes.push((m.inverse(), half));
        }
        Self {
            boxes,
            squares,
            ground,
        }
    }

    /// Whether a box laid by hand reaches to within `spare` metres of `p`
    /// (0.15 m at most).
    pub fn holds(&self, p: Vec3, spare: f32) -> bool {
        let here = self.squares.get(&square(p.x, p.z));
        here.into_iter().flatten().any(|k| {
            let (inside, half) = &self.boxes[*k as usize];
            (inside.transform_point3(p).abs() - *half).max_element() <= spare
        })
    }

    /// Whether one can bump into a part of a box here that nothing stops one
    /// at yet: not covered by a box laid by hand, not deep in the ground and
    /// not so low that one steps over it.
    pub fn lacks(&self, solid: &Solid) -> bool {
        let Solid::Box {
            center,
            half,
            yaw_deg,
        } = *solid
        else {
            return true;
        };
        let ground = self.ground;
        let turn = Quat::from_rotation_y(yaw_deg.to_radians());
        // (Every quarter metre: a wide sheet may lie between two parapets.)
        let steps = |half: f32, every: f32| {
            let n = (half / every).ceil().max(1.) as i32;
            (-n..=n).map(move |k| 0.9 * half * k as f32 / n as f32)
        };
        let top = center.y + half.y;
        let open = |x: f32, z: f32| {
            let p = center + turn * Vec3::new(x, 0., z);
            let step = p.with_y(top - LOW_M);
            let low = ground(step, 0.) || self.holds(step, 0.) && !self.holds(p.with_y(top), 0.);
            !low && steps(half.y, 0.5).any(|y| {
                let p = p + Vec3::Y * y;
                !self.holds(p, PROUD_M) && !ground(p, BURIED_M)
            })
        };
        steps(half.x, 0.25).any(|x| steps(half.z, 0.25).any(|z| open(x, z)))
    }

    /// Of a model's `boxes`, standing upright at `place`, those that close
    /// what the boxes laid by hand leave open.
    pub fn close(&self, boxes: &[FittedBox], place: &Place) -> Vec<Solid> {
        let solids = boxes.iter().map(|b| {
            let (at, half) = b.at(place);
            Solid::cuboid(at.position, half, at.yaw_degrees)
        });
        solids.filter(|s| self.lacks(s)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wall has its box; a buttress before it, a kerb at its foot and its
    /// footing in the ground: only the buttress needs a body of its own.
    #[test]
    fn only_what_stands_open_gets_a_body() {
        let wall = (Place::new(0.0, 1.5, 0.0), Vec3::new(4.0, 1.5, 0.2));
        let ground = |p: Vec3, deep: f32| p.y <= -deep;
        let gaps = Gaps::new([wall], &ground);
        let part = |center: [f32; 3], half: [f32; 3]| FittedBox {
            center: center.into(),
            half: half.into(),
        };
        let parts = [
            part([0.0, 1.5, 0.25], [4.0, 1.5, 0.04]),
            part([1.0, 1.0, 0.6], [0.2, 1.0, 0.4]),
            part([0.0, 0.1, 1.0], [4.0, 0.1, 0.1]),
            part([0.0, -0.6, 1.0], [4.0, 0.2, 0.2]),
        ];
        let made = gaps.close(&parts, &Place::new(0.0, 0.0, 0.0));
        assert_eq!(made, [Solid::cuboid(parts[1].center, parts[1].half, 0.0)]);
    }
}
