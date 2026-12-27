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
use std::sync::{Mutex, PoisonError};

/// What stands out of a box laid by hand by less than this is covered (m).
const PROUD_M: f32 = 0.15;
/// What lies this deep in the ground nobody meets (m).
const BURIED_M: f32 = 0.3;
/// What ends lower than this over the floor is stepped over (m).
const LOW_M: f32 = 0.3;
/// The boxes laid by hand are looked up by squares of this size (m).
const SQUARE_M: f32 = 4.0;

/// Heights of the land are asked for once in squares of this size (m).
const LATTICE_M: f32 = 0.5;

/// Some of the heights asked for, by their square.
type Shelf = Mutex<HashMap<[i32; 2], f32>>;

/// What the boxes stand on.
enum Ground<'a> {
    /// Rock with rooms in it: whether a point lies so many metres deep.
    Rock(&'a (dyn Fn(Vec3, f32) -> bool + Sync)),
    /// Open land, and the heights asked for so far. (A game's land may take
    /// microseconds for one, and a town asks a million times.)
    Land(
        &'a (dyn Fn(f32, f32) -> f32 + Sync),
        Box<[Shelf; 32]>,
        &'a (dyn Fn(Vec3) -> bool + Sync),
    ),
}

/// (A height kept is right whoever panicked meanwhile.)
fn keep<T>(shelf: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    shelf.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Ground<'_> {
    fn covers(&self, p: Vec3, deep: f32) -> bool {
        match self {
            Self::Rock(covers) => covers(p, deep),
            Self::Land(height, kept, open) => {
                let at = [p.x, p.z].map(|v| (v / LATTICE_M).round() as i32);
                let shelf = &kept[(at[0] ^ at[1].rotate_left(3)).rem_euclid(32) as usize];
                let known = keep(shelf).get(&at).copied();
                let y = known.unwrap_or_else(|| {
                    let y = height(at[0] as f32 * LATTICE_M, at[1] as f32 * LATTICE_M);
                    keep(shelf).insert(at, y);
                    y
                });
                p.y <= y - deep && !open(p)
            }
        }
    }
}

/// The boxes laid by hand, by where they stand, and the ground they stand on.
pub struct Gaps<'a> {
    boxes: Vec<(Mat4, Vec3)>,
    squares: HashMap<[i32; 2], Vec<u32>>,
    ground: Ground<'a>,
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
        Self::over(laid, Ground::Rock(ground))
    }

    /// The same on open land of this `height` (x, z), which is asked for once
    /// in every half metre.
    pub fn on_land(
        laid: impl IntoIterator<Item = (Place, Vec3)>,
        height: &'a (dyn Fn(f32, f32) -> f32 + Sync),
    ) -> Self {
        Self::over(laid, Ground::Land(height, Default::default(), &|_| false))
    }

    /// Says where that land is hollow: `open` is asked for points under its
    /// height (a cellar, a shaft). For [`Self::on_land`] alone.
    pub fn but_open(mut self, open: &'a (dyn Fn(Vec3) -> bool + Sync)) -> Self {
        let Ground::Land(_, _, hollow) = &mut self.ground else {
            panic!("the ground given to Gaps::new knows its own rooms");
        };
        *hollow = open;
        self
    }

    fn over(laid: impl IntoIterator<Item = (Place, Vec3)>, ground: Ground<'a>) -> Self {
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
        let ground = |p, deep| self.ground.covers(p, deep);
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
        let gaps = Gaps::on_land([wall], &|_, _| 0.0);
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
        // The footing stands free in a cellar there.
        let gaps = gaps.but_open(&|p| p.y < -0.3);
        assert_eq!(gaps.close(&parts, &Place::new(0.0, 0.0, 0.0)).len(), 2);
    }
}
