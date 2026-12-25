//! Faces seen from behind: a wall, a roof or a prop that is not there when
//! one looks at it from the wrong side.
//!
//! Solid things are drawn from the front only, so an open mesh (a wall with
//! no back, a box without its bottom, a roof over a room one can enter)
//! shows the land through itself. The finder stands where people stand,
//! looks all round and lists what each line of sight meets first from
//! behind.
//!
//! - In a running scene: [`World::find_seen_from_behind`](crate::World::find_seen_from_behind),
//!   from eyes you give or those of [`World::eyes_round`](crate::World::eyes_round).
//! - In a test without a window: [`find`] over [`crate::zfight::triangles`].
//!
//! ```
//! use engine::prelude::*;
//! use engine::behind::{find, Options};
//! use engine::zfight::triangles;
//! let mut wall = Mesh::new();
//! let p = [(-2., 0.), (2., 0.), (2., 3.), (-2., 3.)]
//!     .map(|(x, y)| wall.add_point((x, y, 0.)).unwrap());
//! wall.add_quad(p[0], p[1], p[2], p[3]).unwrap(); // faces +Z only
//! let tris = triangles(&wall.build(), engine::glam::Mat4::IDENTITY, 0);
//! let from = |z| find(&tris, &[engine::glam::DVec3::new(0., 1.6, z)], &Options::default(), |_| false);
//! assert!(from(4.).is_empty());
//! assert!(!from(-4.).is_empty());
//! ```

use crate::buried::Solids;
use crate::fast_map::HashMap;
use crate::platform::time::Duration;
use crate::zfight::Tri;
use glam::{DVec3, Vec3};
use rayon::prelude::*;

/// How closely to look.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// Lines of sight from each eye, spread evenly over all directions.
    pub rays: usize,
    /// How far an eye looks (m).
    pub reach: f32,
    /// Holes that show less than this much from every eye are left out:
    /// the share of all directions, so 0.001 is about 6 by 6 degrees.
    pub least: f32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            rays: 4096,
            reach: 40.0,
            least: 0.001,
        }
    }
}

/// Backs of one mesh and colour within a few metres, seen from the eyes.
#[derive(Clone, Copy, Debug)]
pub struct Behind {
    /// In the middle of what the best eye sees of them.
    pub at: DVec3,
    /// The eye that sees most of them.
    pub eye: DVec3,
    /// How much of its view they fill (share of all directions).
    pub share: f32,
    /// How many of the eyes see them.
    pub eyes: usize,
    /// The colour of the face at `at` (sRGB) and which mesh it is of.
    pub color: [u8; 3],
    pub source: u32,
}

/// What [`World::find_seen_from_behind`](crate::World::find_seen_from_behind) saw.
#[derive(Clone, Debug, Default)]
pub struct BehindReport {
    /// Largest in view first.
    pub found: Vec<Behind>,
    pub triangles: usize,
    pub eyes: usize,
    pub sources: Vec<String>,
    pub notes: Vec<String>,
    pub elapsed: Duration,
}

impl BehindReport {
    /// The name of a mesh in the report.
    pub fn source_name(&self, source: u32) -> &str {
        self.sources
            .get(source as usize)
            .map_or("?", String::as_str)
    }
}

/// `n` directions spread evenly all round.
fn all_round(n: usize) -> Vec<Vec3> {
    let golden = std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
    (0..n)
        .map(|k| {
            let y = 1.0 - (2.0 * k as f32 + 1.0) / n as f32;
            let (s, c) = (golden * k as f32).sin_cos();
            let r = (1.0 - y * y).sqrt();
            Vec3::new(r * c, y, r * s)
        })
        .collect()
}

/// What the `eyes` see from behind. `solid` says where land is: a line of
/// sight ends there.
pub fn find(
    tris: &[Tri],
    eyes: &[DVec3],
    opt: &Options,
    solid: impl Fn(Vec3) -> bool + Sync,
) -> Vec<Behind> {
    let scene = Solids::new(tris);
    let ways = all_round(opt.rays);
    // One thing: faces of a colour in one mesh, a few metres across.
    let one = |tri: &Tri, at: DVec3| {
        let cell = (at / 4.0).floor().as_ivec3();
        (tri.source, tri.color, cell)
    };
    let seen: Vec<_> = (eyes.par_iter())
        .map(|&eye| {
            let mut backs: HashMap<_, (usize, DVec3)> = HashMap::default();
            for &way in &ways {
                let Some(met) = scene.first(eye, way, opt.reach).filter(|m| m.back) else {
                    continue;
                };
                let at = eye + (way * met.distance).as_dvec3();
                // Land on the way hides it: half a metre steps find any
                // that is thick enough to matter.
                let steps = (met.distance / 0.5).ceil().max(1.0);
                let hidden = (1..=steps as usize).any(|k| {
                    solid((eye + (way * met.distance * k as f32 / steps).as_dvec3()).as_vec3())
                });
                if hidden {
                    continue;
                }
                let sum = backs.entry(one(&tris[met.tri], at)).or_default();
                sum.0 += 1;
                sum.1 += at;
            }
            (eye, backs)
        })
        .collect();
    let mut all: HashMap<_, Behind> = HashMap::default();
    for (eye, backs) in seen {
        for ((source, color, cell), (n, sum)) in backs {
            let share = n as f32 / opt.rays as f32;
            let b = all.entry((source, color, cell)).or_insert(Behind {
                at: sum / n as f64,
                eye,
                share: 0.0,
                eyes: 0,
                color,
                source,
            });
            b.eyes += 1;
            if share > b.share {
                (b.at, b.eye, b.share) = (sum / n as f64, eye, share);
            }
        }
    }
    let mut found: Vec<Behind> = (all.into_values())
        .filter(|b| b.share >= opt.least)
        .collect();
    found.sort_by(|a, b| {
        (b.share.total_cmp(&a.share)).then(a.at.to_array().partial_cmp(&b.at.to_array()).unwrap())
    });
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::rgb;
    use crate::mesh::{Mesh, Shape};
    use crate::zfight::triangles;
    use glam::Mat4;

    fn of(meshes: &[Mesh]) -> Vec<Tri> {
        (meshes.iter().zip(0..))
            .flat_map(|(m, k)| triangles(&m.build(), Mat4::IDENTITY, k))
            .collect()
    }

    fn sheet(z: f32, front: bool) -> Mesh {
        let mut m = Mesh::new();
        let p = [(-2., 0.), (2., 0.), (2., 3.), (-2., 3.)]
            .map(|(x, y)| m.add_point((x, y, z)).unwrap());
        if front {
            m.add_quad(p[0], p[1], p[2], p[3]).unwrap();
        } else {
            m.add_quad(p[3], p[2], p[1], p[0]).unwrap();
        }
        m.paint_all(rgb(90, 90, 90));
        m
    }

    #[test]
    fn a_back_counts_only_where_an_eye_meets_it_first() {
        let opt = Options {
            rays: 512,
            ..Options::default()
        };
        let eye = [DVec3::new(0.1, 1.5, -3.0)];
        let look = |meshes: &[Mesh]| find(&of(meshes), &eye, &opt, |_| false);
        // From behind: seen. With a back of its own in the same place: not.
        assert!(!look(&[sheet(0.0, true)]).is_empty());
        assert!(look(&[sheet(0.0, true), sheet(0.0, false)]).is_empty());
        // Behind a closed box, or behind land: not.
        let screen = Shape::box_at((0., 1.5, -1.0), (8., 8., 0.2), rgb(200, 0, 0)).unwrap();
        assert!(look(&[sheet(0.0, true), screen]).is_empty());
        let land = |p: Vec3| p.z > -1.5;
        assert!(find(&of(&[sheet(0.0, true)]), &eye, &opt, land).is_empty());
        // A closed box is never seen from behind, wherever one stands.
        let closed = Shape::box_at((0., 1., 0.), (2., 2., 2.), rgb(0, 90, 0)).unwrap();
        assert!(look(&[closed]).is_empty());
    }
}
