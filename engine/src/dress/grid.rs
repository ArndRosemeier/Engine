//! Points and triangles sorted into cubes, for the many "what is near here"
//! questions dressing asks.
//!
//! One block of cubes covers everything in the grid, and every cube's items
//! lie side by side in one list, so finding a cube is a little arithmetic and
//! reading it touches one piece of memory. A body is small enough for that
//! (some hundred thousand cubes of 2 cm); dressing makes such a grid of every
//! garment in every pose it checks, so making one has to be cheap too.

use glam::Vec3;

/// The cube a place is in, counted from the origin.
pub(crate) type Cube = (i32, i32, i32);

/// A grid is never made of more cubes than this: its cubes grow instead
/// (a stray point far off must not cost gigabytes).
const MOST_CUBES: i64 = 1 << 22;

/// See the module docs. Items are numbers, in rising order in every cube.
pub(crate) struct CubeGrid {
    cell: f32,
    low: [i32; 3],
    count: [i32; 3],
    /// Per cube, where its items start in `items`; one more at the end.
    starts: Vec<u32>,
    items: Vec<u32>,
}

impl CubeGrid {
    /// A grid of `n` items; `bounds` gives the lowest and highest corner of
    /// each (the same place twice for a point). Cubes are `cell` metres.
    pub(crate) fn new(cell: f32, n: usize, bounds: impl Fn(usize) -> (Vec3, Vec3)) -> Self {
        let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for i in 0..n {
            let (a, b) = bounds(i);
            lo = lo.min(a);
            hi = hi.max(b);
        }
        if n == 0 {
            (lo, hi) = (Vec3::ZERO, Vec3::ZERO);
        }
        let mut cell = cell;
        let (low, count) = loop {
            let (a, b) = (super::key(lo, cell), super::key(hi, cell));
            let count = [(a.0, b.0), (a.1, b.1), (a.2, b.2)].map(|(a, b)| b as i64 - a as i64 + 1);
            let cubes = count
                .iter()
                .fold(1i64, |all, n| all.saturating_mul((*n).max(1)));
            if cubes <= MOST_CUBES {
                break ([a.0, a.1, a.2], count.map(|n| n as i32));
            }
            cell *= 2.0;
        };
        let mut grid = Self {
            cell,
            low,
            count,
            starts: vec![],
            items: vec![],
        };
        let cubes = count.iter().map(|n| *n as usize).product::<usize>();
        // Count each cube's items, turn the counts into places, fill them in.
        let mut starts = vec![0u32; cubes + 1];
        for i in 0..n {
            let (a, b) = bounds(i);
            grid.each_cube(a, b, |at| starts[at + 1] += 1);
        }
        for at in 0..cubes {
            starts[at + 1] += starts[at];
        }
        let mut next = starts.clone();
        let mut items = vec![0u32; starts[cubes] as usize];
        for i in 0..n {
            let (a, b) = bounds(i);
            grid.each_cube(a, b, |at| {
                items[next[at] as usize] = i as u32;
                next[at] += 1;
            });
        }
        grid.starts = starts;
        grid.items = items;
        grid
    }

    /// A grid of points.
    pub(crate) fn of_points(cell: f32, points: &[Vec3]) -> Self {
        Self::new(cell, points.len(), |i| (points[i], points[i]))
    }

    /// Edge of a cube (metres).
    pub(crate) fn cell(&self) -> f32 {
        self.cell
    }

    /// The cube `p` is in (it may lie outside the grid).
    pub(crate) fn cube(&self, p: Vec3) -> Cube {
        super::key(p, self.cell)
    }

    fn each_cube(&self, lo: Vec3, hi: Vec3, mut f: impl FnMut(usize)) {
        let (a, b) = (self.cube(lo), self.cube(hi));
        for x in a.0..=b.0 {
            for y in a.1..=b.1 {
                let row = self.at(x - self.low[0], y - self.low[1], a.2 - self.low[2]);
                for at in row..=row + (b.2 - a.2) as usize {
                    f(at);
                }
            }
        }
    }

    fn at(&self, x: i32, y: i32, z: i32) -> usize {
        (x as usize * self.count[1] as usize + y as usize) * self.count[2] as usize + z as usize
    }

    /// The items in cube `c`, none outside the grid.
    pub(crate) fn items(&self, c: Cube) -> &[u32] {
        let (x, y, z) = (c.0 - self.low[0], c.1 - self.low[1], c.2 - self.low[2]);
        let inside = |v: i32, n: i32| (0..n).contains(&v);
        if !inside(x, self.count[0]) || !inside(y, self.count[1]) || !inside(z, self.count[2]) {
            return &[];
        }
        let at = self.at(x, y, z);
        &self.items[self.starts[at] as usize..self.starts[at + 1] as usize]
    }

    /// The items of the cubes along the line from `o` to `o + d * max`, cube
    /// by cube (an item in several of them comes up again). `f` answers how
    /// far along the line it still wants to look: cubes past that are left
    /// out, and below 0 it is done.
    pub(crate) fn along(&self, o: Vec3, d: Vec3, max: f32, mut f: impl FnMut(&[u32]) -> f32) {
        // A hit on the edge between two cubes counts for both.
        let slack = self.cell * 1e-3;
        let e = o + d * max;
        // The part of the line with `axis` in cube `k` of that axis.
        let part = |axis: usize, k: i32, (from, to): (f32, f32)| {
            if d[axis].abs() < 1e-9 {
                return (from, to);
            }
            let edge = |k: i32, slack: f32| (k as f32 * self.cell + slack - o[axis]) / d[axis];
            let (a, b) = (edge(k, -slack), edge(k + 1, slack));
            (from.max(a.min(b)), to.min(a.max(b)))
        };
        // The cubes of `axis` that part of the line runs through.
        let cubes = |axis: usize, (from, to): (f32, f32)| {
            let (a, b) = (o[axis] + d[axis] * from, o[axis] + d[axis] * to);
            let k = |v: f32| (v / self.cell).floor() as i32;
            k(a.min(b) - slack)..=k(a.max(b) + slack)
        };
        let (a, b) = (self.cube(o.min(e)), self.cube(o.max(e)));
        let mut wanted = max;
        for x in a.0..=b.0 {
            let in_x = part(0, x, (0.0, max));
            if in_x.0 > in_x.1.min(wanted) {
                continue;
            }
            for y in cubes(1, in_x) {
                let in_y = part(1, y, in_x);
                if in_y.0 > in_y.1.min(wanted) {
                    continue;
                }
                for z in cubes(2, in_y) {
                    let items = self.items((x, y, z));
                    if items.is_empty() || part(2, z, in_y).0 > wanted {
                        continue;
                    }
                    wanted = f(items);
                    if wanted < 0.0 {
                        return;
                    }
                }
            }
        }
    }
}

/// The offsets of the cubes exactly `ring` cubes away (the shell of a block
/// of `2 * ring + 1` cubes), in rising order.
pub(crate) fn shell(ring: i32) -> impl Iterator<Item = Cube> {
    (-ring..=ring).flat_map(move |x| {
        (-ring..=ring).flat_map(move |y| {
            let side = x.abs() == ring || y.abs() == ring;
            // Inside, only the two ends of the row belong to the shell.
            let step = if side { 1 } else { (2 * ring).max(1) as usize };
            (-ring..=ring).step_by(step).map(move |z| (x, y, z))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;

    fn place(rng: &mut SplitMix64) -> Vec3 {
        let mut one = || rng.range(-1.0, 1.0);
        Vec3::new(one(), one(), one())
    }

    #[test]
    fn a_shell_is_every_cube_at_that_distance_once() {
        for ring in 0..4i32 {
            let want: Vec<Cube> = (-ring..=ring)
                .flat_map(|x| (-ring..=ring).map(move |y| (x, y)))
                .flat_map(|(x, y)| (-ring..=ring).map(move |z| (x, y, z)))
                .filter(|c| c.0.abs().max(c.1.abs()).max(c.2.abs()) == ring)
                .collect();
            assert_eq!(shell(ring).collect::<Vec<_>>(), want, "ring {ring}");
        }
    }

    /// A line finds every point that lies on it, and every point is in the
    /// cube its place says.
    #[test]
    fn a_line_passes_every_cube_it_touches() {
        let mut rng = SplitMix64::new(7);
        for _ in 0..40 {
            let (o, d) = (place(&mut rng), place(&mut rng).normalize());
            let on: Vec<Vec3> = (0..=20).map(|k| o + d * (k as f32 * 0.05)).collect();
            let grid = CubeGrid::of_points(0.07, &on);
            let mut seen = vec![false; on.len()];
            grid.along(o, d, 1.0, |items| {
                for &i in items {
                    seen[i as usize] = true;
                }
                1.0
            });
            assert!(seen.iter().all(|s| *s), "{o} {d}: {seen:?}");
            for (i, p) in on.iter().enumerate() {
                assert!(grid.items(grid.cube(*p)).contains(&(i as u32)));
            }
        }
    }

    #[test]
    #[ignore = "full"]
    fn a_stray_point_makes_the_cubes_bigger_not_the_grid() {
        let grid = CubeGrid::of_points(0.02, &[Vec3::ZERO, Vec3::splat(5000.0)]);
        assert!(grid.starts.len() as i64 <= MOST_CUBES + 1);
        assert_eq!(grid.items(grid.cube(Vec3::splat(5000.0))), &[1]);
        assert!(CubeGrid::of_points(0.02, &[]).items((0, 0, 0)).is_empty());
    }
}
