//! The coarse cage loose cloth is simulated by: an even net over the cloth.
//!
//! Even, because a limb comes through where the net is wide. Simplifying the
//! cloth by its shape crowds the points round the waistband and the hem and
//! leaves long triangles over the flat of the thighs.

use crate::fast_map::{HashMap, HashSet};
use glam::Vec3;
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};

/// Points this much (metres) apart are close enough.
const TOO_NEAR: f32 = 0.01;
/// How much a metre between the joints that move two points counts as distance
/// between them: the net is closer where the cloth bends.
const BEND: f32 = 0.1;
/// Where the joints that move two neighbours are this many times as far apart
/// as they are, the cloth folds between them: both belong to the net.
const HARD: f32 = 24.0;

/// The seeds of an even cage over a piece of cloth: at most `most`
/// of its points, all about as far from each other. The held ring and the free
/// edges get theirs first, so that the cage reaches as far as the cloth does.
pub(super) fn even_seeds(
    at: &[Vec3],
    bone: &[Vec3],
    tris: &[[u32; 3]],
    free: &[f32],
    most: usize,
) -> Vec<u32> {
    let area: f32 = tris
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|v| at[v as usize]);
            (b - a).cross(c - a).length() * 0.5
        })
        .sum();
    let mut uses: HashMap<(u32, u32), u32> = HashMap::default();
    for &[a, b, c] in tris {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            *uses.entry((u.min(v), u.max(v))).or_insert(0) += 1;
        }
    }
    let mut edge = vec![false; at.len()];
    let mut fold = vec![false; at.len()];
    for (&(a, b), &n) in &uses {
        let (a, b) = (a as usize, b as usize);
        if bone[a].distance(bone[b]) > HARD * at[a].distance(at[b]) {
            fold[a] = true;
            fold[b] = true;
        }
        if n == 1 {
            edge[a] = true;
            edge[b] = true;
        }
    }
    let all = 0..at.len() as u32;
    let groups: [Vec<u32>; 4] = [
        all.clone().filter(|&v| free[v as usize] <= 0.0).collect(),
        all.clone()
            .filter(|&v| free[v as usize] > 0.0 && edge[v as usize])
            .collect(),
        all.clone().filter(|&v| fold[v as usize]).collect(),
        all.collect(),
    ];
    let apart = (area / most as f32).sqrt();
    let mut far = vec![f32::MAX; at.len()];
    let mut seeds: Vec<u32> = vec![];
    for (g, apart) in groups.iter().zip([apart, apart, TOO_NEAR, TOO_NEAR]) {
        while seeds.len() < most {
            let next = g
                .iter()
                .max_by(|a, b| far[**a as usize].total_cmp(&far[**b as usize]))
                .filter(|v| far[**v as usize] >= apart * apart);
            let Some(&v) = next else { break };
            seeds.push(v);
            let (p, b) = (at[v as usize], bone[v as usize]);
            for ((f, q), c) in far.iter_mut().zip(at).zip(bone) {
                *f = f.min(p.distance_squared(*q) + BEND * BEND * b.distance_squared(*c));
            }
        }
    }
    seeds
}

/// The triangles between `seeds`: each point of the cloth belongs to the seed
/// nearest along the cloth, and three seeds whose parts meet make a triangle.
/// Also says which seed each point belongs to (`u32::MAX`: none).
pub(super) fn triangles(
    at: &[Vec3],
    tris: &[[u32; 3]],
    seeds: &[u32],
) -> (Vec<[u32; 3]>, Vec<u32>) {
    let ways: HashSet<(u32, u32)> = tris.iter().flat_map(sides).collect();
    let mut next: Vec<Vec<(u32, f32)>> = vec![vec![]; at.len()];
    let mut rim = next.clone();
    for (u, v) in tris.iter().flat_map(sides) {
        let l = at[u as usize].distance(at[v as usize]);
        next[u as usize].push((v, l));
        next[v as usize].push((u, l));
        if !ways.contains(&(v, u)) {
            rim[u as usize].push((v, l));
            rim[v as usize].push((u, l));
        }
    }
    // Along the free edges first: a part from further in that reached one
    // between two of its seeds would leave a notch in the net.
    let mut parts = Parts::of(at.len());
    parts.grow(&rim, seeds.iter().filter(|&&s| !rim[s as usize].is_empty()));
    let held: Vec<bool> = parts.owner.iter().map(|&o| o != u32::MAX).collect();
    for own in &mut next {
        own.retain(|&(o, _)| !held[o as usize]);
    }
    let from: Vec<u32> = (0..at.len() as u32)
        .filter(|&v| held[v as usize])
        .chain(seeds.iter().copied())
        .collect();
    parts.grow(&next, from.iter());
    let owner = parts.owner;
    let mut seen = HashSet::default();
    let mut net: Vec<[u32; 3]> = tris
        .iter()
        .map(|t| t.map(|v| owner[v as usize]))
        .filter(|&[a, b, c]| a != b && b != c && c != a && a.max(b).max(c) != u32::MAX)
        .filter(|t| {
            let mut key = *t;
            key.sort_unstable();
            seen.insert(key)
        })
        .collect();
    close_rims(at, tris, &ways, &owner, &mut net);
    (net, owner)
}

fn sides(t: &[u32; 3]) -> [(u32, u32); 3] {
    [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]
}

/// Which seed each point belongs to, and how far off along the cloth it is.
struct Parts {
    owner: Vec<u32>,
    far: Vec<f32>,
}

impl Parts {
    fn of(points: usize) -> Self {
        Parts {
            owner: vec![u32::MAX; points],
            far: vec![f32::MAX; points],
        }
    }

    /// Grows the parts of `from` (a seed belongs to itself) over `next`.
    fn grow<'a>(&mut self, next: &[Vec<(u32, f32)>], from: impl Iterator<Item = &'a u32>) {
        let um = |d: f32| (d * 1e6) as u32;
        let mut heap: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::new();
        for &s in from {
            let v = s as usize;
            if self.owner[v] == u32::MAX {
                (self.owner[v], self.far[v]) = (s, 0.0);
            }
            heap.push(Reverse((um(self.far[v]), s)));
        }
        while let Some(Reverse((d, v))) = heap.pop() {
            let v = v as usize;
            if d as f32 * 1e-6 > self.far[v] + 1e-5 {
                continue;
            }
            for &(o, l) in &next[v] {
                let d = self.far[v] + l;
                if d + 1e-6 < self.far[o as usize] {
                    self.far[o as usize] = d;
                    self.owner[o as usize] = self.owner[v];
                    heap.push(Reverse((um(d), o)));
                }
            }
        }
    }
}

/// Two seeds side by side on a free edge may have no face between them, and
/// the cloth there would hang on nothing: fills such notches.
fn close_rims(
    at: &[Vec3],
    tris: &[[u32; 3]],
    ways: &HashSet<(u32, u32)>,
    owner: &[u32],
    net: &mut Vec<[u32; 3]>,
) {
    let mut beside: HashMap<u32, BTreeSet<u32>> = HashMap::default();
    for (a, b) in net.iter().flat_map(sides) {
        beside.entry(a).or_default().insert(b);
        beside.entry(b).or_default().insert(a);
    }
    for (u, v) in tris.iter().flat_map(sides) {
        let (a, b) = (owner[u as usize], owner[v as usize]);
        if a == b || ways.contains(&(v, u)) {
            continue;
        }
        let (Some(by_a), Some(by_b)) = (beside.get(&a), beside.get(&b)) else {
            continue;
        };
        if by_a.contains(&b) {
            continue;
        }
        let mid = (at[a as usize] + at[b as usize]) * 0.5;
        let far = |c: &&u32| at[**c as usize].distance_squared(mid);
        let third = by_a
            .intersection(by_b)
            .min_by(|c, d| far(c).total_cmp(&far(d)))
            .copied();
        if let Some(c) = third {
            net.push([a, b, c]);
            beside.entry(a).or_default().insert(b);
            beside.entry(b).or_default().insert(a);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A piece of cloth `cols` by `rows` points, 2 cm apart, its joints one
    /// metre apart above and below row `fold`.
    fn cloth(cols: u32, rows: u32, fold: u32) -> (Vec<Vec3>, Vec<Vec3>, Vec<[u32; 3]>) {
        let place = |i: u32| Vec3::new((i % cols) as f32, (i / cols) as f32, 0.0) * 0.02;
        let at = (0..cols * rows).map(place).collect();
        let bone = |i: u32| Vec3::Y * f32::from(i / cols >= fold);
        let bones = (0..cols * rows).map(bone).collect();
        let mut tris = vec![];
        for i in (0..cols * (rows - 1)).filter(|i| i % cols + 1 < cols) {
            tris.extend([[i, i + 1, i + cols], [i + 1, i + cols + 1, i + cols]]);
        }
        (at, bones, tris)
    }

    #[test]
    fn a_net_is_even_and_reaches_every_rim() {
        let (at, bones, tris) = cloth(25, 25, 99);
        let free: Vec<f32> = (0..at.len()).map(|v| f32::from(v >= 25)).collect();
        let seeds = even_seeds(&at, &bones, &tris, &free, 80);
        assert_eq!(seeds.len(), 80);
        let near = |p: &Vec3| {
            let far = seeds.iter().map(|&s| p.distance(at[s as usize]));
            far.fold(9.0, f32::min)
        };
        let widest = at.iter().map(near).fold(0.0, f32::max);
        assert!(widest < 0.06, "a hole of {widest} in the net");
        // Whole: it covers all the cloth but the bits a rim cuts off.
        let (net, owner) = triangles(&at, &tris, &seeds);
        let area: f32 = net
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|v| at[v as usize]);
                (b - a).cross(c - a).z * 0.5
            })
            .sum();
        assert!(area > 0.48 * 0.48 * 0.97, "only {area} of the cloth");
        // A rim's points belong to seeds on the rim.
        let rim = |v: usize| matches!(v % 25, 0 | 24) || !(25..600).contains(&v);
        assert!((0..at.len()).all(|v| !rim(v) || rim(owner[v] as usize)));
    }

    #[test]
    fn a_net_folds_where_the_cloth_folds() {
        let (at, bones, tris) = cloth(12, 12, 6);
        let seeds = even_seeds(&at, &bones, &tris, &vec![1.0; at.len()], 90);
        assert!((5 * 12..7 * 12).all(|v| seeds.contains(&v)));
    }
}
