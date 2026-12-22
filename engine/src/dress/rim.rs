//! Even rims. A garment modelled by cutting a body's surface along its
//! triangles ends in a zigzag: a cape's edge has teeth, a belt looks torn.

use crate::anim::SkinMesh;
use crate::fast_map::HashMap;
use glam::{DVec2, Vec3};

/// Points closer than this are one point split for its texture or normal.
const SAME: f32 = 1e-4;
/// A triangle that hangs on the garment by one side only is a tooth when its
/// tip turns the rim by more than this (cosine): about 40 degrees.
const TOOTH: f32 = 0.77;
/// Passes that take teeth off: under one tooth there can be another.
const TOOTH_PASSES: usize = 3;
/// Passes that lay the rim even, each a pull towards the neighbours and a
/// slightly larger push back, so that no opening shrinks.
const EVEN_PASSES: usize = 12;
const PULL: f32 = 0.5;
const PUSH: f32 = -0.52;
/// A moved point goes back where it would squeeze a triangle to less than
/// this share of its size, or turn it over.
const LEAST_AREA: f32 = 0.15;

/// The mesh with split points joined: how garments hang together.
struct Joined {
    /// The joined point of every vertex.
    of: Vec<u32>,
    at: Vec<Vec3>,
    /// The two neighbours along the rim of each point on it, where the rim
    /// passes once.
    rim: Vec<Option<[u32; 2]>>,
}

fn joined(positions: &[Vec3], indices: &[u32]) -> Joined {
    let mut ids: HashMap<[i32; 3], u32> = HashMap::default();
    let mut at = vec![];
    let of = (positions.iter())
        .map(|p| {
            *ids.entry((*p / SAME).round().as_ivec3().to_array())
                .or_insert_with(|| {
                    at.push(*p);
                    at.len() as u32 - 1
                })
        })
        .collect();
    let rim = vec![None; at.len()];
    let mut out = Joined { of, at, rim };
    out.find_rim(indices);
    out
}

impl Joined {
    fn corners(&self, triangle: &[u32]) -> [u32; 3] {
        [0, 1, 2].map(|k| self.of[triangle[k] as usize])
    }

    /// The sides that belong to one triangle only.
    fn find_rim(&mut self, indices: &[u32]) {
        let mut sides: HashMap<(u32, u32), u32> = HashMap::default();
        for triangle in indices.chunks_exact(3) {
            let c = self.corners(triangle);
            for k in 0..3 {
                let (a, b) = (c[k], c[(k + 1) % 3]);
                *sides.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        let mut next: Vec<Vec<u32>> = vec![vec![]; self.at.len()];
        for ((a, b), _) in sides.into_iter().filter(|(_, n)| *n == 1) {
            next[a as usize].push(b);
            next[b as usize].push(a);
        }
        self.rim = (next.into_iter())
            .map(|mut n| {
                n.sort_unstable();
                <[u32; 2]>::try_from(n).ok()
            })
            .collect();
    }

    /// Whether `tip` is the point of a tooth between `a` and `b`.
    fn tooth(&self, [a, tip, b]: [u32; 3]) -> bool {
        let on_rim = self.rim[tip as usize] == Some([a.min(b), a.max(b)]);
        let p = |i: u32| self.at[i as usize];
        on_rim && (p(tip) - p(a)).angle_between(p(b) - p(tip)).cos() < TOOTH
    }

    /// Where the points of the rim lie once it is even.
    fn evened(&self) -> Vec<Vec3> {
        let mut at = self.at.clone();
        for _ in 0..EVEN_PASSES {
            for share in [PULL, PUSH] {
                let from = at.clone();
                for (p, rim) in at.iter_mut().zip(&self.rim) {
                    if let Some([a, b]) = rim {
                        let middle = (from[*a as usize] + from[*b as usize]) * 0.5;
                        *p += (middle - *p) * share;
                    }
                }
            }
        }
        at
    }

    /// Lays moved points back on the cloth as it was: on the plane of the
    /// triangle at that point that they lie over, or lie beside the least.
    fn lay_on(&self, at: &mut [Vec3], indices: &[u32]) {
        let mut best = vec![(f64::NEG_INFINITY, Vec3::ZERO); at.len()];
        for triangle in indices.chunks_exact(3) {
            let c = self.corners(triangle);
            let p = c.map(|i| self.at[i as usize]);
            let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
            for i in c
                .map(|i| i as usize)
                .into_iter()
                .filter(|&i| at[i] != self.at[i])
            {
                let inside =
                    shares(at[i], p).map_or(f64::NEG_INFINITY, |s| s[0].min(s[1]).min(s[2]));
                if inside > best[i].0 {
                    best[i] = (inside, at[i] - n * (at[i] - p[0]).dot(n));
                }
            }
        }
        for (to, (inside, laid)) in at.iter_mut().zip(best) {
            if inside > f64::NEG_INFINITY {
                *to = laid;
            }
        }
    }

    /// Puts points back whose move would squeeze a triangle or turn it over.
    fn keep_shape(&self, at: &mut [Vec3], indices: &[u32]) {
        let face = |at: &[Vec3], c: [u32; 3]| {
            let [a, b, d] = c.map(|i| at[i as usize]);
            (b - a).cross(d - a)
        };
        loop {
            let mut back = vec![];
            for triangle in indices.chunks_exact(3) {
                let c = self.corners(triangle);
                let was = face(&self.at, c);
                if face(at, c).dot(was) < was.length_squared() * LEAST_AREA {
                    back.extend(
                        c.into_iter()
                            .filter(|&i| at[i as usize] != self.at[i as usize]),
                    );
                }
            }
            if back.is_empty() {
                return;
            }
            for i in back {
                at[i as usize] = self.at[i as usize];
            }
        }
    }
}

/// Lays the open rims of a garment (hem, neck, cuffs, a belt's edges) even:
/// teeth of single triangles come off, and what is left of a zigzag is
/// drawn straight, on the cloth's own surface: it neither sinks into what lies
/// under it nor stands off. The texture stays where it was. A rim that
/// is even already stays as it is but for a few millimetres. Call it once,
/// before the garment is put on ([`super::Garment`]), and only on cloth: the
/// corners of a cut panel or a buckle get rounded too.
pub fn even_rims(mesh: &mut SkinMesh) {
    let mut indices = mesh.indices.to_vec();
    let whole = indices.clone();
    let mut net = joined(&mesh.positions, &indices);
    if net.rim.iter().all(Option::is_none) {
        return;
    }
    for _ in 0..TOOTH_PASSES {
        let before = indices.len();
        indices = (indices.chunks_exact(3))
            .filter(|t| {
                let [a, b, c] = net.corners(t);
                ![[a, b, c], [b, c, a], [c, a, b]]
                    .into_iter()
                    .any(|t| net.tooth(t))
            })
            .flatten()
            .copied()
            .collect();
        if indices.len() == before {
            break;
        }
        net.find_rim(&indices);
    }
    let mut at = net.evened();
    net.lay_on(&mut at, &whole);
    net.keep_shape(&mut at, &indices);

    let old = mesh.positions.to_vec();
    let old_uvs = mesh.uvs.to_vec();
    let mut done = vec![false; old.len()];
    for triangle in indices.chunks_exact(3) {
        let t = [0, 1, 2].map(|k| triangle[k] as usize);
        for v in t {
            let to = at[net.of[v] as usize];
            if done[v] || to == net.at[net.of[v] as usize] {
                continue;
            }
            done[v] = true;
            mesh.positions[v] = to;
            if let (Some(uv), Some([a, b, c])) =
                (mesh.uvs.get_mut(v), shares(to, t.map(|i| old[i])))
            {
                let on = |i: usize| DVec2::from(old_uvs[t[i]].map(f64::from));
                *uv = (on(0) * a + on(1) * b + on(2) * c).as_vec2().to_array();
            }
        }
    }
    mesh.indices = indices.into();
}

/// The shares of a triangle's corners in `p` (over or beside it).
fn shares(p: Vec3, [a, b, c]: [Vec3; 3]) -> Option<[f64; 3]> {
    let (ab, ac, ap) = ((b - a).as_dvec3(), (c - a).as_dvec3(), (p - a).as_dvec3());
    let n = ab.cross(ac);
    let size = n.length_squared();
    let v = ap.cross(ac).dot(n) / size;
    let w = ab.cross(ap).dot(n) / size;
    (v.is_finite() && w.is_finite()).then_some([1.0 - v - w, v, w])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dress::tests::tube;

    /// How sharply the rims turn: the largest turn in degrees.
    fn sharpest(mesh: &SkinMesh) -> f32 {
        let net = joined(&mesh.positions, &mesh.indices);
        (net.rim.iter().enumerate())
            .filter_map(|(i, rim)| {
                let [a, b] = (*rim)?.map(|k| net.at[k as usize]);
                let p = net.at[i];
                Some((p - a).angle_between(b - p).to_degrees())
            })
            .fold(0.0, f32::max)
    }

    #[test]
    fn a_torn_hem_is_laid_even_and_the_cloth_above_stays() {
        let mut mesh = tube(0.2, 0.0, 0.5, |_| [1.0, 0.0], "cloth");
        for (uv, p) in mesh.uvs.iter_mut().zip(mesh.positions.iter()) {
            *uv = [0.0, p.y];
        }
        // Every other triangle of the lowest ring is missing: a saw's edge.
        let mut n = 0;
        let torn: Vec<u32> = (mesh.indices.chunks_exact(3))
            .filter(|t| {
                let low = t.iter().filter(|&&i| mesh.positions[i as usize].y < 0.001);
                n += 1;
                low.count() < 2 || n % 4 == 0
            })
            .flatten()
            .copied()
            .collect();
        mesh.indices = torn.into();
        let (before, was) = (sharpest(&mesh), mesh.clone());
        even_rims(&mut mesh);
        assert!(before > 60.0, "the test's hem is torn: {before}");
        let after = sharpest(&mesh);
        assert!(after < 45.0, "{before} -> {after} degrees");
        let mut moved = 0;
        for &i in mesh.indices.iter() {
            let (now, old) = (mesh.positions[i as usize], was.positions[i as usize]);
            assert!(now.distance(old) < 0.04, "a point went astray");
            if (0.1..0.45).contains(&old.y) {
                assert_eq!(now, old, "only the rim moves");
            }
            // The pattern stays where it was on the cloth.
            let round = now.with_y(0.0).length();
            assert!(
                (0.185..0.215).contains(&round),
                "the hem left the tube: {round}"
            );
            assert!((mesh.uvs[i as usize][1] - now.y).abs() < 0.003);
            moved += (now != old) as u32;
        }
        assert!(moved > 0);
    }

    #[test]
    fn a_closed_mesh_stays_as_it_is() {
        let mut mesh = tube(0.2, 0.0, 0.5, |_| [1.0, 0.0], "cloth");
        // Shut both ends with a fan.
        let last = mesh.positions.len() as u32 - 12;
        for i in 1..11 {
            mesh.indices.extend([0, i, i + 1]);
            mesh.indices.extend([last, last + i + 1, last + i]);
        }
        let was = mesh.clone();
        even_rims(&mut mesh);
        assert_eq!(mesh.positions.to_vec(), was.positions.to_vec());
        assert_eq!(mesh.indices.to_vec(), was.indices.to_vec());
    }
}
