use super::super::building::BuildingMesh;
use super::{Crescent, TownBuilding};
use glam::{Vec2, Vec3};

// Cut a face at each fold before bending. Share intersections between
// both halves so even long floor and wall triangles meet at the seams.
fn cut(m: &mut BuildingMesh, across: &mut Vec<f32>, i: u32, j: u32, x: f32) -> u32 {
    let (a, b) = (i as usize, j as usize);
    let t = (x - across[a]) / (across[b] - across[a]);
    let index = across.len() as u32;
    across.push(x);
    for stream in [&mut m.position, &mut m.normal] {
        stream.push(Vec3::from(stream[a]).lerp(stream[b].into(), t).to_array());
    }
    m.uv.push(Vec2::from(m.uv[a]).lerp(m.uv[b].into(), t).to_array());
    m.mat.push(m.mat[a]);
    #[cfg(test)]
    m.drawn_at.push(m.drawn_at[a]);
    m.tint.push(std::array::from_fn(|k| {
        let start = m.tint[a][k] as f32;
        (start + (m.tint[b][k] as f32 - start) * t).round() as u8
    }));
    index
}

fn fan(out: &mut Vec<u32>, p: &[u32]) {
    for pair in p[1..].windows(2) {
        out.extend([p[0], pair[0], pair[1]]);
    }
}

fn subdivide(m: &mut BuildingMesh, across: &mut Vec<f32>, knots: &[f32]) {
    let mut rest = Vec::with_capacity(6);
    let mut left = Vec::with_capacity(6);
    let mut right = Vec::with_capacity(6);
    let original = std::mem::take(&mut m.index);
    m.index.reserve(original.len());
    for tri in original.chunks_exact(3) {
        let (lo, hi) = tri
            .iter()
            .map(|&i| across[i as usize])
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), x| {
                (l.min(x), h.max(x))
            });
        rest.clear();
        rest.extend_from_slice(tri);
        for &x in knots.iter().filter(|&&x| lo < x && x < hi) {
            left.clear();
            right.clear();
            let mut j = *rest.last().unwrap();
            for &i in &rest {
                let (a, b) = (across[i as usize], across[j as usize]);
                if (a < x && b > x) || (a > x && b < x) {
                    let k = cut(m, across, i, j, x);
                    left.push(k);
                    right.push(k);
                }
                if a <= x {
                    left.push(i);
                }
                if a >= x {
                    right.push(i);
                }
                j = i;
            }
            fan(&mut m.index, &left);
            std::mem::swap(&mut rest, &mut right);
        }
        fan(&mut m.index, &rest);
    }
}

impl Crescent {
    pub(in super::super) fn deform(self, b: &TownBuilding, origin: [f64; 3], m: &mut BuildingMesh) {
        if self.bow == 0. {
            return;
        }
        let centre = Vec3::new((b.cx - origin[0]) as f32, 0., (b.cz - origin[2]) as f32);
        let u = Vec3::new(b.angle.cos() as f32, 0., b.angle.sin() as f32);
        let v = Vec3::new(b.vx as f32, 0., b.vz as f32);
        let mut across: Vec<_> = m
            .position
            .iter()
            .map(|&p| (Vec3::from(p) - centre).dot(u))
            .collect();
        let knots: Vec<_> = (0..=2 * super::BANDS + 1)
            .map(|i| self.knot(i) as f32)
            .collect();
        subdivide(m, &mut across, &knots);
        for ((p, n), a) in m.position.iter_mut().zip(&mut m.normal).zip(across) {
            let pos = Vec3::from(*p);
            let z = (pos - centre).dot(v) as f64;
            let (shift, deriv) = self.offset(a as f64);
            let weight = 1. + self.taper * z;
            *p = (pos - v * (shift * weight) as f32).to_array();
            // Inverse transpose of the local shear and depth compression.
            let norm = Vec3::from(*n);
            let nv = norm.dot(v);
            let scaled = nv / (1. - self.taper * shift) as f32;
            *n = (norm + v * (scaled - nv) + u * (scaled * (deriv * weight) as f32))
                .normalize_or_zero()
                .to_array();
        }
    }
}
