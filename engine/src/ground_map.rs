//! The ground around the camera as a small height and cover map, for what
//! the GPU grows on streamed ground (grass blades): the generator's height
//! and how green the ground is, sampled on a square grid that follows the
//! camera. [`crate::stream::WorldStream`] builds it on a worker thread and
//! hands it to the world; the renderer uploads it as a texture.

use glam::Vec2;

/// One map: `n` x `n` samples, `cell` metres apart, the first at `origin`
/// (x, z), rows along z.
#[derive(Clone, Debug, PartialEq)]
pub struct GroundMap {
    pub origin: Vec2,
    pub cell: f32,
    pub n: u32,
    /// Height (m), green (0 bare .. 1 grass), grain (0 none .. 1 a ripe
    /// field) and wild (0 grazed .. 1 long grass and wildflowers) per
    /// sample, row by row.
    pub data: Vec<[f32; 4]>,
}

impl GroundMap {
    /// Sample `height`, `green`, `grain` and `wild` around `center`, `half`
    /// metres each way.
    pub fn build(
        center: Vec2,
        half: f32,
        cell: f32,
        height: &(dyn Fn(f32, f32) -> f32 + Sync),
        green: &(dyn Fn(f32, f32) -> f32 + Sync),
        grain: &(dyn Fn(f32, f32) -> f32 + Sync),
        wild: &(dyn Fn(f32, f32) -> f32 + Sync),
    ) -> Self {
        use rayon::prelude::*;
        let cell = cell.max(0.05);
        // Snap to the grid so samples stay put in the world as it moves, and
        // count the cells from the snapped corner so the far side is covered.
        let origin = ((center - Vec2::splat(half)) / cell).floor() * cell;
        let span = (center + Vec2::splat(half) - origin).max_element();
        let n = ((span / cell).ceil() as u32 + 1).clamp(2, 1024);
        let data = (0..n * n)
            .into_par_iter()
            .map(|i| {
                let x = origin.x + (i % n) as f32 * cell;
                let z = origin.y + (i / n) as f32 * cell;
                let h = height(x, z);
                let unit = |v: f32| {
                    if v.is_finite() {
                        v.clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                };
                [
                    if h.is_finite() { h } else { 0.0 },
                    unit(green(x, z)),
                    unit(grain(x, z)),
                    unit(wild(x, z)),
                ]
            })
            .collect();
        Self {
            origin,
            cell,
            n,
            data,
        }
    }

    /// The far corner (x, z).
    pub fn end(&self) -> Vec2 {
        self.origin + Vec2::splat(self.cell * (self.n - 1) as f32)
    }

    /// Height, green and grain at a point, bilinear; `None` outside the map.
    pub fn sample(&self, x: f32, z: f32) -> Option<[f32; 3]> {
        let f = (Vec2::new(x, z) - self.origin) / self.cell;
        let max = (self.n - 1) as f32;
        if !(f.x >= 0.0 && f.y >= 0.0 && f.x <= max && f.y <= max) {
            return None;
        }
        let (ix, iz) = ((f.x as u32).min(self.n - 2), (f.y as u32).min(self.n - 2));
        let (tx, tz) = (f.x - ix as f32, f.y - iz as f32);
        let at = |i: u32, j: u32| self.data[(j * self.n + i) as usize];
        let (a, b, c, d) = (
            at(ix, iz),
            at(ix + 1, iz),
            at(ix, iz + 1),
            at(ix + 1, iz + 1),
        );
        let mix = |k: usize| {
            let lo = a[k] + (b[k] - a[k]) * tx;
            let hi = c[k] + (d[k] - c[k]) * tx;
            lo + (hi - lo) * tz
        };
        Some([mix(0), mix(1), mix(2)])
    }
}
