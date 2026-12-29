//! The ground around the camera as a small height and cover map, for what
//! the GPU grows on streamed ground (grass blades): the generator's height
//! and how green the ground is, sampled on a square grid that follows the
//! camera. [`crate::stream::WorldStream`] builds it on a worker thread and
//! hands it to the world; the renderer uploads it as a texture.

use glam::Vec2;

/// One map: `n` x `n` samples, `cell` metres apart, the first at `origin`
/// (x, z), rows along z.
#[derive(Clone, Debug, PartialEq, engine_shelf::Keep)]
pub struct GroundMap {
    pub origin: Vec2,
    pub cell: f32,
    pub n: u32,
    /// Height (m), green (0 bare .. 1 grass), grain (0 none .. 1 a ripe
    /// field) and wild (0 grazed .. 1 long grass and wildflowers) per
    /// sample, row by row.
    pub data: Vec<[f32; 4]>,
    /// How much the ground keeps its painted colour under thin grass
    /// ([`crate::voxel_terrain::GroundCover::soil`]) per sample; empty: 0
    /// everywhere.
    pub soil: Vec<f32>,
    /// What stands on the ground besides its grass, on the wide map alone
    /// ([`crate::stream::WorldGenerator::low_cover`]): its mean colour
    /// (linear), the share of the ground it covers and how high it stands
    /// (m) per sample. Empty: nothing anywhere.
    pub plants: Vec<[f32; 5]>,
}

impl GroundMap {
    /// The map with what stands on the ground, asked at every sample with
    /// its height and green. What `old` holds of it is taken from there.
    pub(crate) fn with_plants(
        mut self,
        old: Option<&Self>,
        sample: &(dyn Fn(f32, f32, f32, f32) -> Option<crate::stream::FarFoliage> + Sync),
    ) -> Self {
        use rayon::prelude::*;
        let kept = old
            .filter(|m| m.plants.len() == m.data.len())
            .and_then(|m| {
                KeptSamples::new((m.origin, m.cell, m.n), (self.origin, self.cell)).map(|k| (k, m))
            });
        let n = self.n;
        self.plants = crate::parallel::shared_out(|| {
            (0..n * n)
                .into_par_iter()
                .with_min_len(n as usize)
                .map(|i| {
                    if let Some(k) = kept.as_ref().and_then(|(k, _)| k.at(i % n, i / n)) {
                        return kept.as_ref().map_or([0.0; 5], |(_, m)| m.plants[k]);
                    }
                    let x = self.origin.x + (i % n) as f32 * self.cell;
                    let z = self.origin.y + (i / n) as f32 * self.cell;
                    let [h, green, ..] = self.data[i as usize];
                    let Some(p) = sample(x, z, h, green) else {
                        return [0.0; 5];
                    };
                    let c = p.color;
                    let all = [c.r, c.g, c.b, p.coverage, p.height];
                    if all.iter().all(|v| v.is_finite()) {
                        all.map(|v| v.max(0.0))
                    } else {
                        [0.0; 5]
                    }
                })
                .collect()
        });
        if self.plants.iter().all(|p| p[3] <= 0.0) {
            self.plants.clear();
        }
        self
    }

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
        Self::build_with(center, half, cell, &|x, z| {
            [height(x, z), green(x, z), grain(x, z), wild(x, z)]
        })
    }

    /// Like [`Self::build`], with one call per sample giving `[height,
    /// green, grain, wild]`, so a generator whose cover depends on its
    /// height asks for the height once.
    pub fn build_with(
        center: Vec2,
        half: f32,
        cell: f32,
        sample: &(dyn Fn(f32, f32) -> [f32; 4] + Sync),
    ) -> Self {
        let mut map = Self::build_with_soil(center, half, cell, &|x, z| {
            let [h, g, c, w] = sample(x, z);
            [h, g, c, w, 0.0]
        });
        map.soil.clear();
        map
    }

    /// Like [`Self::build_with`], with the soil
    /// ([`crate::voxel_terrain::GroundCover::soil`]) as a fifth value.
    pub fn build_with_soil(
        center: Vec2,
        half: f32,
        cell: f32,
        sample: &(dyn Fn(f32, f32) -> [f32; 5] + Sync),
    ) -> Self {
        Self::build_up_to(1024, None, center, half, cell, sample)
    }

    /// [`Self::build_with_soil`] with at most `most` points along a side.
    /// What `old`, a map of the same land, holds already is taken from it
    /// ([`KeptSamples`]).
    pub(crate) fn build_up_to(
        most: u32,
        old: Option<&Self>,
        center: Vec2,
        half: f32,
        cell: f32,
        sample: &(dyn Fn(f32, f32) -> [f32; 5] + Sync),
    ) -> Self {
        use rayon::prelude::*;
        let cell = cell.max(0.05);
        // Snap to the grid so samples stay put in the world as it moves, and
        // count the cells from the snapped corner so the far side is covered.
        let origin = ((center - Vec2::splat(half)) / cell).floor() * cell;
        let span = (center + Vec2::splat(half) - origin).max_element();
        let n = ((span / cell).ceil() as u32 + 1).clamp(2, most);
        let kept = old.and_then(|m| {
            KeptSamples::new((m.origin, m.cell, m.n), (origin, cell)).map(|k| (k, m))
        });
        let both: Vec<([f32; 4], f32)> = crate::parallel::shared_out(|| {
            (0..n * n)
                .into_par_iter()
                // (Whole rows to a thread: neighbours share what the land has
                // worked out for them.)
                .with_min_len(n as usize)
                .map(|i| {
                    if let Some((k, m)) = &kept {
                        if let Some(k) = k.at(i % n, i / n) {
                            return (m.data[k], m.soil[k]);
                        }
                    }
                    let x = origin.x + (i % n) as f32 * cell;
                    let z = origin.y + (i / n) as f32 * cell;
                    let [h, green, grain, wild, soil] = sample(x, z);
                    let unit = |v: f32| {
                        if v.is_finite() {
                            v.clamp(0.0, 1.0)
                        } else {
                            0.0
                        }
                    };
                    (
                        [
                            if h.is_finite() { h } else { 0.0 },
                            unit(green),
                            unit(grain),
                            unit(wild),
                        ],
                        unit(soil),
                    )
                })
                .collect()
        });
        let (data, soil) = both.into_iter().unzip();
        Self {
            origin,
            cell,
            n,
            data,
            soil,
            plants: Vec::new(),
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

/// Which samples of an older map a new one takes over. The maps round the
/// focus lie on a grid that stays put in the world, so as the focus walks
/// a new map repeats most of the one before: sampling the land for all of
/// it again kept ten cores busy for a second or two every few steps, and
/// the frames of those seconds ran late (Cinderwick, 2026-12-26).
pub(crate) struct KeptSamples {
    /// The new map's first sample, counted in the old map's.
    offset: [i64; 2],
    /// Samples per side of the old map.
    n: i64,
}

impl KeptSamples {
    /// From the old map's first sample, cell and side to the new map's first
    /// sample and cell; None where their grids differ.
    pub(crate) fn new(old: (Vec2, f32, u32), new: (Vec2, f32)) -> Option<Self> {
        let steps = (new.0 - old.0) / new.1;
        let whole = steps.round();
        let same = old.1 == new.1 && (steps - whole).abs().max_element() < 1e-3;
        same.then_some(Self {
            offset: [whole.x as i64, whole.y as i64],
            n: i64::from(old.2),
        })
    }

    /// Where the old map holds the new one's sample `i` along x and `j`
    /// along z, if it does.
    pub(crate) fn at(&self, i: u32, j: u32) -> Option<usize> {
        let (x, z) = (i64::from(i) + self.offset[0], i64::from(j) + self.offset[1]);
        let inside = |v: i64| (0..self.n).contains(&v);
        (inside(x) && inside(z)).then(|| (z * self.n + x) as usize)
    }
}

/// The top of the land around the camera, for the lighting of a streamed
/// world with caves: under it there is no sun, no sky light and no daylight
/// haze (see `land_top` in `render/shadow.rs`). Coarse, and never above the
/// real ground: each sample holds the lowest height of its neighbourhood,
/// so the foot of a cliff and the floor of a gorge stay in the open.
/// [`crate::stream::WorldStream`] builds it on a worker thread.
#[derive(Clone, Debug, PartialEq, engine_shelf::Keep)]
pub struct LandTop {
    /// The first sample's (x, z).
    pub origin: Vec2,
    /// Metres between samples.
    pub cell: f32,
    /// Samples per side.
    pub n: u32,
    /// Heights (m), row by row along z.
    pub heights: Vec<f32>,
    /// The same map resampled to `atlas_size` x `atlas_size` texels (texel
    /// centres), ready to upload as the lighting's height atlas: made here,
    /// on the worker, so the main thread only hands it to the GPU.
    pub atlas: Vec<f32>,
    pub atlas_size: u32,
}

impl LandTop {
    /// Sample `height` around `center`, `half` metres each way, then take
    /// the lowest of each sample and its eight neighbours; `atlas_size` is
    /// the side of the atlas it is resampled to. Call it on a worker thread.
    pub fn build(
        center: Vec2,
        half: f32,
        cell: f32,
        atlas_size: u32,
        height: &(dyn Fn(f32, f32) -> f32 + Sync),
    ) -> Self {
        use rayon::prelude::*;
        let cell = cell.max(0.5);
        let origin = ((center - Vec2::splat(half)) / cell).floor() * cell;
        let span = (center + Vec2::splat(half) - origin).max_element();
        let n = ((span / cell).ceil() as u32 + 1).clamp(2, 1024);
        let raw: Vec<f32> = crate::parallel::shared_out(|| {
            (0..n * n)
                .into_par_iter()
                .map(|i| {
                    let h = height(
                        origin.x + (i % n) as f32 * cell,
                        origin.y + (i / n) as f32 * cell,
                    );
                    if h.is_finite() {
                        h
                    } else {
                        f32::MIN
                    }
                })
                .collect()
        });
        let at = |x: i64, z: i64| {
            let x = x.clamp(0, n as i64 - 1) as usize;
            let z = z.clamp(0, n as i64 - 1) as usize;
            raw[z * n as usize + x]
        };
        let heights = (0..(n * n) as i64)
            .map(|i| {
                let (x, z) = (i % n as i64, i / n as i64);
                let mut low = f32::MAX;
                for dz in -1..=1 {
                    for dx in -1..=1 {
                        low = low.min(at(x + dx, z + dz));
                    }
                }
                low
            })
            .collect();
        let mut top = Self {
            origin,
            cell,
            n,
            heights,
            atlas: Vec::new(),
            atlas_size: atlas_size.max(1),
        };
        let size = top.atlas_size as usize;
        let step = top.extent() / size as f32;
        top.atlas = crate::parallel::shared_out(|| {
            (0..size * size)
                .into_par_iter()
                .map(|i| {
                    let x = origin.x + ((i % size) as f32 + 0.5) * step;
                    let z = origin.y + ((i / size) as f32 + 0.5) * step;
                    // Texel centres lie inside the map.
                    top.sample(x, z).unwrap_or(f32::MIN)
                })
                .collect()
        });
        top
    }

    /// The side of the square the map covers, in metres.
    pub fn extent(&self) -> f32 {
        self.cell * (self.n - 1) as f32
    }

    /// The top at a point (bilinear), or `None` outside the map.
    pub fn sample(&self, x: f32, z: f32) -> Option<f32> {
        let f = (Vec2::new(x, z) - self.origin) / self.cell;
        let max = (self.n - 1) as f32;
        if !(f.x >= 0.0 && f.y >= 0.0 && f.x <= max && f.y <= max) {
            return None;
        }
        let i = f.floor().min(Vec2::splat(max - 1.0));
        let t = f - i;
        let (ix, iz, n) = (i.x as usize, i.y as usize, self.n as usize);
        let h = |x: usize, z: usize| self.heights[z * n + x];
        let a = h(ix, iz) + (h(ix + 1, iz) - h(ix, iz)) * t.x;
        let b = h(ix, iz + 1) + (h(ix + 1, iz + 1) - h(ix, iz + 1)) * t.x;
        Some(a + (b - a) * t.y)
    }
}

#[cfg(test)]
mod land_top_tests {
    use super::*;
    use crate::ground_paint::PaintMap;

    #[test]
    #[ignore = "full"]
    fn the_land_top_is_never_above_the_ground_near_a_cliff() {
        // A plateau at 100 m that drops to 0 at x = 0.
        let cliff = |x: f32, _z: f32| if x < 0.0 { 100.0 } else { 0.0 };
        let top = LandTop::build(Vec2::ZERO, 64.0, 4.0, 64, &cliff);
        // The atlas is the same map, texel by texel.
        assert_eq!(top.atlas.len(), 64 * 64);
        let step = top.extent() / 64.0;
        let texel = |x: usize, z: usize| {
            top.sample(
                top.origin.x + (x as f32 + 0.5) * step,
                top.origin.y + (z as f32 + 0.5) * step,
            )
        };
        assert_eq!(Some(top.atlas[5 * 64 + 9]), texel(9, 5));
        assert_eq!(Some(top.atlas[40 * 64 + 60]), texel(60, 40));
        // At the foot of the cliff and a cell into the plateau it reads the
        // low ground; well inside the plateau it reads the plateau.
        assert_eq!(top.sample(1.0, 0.0), Some(0.0));
        assert_eq!(top.sample(-3.0, 0.0), Some(0.0));
        assert_eq!(top.sample(-20.0, 0.0), Some(100.0));
        assert_eq!(top.sample(200.0, 0.0), None);
    }

    /// The next map as one walks on is the same as one made from nothing,
    /// and only its new edge is asked of the land.
    #[test]
    #[ignore = "full"]
    fn a_map_made_from_the_last_one_is_the_same_and_asks_only_for_its_edge() {
        use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
        let asked = AtomicU32::new(0);
        let grass = |x: f32, z: f32| {
            asked.fetch_add(1, Relaxed);
            let v = ((x * 0.37).sin() * (z * 0.21).cos()).abs();
            [x * 0.1 + z, v, 1.0 - v, v * v, v * 0.5]
        };
        let paint = |x: f32, z: f32| {
            let [_, a, b, ..] = grass(x, z);
            let mut w = [0.0; crate::ground_paint::MAX_GROUND_LAYERS];
            (w[0], w[2]) = (a, b);
            w
        };
        // (half as far for the last: a grass reach that changes.)
        let (from, half) = (Vec2::new(1200.3, -88.9), 60.0);
        for (to, half2, most) in [
            (from + Vec2::new(9.0, -4.0), half, 0.25),
            (from - Vec2::new(3.2, 12.6), half, 0.25),
            (from, half * 0.5, 0.0),
            (from + Vec2::splat(500.0), half, 1.0),
        ] {
            let old = GroundMap::build_with_soil(from, half, 0.5, &grass);
            let fresh = GroundMap::build_with_soil(to, half2, 0.5, &grass);
            asked.store(0, Relaxed);
            let next = GroundMap::build_up_to(1024, Some(&old), to, half2, 0.5, &grass);
            let share = asked.load(Relaxed) as f32 / (next.n * next.n) as f32;
            assert!(share <= most, "{share} of the samples made anew at {to}");
            assert_eq!(next, fresh);

            for cell in [0.5, 6.0] {
                let old = PaintMap::build(from, half, cell, &paint);
                let next = PaintMap::build_from(Some(&old), to, half2, cell, &paint);
                let fresh = PaintMap::build(to, half2, cell, &paint);
                assert_eq!((next.origin, next.n), (fresh.origin, fresh.n));
                assert_eq!(next.cells, fresh.cells);
            }
        }
        // Another spacing shares no samples.
        let old = GroundMap::build_with_soil(from, half, 1.0, &grass);
        let next = GroundMap::build_up_to(1024, Some(&old), from, half, 0.5, &grass);
        assert_eq!(next, GroundMap::build_with_soil(from, half, 0.5, &grass));
    }

    #[test]
    #[ignore = "full"]
    fn a_roof_the_generator_reports_shuts_the_sky_out_but_not_at_its_mouths() {
        use crate::stream::WorldGenerator;
        // Level ground, and a roof 30 m up over x = -40 to 40, z = -60 to 60.
        struct Tunnel;
        impl WorldGenerator for Tunnel {
            fn height(&self, _x: f32, _z: f32) -> f32 {
                0.0
            }
            fn land_top(&self, x: f32, z: f32) -> f32 {
                if x.abs() <= 40.0 && z.abs() <= 60.0 {
                    30.0
                } else {
                    0.0
                }
            }
        }
        let top = LandTop::build(Vec2::ZERO, 96.0, 4.0, 64, &|x, z| Tunnel.land_top(x, z));
        // Deep inside, a walker (2 m up) is well under the land's top;
        // at a mouth and outside the sky is open.
        assert_eq!(top.sample(0.0, 0.0), Some(30.0));
        assert_eq!(top.sample(44.0, 0.0), Some(0.0));
        assert_eq!(top.sample(60.0, 0.0), Some(0.0));
        // The default keeps a generator without roofs as it was.
        struct Plain;
        impl WorldGenerator for Plain {
            fn height(&self, x: f32, _z: f32) -> f32 {
                x
            }
        }
        assert_eq!(Plain.land_top(7.0, 3.0), 7.0);
    }

    #[test]
    fn the_plants_are_asked_for_once_and_kept_as_the_map_moves() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let asked = AtomicUsize::new(0);
        let heath = |x: f32, _: f32, _: f32, green: f32| {
            asked.fetch_add(1, Ordering::Relaxed);
            (x > 0.0).then_some(crate::stream::FarFoliage {
                color: crate::Color::WHITE,
                coverage: green,
                height: 0.5,
                deciduous: false,
            })
        };
        let map = |x: f32| {
            GroundMap::build_with(Vec2::new(x, 0.0), 16.0, 4.0, &|_, _| [0.0, 0.25, 0.0, 0.0])
        };
        let first = map(0.0).with_plants(None, &heath);
        assert_eq!(first.plants.len(), first.data.len());
        assert_eq!(first.plants[0], [0.0; 5]);
        assert_eq!(
            first.plants[first.n as usize - 1],
            [1.0, 1.0, 1.0, 0.25, 0.5]
        );
        asked.store(0, Ordering::Relaxed);
        let moved = map(8.0).with_plants(Some(&first), &heath);
        assert_eq!(
            asked.load(Ordering::Relaxed),
            2 * moved.n as usize,
            "only the new edge"
        );
        assert_eq!(moved.plants, map(8.0).with_plants(None, &heath).plants);
        // Nothing anywhere is no list at all.
        assert!(map(0.0)
            .with_plants(None, &|_, _, _, _| None)
            .plants
            .is_empty());
    }

    #[test]
    fn the_soil_rides_along_with_the_cover() {
        let map = GroundMap::build_with_soil(Vec2::ZERO, 4.0, 2.0, &|x, _| {
            [0.0, 0.5, 0.0, 0.0, if x < 0.0 { 1.0 } else { 0.0 }]
        });
        assert_eq!(map.soil.len(), map.data.len());
        assert_eq!(map.soil[0], 1.0);
        assert_eq!(*map.soil.last().unwrap(), 0.0);
        let plain = GroundMap::build_with(Vec2::ZERO, 4.0, 2.0, &|_, _| [0.0, 0.5, 0.0, 0.0]);
        assert!(plain.soil.is_empty());
    }
}
