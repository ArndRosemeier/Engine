//! Vertical queries against the authored terrain, before edits and meshing.
use super::WorldGenerator;
use glam::Vec3;

/// Select a surface at one horizontal position. All distances are metres.
/// The default is the original uncut height. Other modes search a closed
/// range of the generated density field, with 0.5 m sample spacing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum HeightQuery {
    #[default]
    Base,
    /// Highest floor in the interval, including the roof of a natural bridge.
    Topmost { min: f32, max: f32 },
    /// Highest floor between `y - reach` and `y`.
    FloorBelow { y: f32, reach: f32 },
    /// Lowest ceiling between `y` and `y + reach`.
    CeilingAbove { y: f32, reach: f32 },
    /// Nearest floor on either side of y. Ties go to the lower floor.
    ClosestFloor { y: f32, reach: f32 },
}

/// A change of sign in the generated solid, traversed upwards.
/// A floor may be steep. Test slope and headroom before placing an actor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TerrainSurface {
    Floor(f32),
    Ceiling(f32),
}

impl TerrainSurface {
    pub fn height(self) -> f32 {
        match self {
            Self::Floor(y) | Self::Ceiling(y) => y,
        }
    }
}

/// A single base-height lookup shared by all density samples at (x, z).
/// Mutate only via TerrainColumn::new.
pub struct TerrainColumn<'a, G: WorldGenerator + ?Sized> {
    gen: &'a G,
    x: f32,
    z: f32,
    ground: f32,
}

impl<'a, G: WorldGenerator + ?Sized> TerrainColumn<'a, G> {
    pub fn new(gen: &'a G, x: f32, z: f32) -> Self {
        Self {
            gen,
            x,
            z,
            ground: gen.height(x, z),
        }
    }

    /// The generator's signed density in metres, positive inside rock.
    pub fn density(&self, y: f32) -> f32 {
        self.gen.density(Vec3::new(self.x, y, self.z), self.ground)
    }

    /// All floors and ceilings between min and max, bottom to top.
    /// No allocations. Choose a step smaller than the thinnest feature
    /// that matters. Linear interpolation estimates each crossing.
    /// Invalid bounds, steps below 1 mm or more than 65,536 intervals
    /// produce no hits. Scans over large areas belong on workers.
    pub fn surfaces(
        &self,
        min: f32,
        max: f32,
        step: f32,
    ) -> impl Iterator<Item = TerrainSurface> + '_ {
        let valid = self.x.is_finite()
            && self.z.is_finite()
            && self.ground.is_finite()
            && min.is_finite()
            && max.is_finite()
            && min <= max
            && step.is_finite()
            && step >= 0.001
            && (max - min) / step <= 65536.;
        let first = if valid { self.density(min) } else { f32::NAN };
        // A zero belongs to open space. At a closed search endpoint we
        // may need one neighbouring sample to tell floor from ceiling.
        let lower = valid && first == 0. && self.density(min - step) > 0.;
        let start = if lower {
            Some(TerrainSurface::Floor(min))
        } else {
            None
        };
        let end = std::iter::once_with(move || {
            (valid && self.density(max) == 0. && self.density(max + step) > 0.)
                .then_some(TerrainSurface::Ceiling(max))
        })
        .flatten();
        let range_end = if valid { max } else { min };
        start
            .into_iter()
            .chain(crossings(|y| self.density(y), min, range_end, step, first))
            .chain(end)
    }

    /// As [WorldGenerator::height_with], reusing this column's base.
    pub fn height_with(&self, query: HeightQuery) -> Option<f32> {
        use HeightQuery::*;
        let (min, max) = match query {
            Base => return self.ground.is_finite().then_some(self.ground),
            Topmost { min, max } => (min, max),
            FloorBelow { y, reach } => (y - reach, y),
            CeilingAbove { y, reach } => (y, y + reach),
            ClosestFloor { y, reach } => (y - reach, y + reach),
        };
        let mut hits = self.surfaces(min, max, 0.5);
        if matches!(query, CeilingAbove { .. }) {
            return hits.find_map(|s| match s {
                TerrainSurface::Ceiling(y) => Some(y),
                _ => None,
            });
        }
        let floors = hits.filter_map(|s| match s {
            TerrainSurface::Floor(y) => Some(y),
            _ => None,
        });
        if let ClosestFloor { y, .. } = query {
            floors.min_by(|a, b| (a - y).abs().total_cmp(&(b - y).abs()))
        } else {
            floors.last()
        }
    }
}

/// Water clips open spans to its volume.
/// Terrain queries only report real boundaries, never the scan limits.
pub(crate) fn crossings(
    density: impl Fn(f32) -> f32,
    min: f32,
    max: f32,
    step: f32,
    first: f32,
) -> impl Iterator<Item = TerrainSurface> {
    let n = ((max - min) / step).ceil() as usize;
    let (mut prev_y, mut prev_d) = (min, first);
    (1..=n).filter_map(move |i| {
        let y = if i == n {
            max
        } else {
            (min + i as f32 * step).min(max)
        };
        let d = density(y);
        let hit = if prev_d.is_finite() && d.is_finite() && (prev_d <= 0.) != (d <= 0.) {
            let t = if (prev_d - d).abs() > 1e-12 {
                (prev_d / (prev_d - d)).clamp(0., 1.)
            } else {
                0.5
            };
            let h = prev_y + (y - prev_y) * t;
            Some(if d <= 0. {
                TerrainSurface::Floor(h)
            } else {
                TerrainSurface::Ceiling(h)
            })
        } else {
            None
        };
        (prev_y, prev_d) = (y, d);
        hit
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::water::{Span, WaterTerrain};
    use glam::{IVec2, Vec2};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use HeightQuery::*;
    use TerrainSurface::*;

    // An old height-only generator, unchanged.
    struct Downs;
    impl WorldGenerator for Downs {
        fn height(&self, x: f32, z: f32) -> f32 {
            x - z
        }
    }

    // One extruded arch. At its centre the old ground is 3 m, the
    // underside 47 m and the path over it 60 m. Beyond the piers there
    // is only ground. No special-case surface query or collision mesh.
    #[derive(Default)]
    struct Bridge(AtomicUsize);

    impl WorldGenerator for Bridge {
        fn height(&self, _: f32, _: f32) -> f32 {
            self.0.fetch_add(1, Ordering::Relaxed);
            3.
        }
        fn density(&self, p: Vec3, ground: f32) -> f32 {
            let outer = (14. - p.x.abs()).min(8. - p.z.abs()).min(60. - p.y);
            let opening = (9. - p.x.abs()).min(47. - p.y - p.x * p.x * 0.1);
            (ground - p.y).max(outer.min(-opening))
        }
        fn solid_above(&self, min: Vec2, max: Vec2) -> Option<f32> {
            (min.x < 14. && max.x > -14. && min.y < 8. && max.y > -8.).then_some(60.)
        }
    }

    #[test]
    fn old_generators_and_callers_keep_their_height() {
        let g: &dyn WorldGenerator = &Downs;
        assert_eq!(g.height(1., 3.25), -2.25);
        assert_eq!(g.height_with(1., 3.25, HeightQuery::default()), Some(-2.25));
        assert_eq!(
            g.height_with(1., 3.25, FloorBelow { y: 1., reach: 5. }),
            Some(-2.25)
        );
        assert_eq!(
            g.height_with(1., 3.25, FloorBelow { y: 1., reach: 3. }),
            None
        );
        assert_eq!(
            g.height_with(1., 3.25, CeilingAbove { y: 0., reach: 5. }),
            None
        );
    }

    #[test]
    fn bridge_floor_and_roof_share_one_column_with_water() {
        let bridge = Bridge::default();
        let g: &dyn WorldGenerator = &bridge;
        let c = TerrainColumn::new(g, 0., 0.);
        assert_eq!(c.height_with(Base), Some(3.));
        assert_eq!(c.height_with(Topmost { min: 0., max: 80. }), Some(60.));
        assert_eq!(c.height_with(FloorBelow { y: 6., reach: 3. }), Some(3.));
        assert_eq!(c.height_with(CeilingAbove { y: 6., reach: 41. }), Some(47.));
        assert_eq!(
            c.height_with(ClosestFloor {
                y: 31.5,
                reach: 32.
            }),
            Some(3.)
        );
        assert_eq!(c.height_with(ClosestFloor { y: 59., reach: 3. }), Some(60.));
        assert_eq!(
            c.surfaces(3., 60., 0.5).collect::<Vec<_>>(),
            [Floor(3.), Ceiling(47.), Floor(60.)]
        );
        assert_eq!(bridge.0.load(Ordering::Relaxed), 1);
        let mut spans = Vec::new();
        super::super::GenShape { gen: g }.column(0., 0., 0., 80., &mut spans);
        assert_eq!(bridge.0.load(Ordering::Relaxed), 2);
        assert_eq!(
            spans,
            [
                Span {
                    floor: 3.,
                    ceil: 47.
                },
                Span {
                    floor: 60.,
                    ceil: f32::INFINITY
                }
            ]
        );
        assert_eq!(
            g.height_with(12., 0., FloorBelow { y: 10., reach: 9. }),
            None
        );
        assert_eq!(
            g.height_with(16., 0., Topmost { min: 0., max: 80. }),
            Some(3.)
        );
    }

    #[test]
    fn distant_arch_preserves_the_window_across_tile_levels() {
        use super::super::{build_far, FarTileKey, StreamSettings};
        let bridge = Bridge::default();
        let tile = |x, level, far_cells| {
            build_far(
                &bridge,
                &StreamSettings {
                    far_cells,
                    ..Default::default()
                },
                FarTileKey { x, z: 0, level },
            )
        };
        let empty = tile(1, 0, 8);
        assert!(empty.max.y < 3.);
        assert_eq!(bridge.0.load(Ordering::Relaxed), 11 * 11);
        let edge = |x, level, n: usize| {
            let mesh = tile(x, level, n);
            let base = (n + 1) * (n + 1) + 4 * (n + 1);
            let position = |i: usize| {
                let v = &mesh.vertices[i * 5..];
                mesh.origin
                    + Vec3::new(
                        f32::from_bits(v[0]),
                        f32::from_bits(v[1]),
                        f32::from_bits(v[2]),
                    )
            };
            assert_eq!(mesh.max.y, 60.);
            let mut seam = Vec::new();
            for i in base..mesh.vertex_count() {
                let p = position(i);
                assert_eq!(mesh.vertices[i * 5 + 4] >> 16, 32767, "base paint on rock");
                if p.x.abs() < 0.001 && p.z >= 0. {
                    seam.push(((p.y * 100.).round() as i32, (p.z * 100.).round() as i32));
                    assert!(p.y >= 46.99, "filled the opening at {p:?}");
                }
            }
            // An unbroken roof with outward normals on both sides, even
            // when the height grid is much coarser than the opening.
            assert!(seam.contains(&(4700, 0)) && seam.contains(&(6000, 0)));
            let mut up = false;
            let mut down = false;
            for tri in mesh.indices[(n * n * 6 + 24 * n)..].chunks_exact(3) {
                let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| position(i as usize));
                if [a, b, c].iter().all(|p| p.y == 60.) {
                    up = true;
                    assert!((b - a).cross(c - a).y > 0.);
                }
                if [a, b, c]
                    .iter()
                    .all(|p| p.x.abs() <= 4.1 && p.z.abs() <= 4.1 && p.y < 48.)
                {
                    down = true;
                    assert!((b - a).cross(c - a).y < 0.);
                }
            }
            assert!(up && down);
            // At a near/far transition the final surface-net cell can
            // stop short of the plane. Both sides need real overlap.
            let reaches = (base..mesh.vertex_count()).any(|i| {
                let p = position(i);
                (if x < 0 { p.x } else { -p.x }) > 4. && p.y > 50.
            });
            assert!(reaches, "gap at the last voxel column");
            seam.sort();
            seam
        };
        assert_eq!(edge(-1, 0, 32), edge(0, 4, 8));
    }

    #[test]
    fn limits_are_not_surfaces() {
        let bridge = Bridge::default();
        let c = TerrainColumn::new(&bridge, 0., 0.);
        assert_eq!(c.height_with(FloorBelow { y: 3., reach: 0. }), Some(3.));
        assert_eq!(c.height_with(CeilingAbove { y: 47., reach: 0. }), Some(47.));
        assert_eq!(c.height_with(CeilingAbove { y: 3., reach: 0. }), None);
        assert_eq!(c.height_with(FloorBelow { y: 47., reach: 0. }), None);
        for (min, max, step) in [
            (4., 46., 0.5),
            (9., 8., 0.5),
            (0., 70., 0.),
            (0., 70., f32::NAN),
            (0., f32::INFINITY, 1.),
            (-1e8, 1e8, 1.),
        ] {
            assert!(c.surfaces(min, max, step).next().is_none());
        }
    }

    #[test]
    #[ignore = "full"]
    fn generated_voxels_include_the_bridge_deck_and_the_opening() {
        let settings = crate::stream::StreamSettings {
            voxel_lod: 0,
            ..Default::default()
        };
        let bridge = Bridge::default();
        let chunks = super::super::build_block(&bridge, &settings, IVec2::ZERO);
        let (_, upper) = chunks.iter().find(|(k, _)| k.y == 1).expect("upper span");
        let n = crate::volume::CHUNK_SIZE as usize + 1;
        let at = |y: usize| upper[(y - 32) * n * n];
        assert!(at(40) < 0. && at(50) > 0. && at(62) < 0.);
        for y in [46, 47, 48, 59, 60, 61] {
            assert_eq!(at(y).to_bits() & 3, 1, "base paint at {y}");
        }
        let away = super::super::build_block(&bridge, &settings, IVec2::new(4, 4));
        assert!(away.iter().all(|(k, _)| k.y < 1));
    }
}
