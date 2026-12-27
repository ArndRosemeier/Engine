//! What a generator costs and what it makes, kind by kind, at one place.
//!
//! A change that only makes a [`WorldGenerator`] faster must leave its land
//! as it was: compare the fingerprints of two builds, then the seconds.
use super::{build_block, build_far, build_tile, Tile, WorldStream};
use crate::error::EngineResult;
use crate::platform::time::Instant;
use crate::voxel_terrain::{FarTileKey, FarTileMesh};
use crate::world::World;
use glam::{IVec2, Vec2};
use std::hash::{Hash, Hasher};

/// One kind of work in a [`WorldStream::survey`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurveyPart {
    /// "voxel blocks", "far tiles", "tiles", "paint" or "cover".
    pub kind: &'static str,
    /// Jobs done (for "paint" and "cover": points asked).
    pub jobs: usize,
    /// Seconds they took one after the other on one thread.
    pub seconds: f32,
    /// A hash of everything they made: the same land gives the same number.
    pub fingerprint: u64,
}

/// Points along one side of the squares "paint" and "cover" ask for, and
/// metres between them: close by as the maps round the player are laid, and
/// far apart as the coarse ones are.
const GRIDS: [(i32, f32); 2] = [(80, 0.5), (56, 24.0)];
/// Levels of far tile surveyed.
const FAR_LEVELS: u8 = 5;

type Print = rustc_hash::FxHasher;

fn floats(print: &mut Print, values: impl IntoIterator<Item = f32>) {
    for v in values {
        v.to_bits().hash(print);
    }
}

fn tile_print(print: &mut Print, tile: &Tile) {
    let mut models: Vec<_> = tile.models.iter().collect();
    models.sort_by_key(|(id, _)| **id);
    for (id, places) in models {
        id.hash(print);
        for p in places {
            floats(print, p.to_matrix().to_cols_array());
            format!("{:?}", p.tint).hash(print);
        }
    }
    for m in &tile.meshes {
        floats(print, m.place.to_matrix().to_cols_array());
        m.solid.is_some().hash(print);
    }
    (tile.lamps.len(), tile.effects.len()).hash(print);
    for (_, place) in &tile.bodies {
        floats(print, place.to_matrix().to_cols_array());
    }
    for s in &tile.solids {
        format!("{s:?}").hash(print);
    }
}

fn far_print(print: &mut Print, mesh: &FarTileMesh) {
    mesh.vertices.hash(print);
    mesh.indices.hash(print);
    if let Some(water) = &mesh.water {
        floats(print, water.vertices.iter().flatten().copied());
        water.indices.hash(print);
    }
}

impl WorldStream {
    /// Make some of each kind of land round `centre` on the calling thread,
    /// time it and take its fingerprint. Nothing is put into the world.
    /// `tiles` is how many populated tiles to make (from the middle one out
    /// along +X). For tools and tests: it takes seconds.
    pub fn survey(&self, centre: Vec2, tiles: usize) -> EngineResult<Vec<SurveyPart>> {
        let gen = &*self.gen;
        let settings = &self.settings;
        let mut parts = Vec::new();
        let mut part = |kind, work: &mut dyn FnMut(&mut Print) -> EngineResult<usize>| {
            let mut print = Print::default();
            let start = Instant::now();
            let jobs = work(&mut print)?;
            parts.push(SurveyPart {
                kind,
                jobs,
                seconds: start.elapsed().as_secs_f32(),
                fingerprint: print.finish(),
            });
            EngineResult::Ok(())
        };
        let tile_of = |size: f32| (centre / size).floor().as_ivec2();
        part("voxel blocks", &mut |print| {
            for (key, samples) in build_block(gen, settings, tile_of(settings.block_size())) {
                key.hash(print);
                floats(print, samples);
            }
            Ok(1)
        })?;
        part("far tiles", &mut |print| {
            for level in 0..FAR_LEVELS {
                let at = tile_of(settings.block_size() * (1u32 << level) as f32);
                let key = FarTileKey {
                    level,
                    x: at.x + 1,
                    z: at.y,
                };
                far_print(print, &build_far(gen, settings, key));
            }
            Ok(FAR_LEVELS as usize)
        })?;
        part("tiles", &mut |print| {
            let at = tile_of(settings.tile_size);
            for k in 0..tiles {
                let coord = at + IVec2::new(k as i32, 0);
                tile_print(print, &build_tile(gen, coord, settings.tile_size)?);
            }
            Ok(tiles)
        })?;
        let points = || {
            GRIDS.into_iter().flat_map(|(n, step)| {
                (0..n * n).map(move |i| {
                    let cell = Vec2::new((i % n - n / 2) as f32, (i / n - n / 2) as f32);
                    centre + cell * step
                })
            })
        };
        part("paint", &mut |print| {
            floats(print, points().flat_map(|p| gen.paint(p.x, p.y)));
            Ok(points().count())
        })?;
        part("cover", &mut |print| {
            for Vec2 { x, y: z } in points() {
                floats(print, [gen.height(x, z), gen.grain(x, z), gen.wild(x, z)]);
                floats(print, gen.water_level(x, z));
                floats(
                    print,
                    gen.ground_cover(x, z)
                        .into_iter()
                        .flat_map(|c| [c.green, c.soil, c.snow_line]),
                );
            }
            Ok(points().count())
        })?;
        Ok(parts)
    }

    /// See [`World::lay_stream_tiles`].
    pub(crate) fn lay_tiles(
        &mut self,
        world: &mut World,
        centre: Vec2,
        reach: f32,
    ) -> EngineResult<()> {
        for coord in self.tiles.keys().copied().collect::<Vec<_>>() {
            self.unload_tile(world, coord);
        }
        let size = self.settings.tile_size;
        let lo = ((centre - reach) / size).floor().as_ivec2();
        let hi = ((centre + reach) / size).floor().as_ivec2();
        let coords: Vec<IVec2> = (lo.y..=hi.y)
            .flat_map(|z| (lo.x..=hi.x).map(move |x| IVec2::new(x, z)))
            .collect();
        let gen = &*self.gen;
        let tiles = crate::parallel::build_all(&coords, |&c| build_tile(gen, c, size))?;
        for (coord, tile) in coords.into_iter().zip(tiles) {
            let resident = self.install_tile(world, tile);
            self.tiles.insert(coord, resident);
        }
        self.errors.pop().map_or(Ok(()), Err)
    }
}
