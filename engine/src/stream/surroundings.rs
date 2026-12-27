//! What a stream has made round one place, for the next start there.
use super::*;
use crate::shared::Shared;

/// The voxel chunks of a block, each with its samples.
type Chunks = Vec<(IVec3, Shared<f32>)>;

/// The land round one place as a stream made it: voxel blocks, far ground,
/// and the maps of grass, paint and the land's top. It is what a start at
/// that place would make first, so a game that keeps it on disk (it is
/// `Keep`, see `engine_shelf`) shows the ground at once when it opens there
/// again. What the player dug is not in it, nor what a generator sets down
/// on its tiles.
///
/// It is only good for the same generator over the same land: say so in the
/// print it is kept with.
#[derive(Clone, engine_shelf::Keep)]
pub struct Surroundings {
    blocks: Vec<(IVec2, Chunks)>,
    far: Vec<(FarTileKey, usize, Arc<FarTileMesh>)>,
    /// Round the focus and the far sward's, with where each was made round
    /// and how far it reaches.
    ground: [Option<(Vec2, f32, Arc<GroundMap>)>; 2],
    beach: Option<f32>,
    paint: [Option<(Vec2, Arc<PaintMap>)>; 2],
    land_top: Option<(Vec2, u32, Option<Arc<crate::ground_map::LandTop>>)>,
}

/// The levels of the grass maps that follow the focus.
const GROUND_LEVELS: [usize; 2] = [0, 2];

impl WorldStream {
    /// What stands round the focus now, once all of it does. `None`: not
    /// yet, or the land under it has changed and is being made again, or it
    /// is a round one. Cheap: the lists are shared.
    pub fn surroundings(&self, world: &World) -> Option<Surroundings> {
        let changing = !(self.outdated.is_empty() && self.overtaken.is_empty());
        if !self.is_ready() || changing || self.gen.round_ground().is_some() {
            return None;
        }
        let volume = world.voxel_terrain()?.volume();
        let per = IVec2::splat(1 << self.settings.voxel_lod);
        let mut blocks: std::collections::BTreeMap<[i32; 2], Vec<_>> = Default::default();
        for block in self.wanted_blocks(self.last_focus) {
            if self.blocks.contains(&block) {
                blocks.insert(block.to_array(), vec![]);
            }
        }
        for key in volume.chunk_keys() {
            let block = IVec2::new(key.x, key.z).div_euclid(per).to_array();
            if volume.is_edited(key) {
                blocks.remove(&block);
            }
        }
        for key in volume.chunk_keys() {
            let block = IVec2::new(key.x, key.z).div_euclid(per).to_array();
            if let (Some(chunks), Some(samples)) = (blocks.get_mut(&block), volume.samples(key)) {
                chunks.push((key, samples.clone()));
            }
        }
        for chunks in blocks.values_mut() {
            chunks.sort_by_key(|(key, _)| key.to_array());
        }
        // (An edited chunk that is put away belongs to no loaded block.)
        let mut far: Vec<_> = (self.far_wanted.iter())
            .filter_map(|k| {
                self.far_built
                    .get(k)
                    .map(|(n, mesh)| (*k, *n, mesh.clone()))
            })
            .collect();
        far.sort_by_key(|(key, ..)| *key);
        let grass = [world.ground_map(), world.ground_map_far()];
        let mut ground = [None, None];
        for ((slot, level), map) in ground.iter_mut().zip(GROUND_LEVELS).zip(grass) {
            // (A new map on its way: this one is of another centre.)
            let resting = !self
                .inflight
                .contains(&JobKey::Ground(self.ground_slot[level]));
            let at = self.ground_centre[level].filter(|_| resting);
            *slot = at.zip(map).map(|((c, half), map)| (c, half, map.clone()));
        }
        let mut paint = [None, None];
        for (level, slot) in paint.iter_mut().enumerate() {
            let resting = !self
                .inflight
                .contains(&JobKey::Paint(self.paint_slot[level]));
            let at = self.paint_centre[level].filter(|_| resting);
            *slot = at.zip(world.ground_paint()[level].clone());
        }
        let top = self.land_top_centre;
        let top = top.filter(|_| !self.inflight.contains(&JobKey::LandTop));
        Some(Surroundings {
            blocks: (blocks.into_iter())
                .map(|(b, chunks)| (IVec2::from(b), chunks))
                .collect(),
            far,
            ground,
            beach: self.ground_beach,
            paint,
            land_top: top.map(|(c, atlas)| (c, atlas, world.land_top().cloned())),
        })
    }

    /// Whether it rests: what stands stays, and nothing new is asked for.
    /// For the moment in which [`Surroundings`] are read from the disk.
    pub fn hold(&mut self, on: bool) {
        self.held = on;
    }

    /// Starts with what was made before ([`Self::surroundings`]) instead of
    /// making it. What the focus does not want of it goes again, and what
    /// it lacks is made as ever. For a stream that has nothing there yet:
    /// [`Self::hold`] it while they are read.
    pub fn take_up(&mut self, made: Surroundings) {
        self.held = false;
        for (block, chunks) in made.blocks {
            if !self.blocks.contains(&block) && !self.ready_blocks.iter().any(|(b, _)| *b == block)
            {
                let chunks = chunks
                    .into_iter()
                    .map(|(key, samples)| (key, samples.into_vec()));
                self.ready_blocks.push((block, chunks.collect()));
            }
        }
        for (key, cells, mesh) in made.far {
            self.far_built.entry(key).or_insert((cells, mesh));
        }
        self.ground_beach = made.beach;
        for (level, map) in GROUND_LEVELS.into_iter().zip(made.ground) {
            let coming = self
                .inflight
                .contains(&JobKey::Ground(self.ground_slot[level]));
            let Some((c, half, map)) = map.filter(|_| !coming) else {
                continue;
            };
            self.ground_centre[level] = Some((c, half));
            self.ground_pending[level] = Some(Arc::unwrap_or_clone(map));
        }
        for (level, map) in made.paint.into_iter().enumerate() {
            let coming = self
                .inflight
                .contains(&JobKey::Paint(self.paint_slot[level]));
            let Some((c, map)) = map.filter(|_| !coming) else {
                continue;
            };
            self.paint_centre[level] = Some(c);
            self.paint_pending[level] = Some(Arc::unwrap_or_clone(map));
        }
        let coming = self.inflight.contains(&JobKey::LandTop);
        if let Some((c, atlas, top)) = made.land_top.filter(|_| !coming) {
            self.land_top_centre = Some((c, atlas));
            self.land_top_pending = Some(top.map(Arc::unwrap_or_clone));
        }
    }
}
