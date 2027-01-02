//! World streaming: huge procedural worlds loaded around the camera.
//!
//! You write a [`WorldGenerator`]: the ground height (and, if you like, 3D
//! shape for caves and overhangs), and what stands on each tile of ground
//! (trees, rocks, buildings, lamps). [`WorldStream`] runs it on worker
//! threads around the camera and puts the results into the [`World`] a little
//! at a time, so moving never stalls a frame:
//!
//! - **Diggable ground near the camera.** Voxel terrain in square blocks
//!   around the focus, generated from your height and shape. Digging and
//!   building work as usual, and edits are kept when a block unloads and come
//!   back when you return (and go into save files).
//! - **Ground to the horizon.** Beyond the voxels, height-field tiles in a
//!   quadtree grow coarser with distance. Sparse meshes keep elevated rock
//!   visible. The same shader draws both near and far terrain.
//! - **Things on the ground.** [`WorldGenerator::populate`] fills one tile at
//!   a time. Models you place there are drawn with per-instance LOD, in the
//!   same GPU batches for every tile.
//! - **Water.** With [`WorldGenerator::water_level`], a water simulation
//!   window follows the camera and fills seas, lakes and rivers as you go,
//!   rivers flowing through it; further off, water above the sea is drawn
//!   as still sheets on the far ground.
//!
//! GI, shadows, physics (the ground near moving bodies), navigation and the
//! water read the streamed voxel terrain like any other.
//!
//! ```no_run
//! use engine::prelude::*;
//! use engine::stream::{StreamSettings, Tile, WorldGenerator, WorldStream};
//!
//! struct Hills {
//!     noise: Noise,
//!     oak: LodId,
//! }
//!
//! impl WorldGenerator for Hills {
//!     fn height(&self, x: f32, z: f32) -> f32 {
//!         self.noise.fbm2(x * 0.002, z * 0.002, 5, 2.0, 0.5) * 120.0
//!     }
//!
//!     fn populate(&self, tile: &mut Tile) -> EngineResult<()> {
//!         let (min, max) = (tile.min(), tile.max());
//!         let places = Scatter::new(tile.seed())
//!             .rect(min.x, min.y, max.x, max.y)
//!             .spacing(9.0)
//!             .on_ground(|x, z| self.height(x, z))
//!             .places()?;
//!         tile.place_all(self.oak, places);
//!         Ok(())
//!     }
//! }
//!
//! fn main() -> EngineResult<()> {
//!     Engine::run("hills", |world, frame| {
//!         if frame.first {
//!             // A model spawned with no places is a template the tiles copy.
//!             let oak = world.spawn_lod(tree_model(TreeSpecies::Oak, 0)?.lod_levels())?;
//!             let generator = Hills { noise: Noise::new(7), oak };
//!             world.set_stream(Some(WorldStream::new(generator, StreamSettings::default())))?;
//!             world.prepare_stream(10.0); // ground under the camera first
//!         }
//!         Ok(())
//!     })
//! }
//! ```

use crate::ease::{ease, smoothstep as smooth};
use crate::error::{EngineError, EngineResult};
use crate::fast_map::{HashMap, HashSet};
use crate::ground_map::GroundMap;
use crate::ground_paint::PaintMap;
use crate::lamps::{Lamp, LampId};
use crate::landform::{CliffFace, CLIFF_FACE_MAX_DEPTH_M};
use crate::lands::{LandId, Pose};
use crate::lod::LodId;
use crate::mesh::{BuiltMesh, Mesh};
use crate::place::Place;
use crate::platform::time::Instant;
use crate::volume::{EditedChunk, Volume, VolumeSource, CHUNK_SIZE};
use crate::voxel_terrain::{FarTileKey, FarTileMesh, GroundCover, VoxelTerrain};
use crate::world::{EntityId, World};
use glam::{IVec2, IVec3, Vec2, Vec3};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;

mod column;
mod far_edges;
pub(crate) mod far_relief;
mod far_rock;
mod foliage;
mod round_land;
mod surroundings;
mod survey;
pub(crate) use column::crossings;
pub use column::{HeightQuery, TerrainColumn, TerrainSurface};
pub use foliage::FarFoliage;
pub use surroundings::Surroundings;
pub use survey::SurveyPart;

/// Your world: its ground and what stands on it. Called on worker threads,
/// so it must be cheap to share (`Send + Sync`) and the same input must give
/// the same output (tiles are rebuilt whenever you come back).
pub trait WorldGenerator: Send + Sync + 'static {
    /// Ground height in metres at a point. Drawn to the horizon, and the
    /// base of [`Self::density`].
    fn height(&self, x: f32, z: f32) -> f32;

    /// Search this generator's terrain before voxel edits, local cliff
    /// displacement and placed objects. The default query reads [Self::height].
    /// Returns None for a missing surface or an invalid range. See
    /// [TerrainColumn::surfaces] for precision and sampling limits.
    fn height_with(&self, x: f32, z: f32, query: HeightQuery) -> Option<f32> {
        TerrainColumn::new(self, x, z).height_with(query)
    }

    /// Solid (positive) or open (negative) at `p`, in metres; `ground` is
    /// [`Self::height`] at `p`. Override for caves, overhangs and arches; the
    /// default is plain ground. Near voxels use it everywhere. Distant tiles
    /// also sample it above ground wherever [Self::solid_above] reports rock.
    fn density(&self, p: Vec3, ground: f32) -> f32 {
        ground - p.y
    }

    /// [`Self::density`] where a cliff's face stands out of the land
    /// ([`Self::cliff_face`]): the land's surface is at `face` there (never
    /// under `ground`, which is still [`Self::height`] at `p`). Override it
    /// when `density` measures anything from the ground (a bed so many
    /// metres over the land): the default takes the face for the ground,
    /// which lifts all of that by as much as the face stands out.
    fn density_on_face(&self, p: Vec3, ground: f32, face: f32) -> f32 {
        let _ = ground;
        self.density(p, face)
    }

    /// Rock on the steep ground at a point: beds and jointed blocks that
    /// stand out of the face (see [`CliffFace`]), or `None` (the default)
    /// to keep steep ground as smooth as its height. Asked once per voxel
    /// column, only where the ground near the camera is steep; the voxels
    /// there push the face out by [`CliffFace::relief`], so a gorge or a
    /// cliff gets ledges and blocks in its own painted rock, solid to walk
    /// against. Far ground (beyond the voxels) stays smooth.
    fn cliff_face(&self, x: f32, z: f32) -> Option<CliffFace> {
        let _ = (x, z);
        None
    }

    /// The lowest height [`Self::density`] opens anything under the
    /// rectangle `min` to `max` (x and z): the floor of the deepest cave
    /// there, or `None` when nothing is carved. The rock is generated down
    /// to it, however far that is below the ground, so a cave under a hill
    /// or a cliff keeps its walls: [`StreamSettings::voxel_below`] alone
    /// counts from the lowest ground of a column, which only reaches a cave
    /// hanging a known depth under level land.
    fn carved_below(&self, min: Vec2, max: Vec2) -> Option<f32> {
        let _ = (min, max);
        None
    }

    /// The height under which a point is shut off from the sky: no sun, no
    /// sky light and no daylight haze reach it, and the ground there is
    /// painted as under the land ([`crate::ground_map::LandTop`]). The
    /// default is [`Self::height`], which is right for caves carved under
    /// the ground. A generator whose [`Self::density`] roofs a place over
    /// the ground (a tunnel through a block, a natural bridge wide enough
    /// to be dark under) returns the top of that roof there: without it the
    /// sun's shadow maps alone darken such a place, a few dozen metres
    /// round the camera, and daylight stands in the far end of every
    /// tunnel. Leave a ledge that merely overhangs out of it: the ground
    /// under one is lit from the side. Asked on a worker for the land round
    /// the camera, where [`Self::carved_below`] or [`Self::solid_above`]
    /// report something.
    fn land_top(&self, x: f32, z: f32) -> f32 {
        self.height(x, z)
    }

    /// [`Self::height`] for land drawn from afar in cells `cell_m` metres
    /// wide. A cliff that stands within less than two cells comes out folded
    /// there, as some corners meet its top and others its foot: let it lean
    /// over about three here. Keep everything else as `height` has it, or the
    /// land changes as one comes near.
    fn far_height(&self, x: f32, z: f32, _cell_m: f32) -> f32 {
        self.height(x, z)
    }

    /// Highest solid added by [Self::density] in this horizontal rectangle.
    /// Expands near voxel generation by up to 2 km and preserves additions
    /// on far tiles. Return None outside the feature. A conservative, tight
    /// bound keeps empty regions cheap at every level of the quadtree.
    fn solid_above(&self, _min: Vec2, _max: Vec2) -> Option<f32> {
        None
    }

    /// Put things on one tile of ground: models (with LOD), meshes, lamps.
    /// See [`Tile`]. Runs on a worker thread whenever the tile comes into
    /// range, so it may take a while; keep it deterministic.
    fn populate(&self, tile: &mut Tile) -> EngineResult<()> {
        let _ = tile;
        Ok(())
    }

    /// The ocean, if the world has one: its level and swell. It is drawn
    /// out to the horizon, and the water window around the camera opens
    /// onto it.
    fn sea(&self) -> Option<crate::water::Sea> {
        None
    }

    /// Surface height of the water (sea, lake or river) at a point, or
    /// `None` for dry land. The water window fills open ground below it and
    /// lets it flow: a river whose level steps down runs over the step as a
    /// fall, fed through the window's edge and by [`Self::water_sources`].
    /// Beyond the window, water above the sea is drawn as still sheets at
    /// this level to the horizon. Defaults to the sea level everywhere.
    fn water_level(&self, x: f32, z: f32) -> Option<f32> {
        let _ = (x, z);
        self.sea().map(|s| s.level)
    }

    /// How wide the water at a point is, metres, where it is narrow: a
    /// brook two metres across. Land drawn too coarsely to hold it (beyond
    /// the water window, further out the coarser) leaves it out, where it
    /// would show as a row of dashes. Defaults to wide water everywhere.
    fn water_width(&self, x: f32, z: f32) -> f32 {
        let _ = (x, z);
        f32::INFINITY
    }

    /// True for a permanent channel whose ordinary depth belongs to the
    /// landscape. Called only on wet, sky-facing cells when building a
    /// window. Current still follows the slope. Added water can flood or
    /// drain. Leave false for lakes, sluices and dammable streams.
    fn perennial_channel(&self, _x: f32, _z: f32, _level: f32) -> bool {
        false
    }

    /// Springs inside a rectangle of ground (`min` to `max`, x and z): where
    /// water rises and how much, in cubic metres a second. They feed the
    /// rivers of the water window around the camera; without one a river
    /// whose head lies inside the window runs dry. Keep them few (at most 64
    /// run at once) and the same every time for the same ground.
    fn water_sources(&self, min: Vec2, max: Vec2) -> Vec<crate::water::WaterSource> {
        let _ = (min, max);
        Vec::new()
    }

    /// The round place this is the ground of ([`WorldStream::round`]).
    #[doc(hidden)]
    fn round_ground(&self) -> Option<&dyn crate::round::RoundGenerator> {
        None
    }

    /// What grows on the ground at a point: how green it is (grass, or the
    /// bare dry ground of deserts, steppe and scree) and where the snow line
    /// lies. `None` (the default) is grass everywhere and no snow. Answer
    /// `Some` everywhere or `None` everywhere. The dry ground's colour is
    /// [`VoxelTerrain::with_dry_ground`], through [`WorldStream::with_terrain`].
    fn ground_cover(&self, x: f32, z: f32) -> Option<GroundCover> {
        let _ = (x, z);
        None
    }

    /// Optional distant foliage. Called on far tile workers, never per
    /// frame. Use world coordinates so neighbouring tiles agree at seams.
    /// Height and green reuse the ground samples before skirts or sinking.
    /// Green defaults to one if there is no ground cover. Submerged samples
    /// are skipped using the water levels already collected for this tile.
    fn far_foliage(&self, x: f32, z: f32, height: f32, green: f32) -> Option<FarFoliage> {
        let _ = (x, z, height, green);
        None
    }

    /// The plants too small to be drawn from afar (bushes, flowers, tufts)
    /// at a point, as they look from there: their mean **linear** colour,
    /// the share of the ground they cover and how high they stand. Where
    /// they are no longer drawn one by one the ground wears their colour
    /// and flat tufts of it stand on it. `None` (the default) is grass
    /// alone. Name the same plants, in the same amounts, as
    /// [`Self::populate`] lays, or the land changes as one walks up to it.
    /// Called on workers, for the wide ground map; past that (300 m)
    /// [`Self::far_foliage`] with no height carries the same on.
    fn low_cover(&self, x: f32, z: f32, height: f32, green: f32) -> Option<FarFoliage> {
        let _ = (x, z, height, green);
        None
    }

    /// Ripe grain standing on the ground at a point (barley, wheat, rye):
    /// 0 none (the default) to 1 a full field. Where it stands, the grass
    /// blades near the camera ([`VoxelTerrain::with_grass`]) grow as tall,
    /// thin golden stalks. Give the field dry ground (a low `green` in
    /// [`ground_cover`](Self::ground_cover)) so it is golden from afar too.
    fn grain(&self, x: f32, z: f32) -> f32 {
        let _ = (x, z);
        0.0
    }

    /// Uncut ground at a point: 0 (the default) grazed or mown, 1 left wild.
    /// Where it is wild the grass blades near the camera
    /// ([`VoxelTerrain::with_grass`]) grow twice as long, with seed heads,
    /// and the wildflowers ([`VoxelTerrain::with_flowers`]) stand in them
    /// as real flowers: verges, field margins, the foot of walls.
    fn wild(&self, x: f32, z: f32) -> f32 {
        let _ = (x, z);
        0.0
    }

    /// How much of each ground texture set covers a point (see
    /// [`crate::ground_paint`] and [`VoxelTerrain::with_ground_layers`]),
    /// in the order the sets were given: each 0..1, together at most 1
    /// (more is scaled down). Where they add up to less than 1, the rest is
    /// the terrain's procedural ground; all 0 (the default) is that ground
    /// alone. Called for many points on worker threads: keep it cheap.
    fn paint(&self, x: f32, z: f32) -> [f32; crate::ground_paint::MAX_GROUND_LAYERS] {
        let _ = (x, z);
        [0.0; crate::ground_paint::MAX_GROUND_LAYERS]
    }

    /// Whether this world has water at all (skips the water window when
    /// false). Defaults to having a sea, or water at the origin.
    fn has_water(&self) -> bool {
        self.sea().is_some() || self.water_level(0.0, 0.0).is_some()
    }
}

/// How far and how fine a [`WorldStream`] loads.
#[derive(Clone, Debug)]
pub struct StreamSettings {
    /// Edge of one voxel in metres (diggable ground resolution).
    pub voxel_size: f32,
    /// Coarsest voxel level of detail: one voxel block is
    /// `32 * 2^voxel_lod` voxels across (128 m with the defaults).
    pub voxel_lod: u32,
    /// Voxel blocks loaded in each direction around the camera's block
    /// (1: a 3 x 3 square). One more ring is kept before unloading.
    pub voxel_blocks: u32,
    /// Voxels are generated from this far below the lowest ground of a
    /// column to this far above the highest; widen for caves and overhangs.
    pub voxel_below: f32,
    pub voxel_above: f32,
    /// How far the ground is drawn, in metres.
    pub view_distance: f32,
    /// Far tiles are split while closer than `far_detail` times their size:
    /// higher draws more detail further out.
    pub far_detail: f32,
    /// Cells along one side of a far tile.
    pub far_cells: usize,
    /// Edge of one populated tile, in metres.
    pub tile_size: f32,
    /// Tiles are populated out to this distance, in metres. Models with a
    /// finite range finish fading by this distance, even at high LOD bias.
    pub content_distance: f32,
    /// Around each far view (the far side of an open portal, see
    /// [`World::far_views`]): how far the ground is drawn, and how far its
    /// tiles are populated, in metres. Kept short: a view through a
    /// doorway needs the land near it, not the horizon.
    pub far_view_distance: f32,
    pub far_view_content: f32,
    /// Water simulation window edge (metres) and cell size.
    pub water_window: f32,
    pub water_cell: f32,
    /// Worker threads for generation (0: all cores but two).
    pub threads: usize,
    /// Where the land ends: the lowest and the highest x and z there is
    /// ground at (infinite where it goes on), whole voxel blocks
    /// ([`Self::block_size`]). `None` (the default) is land without end.
    /// Past the edge nothing is drawn, grown or stood on, for the deck of a
    /// ring or a floating island; the cut itself is open, so a wall or a
    /// hull of the game's own belongs along it. The sea does not end there
    /// ([`WorldGenerator::sea`]): give such land lakes.
    pub land_within: Option<(Vec2, Vec2)>,
    /// Main-thread milliseconds per frame for putting finished work into
    /// the world. At least one item goes in each frame.
    pub install_budget_ms: f32,
}

impl Default for StreamSettings {
    fn default() -> Self {
        Self {
            voxel_size: 1.0,
            voxel_lod: 2,
            voxel_blocks: 1,
            voxel_below: 6.0,
            voxel_above: 6.0,
            view_distance: 6000.0,
            far_detail: 2.0,
            far_cells: 32,
            tile_size: 128.0,
            content_distance: 1200.0,
            far_view_distance: 1500.0,
            far_view_content: 400.0,
            water_window: 384.0,
            water_cell: 1.0,
            threads: 0,
            land_within: None,
            install_budget_ms: 2.0,
        }
    }
}

impl StreamSettings {
    fn validate(&self) -> EngineResult<()> {
        let bad = |what: &str| {
            Err(EngineError::InvalidValue(format!(
                "stream settings: {what}"
            )))
        };
        if !(self.voxel_size.is_finite() && self.voxel_size > 0.0) {
            return bad("voxel_size must be > 0");
        }
        if self.voxel_lod > crate::voxel_terrain::VOXEL_MAX_LOD {
            return bad("voxel_lod is above VOXEL_MAX_LOD");
        }
        if !(self.view_distance.is_finite() && self.view_distance > 0.0) {
            return bad("view_distance must be > 0");
        }
        if !(self.far_detail.is_finite() && self.far_detail >= 1.0) {
            return bad("far_detail must be >= 1");
        }
        if !(2..=256).contains(&self.far_cells) {
            return bad("far_cells must be within 2..=256");
        }
        if !(self.tile_size.is_finite() && self.tile_size >= 4.0) {
            return bad("tile_size must be >= 4 m");
        }
        if !(self.content_distance.is_finite() && self.content_distance >= 0.0) {
            return bad("content_distance must be >= 0");
        }
        if !(self.far_view_distance.is_finite()
            && self.far_view_distance >= 0.0
            && self.far_view_content.is_finite()
            && self.far_view_content >= 0.0)
        {
            return bad("far_view_distance and far_view_content must be >= 0");
        }
        if !(self.water_window.is_finite()
            && self.water_cell.is_finite()
            && self.water_cell > 0.0
            && self.water_window >= self.water_cell * 16.0)
        {
            return bad("water_window must be at least 16 water cells");
        }
        if let Some((min, max)) = self.land_within {
            let block = self.block_size();
            let whole = |v: f32| v.is_infinite() || (v / block).fract() == 0.0;
            if !min.cmplt(max).all() || ![min.x, min.y, max.x, max.y].into_iter().all(whole) {
                return bad("land_within must run from low to high in whole voxel blocks");
            }
        }
        if !(self.voxel_below >= 0.0 && self.voxel_above >= 0.0) {
            return bad("voxel_below and voxel_above must be >= 0");
        }
        Ok(())
    }

    /// Whether any of a square of ground lies on the land there is
    /// ([`Self::land_within`]).
    fn has_land(&self, coord: IVec2, size: f32) -> bool {
        self.land_within.is_none_or(|(min, max)| {
            let at = coord.as_vec2() * size;
            at.cmplt(max).all() && (at + size).cmpgt(min).all()
        })
    }

    /// Edge of one voxel block in metres.
    pub fn block_size(&self) -> f32 {
        self.voxel_size * CHUNK_SIZE as f32 * (1u32 << self.voxel_lod) as f32
    }
}

/// One tile of ground being populated by [`WorldGenerator::populate`].
pub struct Tile {
    coord: IVec2,
    min: Vec2,
    size: f32,
    models: HashMap<LodId, Vec<Place>>,
    meshes: Vec<TileMesh>,
    lamps: Vec<Lamp>,
    effects: Vec<crate::particles::ParticleEmitter>,
    solids: Vec<crate::solids::Solid>,
    hulls: Vec<crate::solids::hull::Shaped>,
    /// Exact bodies of placed models.
    bodies: Vec<(crate::physics::SolidMesh, Place)>,
}

struct TileMesh {
    built: BuiltMesh,
    /// The same, packed for the card here on the worker.
    packed: crate::render::gpu_mesh::PackedMesh,
    albedo: (
        Option<crate::mesh::AlbedoMap>,
        Option<crate::mesh::MaterialMaps>,
    ),
    place: Place,
    /// Its triangles to collide with, made ready here on the worker.
    solid: Option<EngineResult<crate::physics::SolidMesh>>,
}

impl Tile {
    fn new(coord: IVec2, size: f32) -> Self {
        Self {
            coord,
            min: coord.as_vec2() * size,
            size,
            models: HashMap::default(),
            meshes: Vec::new(),
            lamps: Vec::new(),
            effects: Vec::new(),
            solids: Vec::new(),
            hulls: Vec::new(),
            bodies: Vec::new(),
        }
    }

    /// Tile index on the tile grid.
    pub fn coord(&self) -> IVec2 {
        self.coord
    }

    /// Lowest corner (x, z) in metres.
    pub fn min(&self) -> Vec2 {
        self.min
    }

    /// Highest corner (x, z) in metres.
    pub fn max(&self) -> Vec2 {
        self.min + Vec2::splat(self.size)
    }

    pub fn centre(&self) -> Vec2 {
        self.min + Vec2::splat(self.size * 0.5)
    }

    pub fn size(&self) -> f32 {
        self.size
    }

    /// Whether `(x, z)` lies on this tile (min edge inclusive): place each
    /// thing on exactly one tile.
    pub fn contains(&self, x: f32, z: f32) -> bool {
        let max = self.max();
        x >= self.min.x && x < max.x && z >= self.min.y && z < max.y
    }

    /// A seed for this tile (the same every time it is built). Mix in your
    /// world seed for different worlds.
    pub fn seed(&self) -> u32 {
        let h = (self.coord.x as u32).wrapping_mul(0x9E37_79B1)
            ^ (self.coord.y as u32).wrapping_mul(0x85EB_CA77);
        let h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
        h ^ (h >> 12)
    }

    /// Place one instance of a model. `model` is a LOD set spawned with
    /// [`World::spawn_lod`] (no places needed): every tile's instances share
    /// its meshes and draw in the same batches.
    pub fn place(&mut self, model: LodId, place: Place) {
        self.models.entry(model).or_default().push(place);
    }

    pub fn place_all(&mut self, model: LodId, places: impl IntoIterator<Item = Place>) {
        self.models.entry(model).or_default().extend(places);
    }

    /// Spawn a one-off mesh (a building, a bridge). It is built on the
    /// worker thread.
    pub fn spawn(&mut self, mesh: Mesh, place: Place) {
        self.push_mesh(mesh, place, false);
    }

    /// Like [`Self::spawn`], with a fixed physics body of the exact mesh, so
    /// bodies and characters collide with it.
    pub fn spawn_solid(&mut self, mesh: Mesh, place: Place) {
        self.push_mesh(mesh, place, true);
    }

    fn push_mesh(&mut self, mesh: Mesh, place: Place, solid: bool) {
        let albedo = (mesh.albedo().cloned(), mesh.material_maps().cloned());
        let built = mesh.build();
        let solid = solid.then(|| crate::physics::SolidMesh::of_built(&built, place.to_matrix()));
        self.meshes.push(TileMesh {
            packed: crate::render::gpu_mesh::PackedMesh::new(&built),
            built,
            albedo,
            place,
            solid,
        });
    }

    /// Make something on the tile stop walkers: a trunk, a rock, a fence
    /// (see [`crate::solids`]). Models placed with [`Self::place`] are drawn
    /// only; give the ones a walker must not pass a solid:
    /// `tile.add_solid(Solid::trunk(&place, 0.4, 5.0))`. Thousands are
    /// cheap: a collider exists only while a body or character is near.
    pub fn add_solid(&mut self, solid: crate::solids::Solid) {
        self.solids.push(solid);
    }

    /// Like [`Self::add_solid`], with the true shape of the model set down at
    /// `place` for bodies and characters: for rocks, which lie half in the
    /// ground (see [`SolidHull`](crate::solids::hull::SolidHull)). `solid` is
    /// what movers without physics go round. As cheap as a post while nobody
    /// is near: `tile.add_hull(rock.solid(&place), &hull, place)`.
    pub fn add_hull(
        &mut self,
        solid: crate::solids::Solid,
        hull: &crate::solids::hull::SolidHull,
        place: Place,
    ) {
        self.hulls.push(crate::solids::hull::Shaped {
            stands_for: solid,
            hull: hull.clone(),
            place,
        });
    }

    /// Like [`Self::add_solid`], with the exact triangles of a model set
    /// down with [`Self::place`], for shapes that boxes would close (a rock
    /// one swims through). `solid` is made for the scale of `place`
    /// ([`SolidMesh::new`](crate::physics::SolidMesh::new)); places of one
    /// scale share it. It is always there, so keep it to a few big things.
    pub fn add_solid_mesh(&mut self, solid: crate::physics::SolidMesh, place: Place) {
        self.bodies.push((solid, place));
    }

    /// Add a lamp (street lamp, camp fire) that lives with the tile.
    pub fn add_lamp(&mut self, lamp: Lamp) {
        self.lamps.push(lamp);
    }

    /// Add a running particle emitter (chimney smoke, a waterfall's mist)
    /// that lives with the tile.
    pub fn add_effect(&mut self, emitter: crate::particles::ParticleEmitter) {
        self.effects.push(emitter);
    }

    /// A camp fire `size` metres across: flames, smoke, embers and its light.
    pub fn add_fire(&mut self, at: Vec3, size: f32) {
        use crate::particles::ParticleEmitter as E;
        self.effects.push(E::flames(at, size));
        self.effects.push(E::smoke(at, size));
        self.effects.push(E::embers(at, size));
        self.lamps.push(
            Lamp::fire(at + Vec3::Y * 0.5 * size)
                .intensity(5.0 * size.max(0.1).sqrt())
                .flicker(0.35),
        );
    }

    /// How many things the tile holds so far.
    pub fn len(&self) -> usize {
        self.models.values().map(Vec::len).sum::<usize>()
            + self.meshes.len()
            + self.lamps.len()
            + self.effects.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Counters for an overlay or a test. See [`WorldStream::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StreamStats {
    /// Voxel blocks resident, and chunks they hold.
    pub voxel_blocks: usize,
    pub voxel_chunks: usize,
    /// Edited chunks kept while their block is unloaded.
    pub stored_edits: usize,
    /// Far terrain tiles shown, and built ones held.
    pub far_shown: usize,
    pub far_built: usize,
    /// Populated tiles in the world, and things in them.
    pub tiles: usize,
    pub tile_things: usize,
    /// Jobs running on the workers, and finished ones waiting to go in.
    pub jobs: usize,
    pub waiting: usize,
    /// What went into the world this frame, and how long that took.
    pub installed: usize,
    pub install_ms: f32,
    /// Whether the water window is up.
    pub water: bool,
}

// ------------------------------------------------------------------ workers

enum JobOut {
    Block {
        block: IVec2,
        chunks: Vec<(IVec3, Vec<f32>)>,
    },
    Far {
        key: FarTileKey,
        cells: usize,
        mesh: Arc<FarTileMesh>,
    },
    Tile {
        coord: IVec2,
        tile: EngineResult<Tile>,
    },
    Water {
        centre: IVec2,
        water: Box<crate::water::Water>,
    },
    Ground {
        slot: usize,
        map: crate::ground_map::GroundMap,
    },
    LandTop {
        centre: Vec2,
        top: Option<crate::ground_map::LandTop>,
    },
    Paint {
        slot: usize,
        map: PaintMap,
    },
}

impl JobOut {
    /// The job this is the answer of.
    fn key(&self) -> JobKey {
        match self {
            JobOut::Block { block, .. } => JobKey::Block(*block),
            JobOut::Far { key, .. } => JobKey::Far(*key),
            JobOut::Tile { coord, .. } => JobKey::Tile(*coord),
            JobOut::Water { .. } => JobKey::Water,
            JobOut::Ground { slot, .. } => JobKey::Ground(*slot),
            JobOut::LandTop { .. } => JobKey::LandTop,
            JobOut::Paint { slot, .. } => JobKey::Paint(*slot),
        }
    }
}

/// Where a far paint map's outer one comes from ([`WorldStream::outer_paint`]).
enum OuterPaint {
    Kept(Arc<PaintMap>),
    /// Made with it, this far each way.
    Anew(f32),
}

/// Whether a map from `lo` to `hi` reaches `margin` metres past `at` on
/// every side.
fn holds(lo: Vec2, hi: Vec2, at: Vec2, margin: f32) -> bool {
    (at - lo).min(hi - at).min_element() >= margin
}

/// The paint maps (see crate::ground_paint): metres between samples, how
/// far each reaches from its centre, and how far the centre moves before it
/// is rebuilt. Near and far follow the focus; the third follows the first
/// far view (a portal's far end), so the land seen through it is painted.
const PAINT_LEVELS: [(f32, f32, f32); 3] =
    [(0.5, 128.0, 32.0), (6.0, 1536.0, 384.0), (1.0, 160.0, 40.0)];

/// The far paint map's outer one ([`PaintMap::outer`]): metres between
/// samples, the farthest it reaches from its centre, and how far the focus
/// moves before it is made again. It is made with the far map. Where it ends
/// inside the view, rock turns to its plain colours along a line one sees.
const PAINT_OUTER: (f32, f32, f32) = (48.0, 12_288.0, 1536.0);

/// The land's top for the lighting (see crate::ground_map::LandTop): how
/// far it reaches from its centre, metres between samples, and how far the
/// focus moves before it is made again.
const LAND_TOP_HALF: f32 = 512.0;
/// How far past the changed land [`WorldStream::refresh`] reaches, metres.
const REFRESH_MARGIN: f32 = 4.0;
/// The sea of the water window follows the tide in steps of this height, and
/// the window is built anew when it has moved by the second, metres.
const TIDE_STEP_M: f32 = 0.01;
const TIDE_ANEW_M: f32 = 0.35;
/// Faster than this, metres a second, the water window falls behind the eye by
/// a metre for each metre a second more, but never farther than the second.
const WATER_CALM_MPS: f32 = 150.0;
const WATER_BEHIND_M: f32 = 3000.0;
const LAND_TOP_CELL: f32 = 4.0;
const LAND_TOP_MOVE: f32 = 128.0;
/// Samples of the grass ground map, metres apart.
const GROUND_MAP_CELL: f32 = 0.5;
/// How far past the grass the ground map reaches. The map is made a little
/// ahead of a moving focus (see `GROUND_MAP_LEAD_S`) and rebuilt when the
/// focus has used up half of this margin on any side.
const GROUND_MAP_SLACK: f32 = 24.0;
/// Seconds of the focus's movement the grass map is centred ahead by: about
/// how long one takes to make, so it is ready where the focus will be.
const GROUND_MAP_LEAD_S: f32 = 1.5;
/// The coarse map of the sward's cover beyond the grass: metres between
/// samples, how far it reaches (at least), and how far the focus moves
/// before it is made again.
const GROUND_FAR_CELL: f32 = 4.0;
const GROUND_FAR_HALF: f32 = 384.0;
const GROUND_FAR_MOVE: f32 = 64.0;
/// How long a verify run waits for one stream job before it goes on without it.
const STEADY_WAIT: crate::platform::time::Duration =
    crate::platform::time::Duration::from_secs(120);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum JobKey {
    Block(IVec2),
    Far(FarTileKey),
    Tile(IVec2),
    Water,
    Ground(usize),
    Paint(usize),
    LandTop,
}

/// `ENGINE_STREAM_TRACE=1`: what each job of the workers took.
fn traced(job: JobKey, began: Instant) {
    if crate::env::flag("ENGINE_STREAM_TRACE", false) {
        eprintln!(
            "stream job: {:.1} ms {job:?}",
            began.elapsed().as_secs_f32() * 1000.0
        );
    }
}

/// The generator as a [`VolumeSource`]: density in voxels, columns sampled
/// once per (x, z).
struct GenSource {
    gen: Arc<dyn WorldGenerator>,
    voxel: f32,
}

impl VolumeSource for GenSource {
    fn density(&self, p: Vec3) -> f32 {
        self.gen.density(p, self.gen.height(p.x, p.z)) / self.voxel
    }

    fn fills_materials(&self) -> bool {
        true
    }

    fn fill(&self, origin: Vec3, step: f32, n: usize, out: &mut Vec<f32>) {
        let mut ground = Vec::with_capacity(n * n);
        for z in 0..n {
            for x in 0..n {
                let (px, pz) = (origin.x + x as f32 * step, origin.z + z as f32 * step);
                ground.push(self.gen.height(px, pz));
            }
        }
        let (wide, r) = wide_ground(&*self.gen, origin, step, n, &ground);
        let low = low_from_wide(&wide, n, r);
        let cliff = CliffColumns::find(&*self.gen, origin, step, n, &wide, r);
        fill_with_ground(
            &*self.gen,
            origin,
            step,
            n,
            &ground,
            &low,
            cliff.as_ref(),
            self.voxel,
            out,
        );
    }
}

/// The lowest ground within [`CLIFF_REACH_M`] of each of the `n` x `n`
/// columns from `origin` (`ground` holds theirs; the generator is asked for
/// the ring round them): a point under it is under the land on every side.
/// A separable min filter.
/// The ground heights of a column of chunks and [`CLIFF_REACH_M`] round
/// it (`INFINITY` where the generator has none), and that margin in cells.
#[cfg(test)]
fn low_ground(gen: &dyn WorldGenerator, origin: Vec3, step: f32, n: usize, ground: &[f32]) -> Low {
    let (wide, r) = wide_ground(gen, origin, step, n, ground);
    low_from_wide(&wide, n, r)
}

fn wide_ground(
    gen: &dyn WorldGenerator,
    origin: Vec3,
    step: f32,
    n: usize,
    ground: &[f32],
) -> (Vec<f32>, usize) {
    let r = (CLIFF_REACH_M / step).ceil().max(1.0) as usize;
    let m = n + 2 * r;
    let mut wide = vec![0.0f32; m * m];
    for z in 0..m {
        for x in 0..m {
            let (gx, gz) = (x as isize - r as isize, z as isize - r as isize);
            wide[z * m + x] = if gx >= 0 && gz >= 0 && (gx as usize) < n && (gz as usize) < n {
                ground[gz as usize * n + gx as usize]
            } else {
                let h = gen.height(origin.x + gx as f32 * step, origin.z + gz as f32 * step);
                if h.is_finite() {
                    h
                } else {
                    f32::INFINITY
                }
            };
        }
    }
    (wide, r)
}

/// The lowest ground beside each column, for each of [`BESIDE_CELLS`].
type Low = [Vec<f32>; BESIDE_CELLS.len()];

fn low_from_wide(wide: &[f32], n: usize, r: usize) -> Low {
    BESIDE_CELLS.map(|cells| low_within(wide, n, r, cells))
}

/// The lowest ground within `cells` of each column (`wide` reaches `r`
/// cells round them).
fn low_within(wide: &[f32], n: usize, r: usize, cells: usize) -> Vec<f32> {
    let m = n + 2 * r;
    let near = cells.min(r);
    let mut rows = vec![0.0f32; m * n];
    for z in 0..m {
        for x in 0..n {
            let mid = z * m + x + r;
            rows[z * n + x] = wide[mid - near..=mid + near]
                .iter()
                .copied()
                .fold(f32::INFINITY, f32::min);
        }
    }
    let mut low = vec![0.0f32; n * n];
    for z in 0..n {
        for x in 0..n {
            low[z * n + x] = (z + r - near..=z + r + near)
                .map(|k| rows[k * n + x])
                .fold(f32::INFINITY, f32::min);
        }
    }
    low
}

/// The columns of a chunk whose steep ground the generator dresses in
/// rock ([`WorldGenerator::cliff_face`]): each with its face, the way out
/// of the slope and how much of the face's relief applies there.
struct CliffColumns<'a> {
    wide: &'a [f32],
    r: usize,
    m: usize,
    origin: Vec2,
    step: f32,
    columns: Vec<Option<(CliffFace, Vec2, f32)>>,
    /// The highest ground a pushed-out face may read.
    top: f32,
}

/// Cells round a column whose slope sets its face's way out and weight.
const CLIFF_FACE_SPREAD: usize = 3;

impl<'a> CliffColumns<'a> {
    fn find(
        gen: &dyn WorldGenerator,
        origin: Vec3,
        step: f32,
        n: usize,
        wide: &'a [f32],
        r: usize,
    ) -> Option<Self> {
        let m = n + 2 * r;
        let k = CLIFF_FACE_SPREAD.min(r.saturating_sub(1));
        // Slope of each cell of the wide grid, rise per run.
        let mut grad = vec![Vec2::ZERO; m * m];
        let mut any = false;
        for z in 1..m - 1 {
            for x in 1..m - 1 {
                let (a, b) = (wide[z * m + x - 1], wide[z * m + x + 1]);
                let (c, d) = (wide[(z - 1) * m + x], wide[(z + 1) * m + x]);
                if !(a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite()) {
                    continue;
                }
                let g = Vec2::new(b - a, d - c) / (2.0 * step);
                any |= g.length() > 0.6;
                grad[z * m + x] = g;
            }
        }
        if !any || k == 0 {
            return None;
        }
        let mut columns = vec![None; n * n];
        let mut found = false;
        for z in 0..n {
            for x in 0..n {
                let (cx, cz) = (x + r, z + r);
                let steep = (cz - k..=cz + k)
                    .any(|j| (cx - k..=cx + k).any(|i| grad[j * m + i].length() > 0.6));
                if !steep {
                    continue;
                }
                let (px, pz) = (origin.x + x as f32 * step, origin.z + z as f32 * step);
                let Some(face) = gen.cliff_face(px, pz).filter(|f| f.amount > 0.0) else {
                    continue;
                };
                let (mut sum_w, mut sum_g, mut count) = (0.0f32, Vec2::ZERO, 0.0f32);
                for j in cz - k..=cz + k {
                    for i in cx - k..=cx + k {
                        let g = grad[j * m + i];
                        let w = smooth(face.min_slope, face.min_slope + 0.8, g.length());
                        sum_w += w;
                        sum_g += g.normalize_or_zero() * w;
                        count += 1.0;
                    }
                }
                let weight = (sum_w / count * 3.0).min(1.0);
                let out = -sum_g.normalize_or_zero();
                if weight > 0.0 && out != Vec2::ZERO {
                    columns[z * n + x] = Some((face, out, weight));
                    found = true;
                }
            }
        }
        if !found {
            return None;
        }
        let top = wide
            .iter()
            .copied()
            .filter(|h| h.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        Some(Self {
            wide,
            r,
            m,
            origin: Vec2::new(origin.x, origin.z),
            step,
            columns,
            top,
        })
    }

    /// The ground the voxel at `p` (column `x`, `z` of the chunk) stands
    /// on once its face is pushed out: the height up the slope by the
    /// face's relief there.
    fn ground(&self, column: usize, p: Vec3, ground: f32) -> f32 {
        let Some((face, out, weight)) = self.columns[column] else {
            return ground;
        };
        let push = (face.relief(p) * weight).min(CLIFF_FACE_MAX_DEPTH_M + 1.0);
        if push <= 0.0 {
            return ground;
        }
        // Up the slope (into the face) by the push.
        let q = (Vec2::new(p.x, p.z) - out * push - self.origin) / self.step
            + Vec2::splat(self.r as f32);
        let hi = (self.m - 1) as f32 - 1e-3;
        let (fx, fz) = (q.x.clamp(0.0, hi), q.y.clamp(0.0, hi));
        let (ix, iz) = (fx.floor() as usize, fz.floor() as usize);
        let (tx, tz) = (fx - ix as f32, fz - iz as f32);
        let at = |i: usize, j: usize| self.wide[j * self.m + i];
        let (a, b, c, d) = (
            at(ix, iz),
            at(ix + 1, iz),
            at(ix, iz + 1),
            at(ix + 1, iz + 1),
        );
        if !(a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite()) {
            return ground;
        }
        let h = (a + (b - a) * tx) * (1.0 - tz) + (c + (d - c) * tx) * tz;
        // Pushed out, never cut in.
        h.max(ground)
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_with_ground(
    gen: &dyn WorldGenerator,
    origin: Vec3,
    step: f32,
    n: usize,
    ground: &[f32],
    low: &Low,
    cliff: Option<&CliffColumns>,
    voxel: f32,
    out: &mut Vec<f32>,
) {
    out.clear();
    out.reserve(n * n * n);
    let inv = 1.0 / voxel;
    if let Some(round) = gen.round_ground() {
        for i in 0..n * n * n {
            let at = Vec3::new((i % n) as f32, (i / (n * n)) as f32, (i / n % n) as f32);
            let (d, bare) = round_land::sample(round, origin + at * step);
            let d = if d.is_finite() { d * inv } else { -1.0 };
            let material = if bare {
                crate::volume::MATERIAL_EXPOSED
            } else {
                0
            };
            out.push(crate::volume::pack_material(d, material));
        }
        return;
    }
    for y in 0..n {
        let py = origin.y + y as f32 * step;
        for z in 0..n {
            let pz = origin.z + z as f32 * step;
            for x in 0..n {
                let px = origin.x + x as f32 * step;
                let p = Vec3::new(px, py, pz);
                let own = ground[z * n + x];
                let g = cliff.map_or(own, |c| c.ground(z * n + x, p, own));
                let d = if g > own {
                    gen.density_on_face(p, own, g)
                } else {
                    gen.density(p, own)
                };
                let d = d * inv;
                let d = if d.is_finite() { d } else { -1.0 };
                // Caves (surfaces well under the ground height) are bare
                // rock and earth: no grass, no painted ground from above.
                // Under the ground on every side, that is: the foot of a
                // cliff (a mesa's face) lies far under the ground of the
                // column above it but level with the one beside it, and
                // keeps the land's paint. A mesh of every second or fourth
                // sample has its face's samples that much farther in.
                let cave = |i: usize| {
                    let below = CAVE_BELOW_M.max(BESIDE_CELLS[i] as f32 * step);
                    py < low[i][z * n + x] - below
                };
                // Above the base only a density addition can expose a
                // surface. Include air samples bordering the solid so the
                // vertex mask also covers the underside of a thin shelf.
                let raised = py > g + step && d > (g - py) * inv;
                let material = if raised || cave(2) {
                    crate::volume::MATERIAL_EXPOSED
                } else if cave(1) {
                    crate::volume::MATERIAL_EXPOSED_HALF
                } else if cave(0) {
                    crate::volume::MATERIAL_EXPOSED_FULL
                } else {
                    0
                };
                out.push(crate::volume::pack_material(d, material));
            }
        }
    }
}

/// How far round a chunk the ground is read (m): a cliff's face is pushed out
/// by up to this much.
const CLIFF_REACH_M: f32 = 8.0;

/// How many cells round a column the ground is searched for a lower neighbour
/// before a point under it counts as a cave, for a mesh of every sample, of
/// every second and of every fourth. The foot of a land's own cliff, however
/// sheer, lies between two columns side by side in that mesh. Looking farther
/// took the wall a tunnel was driven through for one, and painted the rock
/// round its mouth with the meadow on top; looking less far painted cliffs a
/// little way off with patches of cave stone.
const BESIDE_CELLS: [usize; 3] = [1, 2, 4];

/// How far under the ground height a voxel surface counts as a cave's
/// (bare rock and earth, see [`fill_with_ground`]).
pub const CAVE_BELOW_M: f32 = 2.5;

/// Maximum extension above or below the terrain in metres. A
/// wrong answer must not make a column of a thousand chunks.
const MAX_CARVED: f32 = 2000.0;

/// Generate the voxel chunks of one block that hold some surface.
fn build_block(
    gen: &dyn WorldGenerator,
    settings: &StreamSettings,
    block: IVec2,
) -> Vec<(IVec3, Vec<f32>)> {
    let vs = settings.voxel_size;
    let cw = vs * CHUNK_SIZE as f32;
    let per = 1i32 << settings.voxel_lod;
    let n = (CHUNK_SIZE + 1) as usize;
    let mut out = Vec::new();
    let mut ground = vec![0.0; n * n];
    let mut samples = Vec::new();
    for cz in 0..per {
        for cx in 0..per {
            let col = block * per + IVec2::new(cx, cz);
            let ox = col.x as f32 * cw;
            let oz = col.y as f32 * cw;
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for z in 0..n {
                for x in 0..n {
                    let h = gen.height(ox + x as f32 * vs, oz + z as f32 * vs);
                    let h = if h.is_finite() { h } else { 0.0 };
                    ground[z * n + x] = h;
                    lo = lo.min(h);
                    hi = hi.max(h);
                }
            }
            // Down to what the generator carves, wherever that lies.
            let min = Vec2::new(ox, oz);
            let max = Vec2::new(ox + cw, oz + cw);
            let carved = gen
                .carved_below(min, max)
                .filter(|c| c.is_finite())
                .map_or(f32::INFINITY, |c| c.max(lo - MAX_CARVED));
            let bottom = (lo - settings.voxel_below).min(carved);
            let y0 = ((bottom - 2.0 * vs) / cw).floor() as i32;
            let peak = gen
                .solid_above(min, max)
                .filter(|h| h.is_finite())
                .map_or(hi, |h| h.min(hi + MAX_CARVED));
            let (wide, r) = wide_ground(gen, Vec3::new(ox, 0.0, oz), vs, n, &ground);
            let low = low_from_wide(&wide, n, r);
            let cliff = CliffColumns::find(gen, Vec3::new(ox, 0.0, oz), vs, n, &wide, r);
            // A face pushed out reads ground from up the slope: keep its top.
            let hi = cliff.as_ref().map_or(hi, |c| hi.max(c.top));
            let y1 = (((hi + settings.voxel_above).max(peak) + 2.0 * vs) / cw).floor() as i32;
            for cy in y0..=y1 {
                let origin = Vec3::new(ox, cy as f32 * cw, oz);
                let middle = origin + Vec3::splat(cw * 0.5);
                if (gen.round_ground()).is_some_and(|r| round_land::is_air(r, middle, cw)) {
                    continue;
                }
                fill_with_ground(
                    gen,
                    origin,
                    vs,
                    n,
                    &ground,
                    &low,
                    cliff.as_ref(),
                    vs,
                    &mut samples,
                );
                let solid = samples.iter().any(|&d| d > 0.0);
                let open = samples.iter().any(|&d| d <= 0.0);
                if solid && open {
                    out.push((IVec3::new(col.x, cy, col.y), std::mem::take(&mut samples)));
                }
            }
        }
    }
    out
}

/// Water narrower than this many of a far tile's cells is not drawn there.
const NARROWEST_CELLS: f32 = 1.6;

/// Put a loaded block's changed land in the place of the old, chunk by chunk
/// (dug ones stay as they are); returns how many chunks the block has now.
fn renew_block(volume: &mut Volume, block: IVec2, per: i32, chunks: BlockChunks) -> usize {
    let new: HashSet<IVec3> = chunks.iter().map(|(key, _)| *key).collect();
    let gone: Vec<IVec3> = volume
        .chunk_keys()
        .filter(|k| IVec2::new(k.x, k.z).div_euclid(IVec2::splat(per)) == block)
        .filter(|k| !new.contains(k) && !volume.is_edited(*k))
        .collect();
    for key in gone {
        volume.remove_chunk_data(key);
    }
    for (key, samples) in chunks {
        volume.renew_generated(key, samples);
    }
    volume
        .chunk_keys()
        .filter(|k| IVec2::new(k.x, k.z).div_euclid(IVec2::splat(per)) == block)
        .count()
}

fn build_far(gen: &dyn WorldGenerator, settings: &StreamSettings, key: FarTileKey) -> FarTileMesh {
    let size = settings.block_size() * (1u32 << key.level) as f32;
    let n = settings.far_cells;
    let cell = size / n as f32;
    let (x0, z0) = (key.x as f32 * size, key.z as f32 * size);
    let w = n + 3;
    let place = |x: usize, z: usize| {
        let p = Vec2::new(x0 + (x as f32 - 1.0) * cell, z0 + (z as f32 - 1.0) * cell);
        let p = settings
            .land_within
            .map_or(p, |(min, max)| p.clamp(min, max));
        (p.x, p.y)
    };
    let height = |p: Vec2| {
        let h = gen.far_height(p.x, p.y, cell);
        if h.is_finite() {
            h
        } else {
            0.0
        }
    };
    let mut heights = Vec::with_capacity(w * w);
    for z in 0..w {
        for x in 0..w {
            heights.push(height(place(x, z).into()));
        }
    }
    // Lakes and rivers above the sea (the sea itself is drawn to the
    // horizon by the water).
    let sea = gen.sea().map(|s| s.level);
    let mut any = false;
    let mut levels = Vec::with_capacity(w * w);
    for z in 0..w {
        for x in 0..w {
            let (px, pz) = place(x, z);
            let level = gen
                .water_level(px, pz)
                .filter(|l| sea.is_none_or(|s| !crate::water::at_sea(*l, s)))
                .filter(|_| gen.water_width(px, pz) >= NARROWEST_CELLS * cell);
            any |= level.is_some();
            levels.push(level);
        }
    }
    // (Water is laid on the grid as it is, and so is an edge of the land.)
    let moved = match settings.land_within.is_some() || gen.round_ground().is_some() {
        true => vec![Vec2::ZERO; w * w],
        false => far_edges::find(w, cell, &mut heights, &levels, place, &height),
    };
    let covered = gen.ground_cover(x0, z0).is_some();
    let mut green = Vec::with_capacity(if covered { w * w } else { 0 });
    if covered {
        for (i, by) in moved.iter().enumerate() {
            let p = Vec2::from(place(i % w, i / w)) + *by;
            green.push(gen.ground_cover(p.x, p.y).map_or(1.0, |c| c.green));
        }
    }
    // Sunk a little so voxels win wherever both draw; skirts cover the
    // steps between tiles of different detail.
    let sink = 0.04 * cell;
    let skirt = 2.0 + cell * 1.5;
    let mut mesh = FarTileMesh::from_land(
        x0,
        z0,
        cell,
        n,
        &heights,
        &moved,
        covered.then_some(green.as_slice()),
        sink,
        skirt,
        &|x, z, i, green| {
            let h = heights[i];
            if levels[i].or(sea).is_some_and(|l| l >= h) {
                return None;
            }
            gen.far_foliage(x, z, h, green)
        },
    );
    if gen.round_ground().is_some() {
        // Only the place itself: the flat ground is out of the way.
        mesh.indices.clear();
    }
    far_rock::append(gen, settings, key, &mut mesh);
    if any {
        mesh = mesh.with_water(cell, n, &heights, &levels);
    }
    if let Some((min, max)) = settings.land_within {
        mesh.trim(min, max);
    }
    mesh.relief = far_relief::Relief::of(&mesh);
    mesh
}

fn build_tile(gen: &dyn WorldGenerator, coord: IVec2, size: f32) -> EngineResult<Tile> {
    let mut tile = Tile::new(coord, size);
    gen.populate(&mut tile)?;
    Ok(tile)
}

// ------------------------------------------------------------------ resident state

struct ResidentTile {
    lods: Vec<LodId>,
    entities: Vec<EntityId>,
    lamps: Vec<LampId>,
    emitters: Vec<crate::particles::EmitterId>,
    solids: Vec<crate::solids::SolidsId>,
    set_down: SetDown,
    things: usize,
}

/// What a tile of a land with a place of its own has beside: what must be
/// moved with the land, and what is solid there.
#[derive(Default)]
struct SetDown {
    /// Each with its places in the land's own metres.
    lods: Vec<(LodId, Vec<crate::place::MeshInstance>)>,
    emitters: Vec<(
        crate::particles::EmitterId,
        crate::particles::ParticleEmitter,
    )>,
    bodies: Vec<crate::physics::LandSolid>,
    solids: Vec<crate::solids::SolidsId>,
}

/// Generated chunks of one voxel block: key and density samples.
type BlockChunks = Vec<(IVec3, Vec<f32>)>;

/// Streams a [`WorldGenerator`] around the camera. Hand it to
/// [`World::set_stream`]; the engine updates it every frame.
pub struct WorldStream {
    gen: Arc<dyn WorldGenerator>,
    settings: StreamSettings,
    terrain_style: Option<Box<dyn Fn(VoxelTerrain) -> VoxelTerrain + Send + Sync>>,
    pool: crate::parallel::Workers,
    tx: Sender<JobOut>,
    rx: std::sync::Mutex<Receiver<JobOut>>,
    inflight: HashSet<JobKey>,
    /// The land with a place of its own this is (`World::add_land`), and
    /// where it stands: eyes come in through it, what is laid on tiles goes
    /// out.
    land: Option<(LandId, Pose)>,
    focus: Option<Vec3>,
    last_focus: Vec3,
    /// See [`WorldStream::hold`].
    held: bool,
    /// This frame's far views (see `World::far_views`), in the default space.
    views: Vec<Vec3>,
    // Voxel blocks.
    blocks: HashSet<IVec2>,
    block_chunks: HashMap<IVec2, usize>,
    ready_blocks: Vec<(IVec2, BlockChunks)>,
    edits: HashMap<IVec3, EditedChunk>,
    seen_layout: u64,
    // Far terrain.
    far_built: HashMap<FarTileKey, (usize, Arc<FarTileMesh>)>,
    coarse_horizon: bool,
    far_shown: HashSet<FarTileKey>,
    far_wanted: Vec<FarTileKey>,
    /// How far off the nearest land is that nothing shows yet.
    far_gap: f32,
    /// The land round the focus was all there once, and is shown since.
    laid: bool,
    // Populated tiles.
    tiles: HashMap<IVec2, ResidentTile>,
    ready_tiles: Vec<(IVec2, Tile)>,
    // Water window.
    water_centre: Option<IVec2>,
    /// Where the focus was when, for its speed.
    water_motion: Option<(Vec2, f64)>,
    water_pending: Option<(IVec2, Box<crate::water::Water>)>,
    // The ground map for grass (see crate::ground_map).
    // [round the focus, round the first far view].
    /// [round the focus, round the first far view, the far sward map].
    ground_centre: [Option<(Vec2, f32)>; 3],
    ground_pending: [Option<GroundMap>; 3],
    /// The top of the bare beach the ground maps were last made with.
    ground_beach: Option<f32>,
    /// The focus at the last update and its smoothed velocity (m/s), to
    /// make the grass map ahead of it.
    ground_motion: Option<(Vec2, f64, Vec2)>,
    /// Where the land's top was last made round (or is being made), and
    /// for which atlas size.
    land_top_centre: Option<(Vec2, u32)>,
    /// A finished one, waiting for `update_land_top` (`None` inside: no
    /// caves there, so no map).
    land_top_pending: Option<Option<crate::ground_map::LandTop>>,
    // The paint maps, near and far (see crate::ground_paint).
    paint_centre: [Option<Vec2>; 3],
    /// The land's paint past the far map, and where it was made round.
    paint_outer: Option<(Vec2, Arc<PaintMap>)>,
    /// The ground has texture sets but not yet its first near and far
    /// paint maps (being built on a worker): not ready to show.
    paint_missing: bool,
    paint_pending: [Option<PaintMap>; 3],
    /// Which job makes each level's map ([`JobKey::Ground`],
    /// [`JobKey::Paint`]). A step through a portal swaps the camera's and
    /// the far view's, so a map on its way still arrives where it belongs.
    ground_slot: [usize; 3],
    paint_slot: [usize; 3],
    /// The grass map wanted round the focus does not reach it yet.
    ground_missing: bool,
    errors: Vec<EngineError>,
    stats: StreamStats,
    /// Focus and far views for which the wanted/far/tile plan last ran.
    last_plan_focus: Option<Vec3>,
    last_plan_views: Vec<Vec3>,
    /// True when `unload` hit its per-frame cap and more tiles remain to unload.
    had_pending_unload: bool,
    had_terrain: bool,
    /// What stands in the world of land that has changed since (see
    /// [`WorldStream::refresh`]): made again, and shown until then.
    outdated: HashSet<JobKey>,
    /// Jobs that were under way when the land changed: their answer is of
    /// the old land and is dropped.
    overtaken: HashSet<JobKey>,
    /// How far the sea stands above the generator's level, metres, and how
    /// far it did when the water window was asked for.
    tide: f32,
    water_tide: f32,
}

impl std::fmt::Debug for WorldStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorldStream")
            .field("settings", &self.settings)
            .field("stats", &self.stats)
            .finish()
    }
}

impl WorldStream {
    /// Stream `generator` with `settings`. Nothing happens until it is set
    /// on a world with [`World::set_stream`].
    pub fn new(generator: impl WorldGenerator, settings: StreamSettings) -> Self {
        Self::from_arc(Arc::new(generator), settings)
    }

    /// Stream the ground of a round place: a small moon, a hollow one, the
    /// inside of a drum ([`crate::round`]). It can be dug, painted and grown
    /// over like flat land, and the world's up follows it
    /// ([`World::set_round`]). Characters need the place's gravity
    /// ([`crate::round::Round::gravity`]). What stands on it the game spawns
    /// itself, by [`crate::round::Round::stand`].
    pub fn round(ground: impl crate::round::RoundGenerator, settings: StreamSettings) -> Self {
        Self::new(round_land::RoundLand(Box::new(ground)), settings)
    }

    pub fn from_arc(generator: Arc<dyn WorldGenerator>, settings: StreamSettings) -> Self {
        let threads = if settings.threads > 0 {
            settings.threads
        } else {
            crate::platform::thread::available_parallelism()
                .map(|n| n.get().saturating_sub(2))
                .unwrap_or(2)
                .max(1)
        };
        let pool = crate::parallel::workers("engine-stream", threads);
        let (tx, rx) = mpsc::channel();
        Self {
            gen: generator,
            settings,
            terrain_style: None,
            pool,
            tx,
            rx: std::sync::Mutex::new(rx),
            inflight: HashSet::default(),
            focus: None,
            land: None,
            last_focus: Vec3::splat(f32::NAN),
            held: false,
            views: Vec::new(),
            blocks: HashSet::default(),
            block_chunks: HashMap::default(),
            ready_blocks: Vec::new(),
            edits: HashMap::default(),
            seen_layout: u64::MAX,
            far_built: HashMap::default(),
            coarse_horizon: false,
            far_shown: HashSet::default(),
            far_wanted: Vec::new(),
            far_gap: 0.0,
            laid: false,
            tiles: HashMap::default(),
            ready_tiles: Vec::new(),
            water_centre: None,
            water_motion: None,
            water_pending: None,
            ground_centre: [None, None, None],
            ground_pending: [None, None, None],
            ground_beach: None,
            ground_motion: None,
            land_top_centre: None,
            land_top_pending: None,
            paint_centre: [None, None, None],
            paint_outer: None,
            paint_missing: false,
            paint_pending: [None, None, None],
            ground_slot: [0, 1, 2],
            paint_slot: [0, 1, 2],
            ground_missing: false,
            errors: Vec::new(),
            stats: StreamStats::default(),
            last_plan_focus: None,
            last_plan_views: Vec::new(),
            had_pending_unload: false,
            had_terrain: false,
            outdated: HashSet::default(),
            overtaken: HashSet::default(),
            tide: 0.0,
            water_tide: 0.0,
        }
    }

    /// Change the look of the streamed voxel terrain (material, colour,
    /// beaches): `stream.with_terrain(|t| t.with_beach(1.5))`.
    pub fn with_terrain(
        mut self,
        style: impl Fn(VoxelTerrain) -> VoxelTerrain + Send + Sync + 'static,
    ) -> Self {
        self.terrain_style = Some(Box::new(style));
        self
    }

    /// The round place this ground belongs to, if it is one.
    pub fn round_place(&self) -> Option<crate::round::Round> {
        self.gen.round_ground().map(|g| g.round())
    }

    pub(crate) fn set_down(&mut self, land: LandId, pose: Pose) {
        self.land = Some((land, pose));
    }

    /// The land moved: take along what does not hang on its pivot.
    pub(crate) fn move_things(&self, world: &mut World) {
        let Some((_, pose)) = self.land else { return };
        let way = pose.matrix();
        for tile in self.tiles.values() {
            for (id, own) in &tile.set_down.lods {
                world.move_lod_places(*id, own, way);
            }
            for (id, own) in &tile.set_down.emitters {
                let _ = world.particles_mut().change(*id, own.moved(pose));
            }
        }
    }

    pub fn settings(&self) -> &StreamSettings {
        &self.settings
    }

    pub fn generator(&self) -> &Arc<dyn WorldGenerator> {
        &self.gen
    }

    /// Ground height from the generator (anywhere, loaded or not).
    pub fn height_at(&self, x: f32, z: f32) -> f32 {
        self.gen.height(x, z)
    }

    /// Load around `focus` instead of the camera (a player far below a high
    /// camera, say). `None` follows the camera again.
    pub fn set_focus(&mut self, focus: Option<Vec3>) {
        self.focus = focus.filter(|f| f.is_finite());
    }

    /// The generator's land has changed between `min` and `max`: make what is
    /// loaded of it again. The ground, what stands on it, the grass, the
    /// paint, the water and the far ground are built on the workers as
    /// always, and each old piece stays until the new one takes its place, so
    /// nothing shows a hole. What was dug by hand stays dug. Land that is not
    /// loaded needs nothing: it is asked for when it comes near.
    ///
    /// For something that happens once (a star falls and leaves a crater, a
    /// landslide, a wall is raised), not for every frame: a block of ground and
    /// a populated tile cost a worker many milliseconds.
    pub fn refresh(&mut self, min: Vec2, max: Vec2) {
        if !(min.is_finite() && max.is_finite()) || min.x > max.x || min.y > max.y {
            return;
        }
        // Slopes, jointed faces and tile edges are read a few metres round
        // the point they belong to.
        let (min, max) = (
            min - Vec2::splat(REFRESH_MARGIN),
            max + Vec2::splat(REFRESH_MARGIN),
        );
        let block = self.settings.block_size();
        let size = self.settings.tile_size;
        let meets = |lo: Vec2, edge: f32| {
            lo.x <= max.x && lo.y <= max.y && lo.x + edge >= min.x && lo.y + edge >= min.y
        };
        let far = |k: &FarTileKey| {
            let edge = block * (1u64 << k.level) as f32;
            meets(Vec2::new(k.x as f32, k.z as f32) * edge, edge)
        };
        let touched = |job: &JobKey| match job {
            JobKey::Block(b) => meets(b.as_vec2() * block, block),
            JobKey::Tile(t) => meets(t.as_vec2() * size, size),
            JobKey::Far(k) => far(k),
            // The maps round the focus: cheap enough to make again.
            JobKey::Water | JobKey::Ground(_) | JobKey::Paint(_) | JobKey::LandTop => true,
        };
        self.overtaken
            .extend(self.inflight.iter().copied().filter(touched));
        self.ready_blocks
            .retain(|(b, _)| !touched(&JobKey::Block(*b)));
        self.ready_tiles
            .retain(|(t, _)| !touched(&JobKey::Tile(*t)));
        // Far tiles built but not shown (they stand in for finer ones on their
        // way) are simply forgotten.
        let shown = &self.far_shown;
        (self.far_built).retain(|k, _| shown.contains(k) || !touched(&JobKey::Far(*k)));
        let loaded = (self.blocks.iter().map(|b| JobKey::Block(*b)))
            .chain(self.tiles.keys().map(|t| JobKey::Tile(*t)))
            .chain(shown.iter().map(|k| JobKey::Far(*k)));
        let loaded: Vec<JobKey> = loaded.filter(touched).collect();
        self.outdated.extend(loaded);
        // A map without a centre is stale; the one in the world stays up.
        let near = |c: Vec2, half: f32| meets(c - half, half * 2.0);
        let round = self.gen.round_ground().is_some();
        for (level, (_, half, _)) in PAINT_LEVELS.iter().enumerate() {
            // (A round place's maps cover all of it.)
            if self.paint_centre[level].is_some_and(|c| round || near(c, *half)) {
                self.paint_centre[level] = None;
                self.paint_pending[level] = None;
            }
        }
        if (self.paint_outer.as_ref()).is_some_and(|(c, _)| near(*c, PAINT_OUTER.1)) {
            self.paint_outer = None;
            self.paint_centre[1] = None;
            self.paint_pending[1] = None;
        }
        for level in 0..3 {
            if self.ground_centre[level].is_some_and(|(c, half)| round || near(c, half)) {
                self.ground_centre[level] = None;
                self.ground_pending[level] = None;
            }
        }
        if (self.land_top_centre).is_some_and(|(c, _)| near(c, LAND_TOP_HALF)) {
            self.land_top_centre = None;
            self.land_top_pending = None;
        }
        let window = self.settings.water_window;
        let (step, half) = (self.water_step(), window * 0.5);
        if (self.water_centre).is_some_and(|c| near(c.as_vec2() * step, half)) {
            self.water_centre = None;
            self.water_pending = None;
        }
        self.last_plan_focus = None;
    }

    /// The sea stands this far above (below) the generator's level
    /// ([`World::set_tide`]).
    pub fn set_tide(&mut self, metres: f32) {
        if metres.is_finite() {
            self.tide = metres;
        }
    }

    pub fn tide(&self) -> f32 {
        self.tide
    }

    /// A level the generator gave, as it is at this tide: the sea's moves.
    pub(crate) fn with_tide(&self, level: f32) -> f32 {
        level + sea_tide(self.gen.sea().map(|s| s.level), self.tide, level)
    }

    /// The answer of a job the land has changed under: thrown away, so the
    /// next plan asks again.
    fn drop_overtaken(&mut self, key: JobKey) {
        self.inflight.remove(&key);
        match key {
            JobKey::Ground(slot) => {
                if let Some(level) = self.ground_slot.iter().position(|s| *s == slot) {
                    self.ground_centre[level] = None;
                }
            }
            JobKey::Paint(slot) => {
                if let Some(level) = self.paint_slot.iter().position(|s| *s == slot) {
                    self.paint_centre[level] = None;
                }
            }
            JobKey::LandTop => self.land_top_centre = None,
            JobKey::Water | JobKey::Block(_) | JobKey::Tile(_) | JobKey::Far(_) => {}
        }
    }

    pub fn stats(&self) -> StreamStats {
        self.stats
    }

    /// Errors from [`WorldGenerator::populate`] since the last call. The
    /// tile that failed stays empty.
    pub fn take_errors(&mut self) -> Vec<EngineError> {
        std::mem::take(&mut self.errors)
    }

    /// Edited voxel chunks kept while their block is unloaded.
    pub fn stored_edits(&self) -> impl Iterator<Item = &EditedChunk> {
        self.edits.values()
    }

    /// Whether the ground around the focus is loaded: the voxel block under
    /// it and its neighbours, the far ground, and the paint and the grass
    /// of the place it is at now (after a jump the maps of the old place
    /// are still there for a while).
    pub fn is_ready(&self) -> bool {
        self.waiting_for().is_none()
    }

    /// How far round the focus its land is drawn without a gap: 0 until the
    /// far ground is there.
    ///
    /// Land once there stays there while finer tiles of it are made, so in
    /// flight this only draws in to where new land at the edge is missing.
    pub(crate) fn laid_reach(&self) -> f32 {
        if self.laid {
            self.far_gap.min(self.settings.view_distance)
        } else {
            0.0
        }
    }

    fn note_laid(&mut self) {
        let far = |k: &FarTileKey| self.far_built.contains_key(k);
        let there = !self.far_shown.is_empty() && self.far_gap > 0.0;
        self.laid = there
            && (self.laid
                || self.far_wanted.iter().all(far) && self.ground_ready_at(self.last_focus));
    }

    /// What [`Self::is_ready`] still waits for, in words for a log.
    pub fn waiting_for(&self) -> Option<&'static str> {
        if !self.ground_ready_at(self.last_focus) {
            return Some("voxel blocks");
        }
        let far = |k: &FarTileKey| self.far_built.contains_key(k);
        if self.far_shown.is_empty() || !self.far_wanted.iter().all(far) {
            return Some("far ground");
        }
        if self.paint_missing {
            return Some("ground paint");
        }
        self.ground_missing.then_some("the grass map")
    }

    /// Whether the solid ground around `p` is loaded: the voxel block under
    /// it and its neighbours. For a far view: the ground is there before
    /// anyone walks through a portal onto it.
    pub fn ground_ready_at(&self, p: Vec3) -> bool {
        let centre = self.block_of(p);
        let r = self.settings.voxel_blocks as i32;
        p.is_finite()
            && (-r..=r)
                .flat_map(|dz| (-r..=r).map(move |dx| centre + IVec2::new(dx, dz)))
                .all(|b| {
                    self.blocks.contains(&b)
                        || !self.settings.has_land(b, self.settings.block_size())
                })
    }

    /// Whether the voxel block under `p` is loaded, or there is no land.
    pub(crate) fn block_ready_at(&self, p: Vec3) -> bool {
        let b = self.block_of(p);
        self.blocks.contains(&b) || !self.settings.has_land(b, self.settings.block_size())
    }

    fn block_of(&self, p: Vec3) -> IVec2 {
        if !p.is_finite() {
            return IVec2::ZERO;
        }
        (Vec2::new(p.x, p.z) / self.settings.block_size())
            .floor()
            .as_ivec2()
    }

    /// Set up the voxel terrain this stream fills.
    pub(crate) fn attach(&mut self, world: &mut World) -> EngineResult<()> {
        self.settings.validate()?;
        if let Some(ground) = self.gen.round_ground() {
            world.set_round(Some(ground.round()))?;
        }
        let source = Arc::new(GenSource {
            gen: self.gen.clone(),
            voxel: self.settings.voxel_size,
        });
        let volume = Volume::try_new(self.settings.voxel_size)?.with_source(source);
        let mut terrain = VoxelTerrain::new(volume).with_max_lod(self.settings.voxel_lod);
        if self.gen.ground_cover(0.0, 0.0).is_some() {
            let gen = self.gen.clone();
            terrain = terrain.with_ground_cover(move |x, z| {
                gen.ground_cover(x, z).unwrap_or(GroundCover::GRASS)
            });
        }
        if let Some(style) = &self.terrain_style {
            terrain = style(terrain);
        }
        world.set_voxel_terrain(Some(terrain));
        self.blocks.clear();
        self.block_chunks.clear();
        self.far_shown.clear();
        self.laid = false;
        self.tiles.clear();
        self.seen_layout = u64::MAX;
        self.water_centre = None;
        self.last_plan_focus = None;
        self.last_plan_views.clear();
        self.had_pending_unload = false;
        self.had_terrain = false;
        self.outdated.clear();
        Ok(())
    }

    /// Remove everything this stream put into the world.
    pub(crate) fn detach(&mut self, world: &mut World) {
        let coords: Vec<IVec2> = self.tiles.keys().copied().collect();
        for c in coords {
            self.unload_tile(world, c);
        }
        if self.gen.round_ground().is_some() {
            let _ = world.set_round(None);
        }
        world.set_voxel_terrain(None);
        world.set_ground_map(None);
        world.set_ground_map_view(None);
        world.set_ground_map_far(None);
        self.ground_centre = [None, None, None];
        self.ground_motion = None;
        world.set_land_top(None);
        self.land_top_centre = None;
        self.land_top_pending = None;
        for level in 0..3 {
            world.set_ground_paint(level, None);
        }
        self.paint_centre = [None, None, None];
        self.paint_outer = None;
        if self.water_centre.is_some() || self.inflight.contains(&JobKey::Water) {
            world.set_water(None);
        }
        self.blocks.clear();
        self.far_shown.clear();
        self.laid = false;
        self.last_plan_focus = None;
        self.last_plan_views.clear();
        self.had_pending_unload = false;
        self.had_terrain = false;
        self.outdated.clear();
    }

    /// One frame: take finished work, start new work, put things in and
    /// take far things out. The engine calls this every frame.
    pub fn update(&mut self, world: &mut World) {
        let started = Instant::now();
        let here = |p: Vec3| self.land.map_or(p, |(_, at)| at.to_local(p));
        let focus = self.focus.unwrap_or_else(|| here(world.camera().eye()));
        if !focus.is_finite() {
            return;
        }
        self.last_focus = focus;
        if self.held {
            return;
        }
        self.views = world
            .far_views_in(crate::portal::SpaceId::DEFAULT)
            .into_iter()
            .filter(|p| p.is_finite())
            .map(here)
            .collect();
        let received = self.receive();
        let has_terrain = world.voxel_terrain().is_some();
        let tol_sq = if crate::verify::steady_frames() {
            0.0
        } else {
            0.5 * 0.5
        };
        let focus_moved = self
            .last_plan_focus
            .is_none_or(|p| p.distance_squared(focus) > tol_sq);
        let views_changed = self.views != self.last_plan_views;
        let coarse = world.memory_pressure() >= crate::memory_budget::Pressure::Tight;
        let changed = self.coarse_horizon != coarse;
        self.coarse_horizon = coarse;
        let need_plan = changed
            || received
            || focus_moved
            || views_changed
            || has_terrain != self.had_terrain
            || !self.ready_blocks.is_empty()
            || !self.ready_tiles.is_empty()
            || self.had_pending_unload;

        self.stats.installed = 0;
        let (t0, t1, t2, t3, t4, t5);
        if need_plan {
            let wanted_blocks = self.wanted_blocks(focus);
            let far = self.far_tree(focus, &wanted_blocks);
            let wanted_tiles = self.wanted_tiles(focus);

            t0 = Instant::now();
            self.schedule(focus, &wanted_blocks, &far, &wanted_tiles);
            t1 = Instant::now();
            self.install_blocks(world, focus, &wanted_blocks);
            t2 = Instant::now();
            self.update_far(world, &far);
            t3 = Instant::now();
            self.install_tiles(world, focus);
            t4 = Instant::now();
            self.had_pending_unload = self.unload(world, focus);
            t5 = Instant::now();
            self.last_plan_focus = Some(focus);
            self.last_plan_views.clear();
            self.last_plan_views.extend_from_slice(&self.views);
            self.had_terrain = has_terrain;
        } else {
            let now = Instant::now();
            t0 = now;
            t1 = now;
            t2 = now;
            t3 = now;
            t4 = now;
            t5 = now;
        }
        // Spans for the hitch log: which part of the stream took a slow frame.
        if need_plan {
            let ms = |d: crate::platform::time::Duration| d.as_secs_f32() * 1000.0;
            let spans = &mut world.step_spans;
            spans.note("stream.wanted", ms(t0 - started));
            spans.note("stream.schedule", ms(t1 - t0));
            spans.note("stream.blocks", ms(t2 - t1));
            spans.note("stream.far", ms(t3 - t2));
            spans.note("stream.tiles", ms(t4 - t3));
            spans.note("stream.unload", ms(t5 - t4));
        }
        let mut t = Instant::now();
        if self.land.is_none() {
            self.update_water(world, focus);
        }
        world.step_spans.mark("stream.water", &mut t);
        self.update_ground(world, focus);
        world.step_spans.mark("stream.ground", &mut t);
        self.update_land_top(world, focus);
        world.step_spans.mark("stream.land_top", &mut t);
        self.update_paint(world, focus);
        world.step_spans.mark("stream.paint", &mut t);
        self.store_stray_edits(world);
        self.note_laid();
        let t6 = Instant::now();
        if (t6 - started).as_secs_f32() > 0.003 && crate::env::flag("ENGINE_STREAM_TRACE", false) {
            let ms = |a: Instant, b: Instant| (b - a).as_secs_f32() * 1000.0;
            eprintln!(
                "stream slow frame: wanted {:.2} schedule {:.2} blocks {:.2} far {:.2} tiles {:.2} unload {:.2} water, ground and paint {:.2}",
                ms(started, t0), ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4), ms(t4, t5), ms(t5, t6)
            );
        }

        if need_plan {
            self.stats.voxel_blocks = self.blocks.len();
            self.stats.voxel_chunks = self.block_chunks.values().sum();
            self.stats.far_built = self.far_built.len();
            self.stats.far_shown = self.far_shown.len();
            self.stats.tiles = self.tiles.len();
            self.stats.tile_things = self.tiles.values().map(|t| t.things).sum();
        }
        self.stats.stored_edits = self.edits.len();
        self.stats.jobs = self.inflight.len();
        self.stats.waiting = self.ready_blocks.len() + self.ready_tiles.len();
        self.stats.install_ms = started.elapsed().as_secs_f32() * 1000.0;
        self.stats.water = self.water_centre.is_some();
    }

    /// Run updates (waiting for the workers) until the ground around the
    /// focus is loaded, or `timeout_s` passed. For the first frame, so the
    /// player does not start in the void or fall through the ground.
    pub fn prepare(&mut self, world: &mut World, timeout_s: f32) -> bool {
        let start = Instant::now();
        let budget = self.settings.install_budget_ms;
        self.settings.install_budget_ms = 1.0e6;
        loop {
            self.update(world);
            if self.is_ready() && self.inflight.is_empty() {
                break;
            }
            if start.elapsed().as_secs_f32() > timeout_s {
                break;
            }
            crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(2));
        }
        self.settings.install_budget_ms = budget;
        self.is_ready()
    }

    fn receive(&mut self) -> bool {
        let rx = self.rx.get_mut().unwrap_or_else(|e| e.into_inner());
        let mut outs = Vec::new();
        while let Ok(out) = rx.try_recv() {
            outs.push(out);
        }
        // A verify run waits for everything in flight, so the frame a tile
        // arrives in never depends on thread timing.
        let steady = crate::verify::steady_frames();
        if steady {
            while outs.len() < self.inflight.len() {
                match rx.recv_timeout(STEADY_WAIT) {
                    Ok(out) => outs.push(out),
                    Err(_) => {
                        eprintln!("world stream: a job did not answer within {STEADY_WAIT:?}");
                        break;
                    }
                }
            }
        }
        let received = !outs.is_empty();
        for out in outs {
            if self.overtaken.remove(&out.key()) {
                self.drop_overtaken(out.key());
                continue;
            }
            match out {
                JobOut::Block { block, chunks } => {
                    self.inflight.remove(&JobKey::Block(block));
                    self.ready_blocks.push((block, chunks));
                }
                JobOut::Far { key, cells, mesh } => {
                    self.inflight.remove(&JobKey::Far(key));
                    self.outdated.remove(&JobKey::Far(key));
                    self.far_built.insert(key, (cells, mesh));
                }
                JobOut::Tile { coord, tile } => {
                    self.inflight.remove(&JobKey::Tile(coord));
                    match tile {
                        Ok(tile) => self.ready_tiles.push((coord, tile)),
                        Err(e) => {
                            eprintln!("world stream: tile {coord} failed: {e}");
                            self.errors.push(e);
                            // Leave it empty rather than retrying every frame.
                            self.ready_tiles
                                .push((coord, Tile::new(coord, self.settings.tile_size)));
                        }
                    }
                }
                JobOut::Water { centre, water } => {
                    self.inflight.remove(&JobKey::Water);
                    self.water_pending = Some((centre, water));
                }
                JobOut::Ground { slot, map } => {
                    self.inflight.remove(&JobKey::Ground(slot));
                    // The place it was made for may be another level's by now.
                    let level = self.ground_slot.iter().position(|s| *s == slot);
                    self.ground_pending[level.unwrap_or(slot)] = Some(map);
                }
                JobOut::LandTop { centre, top } => {
                    self.inflight.remove(&JobKey::LandTop);
                    // A map made for a place the focus has since left by a
                    // jump is dropped; the next one is on its way.
                    if self.land_top_centre.map(|(c, _)| c) == Some(centre) {
                        self.land_top_pending = Some(top);
                    }
                }
                JobOut::Paint { slot, map } => {
                    self.inflight.remove(&JobKey::Paint(slot));
                    let level = self.paint_slot.iter().position(|s| *s == slot);
                    self.paint_pending[level.unwrap_or(slot)] = Some(map);
                }
            }
        }
        if steady {
            // The workers answer in any order: put what came in a fixed one.
            self.ready_blocks.sort_by_key(|(b, _)| (b.x, b.y));
            self.ready_tiles.sort_by_key(|(c, _)| (c.x, c.y));
        }
        received
    }

    // -------------------------------------------------------------- wanted sets

    fn wanted_blocks(&self, focus: Vec3) -> Vec<IVec2> {
        let c = self.block_of(focus);
        let r = self.settings.voxel_blocks as i32;
        let mut out = Vec::with_capacity(((2 * r + 1) * (2 * r + 1)) as usize);
        for dz in -r..=r {
            for dx in -r..=r {
                out.push(c + IVec2::new(dx, dz));
            }
        }
        out.sort_by_key(|b| (*b - c).abs().max_element());
        // Then the ground around each far view, so a walker crossing a
        // portal lands on solid ground.
        for v in &self.views {
            let vc = self.block_of(*v);
            for dz in -r..=r {
                for dx in -r..=r {
                    let b = vc + IVec2::new(dx, dz);
                    if !out.contains(&b) {
                        out.push(b);
                    }
                }
            }
        }
        out.retain(|b| self.settings.has_land(*b, self.settings.block_size()));
        out
    }

    /// The far views as ground points.
    fn view_points(&self) -> Vec<Vec2> {
        self.views.iter().map(|v| Vec2::new(v.x, v.z)).collect()
    }

    /// Distance from the nearest of the focus and the far views, where a
    /// far view's distance counts `reach / view_reach` times (so each has
    /// its own reach on one scale): `d <= reach` means wanted.
    fn reach_distance(
        &self,
        f: Vec2,
        views: &[Vec2],
        reach: f32,
        view_reach: f32,
        d: impl Fn(Vec2) -> f32,
    ) -> f32 {
        let mut best = d(f);
        if view_reach > 0.0 {
            let scale = reach / view_reach;
            for v in views {
                best = best.min(d(*v) * scale);
            }
        }
        best
    }

    fn far_tree(&self, focus: Vec3, voxel: &[IVec2]) -> FarTree {
        let base = self.settings.block_size();
        let view = self.settings.view_distance;
        let mut top = 0u8;
        while base * ((1u64 << top) as f32) < view * 0.5 && top < 20 {
            top += 1;
        }
        let size = base * (1u64 << top) as f32;
        let f = Vec2::new(focus.x, focus.z);
        let views = self.view_points();
        let vr = self.settings.far_view_distance;
        let mut lo = ((f - view) / size).floor().as_ivec2();
        let mut hi = ((f + view) / size).floor().as_ivec2();
        for v in &views {
            lo = lo.min(((*v - vr) / size).floor().as_ivec2());
            hi = hi.max(((*v + vr) / size).floor().as_ivec2());
        }
        let mut tree = FarTree::default();
        for z in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let key = FarTileKey { level: top, x, z };
                if self.far_has_land(key) && self.far_reach(key, f, &views) <= view {
                    tree.roots.push(key);
                    self.far_expand(key, f, &views, voxel, &mut tree);
                }
            }
        }
        tree
    }

    /// A far tile's distance on the focus's scale (see `reach_distance`).
    fn far_reach(&self, key: FarTileKey, f: Vec2, views: &[Vec2]) -> f32 {
        let s = &self.settings;
        self.reach_distance(f, views, s.view_distance, s.far_view_distance, |p| {
            self.far_rect_distance(key, p)
        })
    }

    /// The nearest of the focus and the far views to a far tile, in metres.
    fn far_nearest(&self, key: FarTileKey, f: Vec2, views: &[Vec2]) -> f32 {
        views
            .iter()
            .map(|v| self.far_rect_distance(key, *v))
            .fold(self.far_rect_distance(key, f), f32::min)
    }

    fn far_has_land(&self, key: FarTileKey) -> bool {
        self.settings
            .has_land(IVec2::new(key.x, key.z), self.far_size(key.level))
    }

    fn far_size(&self, level: u8) -> f32 {
        self.settings.block_size() * (1u64 << level) as f32
    }

    fn far_has_built_ancestor(&self, key: FarTileKey) -> bool {
        let mut k = key;
        while k.level < 16 {
            k = FarTileKey {
                level: k.level + 1,
                x: k.x.div_euclid(2),
                z: k.z.div_euclid(2),
            };
            if self.far_built.contains_key(&k) {
                return true;
            }
        }
        false
    }

    fn block_rect_distance(&self, block: IVec2, f: Vec2) -> f32 {
        tile_distance(block, self.settings.block_size(), f)
    }

    fn far_rect_distance(&self, key: FarTileKey, f: Vec2) -> f32 {
        let size = self.far_size(key.level);
        let min = Vec2::new(key.x as f32, key.z as f32) * size;
        let max = min + Vec2::splat(size);
        (f.clamp(min, max) - f).length()
    }

    fn far_expand(
        &self,
        key: FarTileKey,
        f: Vec2,
        views: &[Vec2],
        voxel: &[IVec2],
        tree: &mut FarTree,
    ) {
        let size = self.far_size(key.level);
        // Block range this tile covers.
        let per = 1i32 << key.level;
        let blo = IVec2::new(key.x, key.z) * per;
        let bhi = blo + IVec2::splat(per - 1);
        let over_voxels = voxel
            .iter()
            .any(|b| blo.cmple(*b).all() && bhi.cmpge(*b).all());
        let split = key.level > 0
            && (self.far_nearest(key, f, views) < self.settings.far_detail * size || over_voxels);
        if !split {
            tree.leaves.insert(key);
            return;
        }
        tree.split.insert(key);
        for child in far_children(key) {
            if self.far_has_land(child)
                && self.far_reach(child, f, views) <= self.settings.view_distance
            {
                self.far_expand(child, f, views, voxel, tree);
            }
        }
    }

    fn wanted_tiles(&self, focus: Vec3) -> Vec<IVec2> {
        let size = self.settings.tile_size;
        let reach = self.settings.content_distance;
        if reach <= 0.0 {
            return Vec::new();
        }
        let f = Vec2::new(focus.x, focus.z);
        let views = self.view_points();
        let vr = self.settings.far_view_content;
        let mut lo = ((f - reach) / size).floor().as_ivec2();
        let mut hi = ((f + reach) / size).floor().as_ivec2();
        for v in views.iter().filter(|_| vr > 0.0) {
            lo = lo.min(((*v - vr) / size).floor().as_ivec2());
            hi = hi.max(((*v + vr) / size).floor().as_ivec2());
        }
        let mut out = Vec::new();
        for z in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let c = IVec2::new(x, z);
                if self.settings.has_land(c, size) && self.tile_reach(c, f, &views) <= reach {
                    out.push(c);
                }
            }
        }
        out.sort_by(|a, b| {
            self.tile_reach(*a, f, &views)
                .total_cmp(&self.tile_reach(*b, f, &views))
        });
        out
    }

    /// A populated tile's distance on the focus's content scale.
    fn tile_reach(&self, c: IVec2, f: Vec2, views: &[Vec2]) -> f32 {
        let s = &self.settings;
        self.reach_distance(f, views, s.content_distance, s.far_view_content, |p| {
            tile_distance(c, s.tile_size, p)
        })
    }

    // -------------------------------------------------------------- scheduling

    fn schedule(&mut self, focus: Vec3, blocks: &[IVec2], far: &FarTree, tiles: &[IVec2]) {
        let max = self.pool.current_num_threads() * 2 + 2;
        let f = Vec2::new(focus.x, focus.z);
        let ready_blocks: HashSet<IVec2> = self.ready_blocks.iter().map(|(b, _)| *b).collect();
        let ready_tiles: HashSet<IVec2> = self.ready_tiles.iter().map(|(t, _)| *t).collect();
        // Candidates by urgency: the voxel block under the camera, then far
        // ground (cheap, and holes there show sky), then the other blocks
        // and tiles by distance.
        // Everything else by distance, so near tiles are not starved while
        // flying fast. Far ground that only refines a tile already shown (an
        // ancestor is built) counts as twice as far; far ground with nothing
        // to stand in for it is urgent (it would show a hole).
        let mut ranked: Vec<(f32, JobKey)> = Vec::new();
        let views = self.view_points();
        for k in far.leaves.iter().copied() {
            if let Some((cells, _)) = self.far_built.get(&k) {
                // Quality changes are optional. Keep the old surface until
                // the replacement is ready and put coverage jobs first.
                if *cells != self.far_cells(k) || self.outdated.contains(&JobKey::Far(k)) {
                    ranked.push((1.0e8 + self.far_nearest(k, f, &views), JobKey::Far(k)));
                }
                continue;
            }
            let d = self.far_nearest(k, f, &views);
            let rank = if self.far_has_built_ancestor(k) {
                d * 2.0
            } else {
                -1.0e6 + d
            };
            ranked.push((rank, JobKey::Far(k)));
        }
        self.far_wanted = far.leaves.iter().copied().collect();
        let mut jobs: Vec<JobKey> = Vec::new();
        let mut first_block = true;
        // Where a fast driver is in the next seconds the ground has to be
        // solid, whatever else is missing out to the horizon.
        let moves = self.ground_motion.map_or(Vec2::ZERO, |(_, _, v)| v);
        let soon = |b: IVec2| {
            let at = |t: &f32| self.block_rect_distance(b, f + moves * *t) < 24.0;
            let ahead = [1.0, 2.0, 3.0, 4.0].into_iter().find(at);
            ahead.filter(|_| moves.length() > 8.0)
        };
        for b in blocks {
            let again = self.outdated.contains(&JobKey::Block(*b));
            if (self.blocks.contains(b) && !again) || ready_blocks.contains(b) {
                continue;
            }
            if first_block && !again {
                // The block under the camera goes before anything.
                jobs.push(JobKey::Block(*b));
                first_block = false;
            } else {
                let d = views
                    .iter()
                    .map(|v| self.block_rect_distance(*b, *v))
                    .fold(self.block_rect_distance(*b, f), f32::min);
                let d = soon(*b).filter(|_| !again).map_or(d, |t| t - 2.0e6);
                ranked.push((d, JobKey::Block(*b)));
            }
        }
        let size = self.settings.tile_size;
        for t in tiles {
            let again = self.outdated.contains(&JobKey::Tile(*t));
            if (again || !self.tiles.contains_key(t)) && !ready_tiles.contains(t) {
                let d = views
                    .iter()
                    .map(|v| tile_distance(*t, size, *v))
                    .fold(tile_distance(*t, size, f), f32::min);
                ranked.push((d, JobKey::Tile(*t)));
            }
        }
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        jobs.extend(ranked.into_iter().map(|(_, j)| j));
        let mut replacements = 0;
        for job in jobs {
            if self.inflight.len() >= max {
                break;
            }
            if self.inflight.contains(&job) {
                continue;
            }
            if matches!(job, JobKey::Far(k) if self.far_built.contains_key(&k)) {
                if replacements >= 2 {
                    continue;
                }
                replacements += 1;
            }
            self.spawn_job(job);
        }
    }

    // Keep the voxel transition and its first ring at the original density.
    // Tile keys, the height function and the collision world stay identical.
    fn far_cells(&self, key: FarTileKey) -> usize {
        if self.coarse_horizon && key.level >= 2 {
            (self.settings.far_cells / 2).max(2)
        } else {
            self.settings.far_cells
        }
    }

    fn spawn_job(&mut self, job: JobKey) {
        self.inflight.insert(job);
        let gen = self.gen.clone();
        let mut settings = self.settings.clone();
        if let JobKey::Far(key) = job {
            settings.far_cells = self.far_cells(key);
        }
        let tx = self.tx.clone();
        self.pool.spawn(move || {
            let began = Instant::now();
            let out = match job {
                JobKey::Block(block) => JobOut::Block {
                    block,
                    chunks: build_block(&*gen, &settings, block),
                },
                JobKey::Far(key) => JobOut::Far {
                    key,
                    cells: settings.far_cells,
                    mesh: Arc::new(build_far(&*gen, &settings, key)),
                },
                JobKey::Tile(coord) => JobOut::Tile {
                    coord,
                    tile: build_tile(&*gen, coord, settings.tile_size),
                },
                JobKey::Water => unreachable!("water jobs are spawned by update_water"),
                JobKey::Ground(_) => unreachable!("ground maps are spawned by update_ground"),
                JobKey::LandTop => unreachable!("the land's top is spawned by update_land_top"),
                JobKey::Paint(_) => unreachable!("paint maps are spawned by update_paint"),
            };
            traced(job, began);
            let _ = tx.send(out);
        });
    }

    // -------------------------------------------------------------- voxels

    fn install_blocks(&mut self, world: &mut World, focus: Vec3, wanted: &[IVec2]) {
        if self.ready_blocks.is_empty() {
            return;
        }
        let keep = self.block_keep_range(focus);
        let ready = std::mem::take(&mut self.ready_blocks);
        let wanted: HashSet<IVec2> = wanted.iter().copied().collect();
        let Some(terrain) = world.voxel_terrain_mut() else {
            return;
        };
        let volume = terrain.volume_mut();
        let per = 1i32 << self.settings.voxel_lod;
        for (block, chunks) in ready {
            if !wanted.contains(&block) && !keep(block) {
                continue; // walked away while it was being built
            }
            let mut count = 0;
            if self.outdated.remove(&JobKey::Block(block)) {
                count += renew_block(volume, block, per, chunks);
            } else {
                for (key, samples) in chunks {
                    if volume.insert_generated(key, samples) {
                        count += 1;
                    }
                }
            }
            // Put back edits made here before it unloaded.
            let mine: Vec<IVec3> = self
                .edits
                .keys()
                .copied()
                .filter(|k| IVec2::new(k.x, k.z).div_euclid(IVec2::splat(per)) == block)
                .collect();
            for key in mine {
                if let Some(edit) = self.edits.remove(&key) {
                    volume.restore_edited(edit);
                    count += 1;
                }
            }
            self.blocks.insert(block);
            self.block_chunks.insert(block, count);
            self.stats.installed += 1;
        }
    }

    fn block_keep_range(&self, focus: Vec3) -> impl Fn(IVec2) -> bool {
        let mut centres = vec![self.block_of(focus)];
        centres.extend(self.views.iter().map(|v| self.block_of(*v)));
        let r = self.settings.voxel_blocks as i32 + 1;
        move |b: IVec2| centres.iter().any(|c| (b - *c).abs().max_element() <= r)
    }

    /// All in one go over the chunks: whoever leaves fast drops hundreds of
    /// blocks in one frame.
    fn unload_blocks(&mut self, world: &mut World, gone: &HashSet<IVec2>) {
        if gone.is_empty() {
            return;
        }
        for block in gone {
            self.outdated.remove(&JobKey::Block(*block));
            self.blocks.remove(block);
            self.block_chunks.remove(block);
        }
        let Some(terrain) = world.voxel_terrain_mut() else {
            return;
        };
        let per = 1i32 << self.settings.voxel_lod;
        let volume = terrain.volume_mut();
        let keys: Vec<IVec3> = volume
            .chunk_keys()
            .filter(|k| gone.contains(&IVec2::new(k.x, k.z).div_euclid(IVec2::splat(per))))
            .collect();
        for key in keys {
            if let Some(edit) = volume.evict(key) {
                self.edits.insert(key, edit);
            }
        }
    }

    /// Edits made outside the loaded blocks (a far explosion) go to the
    /// store too, or they would float there on their own.
    fn store_stray_edits(&mut self, world: &mut World) {
        let per = 1i32 << self.settings.voxel_lod;
        let Some(terrain) = world.voxel_terrain_mut() else {
            return;
        };
        let volume = terrain.volume_mut();
        if volume.layout_rev() == self.seen_layout {
            return;
        }
        let stray: Vec<IVec3> = volume
            .edited_chunks()
            .filter(|k| {
                !self
                    .blocks
                    .contains(&IVec2::new(k.x, k.z).div_euclid(IVec2::splat(per)))
            })
            .collect();
        for key in stray {
            if let Some(edit) = volume.evict(key) {
                self.edits.insert(key, edit);
            }
        }
        self.seen_layout = volume.layout_rev();
    }

    // -------------------------------------------------------------- far

    fn update_far(&mut self, world: &mut World, tree: &FarTree) {
        // What to show: each wanted tile once built; until then its built
        // parent (or its built children when merging back).
        let mut shown: Vec<FarTileKey> = Vec::new();
        let here = Vec2::new(self.last_focus.x, self.last_focus.z);
        let mut gaps = Vec::new();
        for &root in &tree.roots {
            self.far_cover(root, tree, &mut shown, &mut gaps);
        }
        self.far_gap = (gaps.iter())
            .map(|k| self.far_rect_distance(*k, here))
            .fold(f32::INFINITY, f32::min);
        let shown_set: HashSet<FarTileKey> = shown.into_iter().collect();
        let Some(terrain) = world.voxel_terrain_mut() else {
            return;
        };
        for key in self.far_shown.difference(&shown_set) {
            terrain.remove_far_tile(*key);
        }
        for key in &shown_set {
            if let Some((_, mesh)) = self.far_built.get(key) {
                if !terrain
                    .far_tiles()
                    .tiles
                    .get(key)
                    .is_some_and(|old| Arc::ptr_eq(old, mesh))
                {
                    terrain.set_far_tile(*key, mesh.clone());
                }
            }
        }
        self.far_shown = shown_set;
        // Forget built tiles nobody wants or shows.
        let keep = |k: &FarTileKey| {
            tree.leaves.contains(k) || tree.split.contains(k) || self.far_shown.contains(k)
        };
        let drop: Vec<FarTileKey> = self
            .far_built
            .keys()
            .copied()
            .filter(|k| !keep(k))
            .collect();
        for k in drop {
            self.far_built.remove(&k);
            self.outdated.remove(&JobKey::Far(k));
        }
    }

    /// Add the tiles that show `key` now to `shown`, and what nothing shows
    /// yet to `gaps`. A tile not made yet is a gap of its own size: the land
    /// beside it, perhaps under the eye, stays. False if there is a gap.
    fn far_cover(
        &self,
        key: FarTileKey,
        tree: &FarTree,
        shown: &mut Vec<FarTileKey>,
        gaps: &mut Vec<FarTileKey>,
    ) -> bool {
        let built = self.far_built.contains_key(&key);
        let (had, holes) = (shown.len(), gaps.len());
        if tree.leaves.contains(&key) {
            if built {
                shown.push(key);
                return true;
            }
            // Merging back: the finer tiles still shown can stand in.
            if self.far_stand_in(key, shown) {
                return true;
            }
            shown.truncate(had);
            gaps.push(key);
            return false;
        }
        if !tree.split.contains(&key) {
            return true; // beyond the view distance
        }
        let mut whole = true;
        for child in far_children(key) {
            whole &= self.far_cover(child, tree, shown, gaps);
        }
        if !whole && built {
            shown.truncate(had);
            gaps.truncate(holes);
            shown.push(key);
            return true;
        }
        whole
    }

    /// The finer tiles shown now that lie in `key`, however much finer: a
    /// fast flight leaves land of several levels behind within one tile. False
    /// when they leave a gap.
    fn far_stand_in(&self, key: FarTileKey, out: &mut Vec<FarTileKey>) -> bool {
        if key.level == 0 {
            return false;
        }
        let f = Vec2::new(self.last_focus.x, self.last_focus.z);
        let views = self.view_points();
        far_children(key).into_iter().all(|c| {
            if self.far_shown.contains(&c) && self.far_built.contains_key(&c) {
                out.push(c);
                return true;
            }
            !self.far_has_land(c)
                || self.far_reach(c, f, &views) > self.settings.view_distance
                || self.far_stand_in(c, out)
        })
    }

    // -------------------------------------------------------------- tiles

    fn install_tiles(&mut self, world: &mut World, focus: Vec3) {
        if self.ready_tiles.is_empty() {
            return;
        }
        let f = Vec2::new(focus.x, focus.z);
        let views = self.view_points();
        let size = self.settings.tile_size;
        let reach = self.settings.content_distance + size;
        // (Its own limit is 1e6 while the land is made ready before play.)
        let began = Instant::now();
        let mut budget = self.settings.install_budget_ms;
        if budget < 1.0e6 {
            budget = budget.min(world.spare_ms("land"));
        }
        if budget <= 0.0 {
            return;
        }
        // Nearest first.
        let mut ready = std::mem::take(&mut self.ready_tiles);
        ready.sort_by(|a, b| {
            self.tile_reach(b.0, f, &views)
                .total_cmp(&self.tile_reach(a.0, f, &views))
        });
        self.ready_tiles = ready;
        let mut first = self.stats.installed == 0;
        while let Some((coord, tile)) = self.ready_tiles.pop() {
            let again = self.outdated.remove(&JobKey::Tile(coord));
            if self.tile_reach(coord, f, &views) > reach {
                continue;
            }
            if self.tiles.contains_key(&coord) {
                if !again {
                    continue;
                }
                self.unload_tile(world, coord);
            }
            let resident = self.install_tile(world, tile);
            self.tiles.insert(coord, resident);
            self.stats.installed += 1;
            // A verify run installs all that is ready: its frames must not
            // depend on how fast this machine is.
            let spent = began.elapsed().as_secs_f32() * 1000.0 > budget;
            if !first && spent && !crate::verify::steady_frames() {
                break;
            }
            first = false;
        }
        world.spend_spare(began);
    }

    fn install_tile(&mut self, world: &mut World, mut tile: Tile) -> ResidentTile {
        let things = tile.len();
        let mut resident = ResidentTile {
            lods: Vec::new(),
            entities: Vec::new(),
            lamps: Vec::new(),
            emitters: Vec::new(),
            solids: Vec::new(),
            set_down: SetDown::default(),
            things,
        };
        if let Some((land, _)) = self.land {
            let own = std::mem::take(&mut tile.solids);
            resident.set_down.bodies.extend(own.iter().filter_map(|s| {
                let (at, half) = s.as_box();
                world.add_land_solid(land, &at, crate::physics::LandShape::Box(half), None)
            }));
            if let Some(l) = world.placed_land_mut(land).filter(|_| !own.is_empty()) {
                resident.set_down.solids.push(l.solids.add(own, true));
            }
            let own = std::mem::take(&mut tile.hulls);
            for s in own.iter().filter(|s| s.is_valid()) {
                let shape = match s.hull.shape(s.size()) {
                    Ok(shape) => crate::physics::LandShape::Hull(shape),
                    Err(e) => {
                        self.errors.push(e);
                        continue;
                    }
                };
                let body = world.add_land_solid(land, &s.place, shape, None);
                resident.set_down.bodies.extend(body);
            }
            if let Some(l) = world.placed_land_mut(land).filter(|_| !own.is_empty()) {
                resident
                    .set_down
                    .solids
                    .push(l.solids.add_shaped(own, true));
            }
        }
        let mut models: Vec<(LodId, Vec<Place>)> = tile.models.into_iter().collect();
        models.sort_by_key(|(id, _)| *id);
        for (model, places) in models {
            if places.is_empty() {
                continue;
            }
            match world.spawn_tile_lod(model, &places, self.settings.content_distance) {
                Ok(id) => {
                    resident.lods.push(id);
                    if let Some((_, pose)) = self.land {
                        let own = crate::lod::instances_from(&places);
                        world.move_lod_places(id, &own, pose.matrix());
                        resident.set_down.lods.push((id, own));
                    }
                }
                Err(e) => {
                    eprintln!("world stream: model {model:?} on tile {}: {e}", tile.coord);
                    self.errors.push(e);
                }
            }
        }
        for m in tile.meshes {
            match world.spawn_prebuilt(m.built, m.packed, m.albedo, m.place) {
                Ok(id) => {
                    if let Some((land, _)) = self.land {
                        let solid = m
                            .solid
                            .and_then(|s| s.map_err(|e| self.errors.push(e)).ok());
                        let hung = world.hang_on_land(land, id, m.place, solid);
                        resident.set_down.bodies.extend(hung);
                        resident.entities.push(id);
                        continue;
                    }
                    let body = m.solid.map(|solid| {
                        let shape = crate::physics::BodyShape::Solid(solid?);
                        world.add_body(id, crate::physics::Body::fixed().shape(shape))
                    });
                    if let Some(Err(e)) = body {
                        self.errors.push(e);
                    }
                    resident.entities.push(id);
                }
                Err(e) => self.errors.push(e),
            }
        }
        for (solid, place) in tile.bodies {
            if let Some((land, _)) = self.land {
                let shape = crate::physics::LandShape::Solid(&solid);
                let body = world.add_land_solid(land, &place, shape, None);
                resident.set_down.bodies.extend(body);
                continue;
            }
            let id = world.spawn(crate::mesh::Mesh::new());
            resident.entities.push(id);
            let shape = crate::physics::BodyShape::Solid(solid);
            let body = crate::physics::Body::fixed().shape(shape);
            let set = world
                .set_place(id, place)
                .and_then(|()| world.add_body(id, body));
            if let Err(e) = set {
                self.errors.push(e);
            }
        }
        if !tile.solids.is_empty() {
            match world.add_solids(tile.solids) {
                Ok(id) => resident.solids.push(id),
                Err(e) => self.errors.push(e),
            }
        }
        if !tile.hulls.is_empty() {
            let hulls = tile
                .hulls
                .into_iter()
                .map(|s| (s.stands_for, s.hull, s.place));
            match world.add_hulls(hulls.collect()) {
                Ok(id) => resident.solids.push(id),
                Err(e) => self.errors.push(e),
            }
        }
        for lamp in tile.lamps {
            match world.add_lamp(lamp) {
                Ok(id) => {
                    if let Some((land, _)) = self.land {
                        world.hang_lamp_on_land(land, id, lamp.position);
                    }
                    resident.lamps.push(id);
                }
                Err(e) => self.errors.push(e),
            }
        }
        for effect in tile.effects {
            // Out of emitter slots: the tile just goes without.
            let there = self.land.map_or(effect, |(_, pose)| effect.moved(pose));
            if let Ok(id) = world.particles_mut().start(there) {
                resident.emitters.push(id);
                if self.land.is_some() {
                    resident.set_down.emitters.push((id, effect));
                }
            }
        }
        resident
    }

    fn unload_tile(&mut self, world: &mut World, coord: IVec2) {
        if let Some(t) = self.tiles.remove(&coord) {
            self.outdated.remove(&JobKey::Tile(coord));
            for id in t.lods {
                world.despawn_lod(id);
            }
            for e in t.entities {
                world.despawn(e);
            }
            for l in t.lamps {
                world.remove_lamp(l);
            }
            for id in t.solids {
                world.remove_solids(id);
            }
            world.clear_land_solids(
                self.land.map(|(id, _)| id),
                t.set_down.bodies,
                t.set_down.solids,
            );
            world.particles_mut().stop_all(&t.emitters);
        }
    }

    // -------------------------------------------------------------- unloading

    fn unload(&mut self, world: &mut World, focus: Vec3) -> bool {
        let keep = self.block_keep_range(focus);
        let gone = self.blocks.iter().copied().filter(|b| !keep(*b)).collect();
        self.unload_blocks(world, &gone);
        let f = Vec2::new(focus.x, focus.z);
        let views = self.view_points();
        let reach = self.settings.content_distance + self.settings.tile_size;
        let gone: Vec<IVec2> = self
            .tiles
            .keys()
            .copied()
            .filter(|c| self.tile_reach(*c, f, &views) > reach)
            .collect();
        let more = gone.len() > 16;
        // Unloading is cheap but not free: a few per frame is plenty.
        for c in gone.into_iter().take(16) {
            self.unload_tile(world, c);
        }
        more
    }

    // -------------------------------------------------------------- water

    /// Keep the ground maps for grass: one around the focus and one around
    /// the first far view (the grass seen through a portal), rebuilt on a
    /// worker when its centre has moved a little, so the blades never run
    /// out; and a coarse one far round the focus, for the sward's colour on
    /// the ground beyond the blades. The focus's map is made ahead of it
    /// when it moves, so fast travel does not outrun it.
    fn update_ground(&mut self, world: &mut World, focus: Vec3) {
        if self.gen.round_ground().is_some() {
            self.update_round_maps(world);
            return;
        }
        let grass = world.voxel_terrain().and_then(|t| t.grass());
        let scatter_reach = world
            .voxel_terrain()
            .and_then(|t| t.ground_layers())
            .map_or(0.0, |l| l.max_scatter_reach());
        if grass.is_none() && scatter_reach < 1.0 {
            if world.ground_map().is_some() {
                world.set_ground_map(None);
            }
            if world.ground_map_view().is_some() {
                world.set_ground_map_view(None);
            }
            if world.ground_map_far().is_some() {
                world.set_ground_map_far(None);
            }
            self.ground_centre = [None, None, None];
            self.ground_motion = None;
            self.ground_missing = false;
            return;
        }
        let here = Vec2::new(focus.x, focus.z);
        self.ground_missing = false;
        self.step_through_ground(world, here);
        // The focus's velocity, smoothed over about half a second; a jump
        // (a teleport, a new start) resets it.
        let now = world.time() as f64;
        let velocity = match self.ground_motion {
            Some((last, t, v)) if now > t => {
                let dt = (now - t) as f32;
                let step = (here - last) / dt;
                if step.length() > 120.0 {
                    Vec2::ZERO
                } else {
                    v.lerp(step, (dt / 0.5).min(1.0))
                }
            }
            Some((_, _, v)) => v,
            None => Vec2::ZERO,
        };
        self.ground_motion = Some((here, now, velocity));
        // No grass on the sand: it fades out over the beach's top 1.5 m.
        // (Nor under a lake, a river or the sea: see below.) Another beach
        // makes every map anew.
        let beach = world.voxel_terrain().and_then(|t| t.beach());
        if beach != self.ground_beach {
            self.ground_beach = beach;
            self.ground_centre = [None, None, None];
        }
        let off_beach = move |h: f32| beach.map_or(1.0, |top| ease((h - top) / 1.5));
        let view = self.views.first().map(|v| Vec2::new(v.x, v.z));
        for level in 0..3 {
            if let Some(map) = self.ground_pending[level].take() {
                let map = Some(Arc::new(map));
                match level {
                    0 => world.set_ground_map(map),
                    1 => world.set_ground_map_view(map),
                    _ => world.set_ground_map_far(map),
                }
            }
            if level == 2 && grass.is_none() {
                continue;
            }
            let scale = world.grass_scale();
            let grass_reach = grass.map_or(0.0, |g| (g.distance * scale).clamp(0.0, 400.0));
            let eff_scatter_reach = (scatter_reach * scale.max(0.0).sqrt()).clamp(0.0, 160.0);
            let reach = grass_reach.max(eff_scatter_reach);
            if reach < 2.0 {
                continue;
            }
            if level == 0 {
                self.ground_missing = !world
                    .ground_map()
                    .is_some_and(|m| holds(m.origin, m.end(), here, reach * 0.5));
            }
            // Where the map is wanted (its centre), how far it reaches, its
            // cells, and when the one it has is stale.
            let speed = velocity.length();
            let (c, half, cell) = match (level, view) {
                (0, _) => {
                    let lead = velocity * GROUND_MAP_LEAD_S;
                    let max_lead = GROUND_MAP_SLACK * 0.5;
                    let lead = if speed * GROUND_MAP_LEAD_S > max_lead {
                        lead * (max_lead / (speed * GROUND_MAP_LEAD_S))
                    } else {
                        lead
                    };
                    (here + lead, reach + GROUND_MAP_SLACK, GROUND_MAP_CELL)
                }
                (1, Some(v)) => (v, reach + GROUND_MAP_SLACK, GROUND_MAP_CELL),
                (1, None) => {
                    // No far view: no map round one (a late build is dropped).
                    if world.ground_map_view().is_some() {
                        world.set_ground_map_view(None);
                    }
                    self.ground_centre[1] = None;
                    continue;
                }
                _ => (here, GROUND_FAR_HALF + GROUND_FAR_MOVE, GROUND_FAR_CELL),
            };
            let stale = self.ground_centre[level].is_none_or(|(old, h)| {
                (h - half).abs() > 1.0
                    || match level {
                        // The map left past the grass on the nearest side is
                        // less than the focus covers while one is made.
                        0 => {
                            let left = h - (old - here).abs().max_element() - reach;
                            left < (speed * GROUND_MAP_LEAD_S).max(GROUND_MAP_SLACK * 0.25)
                        }
                        1 => (old - c).length() > GROUND_MAP_SLACK * 0.75,
                        _ => (old - c).length() > GROUND_FAR_MOVE,
                    }
            });
            if !stale
                || self
                    .inflight
                    .contains(&JobKey::Ground(self.ground_slot[level]))
            {
                continue;
            }
            let slot = self.ground_slot[level];
            self.inflight.insert(JobKey::Ground(slot));
            // The map there is, while the land has not changed under it: the
            // new one takes over what it holds.
            let old = match level {
                0 => world.ground_map(),
                1 => world.ground_map_view(),
                _ => world.ground_map_far(),
            };
            let old = old.filter(|_| self.ground_centre[level].is_some()).cloned();
            self.ground_centre[level] = Some((c, half));
            let gen = self.gen.clone();
            let tx = self.tx.clone();
            self.pool.spawn(move || {
                let began = Instant::now();
                let old = old.as_deref();
                let map = GroundMap::build_up_to(1024, old, c, half, cell, &|x, z| {
                    let h = gen.height(x, z);
                    // No grass under water: it stops at the waterline.
                    let dry = gen
                        .water_level(x, z)
                        .map_or(1.0, |level| ease((h - level + 0.05) / 0.15));
                    let beach = off_beach(h) * dry;
                    let cover = gen.ground_cover(x, z);
                    let green = match cover {
                        Some(g) if h > g.snow_line => 0.0,
                        Some(g) => g.green,
                        None => 1.0,
                    };
                    [
                        h,
                        beach * green,
                        beach * gen.grain(x, z),
                        beach * gen.wild(x, z),
                        cover.map_or(0.0, |g| g.soil),
                    ]
                });
                // What else stands there, for the ground beyond the plants.
                let map = if level == 2 {
                    map.with_plants(old, &|x, z, h, green| {
                        let dry = gen.water_level(x, z).is_none_or(|level| h > level);
                        dry.then(|| gen.low_cover(x, z, h, green)).flatten()
                    })
                } else {
                    map
                };
                traced(JobKey::Ground(slot), began);
                let _ = tx.send(JobOut::Ground { slot, map });
            });
        }
    }

    /// The maps of grass and paint of a round place: all of it at once, made
    /// on a worker, and again when the land has changed.
    fn update_round_maps(&mut self, world: &mut World) {
        let terrain = world.voxel_terrain();
        let grass = terrain.is_some_and(|t| t.grass().is_some());
        let paint = terrain.is_some_and(|t| t.ground_layers().is_some());
        if let Some(map) = self.ground_pending[0].take() {
            world.set_ground_map(Some(Arc::new(map)));
        }
        if let Some(map) = self.paint_pending[0].take() {
            world.set_ground_paint(0, Some(Arc::new(map)));
        }
        self.ground_missing = grass && world.ground_map().is_none();
        self.paint_missing = paint && world.ground_paint()[0].is_none();
        if grass && self.ground_centre[0].is_none() {
            self.ground_centre[0] = Some((Vec2::ZERO, f32::INFINITY));
            self.inflight.insert(JobKey::Ground(self.ground_slot[0]));
            let (gen, tx, slot) = (self.gen.clone(), self.tx.clone(), self.ground_slot[0]);
            self.pool.spawn(move || {
                if let Some(ground) = gen.round_ground() {
                    let map = round_land::grass_map(ground);
                    let _ = tx.send(JobOut::Ground { slot, map });
                }
            });
        }
        if paint && self.paint_centre[0].is_none() {
            self.paint_centre[0] = Some(Vec2::ZERO);
            self.inflight.insert(JobKey::Paint(self.paint_slot[0]));
            let (gen, tx, slot) = (self.gen.clone(), self.tx.clone(), self.paint_slot[0]);
            self.pool.spawn(move || {
                if let Some(ground) = gen.round_ground() {
                    let map = round_land::paint_map(ground);
                    let _ = tx.send(JobOut::Paint { slot, map });
                }
            });
        }
    }

    /// Someone who steps through a portal stands on the land its far view
    /// showed: the grass map made for that view becomes the camera's in the
    /// same frame, and the camera's own becomes the one for looking back.
    fn step_through_ground(&mut self, world: &mut World, here: Vec2) {
        let away = |c: Vec2| (c - here).abs().max_element();
        let left = self.ground_centre[0].is_some_and(|(c, half)| away(c) > half);
        if !left || self.ground_centre[1].is_none_or(|(c, _)| away(c) > GROUND_MAP_SLACK) {
            return;
        }
        self.ground_centre.swap(0, 1);
        self.ground_pending.swap(0, 1);
        self.ground_slot.swap(0, 1);
        let (near, view) = (
            world.ground_map().cloned(),
            world.ground_map_view().cloned(),
        );
        world.set_ground_map(view.or_else(|| near.clone()));
        world.set_ground_map_view(near);
    }

    /// [`Self::step_through_ground`] for the paint. The far view's map is
    /// the coarser one: the fine one round the camera follows when made.
    fn step_through_paint(&mut self, world: &mut World, here: Vec2) {
        let away = |c: Option<Vec2>| c.map(|c| (c - here).abs().max_element());
        let left = away(self.paint_centre[0]).is_some_and(|d| d > PAINT_LEVELS[0].1);
        if !left || away(self.paint_centre[2]).is_none_or(|d| d > PAINT_LEVELS[2].2) {
            return;
        }
        self.paint_centre.swap(0, 2);
        self.paint_pending.swap(0, 2);
        self.paint_slot.swap(0, 2);
        let [near, _, view] = world.ground_paint().clone();
        world.set_ground_paint(0, view.or_else(|| near.clone()));
        world.set_ground_paint(2, near);
    }

    /// Keep the land's top round the focus for the lighting, where the
    /// generator carves caves (`carved_below`): made on a worker, and again
    /// when the focus has moved a good way.
    fn update_land_top(&mut self, world: &mut World, focus: Vec3) {
        // A land with a place of its own keeps no cave light: the lighting
        // has one such map.
        if self.gen.round_ground().is_some() || self.land.is_some() {
            return;
        }
        if let Some(top) = self.land_top_pending.take() {
            world.set_land_top(top.map(Arc::new));
        }
        let c = Vec2::new(focus.x, focus.z);
        // The lighting's height atlas, which the map is resampled to on the
        // worker (the main thread only uploads it).
        let atlas = world
            .shadows()
            .map_or(crate::ShadowSettings::default().atlas_size, |s| {
                s.atlas_size
            });
        let stale = self
            .land_top_centre
            .is_none_or(|(old, size)| (old - c).length() > LAND_TOP_MOVE || size != atlas);
        if !stale || self.inflight.contains(&JobKey::LandTop) {
            return;
        }
        self.inflight.insert(JobKey::LandTop);
        self.land_top_centre = Some((c, atlas));
        let gen = self.gen.clone();
        let tx = self.tx.clone();
        self.pool.spawn(move || {
            let half = Vec2::splat(LAND_TOP_HALF);
            // Caves under the ground, or roofs over it: either way there
            // are places the sky does not reach.
            let shut = gen
                .carved_below(c - half, c + half)
                .or_else(|| gen.solid_above(c - half, c + half));
            let top = shut.map(|_| {
                crate::ground_map::LandTop::build(
                    c,
                    LAND_TOP_HALF,
                    LAND_TOP_CELL,
                    atlas,
                    &|x, z| gen.land_top(x, z),
                )
            });
            let _ = tx.send(JobOut::LandTop { centre: c, top });
        });
    }

    /// The paint past a far map made round `c`: the one there is while it
    /// still reaches far enough, else how far a new one has to. None where
    /// the far map holds all one sees.
    fn outer_paint(&self, c: Vec2) -> Option<OuterPaint> {
        let seen = self.settings.view_distance;
        if seen <= PAINT_LEVELS[1].1 {
            return None;
        }
        // Past what is seen by as far as the focus may have moved on.
        let half = (seen + PAINT_OUTER.2).min(PAINT_OUTER.1);
        Some(match &self.paint_outer {
            Some((at, map)) if (*at - c).length() < PAINT_OUTER.2 => OuterPaint::Kept(map.clone()),
            _ => OuterPaint::Anew(half),
        })
    }

    /// Keep the paint maps around the focus when the ground has texture
    /// sets: built on a worker, again when the focus has moved. Until the
    /// first near and far maps are there the stream is not ready
    /// ([`WorldStream::is_ready`]), so a loading screen waits for them and
    /// the first frame is painted (building them on the main thread held a
    /// frame for seconds).
    fn update_paint(&mut self, world: &mut World, focus: Vec3) {
        if self.gen.round_ground().is_some() {
            return;
        }
        if world
            .voxel_terrain()
            .and_then(|t| t.ground_layers())
            .is_none()
        {
            for level in 0..3 {
                if world.ground_paint()[level].is_some() {
                    world.set_ground_paint(level, None);
                }
            }
            self.paint_centre = [None, None, None];
            self.paint_outer = None;
            self.paint_missing = false;
            return;
        }
        let here = Vec2::new(focus.x, focus.z);
        self.step_through_paint(world, here);
        let view = self.views.first().map(|v| Vec2::new(v.x, v.z));
        for (level, &(cell, half, step)) in PAINT_LEVELS.iter().enumerate() {
            if let Some(map) = self.paint_pending[level].take() {
                if let (1, Some(outer)) = (level, &map.outer) {
                    let centre = (outer.origin + outer.end()) * 0.5;
                    self.paint_outer = Some((centre, outer.clone()));
                }
                world.set_ground_paint(level, Some(Arc::new(map)));
            }
            let c = match (level, view) {
                (2, None) => {
                    // No far view: no map round one (a late build is dropped).
                    if world.ground_paint()[2].is_some() {
                        world.set_ground_paint(2, None);
                    }
                    self.paint_centre[2] = None;
                    continue;
                }
                (2, Some(v)) => v,
                _ => here,
            };
            // The map of a far view one has stepped into is a coarse one.
            let coarse = level < 2
                && world.ground_paint()[level]
                    .as_ref()
                    .is_some_and(|m| m.cell > cell);
            let slot = self.paint_slot[level];
            let stale =
                coarse || self.paint_centre[level].is_none_or(|old| (old - c).length() > step);
            if !stale || self.inflight.contains(&JobKey::Paint(slot)) {
                continue;
            }
            // As for the grass: only what the map there is does not hold.
            let old = world.ground_paint()[level].clone();
            let old = old.filter(|_| self.paint_centre[level].is_some());
            self.paint_centre[level] = Some(c);
            let gen = self.gen.clone();
            self.inflight.insert(JobKey::Paint(slot));
            let tx = self.tx.clone();
            let outer = (level == 1).then(|| self.outer_paint(c)).flatten();
            self.pool.spawn(move || {
                let began = Instant::now();
                let paint = |x: f32, z: f32| gen.paint(x, z);
                let mut map = PaintMap::build_from(old.as_deref(), c, half, cell, &paint);
                map.outer = outer.map(|outer| match outer {
                    OuterPaint::Kept(map) => map,
                    OuterPaint::Anew(half) => {
                        Arc::new(PaintMap::build(c, half, PAINT_OUTER.0, &paint))
                    }
                });
                traced(JobKey::Paint(slot), began);
                let _ = tx.send(JobOut::Paint { slot, map });
            });
        }
        self.paint_missing =
            !world.ground_paint()[..2]
                .iter()
                .zip(&PAINT_LEVELS)
                .all(|(m, (_, half, _))| {
                    m.as_ref()
                        .is_some_and(|m| holds(m.origin, m.end(), here, half * 0.25))
                });
    }

    /// The window moves in steps of a quarter of its size.
    fn water_step(&self) -> f32 {
        let cell = self.settings.water_cell;
        (self.settings.water_window * 0.25 / cell).round().max(1.0) * cell
    }

    /// The water round `mid` as this stream lays it down when the camera is
    /// there, at the sea's own level: for a game's tests of where its land is
    /// wet and where it is dry.
    pub fn lay_water(&self, mid: Vec2) -> crate::water::Water {
        water_window(&*self.gen, mid, &self.settings, None, 0.0)
    }

    /// Move the window's sea to where the tide has it by now.
    fn follow_tide(&self, world: &mut World) {
        let Some(base) = self.gen.sea().map(|s| s.level) else {
            return;
        };
        let level = base + self.tide;
        if let Some(water) = world.water_mut() {
            let off = water.sea().map_or(0.0, |s| (s.level - level).abs());
            if off > TIDE_STEP_M || (off > 0.0 && self.tide == 0.0) {
                water.move_sea(level);
            }
        }
    }

    fn update_water(&mut self, world: &mut World, focus: Vec3) {
        if !self.gen.has_water() {
            return;
        }
        let step = self.water_step();
        let centre = (Vec2::new(focus.x, focus.z) / step).round().as_ivec2();
        if let Some((c, water)) = self.water_pending.take() {
            let mut water = *water;
            if let Some(old) = world.water() {
                // The tide may have moved on since this window was asked for.
                if let Some(sea) = old.sea() {
                    water.move_sea(sea.level);
                }
                water.adopt_state(old);
            }
            world.set_water(Some(water));
            // Edits inside the window: let the water see them.
            if let Some(t) = world.voxel_terrain() {
                let size = t.volume().chunk_world_size();
                let region = *world.water().expect("just set").region();
                let mut changed = vec![false; region.column_count()];
                let mut any = false;
                for key in t.volume().edited_chunks() {
                    let min = Vec2::new(key.x as f32, key.z as f32) * size;
                    crate::water::mark_columns(&region, min, min + Vec2::splat(size), &mut changed);
                    any = true;
                }
                if any {
                    world.resync_water_columns(&changed);
                }
            }
            self.water_centre = Some(c);
        }
        self.follow_tide(world);
        let wanted = centre;
        // A window a fast flight is through in a moment shows nobody anything,
        // and each costs a frame its copying to the card: it stays where it is
        // until the eye is about a second away from its middle. The sea's
        // rings round it carry the picture on.
        let here = Vec2::new(focus.x, focus.z);
        let now = f64::from(world.time());
        let speed = match self.water_motion.replace((here, now)) {
            Some((last, t)) if now > t => (here - last).length() / (now - t) as f32,
            _ => 0.0,
        };
        let holds = self.water_centre.is_some_and(|c| {
            let off = (c.as_vec2() * step - here).length();
            off < (speed - WATER_CALM_MPS).clamp(0.0, WATER_BEHIND_M)
        });
        if holds {
            return;
        }
        // A sea that has moved far breaks on another shore: a new window.
        let ebbed = (self.tide - self.water_tide).abs() >= TIDE_ANEW_M;
        if (self.water_centre == Some(wanted) && !ebbed) || self.inflight.contains(&JobKey::Water) {
            return;
        }
        if self.water_pending.is_some() {
            return;
        }
        // Build the new window on a worker from the generator's shape; the
        // old one keeps running until it is ready.
        self.inflight.insert(JobKey::Water);
        let gen = self.gen.clone();
        let tx = self.tx.clone();
        let settings = self.settings.clone();
        let look = world.water().map(|w| *w.look());
        let tide = self.tide;
        self.water_tide = tide;
        self.pool.spawn(move || {
            let began = Instant::now();
            let mid = wanted.as_vec2() * step;
            let water = water_window(&*gen, mid, &settings, look, tide);
            traced(JobKey::Water, began);
            let _ = tx.send(JobOut::Water {
                centre: wanted,
                water: Box::new(water),
            });
        });
    }
}

/// The water round `mid` as the stream lays it down: the generator's sea,
/// lakes and rivers in a window of `settings.water_window` metres, `tide`
/// metres off the sea's own level.
fn water_window(
    gen: &dyn WorldGenerator,
    mid: Vec2,
    settings: &StreamSettings,
    look: Option<crate::water::WaterLook>,
    tide: f32,
) -> crate::water::Water {
    let sea = gen.sea().map(|s| s.level);
    let level = |x: f32, z: f32| (gen.water_level(x, z)).map(|l| l + sea_tide(sea, tide, l));
    let half = Vec2::splat(settings.water_window * 0.5);
    let (lo, hi) = water_height_range(gen, mid - half, mid + half);
    let region = crate::water::WaterRegion::new(
        mid - half,
        mid + half,
        settings.water_cell,
        lo - 4.0,
        hi + 8.0,
    );
    let shape = GenShape { gen };
    let mut water = crate::water::Water::new(region, &shape)
        .with_backend(crate::water::WaterBackend::preferred());
    if let Some(look) = look {
        water.set_look(look);
    }
    water.fill_channels(level, |x, z, level| gen.perennial_channel(x, z, level));
    if let Some(mut sea) = gen.sea() {
        sea.level += tide;
        water.set_sea_on_land(Some(sea), &|x, z| gen.height(x, z));
    }
    // The window's edges open onto the water outside it: the sea,
    // and a river or lake that carries on past the window.
    water.set_open_edges(level);
    // The levels know nothing of what was cut through the land.
    water.leave_shafts_dry(|x, z| gen.height(x, z));
    for source in gen.water_sources(mid - half, mid + half) {
        water.add_source(source);
    }
    // Long lists the card needs: made here, not in the frame that shows it.
    water.prepare_tables();
    water
}

/// The generator's solid shape, for building water columns on a worker.
struct GenShape<'a> {
    gen: &'a dyn WorldGenerator,
}

impl crate::water::WaterTerrain for GenShape<'_> {
    fn density(&self, p: Vec3) -> f32 {
        self.gen.density(p, self.gen.height(p.x, p.z))
    }

    /// The ground height is asked for once per column, not once per sample
    /// up it: a generator's height can be costly (a whole planet's relief),
    /// and a window has a hundred thousand columns.
    fn column(&self, x: f32, z: f32, y_min: f32, y_max: f32, out: &mut Vec<crate::water::Span>) {
        let column = TerrainColumn::new(self.gen, x, z);
        crate::water::scan_column(|y| column.density(y), y_min, y_max, self.scan_step(), out);
    }
}

/// What the tide adds to a `level` the generator gave: only the sea's moves.
fn sea_tide(sea: Option<f32>, tide: f32, level: f32) -> f32 {
    match sea {
        Some(sea) if crate::water::at_sea(level, sea) => tide,
        _ => 0.0,
    }
}

fn water_height_range(gen: &dyn WorldGenerator, min: Vec2, max: Vec2) -> (f32, f32) {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    let n = 24;
    for z in 0..=n {
        for x in 0..=n {
            let p = min + (max - min) * Vec2::new(x as f32, z as f32) / n as f32;
            let h = gen.height(p.x, p.y);
            if h.is_finite() {
                lo = lo.min(h);
                hi = hi.max(h);
            }
            if let Some(w) = gen.water_level(p.x, p.y) {
                hi = hi.max(w);
            }
        }
    }
    if !lo.is_finite() {
        (0.0, 1.0)
    } else {
        (lo, hi)
    }
}

#[derive(Default)]
struct FarTree {
    roots: Vec<FarTileKey>,
    leaves: HashSet<FarTileKey>,
    split: HashSet<FarTileKey>,
}

fn far_children(key: FarTileKey) -> [FarTileKey; 4] {
    let l = key.level - 1;
    let (x, z) = (key.x * 2, key.z * 2);
    [
        FarTileKey { level: l, x, z },
        FarTileKey {
            level: l,
            x: x + 1,
            z,
        },
        FarTileKey {
            level: l,
            x,
            z: z + 1,
        },
        FarTileKey {
            level: l,
            x: x + 1,
            z: z + 1,
        },
    ]
}

fn tile_distance(c: IVec2, size: f32, f: Vec2) -> f32 {
    let min = c.as_vec2() * size;
    let max = min + Vec2::splat(size);
    (f.clamp(min, max) - f).length()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::rgb;
    use crate::mesh::Shape;

    #[test]
    fn horizon_replacements_keep_the_same_footprint_and_the_old_tile_until_ready() {
        let mut stream = WorldStream::new(
            TestWorld {
                model: None,
                water: false,
            },
            StreamSettings {
                threads: 1,
                far_cells: 8,
                ..Default::default()
            },
        );
        let key = FarTileKey {
            level: 2,
            x: 3,
            z: -1,
        };
        let tree = FarTree {
            roots: vec![key],
            leaves: HashSet::from_iter([key]),
            split: HashSet::default(),
        };
        let mut world = World::default();
        world.set_voxel_terrain(Some(VoxelTerrain::new(Volume::new(1.))));
        let original = Arc::new(build_far(&*stream.gen, &stream.settings, key));
        stream.far_built.insert(key, (8, original.clone()));
        stream.update_far(&mut world, &tree);
        stream.coarse_horizon = true;
        assert_eq!(stream.far_cells(FarTileKey { level: 1, ..key }), 8);
        let mut settings = stream.settings.clone();
        settings.far_cells = stream.far_cells(key);
        assert_eq!(settings.far_cells, 4);
        stream.update_far(&mut world, &tree);
        let shown = |w: &World| w.voxel_terrain().unwrap().far_tiles().tiles[&key].clone();
        assert!(Arc::ptr_eq(&shown(&world), &original));
        let next = Arc::new(build_far(&*stream.gen, &settings, key));
        assert_eq!(original.footprint, next.footprint);
        assert!(next.indices.len() < original.indices.len());
        stream.far_built.insert(key, (4, next.clone()));
        stream.update_far(&mut world, &tree);
        assert!(Arc::ptr_eq(&shown(&world), &next));
    }

    /// Over a planet the globe comes up where land is not laid. It did so for
    /// a few frames whenever finer tiles were wanted, all over the sea.
    #[test]
    fn laid_land_stays_laid_while_finer_tiles_are_made() {
        let gen = TestWorld {
            model: None,
            water: false,
        };
        let settings = StreamSettings {
            threads: 1,
            far_cells: 8,
            voxel_blocks: 0,
            ..Default::default()
        };
        let mut s = WorldStream::new(gen, settings);
        s.last_focus = Vec3::ZERO;
        let mut world = World::default();
        world.set_voxel_terrain(Some(VoxelTerrain::new(Volume::new(1.))));
        let key = FarTileKey {
            level: 2,
            x: 0,
            z: 0,
        };
        let whole = FarTree {
            roots: vec![key],
            leaves: HashSet::from_iter([key]),
            split: HashSet::default(),
        };
        let mesh = Arc::new(build_far(&*s.gen, &s.settings, key));
        s.far_built.insert(key, (8, mesh));
        s.far_wanted = vec![key];
        s.update_far(&mut world, &whole);
        s.note_laid();
        assert_eq!(s.laid_reach(), 0.0, "no ground under the eye yet");
        s.blocks.insert(IVec2::ZERO);
        s.note_laid();
        let view = s.settings.view_distance;
        assert_eq!(s.laid_reach(), view);
        // Finer tiles are wanted and not there: their parent still shows.
        let fine = far_children(key);
        let finer = FarTree {
            roots: vec![key],
            leaves: HashSet::from_iter(fine),
            split: HashSet::from_iter([key]),
        };
        s.far_wanted = fine.to_vec();
        s.update_far(&mut world, &finer);
        s.note_laid();
        assert_eq!(s.laid_reach(), view);
        // New land at the edge that nothing shows yet: only so far.
        let next = FarTileKey { x: 1, ..key };
        let wider = FarTree {
            roots: vec![key, next],
            leaves: HashSet::from_iter([key, next]),
            split: HashSet::default(),
        };
        s.update_far(&mut world, &wider);
        s.note_laid();
        assert_eq!(s.laid_reach(), s.far_size(2).min(view));
    }

    /// A tile behind a fast ship merges over several levels at once. Until it
    /// was made the globe came up in its place, all round the eye.
    #[test]
    fn missing_far_land_leaves_no_wider_gap_than_its_own() {
        let gen = TestWorld {
            model: None,
            water: false,
        };
        let settings = StreamSettings {
            threads: 1,
            far_cells: 8,
            ..Default::default()
        };
        let mut s = WorldStream::new(gen, settings);
        s.last_focus = Vec3::ZERO;
        let key = FarTileKey {
            level: 2,
            x: 0,
            z: 0,
        };
        let [deep, rest @ ..] = far_children(key);
        let fine: Vec<_> = far_children(deep).into_iter().chain(rest).collect();
        let mesh = Arc::new(build_far(&*s.gen, &s.settings, key));
        for k in &fine {
            s.far_built.insert(*k, (8, mesh.clone()));
            s.far_shown.insert(*k);
        }
        let merged = FarTree {
            roots: vec![key],
            leaves: HashSet::from_iter([key]),
            split: HashSet::default(),
        };
        let (mut shown, mut gaps) = (Vec::new(), Vec::new());
        assert!(s.far_cover(key, &merged, &mut shown, &mut gaps));
        assert_eq!(HashSet::from_iter(shown), HashSet::from_iter(fine.clone()));
        // New land at the edge of a tile does not take the rest along.
        let wider = FarTree {
            roots: vec![key],
            leaves: fine.iter().copied().collect(),
            split: HashSet::from_iter([key, deep]),
        };
        s.far_built.remove(&fine[6]);
        let (mut shown, mut gaps) = (Vec::new(), Vec::new());
        assert!(!s.far_cover(key, &wider, &mut shown, &mut gaps));
        assert_eq!((shown.len(), gaps), (6, vec![fine[6]]));
    }

    /// Gentle hills with a sea below 0 and a model on every tile.
    struct TestWorld {
        model: Option<LodId>,
        water: bool,
    }

    impl WorldGenerator for TestWorld {
        fn height(&self, x: f32, z: f32) -> f32 {
            (x * 0.01).sin() * 6.0 + (z * 0.013).cos() * 4.0 + 2.0
        }

        fn populate(&self, tile: &mut Tile) -> EngineResult<()> {
            if let Some(model) = self.model {
                let c = tile.centre();
                let place = Place::new(c.x, self.height(c.x, c.y), c.y);
                tile.place(model, place);
                tile.add_solid(crate::solids::Solid::trunk(&place, 0.5, 1.0));
            }
            Ok(())
        }

        fn water_level(&self, _x: f32, _z: f32) -> Option<f32> {
            self.water.then_some(6.0)
        }
    }

    /// A hill 300 m high with a cave under it at sea level: far deeper
    /// below the ground than `voxel_below` reaches.
    struct CaveUnderAHill {
        tells: bool,
    }

    impl WorldGenerator for CaveUnderAHill {
        fn height(&self, _x: f32, _z: f32) -> f32 {
            300.0
        }

        fn density(&self, p: Vec3, ground: f32) -> f32 {
            let cave = (p - Vec3::new(16.0, 4.0, 16.0)).length() - 6.0;
            (ground - p.y).min(cave)
        }

        fn carved_below(&self, min: Vec2, max: Vec2) -> Option<f32> {
            let near = min.x < 22.0 && max.x > 10.0 && min.y < 22.0 && max.y > 10.0;
            (self.tells && near).then_some(-2.0)
        }
    }

    #[test]
    #[ignore = "full"]
    fn rock_is_generated_down_to_a_cave_far_under_the_ground() {
        let settings = small();
        let cave_chunks = |tells: bool| {
            build_block(&CaveUnderAHill { tells }, &settings, IVec2::ZERO)
                .iter()
                .filter(|(c, _)| c.y == 0)
                .count()
        };
        // Without the generator's word the cave has no walls: nothing is
        // generated 300 m under the ground.
        assert_eq!(cave_chunks(false), 0);
        assert!(cave_chunks(true) > 0);
        // A wild answer does not build to the centre of the earth.
        struct Wild;
        impl WorldGenerator for Wild {
            fn height(&self, _x: f32, _z: f32) -> f32 {
                0.0
            }
            fn carved_below(&self, _min: Vec2, _max: Vec2) -> Option<f32> {
                Some(-1e9)
            }
        }
        assert!(build_block(&Wild, &settings, IVec2::ZERO).len() < 64);
    }

    fn small() -> StreamSettings {
        StreamSettings {
            view_distance: 1500.0,
            content_distance: 200.0,
            tile_size: 64.0,
            threads: 2,
            water_window: 64.0,
            ..StreamSettings::default()
        }
    }

    fn look(world: &mut World, x: f32, z: f32) {
        world.look_first_person((x, 20.0, z), 0.0, 0.0);
    }

    fn pump(world: &mut World) {
        assert!(world.prepare_stream(30.0), "stream got ready");
    }

    /// [`TestWorld`]'s hills, dry towards +x, snow above 5 m.
    struct DryWorld;

    impl WorldGenerator for DryWorld {
        fn height(&self, x: f32, z: f32) -> f32 {
            (x * 0.01).sin() * 6.0 + (z * 0.013).cos() * 4.0 + 2.0
        }

        fn populate(&self, _tile: &mut Tile) -> EngineResult<()> {
            Ok(())
        }

        fn ground_cover(&self, x: f32, _z: f32) -> Option<GroundCover> {
            Some(GroundCover {
                green: (1.0 - x / 1000.0).clamp(0.0, 1.0),
                snow_line: 5.0,
                soil: 0.0,
            })
        }
    }

    /// A river 20 m wide on a plateau 300 m up that falls off it to a pool.
    struct FallWorld;

    impl WorldGenerator for FallWorld {
        fn height(&self, x: f32, z: f32) -> f32 {
            let ground = if z < 503.0 { 300.0 } else { 10.0 };
            ground - if (x - 500.0).abs() < 10.0 { 3.0 } else { 0.0 }
        }

        /// From afar the wall leans over three cells.
        fn far_height(&self, x: f32, z: f32, cell_m: f32) -> f32 {
            let fallen = ((z - 503.0) / (3.0 * cell_m)).clamp(0.0, 1.0);
            self.height(x, 0.0) - 290.0 * fallen
        }

        fn water_level(&self, x: f32, z: f32) -> Option<f32> {
            let level = if z < 503.0 { 299.0 } else { 9.0 };
            ((x - 500.0).abs() < 10.0).then_some(level)
        }
    }

    #[test]
    fn far_land_leans_its_cliffs_and_hangs_no_water_over_them() {
        let s = StreamSettings::default();
        let size = s.block_size();
        let key = FarTileKey {
            level: 0,
            x: (500.0 / size) as i32,
            z: (503.0 / size) as i32,
        };
        let cell = size / s.far_cells as f32;
        let mesh = build_far(&FallWorld, &s, key);
        let water = mesh.water.as_ref().unwrap();
        assert!(!water.indices.is_empty());
        for t in water.indices.chunks_exact(3) {
            let y = [0, 1, 2].map(|i| water.vertices[t[i] as usize][1]);
            let high = y.into_iter().fold(f32::MIN, f32::max);
            let low = y.into_iter().fold(f32::MAX, f32::min);
            assert!(high - low <= cell, "a pane of water from {low} to {high}");
        }
        // Some of the land's points stand half way down the wall.
        let (lo, hi) = (mesh.min.y, mesh.max.y);
        assert!(lo < 150.0 && hi > 290.0, "{lo} {hi}");
        let lean = FallWorld.far_height(0.0, 503.0 + 1.5 * cell, cell);
        assert!((lean - 155.0).abs() < 1.0);
    }

    /// [`TestWorld`]'s hills with a tarn: a round lake at 40 m in a bowl on
    /// a hill, far above the sea at 0, fed by a spring.
    struct TarnWorld;

    impl TarnWorld {
        const AT: Vec2 = Vec2::new(900.0, 300.0);
    }

    impl WorldGenerator for TarnWorld {
        fn height(&self, x: f32, z: f32) -> f32 {
            let d = Vec2::new(x, z).distance(Self::AT);
            let hills = (x * 0.01).sin() * 6.0 + (z * 0.013).cos() * 4.0 + 2.0;
            // A hill 46 m high with a bowl 10 m deep in its top.
            let hill = 46.0 * (1.0 - d / 400.0).clamp(0.0, 1.0);
            let bowl = 16.0 * (1.0 - d / 120.0).clamp(0.0, 1.0);
            hills.max(hill) - bowl
        }

        fn sea(&self) -> Option<crate::water::Sea> {
            Some(crate::water::Sea::calm(0.0))
        }

        fn water_level(&self, x: f32, z: f32) -> Option<f32> {
            if Vec2::new(x, z).distance(Self::AT) < 110.0 {
                Some(40.0)
            } else {
                Some(0.0)
            }
        }

        fn water_sources(&self, min: Vec2, max: Vec2) -> Vec<crate::water::WaterSource> {
            let inside = Self::AT.cmpge(min).all() && Self::AT.cmple(max).all();
            if inside {
                vec![crate::water::WaterSource {
                    position: Vec3::new(Self::AT.x, 41.0, Self::AT.y),
                    rate: 0.5,
                }]
            } else {
                Vec::new()
            }
        }
    }

    #[test]
    #[ignore = "full"]
    fn a_lake_above_the_sea_is_drawn_far_away_and_simulated_close_up() {
        // Far away: the tile that holds the tarn carries its sheet, at the
        // lake's level; a tile of plain coast carries none (the sea is drawn
        // by the water itself).
        let gen: Arc<dyn WorldGenerator> = Arc::new(TarnWorld);
        let s = small();
        let size = s.block_size();
        let key = |p: Vec2| FarTileKey {
            level: 0,
            x: (p.x / size).floor() as i32,
            z: (p.y / size).floor() as i32,
        };
        let tarn = build_far(&*gen, &s, key(TarnWorld::AT));
        assert!(tarn.water_triangle_count() > 0, "the tarn has a sheet");
        let sheet = tarn.water.as_ref().unwrap();
        assert!(sheet.vertices.iter().any(|v| v[1] == 40.0 && v[3] > 1.0));
        assert!(sheet.vertices.iter().all(|v| v[1] <= 40.0));
        let coast = build_far(&*gen, &s, key(Vec2::new(-3000.0, 0.0)));
        assert_eq!(coast.water_triangle_count(), 0);

        // Close up: the water window fills the tarn to its level and takes
        // the generator's spring.
        let mut world = World::new();
        world
            .set_stream(Some(WorldStream::new(TarnWorld, s)))
            .unwrap();
        look(&mut world, TarnWorld::AT.x, TarnWorld::AT.y);
        pump(&mut world);
        let water = world.water().expect("a water window");
        let at = Vec3::new(TarnWorld::AT.x, 39.0, TarnWorld::AT.y);
        let surface = water.surface_at(at).expect("the tarn is wet");
        assert!((surface - 40.0).abs() < 0.5, "tarn surface at {surface}");
        assert_eq!(water.sources.len(), 1);
    }

    #[test]
    #[ignore = "full"]
    fn a_generators_ground_cover_reaches_the_terrain_and_the_far_tiles() {
        let mut world = World::new();
        world
            .set_stream(Some(WorldStream::new(DryWorld, small())))
            .unwrap();
        look(&mut world, 0.0, 0.0);
        pump(&mut world);
        let terrain = world.voxel_terrain().expect("streamed ground");
        let here = terrain.ground_cover(0.0, 0.0).expect("cover");
        assert_eq!(here.green, 1.0);
        assert_eq!(here.snow_line, 5.0);
        assert_eq!(terrain.ground_cover(1000.0, 0.0).unwrap().green, 0.0);

        // A far tile carries how bare each vertex is in its spare half word:
        // 0 where it is green, -1 where it is dry.
        let gen: Arc<dyn WorldGenerator> = Arc::new(DryWorld);
        let bare = |tile: &FarTileMesh, i: usize| {
            ((tile.vertices[i * 5 + 4] >> 16) as u16 as i16) as f32 / 32767.0
        };
        let green_tile = build_far(
            &*gen,
            &small(),
            FarTileKey {
                level: 0,
                x: -2,
                z: 0,
            },
        );
        let dry_tile = build_far(
            &*gen,
            &small(),
            FarTileKey {
                level: 0,
                x: 20,
                z: 0,
            },
        );
        assert_eq!(bare(&green_tile, 0), 0.0);
        assert_eq!(bare(&dry_tile, 0), -1.0);

        // A world without cover leaves the half word at 0, as before.
        let plain: Arc<dyn WorldGenerator> = Arc::new(TestWorld {
            model: None,
            water: false,
        });
        let tile = build_far(
            &*plain,
            &small(),
            FarTileKey {
                level: 0,
                x: 20,
                z: 0,
            },
        );
        assert!((0..tile.vertices.len() / 5).all(|i| bare(&tile, i) == 0.0));
    }

    /// A ring's deck ends at its walls, whatever size of tile straddles the
    /// edge, and nothing waits for land that never comes.
    #[test]
    fn land_ends_where_the_settings_say() {
        let mut settings = StreamSettings::default();
        let edge = Vec2::new(f32::INFINITY, settings.block_size() * 5.0);
        settings.land_within = Some((-edge, edge));
        assert!(settings.validate().is_ok());
        let world = TestWorld {
            model: None,
            water: false,
        };
        for level in [0, 2, 4] {
            let size = settings.block_size() * (1u32 << level) as f32;
            let z = ((edge.y - 1.0) / size).floor() as i32;
            let tile = build_far(&world, &settings, FarTileKey { level, x: 3, z });
            let far = (0..tile.vertices.len() / 5)
                .map(|i| tile.origin.z + f32::from_bits(tile.vertices[i * 5 + 2]))
                .fold(f32::MIN, f32::max);
            assert_eq!(far, edge.y, "level {level}");
            assert!(tile.triangle_count() > 0);
        }
        let block = settings.block_size();
        assert!(settings.has_land(IVec2::new(900, 4), block));
        assert!(!settings.has_land(IVec2::new(0, 5), block));
        assert!(!settings.has_land(IVec2::new(0, -6), block));
        settings.land_within = Some((-edge, edge + 1.0));
        assert!(settings.validate().is_err());
    }

    #[test]
    fn gathering_unloaded_ground_matches_sampling_it_point_by_point() {
        let gen: Arc<dyn WorldGenerator> = Arc::new(TestWorld {
            model: None,
            water: false,
        });
        let source = Arc::new(GenSource {
            gen: gen.clone(),
            voxel: 1.0,
        });
        let mut volume = crate::volume::Volume::new(1.0).with_source(source.clone());
        // One chunk loaded (and edited), the rest of the region not.
        volume.dig_sphere(Vec3::new(8.0, 2.0, 8.0), 3.0);
        // A block with no chunk loaded is read from the source alone (on
        // another thread, in the renderer) and comes out the same.
        let far = IVec3::new(300, -6, 300);
        let job = volume.source_gather(far, 2, 12).expect("no chunk there");
        let mut here = Vec::new();
        volume.gather(far, 2, 12, &mut here);
        assert_eq!(job.run(), here);
        // A block that touches the edited chunk: the source's part from the
        // job, the loaded chunk laid over it.
        let near = IVec3::new(-5, -6, -7);
        let job = volume.source_gather(near, 1, 12).expect("partly loaded");
        let mut block = job.run();
        volume.gather(near, 1, 12, &mut here);
        assert_ne!(block, here, "the dig is not in the source");
        assert!(volume.overlay_loaded(near, 1, 12, &mut block));
        assert_eq!(block, here);
        assert!(!volume.overlay_loaded(near, 1, 12, &mut block));
        for stride in [1, 2, 4] {
            let origin = IVec3::new(-5, -6, -7) * stride;
            let mut fast = Vec::new();
            volume.gather(origin, stride, 12, &mut fast);
            let mut i = 0;
            for z in 0..12 {
                for y in 0..12 {
                    for x in 0..12 {
                        let g = origin + IVec3::new(x, y, z) * stride;
                        let want = volume.corner(g);
                        let got = fast[i];
                        // Packing keeps the material in the low mantissa bits.
                        assert!((want - got).abs() < 1e-3, "{g}: {want} vs {got}");
                        i += 1;
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "full"]
    fn ground_loads_around_the_camera_and_unloads_behind_it() {
        let mut world = World::new();
        look(&mut world, 10.0, 10.0);
        let gen = TestWorld {
            model: None,
            water: false,
        };
        world
            .set_stream(Some(WorldStream::new(gen, small())))
            .unwrap();
        pump(&mut world);
        let stats = world.stream().unwrap().stats();
        assert_eq!(stats.voxel_blocks, 9, "3 x 3 blocks around the camera");
        assert!(
            stats.voxel_chunks >= 9 * 16,
            "every column has surface chunks"
        );
        assert!(stats.far_shown > 0);
        // The volume answers below and above the loaded chunks from the
        // generator: deep is solid, high is open.
        let t = world.voxel_terrain().unwrap();
        assert!(t.is_solid(Vec3::new(10.0, -200.0, 10.0)));
        assert!(!t.is_solid(Vec3::new(10.0, 200.0, 10.0)));
        assert!(t.volume().has_source());

        // 2 km away: the old blocks go, new ones come.
        look(&mut world, 2000.0, 10.0);
        pump(&mut world);
        let s = world.stream().unwrap();
        assert_eq!(s.stats().voxel_blocks, 9);
        let block = s.settings().block_size();
        let t = world.voxel_terrain().unwrap();
        assert!(t
            .volume()
            .chunk_keys()
            .all(|k| (k.x as f32 * 32.0 - 2000.0).abs() < block * 3.0));
    }

    #[test]
    #[ignore = "full"]
    fn far_views_load_the_ground_and_tiles_around_them() {
        let mut world = World::new();
        look(&mut world, 0.0, 0.0);
        let model = world
            .spawn_lod(vec![crate::lod::LodLevel::new(
                Shape::box_at((0.0, 0.5, 0.0), (1.0, 1.0, 1.0), rgb(200, 100, 50)).unwrap(),
                100.0,
            )])
            .unwrap();
        let settings = StreamSettings {
            far_view_content: 100.0,
            ..small()
        };
        world
            .set_stream(Some(WorldStream::new(
                TestWorld {
                    model: Some(model),
                    water: false,
                },
                settings,
            )))
            .unwrap();
        // Far past the content distance (200 m) and the voxel blocks.
        let far = Vec3::new(1200.0, 10.0, 300.0);
        world.set_far_views(&[far]).unwrap();
        pump(&mut world);
        let s = world.stream().unwrap();
        assert!(s.ground_ready_at(far), "solid ground under the far view");
        let tile = (Vec2::new(far.x, far.z) / s.settings.tile_size)
            .floor()
            .as_ivec2();
        assert!(
            s.tiles.contains_key(&tile),
            "the far view's tile is populated"
        );
        let size = s.far_size(0);
        assert!(
            s.far_shown.iter().any(|k| k.level == 0
                && Vec2::new(k.x as f32, k.z as f32) * size
                    == (Vec2::new(far.x, far.z) / size).floor() * size),
            "fine far ground under the far view"
        );
        // Without the view, it all goes again.
        world.set_far_views(&[]).unwrap();
        for _ in 0..40 {
            world.tick_stream();
        }
        let s = world.stream().unwrap();
        assert!(!s.ground_ready_at(far));
        assert!(!s.tiles.contains_key(&tile));
    }

    #[test]
    #[ignore = "full"]
    fn a_moving_camera_gets_its_grass_map_made_ahead_of_it() {
        let mut world = World::new();
        look(&mut world, 0.0, 0.0);
        let stream = WorldStream::new(
            TestWorld {
                model: None,
                water: false,
            },
            small(),
        )
        .with_terrain(|t| {
            t.with_grass(Some(crate::proc_terrain::Grass {
                height: 0.4,
                density: 1.0,
                distance: 40.0,
            }))
        });
        world.set_stream(Some(stream)).unwrap();
        pump(&mut world);
        world
            .ground_map()
            .cloned()
            .expect("a grass map round the camera");
        // Run along +x at 8 m/s, a tenth of a second a step, until a new map
        // comes: it is centred ahead of the camera, and the grass round the
        // camera never reaches the edge of the map it has.
        let mut x = 0.0;
        let mut ahead = None;
        for step in 1..400 {
            x += 0.8;
            world.set_time(step as f32 * 0.1);
            look(&mut world, x, 0.0);
            world.tick_stream();
            let map = world.ground_map().cloned().unwrap();
            let end = map.end();
            assert!(
                map.origin.x <= x - 40.0 && end.x >= x + 40.0,
                "the grass at {x} m is on the map ({} .. {})",
                map.origin.x,
                end.x
            );
            let centre = (map.origin.x + end.x) * 0.5;
            if centre > x + 2.0 {
                ahead = Some(centre - x);
                break;
            }
            crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(5));
        }
        let ahead = ahead.expect("a map made ahead of the camera");
        assert!(ahead <= GROUND_MAP_SLACK * 0.5 + 1.0, "{ahead}");
    }

    #[test]
    #[ignore = "full"]
    fn a_far_view_gets_its_own_grass_map() {
        let mut world = World::new();
        look(&mut world, 0.0, 0.0);
        let stream = WorldStream::new(
            TestWorld {
                model: None,
                water: false,
            },
            small(),
        )
        .with_terrain(|t| {
            t.with_grass(Some(crate::proc_terrain::Grass {
                height: 0.4,
                density: 1.0,
                distance: 40.0,
            }))
        });
        world.set_stream(Some(stream)).unwrap();
        pump(&mut world);
        assert!(world.ground_map_view().is_none(), "no far view, no map");
        let far = Vec3::new(2600.0, 10.0, 300.0);
        world.set_far_views(&[far]).unwrap();
        for _ in 0..200 {
            world.tick_stream();
            if world.ground_map_view().is_some() {
                break;
            }
            crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(5));
        }
        let map = world
            .ground_map_view()
            .cloned()
            .expect("a grass map round the far view");
        let reach = map.cell * (map.n - 1) as f32;
        let centre = map.origin + Vec2::splat(reach * 0.5);
        assert!((centre - Vec2::new(far.x, far.z)).length() < 2.0);
        // The one round the camera stays where it was.
        let near = world.ground_map().cloned().expect("the camera's grass map");
        assert!(near.origin.length() < 100.0);
        world.set_far_views(&[]).unwrap();
        world.tick_stream();
        assert!(world.ground_map_view().is_none());
    }

    #[test]
    #[ignore = "full"]
    fn a_far_view_gets_its_own_ground_paint() {
        use crate::ground_paint::GroundLayers;
        let set = || crate::texgen::TextureLayer {
            size: 4,
            tile_metres: 2.0,
            albedo: vec![255; 64].into(),
            normal: vec![128; 64].into(),
            orm: vec![200; 64].into(),
            normal_scale: 1.0,
        };
        let layers = GroundLayers::new(vec![set()]).unwrap();
        let mut world = World::new();
        look(&mut world, 0.0, 0.0);
        let stream = WorldStream::new(
            TestWorld {
                model: None,
                water: false,
            },
            small(),
        )
        .with_terrain(move |t| t.with_ground_layers(Some(layers.clone())));
        world.set_stream(Some(stream)).unwrap();
        pump(&mut world);
        assert!(
            world.ground_paint()[0].is_some(),
            "near paint before the stream is ready"
        );
        assert!(
            world.ground_paint()[2].is_none(),
            "no far view, no third map"
        );
        // A far view past the far map's reach (1536 m) gets its own map.
        let far = Vec3::new(2600.0, 10.0, 300.0);
        world.set_far_views(&[far]).unwrap();
        for _ in 0..200 {
            world.tick_stream();
            if world.ground_paint()[2].is_some() {
                break;
            }
            crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(5));
        }
        let map = world.ground_paint()[2]
            .clone()
            .expect("a paint map round the far view");
        let reach = map.cell * map.n as f32;
        let centre = map.origin + Vec2::splat(reach * 0.5);
        assert!((centre - Vec2::new(far.x, far.z)).length() < map.cell * 2.0);
        // Without the view it goes again.
        world.set_far_views(&[]).unwrap();
        world.tick_stream();
        assert!(world.ground_paint()[2].is_none());
    }

    /// Past the far map a mountain wore the plain colour of its rock, and
    /// was painted over as one came nearer.
    #[test]
    #[ignore = "full"]
    fn the_land_is_painted_to_the_horizon() {
        use crate::ground_paint::GroundLayers;
        let set = crate::texgen::TextureLayer {
            size: 4,
            tile_metres: 2.0,
            albedo: vec![255; 64].into(),
            normal: vec![128; 64].into(),
            orm: vec![200; 64].into(),
            normal_scale: 1.0,
        };
        let layers = GroundLayers::new(vec![set]).unwrap();
        let mut world = World::new();
        look(&mut world, 0.0, 0.0);
        let land = TestWorld {
            model: None,
            water: false,
        };
        let settings = StreamSettings {
            view_distance: 5000.0,
            ..small()
        };
        let stream = WorldStream::new(land, settings)
            .with_terrain(move |t| t.with_ground_layers(Some(layers.clone())));
        world.set_stream(Some(stream)).unwrap();
        pump(&mut world);
        let outer = |world: &World| world.ground_paint()[1].as_ref().unwrap().outer.clone();
        let first = outer(&world).expect("paint past the far map");
        assert!(first.origin.max_element() <= -5000.0 && first.end().min_element() >= 5000.0);
        // A few hundred metres on the far map is made anew, this one stays.
        let origin = |world: &World| world.ground_paint()[1].as_ref().unwrap().origin;
        let was = origin(&world);
        look(&mut world, 500.0, 0.0);
        pump(&mut world);
        assert_ne!(origin(&world), was);
        assert!(Arc::ptr_eq(&first, &outer(&world).unwrap()));
    }

    #[test]
    #[ignore = "full"]
    fn a_start_with_the_surroundings_of_the_last_makes_nothing_anew() {
        let set = crate::texgen::TextureLayer {
            size: 4,
            tile_metres: 2.0,
            albedo: vec![255; 64].into(),
            normal: vec![128; 64].into(),
            orm: vec![200; 64].into(),
            normal_scale: 1.0,
        };
        let layers = crate::ground_paint::GroundLayers::new(vec![set]).unwrap();
        let start = || {
            let layers = layers.clone();
            let grass = crate::Grass::default();
            let mut world = World::new();
            look(&mut world, 10.0, 20.0);
            let stream = WorldStream::new(DryWorld, small()).with_terrain(move |t| {
                t.with_ground_layers(Some(layers.clone()))
                    .with_grass(Some(grass))
            });
            world.set_stream(Some(stream)).unwrap();
            world
        };
        let mut first = start();
        assert!(first.stream().unwrap().surroundings(&first).is_none());
        pump(&mut first);
        let made = first.stream().unwrap().surroundings(&first).unwrap();

        let mut again = start();
        again.stream_mut().unwrap().hold(true);
        again.tick_stream();
        let stream = again.stream_mut().unwrap();
        assert!(stream.inflight.is_empty(), "it rests");
        stream.take_up(engine_shelf::copy(&made).unwrap());
        again.tick_stream();
        let stream = again.stream().unwrap();
        assert!(stream.is_ready(), "waits for {:?}", stream.waiting_for());
        let anew = |job: &&JobKey| !matches!(job, JobKey::Tile(_) | JobKey::Water);
        assert_eq!(stream.inflight.iter().find(anew), None);
        let [old, new] = [&first, &again].map(|w| w.voxel_terrain().unwrap().volume());
        assert_eq!(old.chunk_keys().count(), new.chunk_keys().count());
        for key in old.chunk_keys() {
            assert_eq!(old.samples(key).unwrap()[..], new.samples(key).unwrap()[..]);
        }
        assert_eq!(first.ground_map(), again.ground_map());
        assert_eq!(first.ground_map_far(), again.ground_map_far());
        assert_eq!(first.ground_paint(), again.ground_paint());
    }

    /// Solvane issue 550: grass stood behind a portal, one stepped through,
    /// and the ground was bare until a new map was made.
    #[test]
    #[ignore = "full"]
    fn a_step_through_a_portal_takes_grass_and_paint_along() {
        let set = crate::texgen::TextureLayer {
            size: 4,
            tile_metres: 2.0,
            albedo: vec![255; 64].into(),
            normal: vec![128; 64].into(),
            orm: vec![200; 64].into(),
            normal_scale: 1.0,
        };
        let layers = crate::ground_paint::GroundLayers::new(vec![set]).unwrap();
        let mut world = World::new();
        look(&mut world, 0.0, 0.0);
        let stream = WorldStream::new(
            TestWorld {
                model: None,
                water: false,
            },
            small(),
        )
        .with_terrain(move |t| {
            t.with_ground_layers(Some(layers.clone())).with_grass(Some(
                crate::proc_terrain::Grass {
                    height: 0.4,
                    density: 1.0,
                    distance: 40.0,
                },
            ))
        });
        world.set_stream(Some(stream)).unwrap();
        pump(&mut world);
        // What the camera's maps reach at `x`, `z`: grass, paint.
        let covered = |world: &World, x: f32, z: f32| {
            let at = Vec2::new(x, z);
            let paint = world.ground_paint()[0].as_ref().unwrap();
            let grass = world.ground_map().unwrap();
            (
                holds(grass.origin, grass.end(), at, 30.0),
                holds(paint.origin, paint.end(), at, 60.0),
            )
        };
        let (x, z) = (2600.0, 300.0);
        world.set_far_views(&[Vec3::new(x, 10.0, z)]).unwrap();
        pump(&mut world);
        assert_eq!(covered(&world, x, z), (false, false));
        // Through, with the door still open behind one: both sides keep
        // their ground in the very next frame.
        look(&mut world, x, z);
        world.set_far_views(&[Vec3::new(0.0, 10.0, 0.0)]).unwrap();
        world.tick_stream();
        assert_eq!(covered(&world, x, z), (true, true));
        let back = world.ground_map_view().expect("grass for looking back");
        assert!(holds(back.origin, back.end(), Vec2::ZERO, 30.0));
        let back = world.ground_paint()[2].as_ref().unwrap();
        assert!(holds(back.origin, back.end(), Vec2::ZERO, 60.0));
        pump(&mut world);
        assert_eq!(covered(&world, x, z), (true, true));
        let fine = world.ground_paint()[0].as_ref().unwrap().cell;
        assert_eq!(fine, PAINT_LEVELS[0].0, "the fine paint follows");
        // A jump with no view of the place first: not ready until the maps
        // of the new place are there.
        world.set_far_views(&[]).unwrap();
        look(&mut world, -2600.0, 0.0);
        world.tick_stream();
        assert!(!world.stream().unwrap().is_ready());
        pump(&mut world);
        assert_eq!(covered(&world, -2600.0, 0.0), (true, true));
    }

    #[test]
    #[ignore = "full"]
    fn far_tiles_shown_never_overlap() {
        let mut world = World::new();
        look(&mut world, 300.0, -40.0);
        world
            .set_stream(Some(WorldStream::new(
                TestWorld {
                    model: None,
                    water: false,
                },
                small(),
            )))
            .unwrap();
        pump(&mut world);
        let s = world.stream().unwrap();
        let shown: Vec<FarTileKey> = s.far_shown.iter().copied().collect();
        let rect = |k: &FarTileKey| {
            let size = s.far_size(k.level);
            let min = Vec2::new(k.x as f32, k.z as f32) * size;
            (min, min + Vec2::splat(size))
        };
        for (i, a) in shown.iter().enumerate() {
            for b in &shown[i + 1..] {
                let (a0, a1) = rect(a);
                let (b0, b1) = rect(b);
                let overlap = a0.cmplt(b1).all() && b0.cmplt(a1).all();
                assert!(!overlap, "{a:?} overlaps {b:?}");
            }
        }
        // The camera's own ground is covered by base-size tiles.
        let f = Vec2::new(300.0, -40.0);
        assert!(shown.iter().any(|k| {
            let (a, b) = rect(k);
            k.level == 0 && f.cmpge(a).all() && f.cmplt(b).all()
        }));
    }

    #[test]
    #[ignore = "full"]
    fn edits_survive_unloading_and_come_back() {
        let mut world = World::new();
        look(&mut world, 0.0, 0.0);
        world
            .set_stream(Some(WorldStream::new(
                TestWorld {
                    model: None,
                    water: false,
                },
                small(),
            )))
            .unwrap();
        pump(&mut world);
        let hole = Vec3::new(5.0, 3.0, 5.0);
        let ground = world.stream().unwrap().height_at(hole.x, hole.z);
        let probe = Vec3::new(hole.x, ground - 1.0, hole.z);
        assert!(world.voxel_terrain().unwrap().is_solid(probe));
        let changed = world
            .voxel_terrain_mut()
            .unwrap()
            .dig_sphere(Vec3::new(hole.x, ground, hole.z), 3.0);
        assert!(changed > 0);
        assert!(!world.voxel_terrain().unwrap().is_solid(probe));

        look(&mut world, 3000.0, 0.0);
        pump(&mut world);
        let s = world.stream().unwrap();
        assert!(s.stats().stored_edits > 0, "the dug chunks were kept");
        // Out of range, the volume falls back to the untouched generator.
        assert!(world.voxel_terrain().unwrap().is_solid(probe));

        look(&mut world, 0.0, 0.0);
        pump(&mut world);
        assert!(
            !world.voxel_terrain().unwrap().is_solid(probe),
            "the hole is back"
        );
        assert_eq!(world.stream().unwrap().stats().stored_edits, 0);
    }

    #[test]
    #[ignore = "full"]
    fn saved_games_keep_edits_of_unloaded_ground() {
        let gen = || TestWorld {
            model: None,
            water: false,
        };
        let mut world = World::new();
        look(&mut world, 0.0, 0.0);
        world
            .set_stream(Some(WorldStream::new(gen(), small())))
            .unwrap();
        pump(&mut world);
        let ground = world.stream().unwrap().height_at(5.0, 5.0);
        let probe = Vec3::new(5.0, ground - 1.0, 5.0);
        world
            .voxel_terrain_mut()
            .unwrap()
            .dig_sphere(Vec3::new(5.0, ground, 5.0), 3.0);
        // Walk away so the dug chunks sit in the stream's store, then save.
        look(&mut world, 3000.0, 0.0);
        pump(&mut world);
        assert!(world.stream().unwrap().stats().stored_edits > 0);
        let bytes = world.save_to_bytes(&()).unwrap();

        let mut fresh = World::new();
        look(&mut fresh, 3000.0, 0.0);
        fresh
            .set_stream(Some(WorldStream::new(gen(), small())))
            .unwrap();
        pump(&mut fresh);
        fresh.load_from_bytes(&bytes).unwrap();
        look(&mut fresh, 0.0, 0.0);
        pump(&mut fresh);
        assert!(
            !fresh.voxel_terrain().unwrap().is_solid(probe),
            "the hole came back from the save"
        );
    }

    /// The main thread only puts a tile's meshes in: their vertices are
    /// packed for the card and their triangles sorted on the worker.
    #[test]
    fn a_tiles_meshes_come_ready_for_the_card_and_to_walk_on() {
        let mut world = World::new();
        let gen = TestWorld {
            model: None,
            water: false,
        };
        let mut stream = WorldStream::new(gen, small());
        let mut tile = Tile::new(IVec2::ZERO, 64.0);
        let rock = Shape::ball((0.0, 0.0, 0.0), 1.0, rgb(120, 110, 100)).unwrap();
        tile.spawn_solid(rock.clone(), Place::new(3.0, 0.0, 3.0).with_scale(2.0));
        tile.spawn(rock, Place::new(9.0, 0.0, 3.0));
        let made = stream.install_tile(&mut world, tile);
        assert!(stream.errors.is_empty(), "{:?}", stream.errors);
        assert_eq!(made.entities.len(), 2);
        for id in &made.entities {
            assert!(world.packed_ahead.contains_key(id));
        }
        assert!(world.has_body(made.entities[0]) && !world.has_body(made.entities[1]));
        // One that goes before it was drawn leaves nothing behind.
        world.despawn(made.entities[0]);
        assert_eq!(world.packed_ahead.len(), 1);
    }

    /// A model placed on a tile can have its exact triangles as a body: it
    /// stops what falls on it, draws nothing and goes with the tile.
    #[test]
    fn a_placed_models_exact_body_comes_and_goes_with_its_tile() {
        let mut world = World::new();
        let gen = TestWorld {
            model: None,
            water: false,
        };
        let mut stream = WorldStream::new(gen, small());
        let mut tile = Tile::new(IVec2::ZERO, 64.0);
        let slab = Shape::box_at((0.0, 0.5, 0.0), (2.0, 1.0, 2.0), rgb(120, 110, 100)).unwrap();
        let at = Place::new(3.0, 0.0, 3.0).with_scale(2.0);
        let solid = crate::physics::SolidMesh::new(&slab.prepare(), &at).unwrap();
        tile.add_solid_mesh(solid, at);
        let made = stream.install_tile(&mut world, tile);
        assert!(stream.errors.is_empty(), "{:?}", stream.errors);
        world.tick_physics(1.0 / 60.0);
        let down = |w: &World| w.cast_ray(Vec3::new(4.5, 9.0, 3.0), Vec3::NEG_Y, 20.0);
        assert!((down(&world).unwrap().point.y - 2.0).abs() < 0.01);
        assert!(world.packed_ahead.is_empty());
        stream.tiles.insert(IVec2::ZERO, made);
        stream.unload_tile(&mut world, IVec2::ZERO);
        world.tick_physics(1.0 / 60.0);
        // (What is left is the world's own floor.)
        assert!(down(&world).is_none_or(|h| h.point.y < 0.01));
    }

    #[test]
    #[ignore = "full"]
    fn laid_tiles_stand_at_once_and_make_room_for_the_next_place() {
        let mut world = World::new();
        let cube = Shape::box_at((0.0, 0.5, 0.0), (1.0, 1.0, 1.0), rgb(200, 100, 50)).unwrap();
        let model = world
            .spawn_lod(vec![crate::lod::LodLevel::new(cube, 500.0)])
            .unwrap();
        let gen = TestWorld {
            model: Some(model),
            water: false,
        };
        world
            .set_stream(Some(WorldStream::new(gen, small())))
            .unwrap();
        for at in [Vec2::splat(32.0), Vec2::new(5024.0, 32.0)] {
            world.lay_stream_tiles(at, 40.0).unwrap();
            // Three tiles of 64 m to a side, one solid on each.
            assert_eq!(world.solid_count().0, 9);
        }
    }

    #[test]
    #[ignore = "full"]
    fn tiles_place_models_and_take_them_away() {
        let mut world = World::new();
        let cube = Shape::box_at((0.0, 0.5, 0.0), (1.0, 1.0, 1.0), rgb(200, 100, 50)).unwrap();
        let model = world
            .spawn_lod(vec![crate::lod::LodLevel::new(cube, 500.0)])
            .unwrap();
        look(&mut world, 0.0, 0.0);
        let gen = TestWorld {
            model: Some(model),
            water: false,
        };
        world
            .set_stream(Some(WorldStream::new(gen, small())))
            .unwrap();
        pump(&mut world);
        // Install the remaining tiles (the prepare waits for ground only).
        for _ in 0..400 {
            world.tick_stream();
            let s = world.stream().unwrap().stats();
            if s.jobs == 0 && s.waiting == 0 {
                break;
            }
            crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(5));
        }
        let s = world.stream().unwrap().stats();
        // Tiles within 200 m of the camera: about pi * (200 + 32)^2 / 64^2.
        assert!(s.tiles >= 30, "tiles {}", s.tiles);
        assert_eq!(s.tile_things, s.tiles);
        let levels = world.lod_levels(model).unwrap();
        // Every like-set draws the template's meshes.
        let likes = world
            .entities()
            .filter(|(_, e)| e.instance_of == Some(levels[0]))
            .count();
        assert_eq!(likes, s.tiles);
        // Each tile's solid came with it (no body is near: no collider).
        assert_eq!(world.solid_count(), (s.tiles, 0));

        look(&mut world, 5000.0, 0.0);
        for _ in 0..40 {
            world.tick_stream();
        }
        let likes = world
            .entities()
            .filter(|(_, e)| e.instance_of == Some(levels[0]))
            .count();
        assert!(likes < s.tiles, "far tiles unloaded");
        assert_eq!(world.solid_count().0, likes, "solids left with their tiles");
    }

    /// Flat land that sinks and stands empty once it is told to.
    struct Sinking {
        sunk: Arc<std::sync::atomic::AtomicBool>,
        model: LodId,
    }

    impl Sinking {
        fn down(&self, x: f32, z: f32) -> bool {
            let near = Vec2::new(x - 20.0, z - 20.0).length() < 12.0;
            near && self.sunk.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    impl WorldGenerator for Sinking {
        fn height(&self, x: f32, z: f32) -> f32 {
            if self.down(x, z) {
                3.0
            } else {
                8.0
            }
        }

        fn populate(&self, tile: &mut Tile) -> EngineResult<()> {
            if tile.contains(20.0, 20.0) && !self.down(20.0, 20.0) {
                tile.place(self.model, Place::new(20.0, 8.0, 20.0));
            }
            Ok(())
        }
    }

    #[test]
    #[ignore = "full"]
    fn changed_land_is_made_again_under_a_standing_camera() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut world = World::new();
        let cube = Shape::box_at((0.0, 0.5, 0.0), (1.0, 1.0, 1.0), rgb(200, 100, 50)).unwrap();
        let model = world
            .spawn_lod(vec![crate::lod::LodLevel::new(cube, 500.0)])
            .unwrap();
        let sunk = Arc::new(AtomicBool::new(false));
        look(&mut world, 0.0, 0.0);
        let land = Sinking {
            sunk: sunk.clone(),
            model,
        };
        world
            .set_stream(Some(WorldStream::new(land, small())))
            .unwrap();
        let settle = |world: &mut World| {
            pump(world);
            for _ in 0..400 {
                world.tick_stream();
                let s = world.stream().unwrap().stats();
                if s.jobs == 0 && s.waiting == 0 {
                    return s;
                }
                crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(5));
            }
            panic!("the stream never settled");
        };
        // The ground as the loaded voxels have it, not as the generator says.
        let solid = |world: &World, y: f32| {
            let size = small().voxel_size;
            let p = Vec3::new(20.0, y, 20.0);
            world.voxel_terrain().unwrap().volume().sample(p) * size > 0.0
        };
        let before = settle(&mut world);
        assert_eq!(before.tile_things, 1);
        assert!(solid(&world, 6.0) && !solid(&world, 9.0));
        // One hole dug by hand, away from what will sink.
        world.dig((-20.0, 8.0, -20.0), 3.0);

        // A job already under way when the land changes brings back the old
        // land; it must not win.
        sunk.store(true, Ordering::Relaxed);
        let (lo, hi) = (Vec2::splat(8.0), Vec2::splat(32.0));
        world.refresh_land(lo, hi);
        world.tick_stream();
        world.refresh_land(lo, hi);
        let after = settle(&mut world);
        assert!(!solid(&world, 6.0) && solid(&world, 2.0));
        assert_eq!(after.tile_things, 0, "the model on it is gone");
        assert_eq!(after.tiles, before.tiles);
        assert_eq!(after.voxel_blocks, before.voxel_blocks);
        let volume = world.voxel_terrain().unwrap().volume();
        assert!(volume.sample(Vec3::new(-20.0, 7.0, -20.0)) < 0.0);
        let stream = world.stream().unwrap();
        assert!(stream.outdated.is_empty() && stream.overtaken.is_empty());
    }

    #[test]
    #[ignore = "full"]
    fn water_window_fills_the_sea_and_follows() {
        let mut world = World::new();
        look(&mut world, 0.0, 0.0);
        let gen = TestWorld {
            model: None,
            water: true,
        };
        world
            .set_stream(Some(WorldStream::new(gen, small())))
            .unwrap();
        pump(&mut world);
        for _ in 0..400 {
            world.tick_stream();
            if world.water().is_some() {
                break;
            }
            crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(5));
        }
        let water = world.water().expect("water window");
        assert!(water.total_volume() > 0.0, "the low ground is flooded");
        let first = water.region().min_xz;
        look(&mut world, 200.0, 0.0);
        for _ in 0..400 {
            world.tick_stream();
            if world.water().is_some_and(|w| w.region().min_xz != first) {
                break;
            }
            crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(5));
        }
        assert_ne!(
            world.water().unwrap().region().min_xz,
            first,
            "the window moved"
        );
    }

    /// Caves carved deep under the ground are bare (material 1); the land
    /// near its surface is natural, so grass and painted ground stay on top.
    #[test]
    fn the_foot_of_a_cliff_is_not_a_cave() {
        // A mesa: ground at 40 for x >= 3, at 0 below; a sheer face between.
        struct Mesa;
        impl WorldGenerator for Mesa {
            fn height(&self, x: f32, _z: f32) -> f32 {
                if x >= 3.0 {
                    40.0
                } else {
                    0.0
                }
            }
        }
        let gen = Mesa;
        let n = 8;
        let origin = Vec3::new(0.0, 1.0, 0.0);
        let ground: Vec<f32> = (0..n * n)
            .map(|i| gen.height((i % n) as f32, 0.0))
            .collect();
        let low = low_ground(&gen, origin, 1.0, n, &ground);
        let mut out = vec![];
        fill_with_ground(&gen, origin, 1.0, n, &ground, &low, None, 1.0, &mut out);
        // The solid samples of the face (the mesa's first column) are the
        // land's own surface, not bare cave rock. What a tunnel driven
        // through that face lays open behind it is.
        for y in 0..n {
            // (To a coarser mesh the first few columns behind it are the
            // face: 2 and 3 are bare only to the finer ones.)
            for (x, bare) in [(3, 0), (4, 2), (5, 3), (6, 3), (7, 1)] {
                assert_eq!(out[y * n * n + x].to_bits() & 3, bare, "x {x}, y {y}");
            }
        }
    }

    /// A little way off the land is meshed from every second or fourth
    /// sample. The one behind a steep face then lies some metres in: marked
    /// as a cave, cliffs wore patches of cave stone until one came near.
    #[test]
    #[ignore = "full"]
    fn a_cliff_is_no_cave_to_a_coarser_mesh() {
        struct Wall;
        impl WorldGenerator for Wall {
            fn height(&self, x: f32, z: f32) -> f32 {
                2.7 + ((x + z * 0.4 - 24.0) * 3.0).clamp(0.0, 25.0)
            }
            fn density(&self, p: Vec3, ground: f32) -> f32 {
                // A cave deep in the rock behind the wall.
                (ground - p.y).min(Vec3::new(30.0, 6.0, 28.0).distance(p) - 3.0)
            }
        }
        let gen: Arc<dyn WorldGenerator> = Arc::new(Wall);
        let n = CHUNK_SIZE + 1;
        let mut samples = vec![];
        let source = GenSource { gen, voxel: 1.0 };
        source.fill(Vec3::ZERO, 1.0, n as usize, &mut samples);
        let mut v = Volume::new(1.0).with_source(Arc::new(source));
        assert!(v.insert_generated(IVec3::ZERO, samples));
        for stride in [1, 2, 4] {
            let n = CHUNK_SIZE / stride;
            let mut got = vec![];
            v.gather(IVec3::ZERO, stride, n, &mut got);
            let at = |p: IVec3| got[((p.z * n + p.y) * n + p.x) as usize];
            let (mut face, mut cave) = (0, 0);
            for i in 0..n * n * n {
                let p = IVec3::new(i % n, i / n % n, i / (n * n));
                for next in [IVec3::X, IVec3::Y, IVec3::Z]
                    .into_iter()
                    .flat_map(|a| [p + a, p - a])
                {
                    if next.min_element() < 0
                        || next.max_element() >= n
                        || at(p) <= 0.0
                        || at(next) > 0.0
                    {
                        continue;
                    }
                    let q = (next * stride).as_vec3();
                    let inside = q.distance(Vec3::new(30.0, 6.0, 28.0)) <= 3.0;
                    let bare = at(p).to_bits() & 3 == 1;
                    assert_eq!(bare, inside, "sample {p} of every {stride}");
                    face += usize::from(!inside);
                    cave += usize::from(inside);
                }
            }
            assert!(
                face > 60 && cave > 0,
                "{face} on the face, {cave} in the cave"
            );
        }
    }

    /// A generator's cliff face pushes a steep wall out into rock and leaves
    /// gentle ground as it was.
    #[test]
    #[ignore = "full"]
    fn cliff_faces_stand_out_of_steep_walls_only() {
        struct Wall(bool);
        impl WorldGenerator for Wall {
            fn height(&self, x: f32, _z: f32) -> f32 {
                ((x - 16.0) * 4.0).clamp(0.0, 40.0)
            }
            fn cliff_face(&self, _x: f32, _z: f32) -> Option<CliffFace> {
                self.0.then(|| CliffFace::new(1.0))
            }
        }
        let n = CHUNK_SIZE as usize + 1;
        let origin = Vec3::new(0.0, 0.0, 0.0);
        let solid = |gen: &Wall| {
            let ground: Vec<f32> = (0..n * n)
                .map(|i| gen.height((i % n) as f32, (i / n) as f32))
                .collect();
            let (wide, r) = wide_ground(gen, origin, 1.0, n, &ground);
            let low = low_from_wide(&wide, n, r);
            let cliff = CliffColumns::find(gen, origin, 1.0, n, &wide, r);
            assert_eq!(cliff.is_some(), gen.0);
            let mut out = vec![];
            fill_with_ground(
                gen,
                origin,
                1.0,
                n,
                &ground,
                &low,
                cliff.as_ref(),
                1.0,
                &mut out,
            );
            out.iter().map(|&d| d > 0.0).collect::<Vec<_>>()
        };
        let (plain, rock) = (solid(&Wall(false)), solid(&Wall(true)));
        let mut pushed = 0;
        for (i, (a, b)) in plain.iter().zip(&rock).enumerate() {
            let x = i % n;
            assert!(!(*a && !*b), "rock never cuts into the ground (sample {i})");
            if b != a {
                pushed += 1;
                assert!((8..=27).contains(&x), "only by the wall: x {x}");
            }
        }
        assert!(pushed > 200, "the wall stands out: {pushed} samples");
    }

    /// A bed measured from the ground keeps its level where the wall's
    /// face stands out: the generator is told the ground and the face.
    #[test]
    fn a_face_that_stands_out_leaves_the_ground_to_the_generator() {
        /// A wall 24 m high with a bed 2 m thick under its rim, measured
        /// from the ground (true) or from whatever it is handed (false).
        struct Bedded(bool);
        impl WorldGenerator for Bedded {
            fn height(&self, x: f32, _z: f32) -> f32 {
                ((x - 16.0) * 4.0).clamp(0.0, 24.0)
            }
            fn cliff_face(&self, _x: f32, _z: f32) -> Option<CliffFace> {
                Some(CliffFace::new(1.0))
            }
            fn density(&self, p: Vec3, ground: f32) -> f32 {
                self.density_on_face(p, ground, ground)
            }
            fn density_on_face(&self, p: Vec3, ground: f32, face: f32) -> f32 {
                let own = self.height(p.x, p.z);
                assert_eq!(ground, own, "the ground is the height");
                assert!(face >= ground, "a face never cuts in");
                let over = p.y - if self.0 { ground } else { face };
                let bed = (over - (22.0 - own)).min(24.0 - own - over);
                let juts = (10.0..22.0).contains(&p.x);
                (face - p.y).max(if juts { bed } else { -1.0 })
            }
        }
        let n = CHUNK_SIZE as usize + 1;
        let origin = Vec3::ZERO;
        let highest = |gen: &Bedded| {
            let ground: Vec<f32> = (0..n * n)
                .map(|i| gen.height((i % n) as f32, (i / n) as f32))
                .collect();
            let (wide, r) = wide_ground(gen, origin, 1.0, n, &ground);
            let low = low_from_wide(&wide, n, r);
            let cliff = CliffColumns::find(gen, origin, 1.0, n, &wide, r);
            let mut out = vec![];
            fill_with_ground(
                gen,
                origin,
                1.0,
                n,
                &ground,
                &low,
                cliff.as_ref(),
                1.0,
                &mut out,
            );
            let top = out.iter().rposition(|&d| d > 0.0).expect("some rock");
            top / (n * n)
        };
        assert!(
            highest(&Bedded(false)) > 24,
            "measured from the face the bed is lifted"
        );
        assert!(
            highest(&Bedded(true)) <= 24,
            "measured from the ground it stays under the rim"
        );
    }

    #[test]
    #[ignore = "full"]
    fn generated_caves_are_bare_and_the_surface_natural() {
        struct Cave;
        impl WorldGenerator for Cave {
            fn height(&self, _x: f32, _z: f32) -> f32 {
                20.0
            }
            fn density(&self, p: Vec3, ground: f32) -> f32 {
                // A room from y = 2 to 6 under level ground at 20.
                let room = (p.y - 2.0).min(6.0 - p.y);
                (ground - p.y).min(-room)
            }
        }
        let gen: Arc<dyn WorldGenerator> = Arc::new(Cave);
        let n = 4;
        let ground = vec![20.0; n * n];
        let low = low_ground(&*gen, Vec3::ZERO, 1.0, n, &ground);
        let mut out = vec![];
        fill_with_ground(
            &*gen,
            Vec3::new(0.0, 1.0, 0.0),
            1.0,
            n,
            &ground,
            &low,
            None,
            1.0,
            &mut out,
        );
        assert!(
            out.iter().all(|d| d.to_bits() & 3 == 1),
            "the cave's samples are bare"
        );
        fill_with_ground(
            &*gen,
            Vec3::new(0.0, 18.5, 0.0),
            1.0,
            n,
            &ground,
            &low,
            None,
            1.0,
            &mut out,
        );
        assert!(
            out.iter().all(|d| d.to_bits() & 3 == 0),
            "the top of the ground is natural"
        );
        // The volume keeps the cave's material for the mesher.
        let src = GenSource { gen, voxel: 1.0 };
        let mut v = Volume::new(1.0).with_source(Arc::new(src));
        let mut samples = vec![];
        v.source_gather(IVec3::new(0, 0, 0), 1, CHUNK_SIZE + 1)
            .expect("nothing loaded")
            .run()
            .clone_into(&mut samples);
        assert!(samples.iter().any(|d| d.to_bits() & 3 == 1));
        let mut chunk = vec![];
        GenSource {
            gen: Arc::new(Cave),
            voxel: 1.0,
        }
        .fill(Vec3::ZERO, 1.0, (CHUNK_SIZE + 1) as usize, &mut chunk);
        assert!(v.insert_generated(IVec3::new(0, 0, 0), chunk));
        let mut gathered = vec![];
        v.gather(IVec3::new(0, 0, 0), 1, 4, &mut gathered);
        assert!(
            gathered.iter().all(|d| d.to_bits() & 3 == 1),
            "loaded chunks keep it"
        );
    }

    #[test]
    fn volume_cache_keeps_edits_only() {
        struct Flat;
        impl VolumeSource for Flat {
            fn density(&self, p: Vec3) -> f32 {
                -p.y
            }
        }
        let mut v = Volume::new(1.0).with_source(Arc::new(Flat));
        let n = ((CHUNK_SIZE + 1) as usize).pow(3);
        let mut samples = Vec::new();
        Flat.fill(
            Vec3::new(0.0, -16.0, 0.0),
            1.0,
            (CHUNK_SIZE + 1) as usize,
            &mut samples,
        );
        assert_eq!(samples.len(), n);
        let rev = v.rev();
        let layout = v.layout_rev();
        assert!(v.insert_generated(IVec3::new(0, -1, 0), samples.clone()));
        assert_eq!(v.rev(), rev, "a cached copy is not a change");
        assert!(v.layout_rev() > layout);
        assert!(!v.is_edited(IVec3::new(0, -1, 0)));
        assert!(v.evict(IVec3::new(0, -1, 0)).is_none());

        v.insert_generated(IVec3::new(0, -1, 0), samples);
        v.dig_sphere(Vec3::new(10.0, 0.0, 10.0), 2.0);
        assert!(v.is_edited(IVec3::new(0, -1, 0)));
        let edit = v.evict(IVec3::new(0, -1, 0)).expect("kept");
        assert_eq!(v.removed_since(rev).unwrap(), vec![IVec3::new(0, -1, 0)]);
        assert!(
            v.is_solid(Vec3::new(10.0, -1.0, 10.0)),
            "back to the source"
        );
        v.restore_edited(edit);
        assert!(!v.is_solid(Vec3::new(10.0, -1.0, 10.0)), "the edit is back");
    }

    #[test]
    #[ignore = "full"]
    fn a_survey_repeats_and_tells_other_land_apart() {
        struct Slope(f32);
        impl WorldGenerator for Slope {
            fn height(&self, x: f32, _: f32) -> f32 {
                x * self.0
            }
        }
        let settings = StreamSettings {
            voxel_lod: 0,
            far_cells: 4,
            threads: 1,
            ..StreamSettings::default()
        };
        let survey = |rise: f32| {
            let parts = WorldStream::new(Slope(rise), settings.clone())
                .survey(Vec2::splat(20.0), 1)
                .unwrap();
            parts.iter().map(|p| p.fingerprint).collect::<Vec<_>>()
        };
        assert_eq!(survey(0.1), survey(0.1));
        for (kind, (a, b)) in survey(0.1).into_iter().zip(survey(0.2)).enumerate() {
            // (Nothing grows on either, and neither is painted.)
            assert_eq!(a == b, kind == 2 || kind == 3, "part {kind}");
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use crate::color::rgb;
    use crate::mesh::Shape;

    struct Rolling {
        models: Vec<LodId>,
    }

    impl WorldGenerator for Rolling {
        fn height(&self, x: f32, z: f32) -> f32 {
            (x * 0.004).sin() * 30.0 + (z * 0.003).cos() * 25.0 + (x * 0.03 + z * 0.02).sin() * 3.0
        }

        fn populate(&self, tile: &mut Tile) -> EngineResult<()> {
            let (min, max) = (tile.min(), tile.max());
            let places = crate::scatter::Scatter::new(tile.seed())
                .rect(min.x, min.y, max.x, max.y)
                .spacing(9.0)
                .on_ground(|x, z| self.height(x, z))
                .places()?;
            for (i, p) in places.into_iter().enumerate() {
                tile.place(self.models[i % self.models.len()], p);
            }
            Ok(())
        }
    }

    /// World-side cost of flying over a streamed world (no renderer):
    /// `cargo test --release -p engine --lib stream::bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn flight_costs() {
        let mut world = World::new();
        let mut models = Vec::new();
        for k in 0..12 {
            let cube = Shape::box_at(
                (0.0, 0.5, 0.0),
                (1.0, 1.0 + k as f32 * 0.1, 1.0),
                rgb(90, 140, 60),
            )
            .unwrap();
            models.push(
                world
                    .spawn_lod(vec![
                        crate::lod::LodLevel::new(cube.clone(), 60.0),
                        crate::lod::LodLevel::new(cube.clone(), 200.0),
                        crate::lod::LodLevel::new(cube, 1100.0),
                    ])
                    .unwrap(),
            );
        }
        world.look_first_person((0.0, 40.0, 0.0), 90.0, 0.0);
        world
            .set_stream(Some(WorldStream::new(
                Rolling { models },
                StreamSettings::default(),
            )))
            .unwrap();
        let t = Instant::now();
        assert!(world.prepare_stream(60.0));
        println!(
            "prepare {:.0} ms {:?}",
            t.elapsed().as_secs_f32() * 1000.0,
            world.stream().unwrap().stats()
        );
        for speed in [15.0f32, 120.0, 400.0] {
            let mut x = world.camera().eye().x;
            let mut stream_ms = Vec::new();
            let mut lod_ms = Vec::new();
            for _ in 0..600 {
                x += speed / 60.0;
                world.look_first_person((x, 40.0, 0.0), 90.0, 0.0);
                let a = Instant::now();
                world.tick_stream();
                let b = Instant::now();
                world.tick_lods();
                let c = Instant::now();
                stream_ms.push((b - a).as_secs_f32() * 1000.0);
                lod_ms.push((c - b).as_secs_f32() * 1000.0);
                crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(16));
            }
            let stat = |v: &mut Vec<f32>| {
                v.sort_by(f32::total_cmp);
                (v[v.len() / 2], v[v.len() * 99 / 100], v[v.len() - 1])
            };
            println!(
                "{speed} m/s: stream p50/p99/max {:?} ms, lod {:?} ms, entities {}, {:?}",
                stat(&mut stream_ms),
                stat(&mut lod_ms),
                world.entity_count(),
                world.stream().unwrap().stats()
            );
        }
    }
}
