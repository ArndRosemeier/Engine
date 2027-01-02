//! Ground to walk on, anywhere on a planet.

use super::{Chart, Globe, GlobeGenerator, GlobePlace, GroundAt};
use crate::error::EngineResult;
use crate::ground_paint::MAX_GROUND_LAYERS;
use crate::stream::{FarFoliage, StreamSettings, Tile, WorldGenerator, WorldStream};
use crate::voxel_terrain::{GroundCover, VoxelTerrain};
use crate::water::{Sea, Surf};
use crate::world::World;
use glam::{DVec3, Mat4, Vec3};
use std::sync::Arc;

type Dress = dyn Fn(&ChartLand, &mut Tile) -> EngineResult<()> + Send + Sync;
type Terrain = dyn Fn(VoxelTerrain) -> VoxelTerrain + Send + Sync;

/// A planet's ground on a [`Chart`]: the generator of the streamed land
/// there. Ask it where trees and houses go in [`GlobeGround::dress`].
#[derive(Clone)]
pub struct ChartLand {
    land: Arc<dyn GlobeGenerator>,
    chart: Chart,
    sea: Option<Sea>,
    foliage: Option<FarFoliage>,
    dress: Option<Arc<Dress>>,
}

impl ChartLand {
    /// The bare land on a map, without sea and dressing: to ask it where things would stand, as a
    /// test does.
    pub fn new(land: Arc<dyn GlobeGenerator>, chart: Chart) -> Self {
        Self {
            land,
            chart,
            sea: None,
            foliage: None,
            dress: None,
        }
    }

    pub fn chart(&self) -> &Chart {
        &self.chart
    }

    /// The place on the planet under a place on the map.
    pub fn at(&self, x: f32, z: f32) -> GroundAt {
        self.seen_from(x, z, 0.0)
    }

    fn seen_from(&self, x: f32, z: f32, finest_m: f32) -> GroundAt {
        const STEP: f64 = 3.0;
        let (x, z) = (f64::from(x), f64::from(z));
        let high = |x, z| self.land.height(self.chart.direction(x, z), finest_m);
        let h = high(x, z);
        let (dx, dz) = (high(x + STEP, z) - h, high(x, z + STEP) - h);
        GroundAt {
            direction: self.chart.direction(x, z),
            height: h as f32,
            slope: 1.0 - Vec3::new(dx as f32, STEP as f32, dz as f32).normalize().y,
            finest_m,
        }
    }

    /// The share of the ground under trees at a place, 0 to 1
    /// ([`GlobeGenerator::canopy`]).
    pub fn canopy(&self, x: f32, z: f32) -> f32 {
        self.land.canopy(&self.at(x, z))
    }
}

impl WorldGenerator for ChartLand {
    fn height(&self, x: f32, z: f32) -> f32 {
        let d = self.chart.direction(f64::from(x), f64::from(z));
        self.land.height(d, 0.0) as f32
    }

    fn far_height(&self, x: f32, z: f32, cell_m: f32) -> f32 {
        let d = self.chart.direction(f64::from(x), f64::from(z));
        self.land.far_height(d, cell_m) as f32
    }

    fn paint(&self, x: f32, z: f32) -> [f32; MAX_GROUND_LAYERS] {
        self.land.paint(&self.seen_from(x, z, 1.0))
    }

    fn ground_cover(&self, x: f32, z: f32) -> Option<GroundCover> {
        Some(GroundCover {
            green: match self.land.has_plants() {
                true => self.land.green(&self.seen_from(x, z, 1.0)),
                false => 0.0,
            },
            // Snow is one of the texture sets.
            snow_line: 1.0e9,
            soil: 1.0,
        })
    }

    fn far_foliage(&self, x: f32, z: f32, _: f32, _: f32) -> Option<FarFoliage> {
        let crowns = self.foliage?;
        let at = self.seen_from(x, z, 8.0);
        let share = self.land.canopy(&at);
        (share > 0.02).then(|| FarFoliage {
            coverage: crowns.coverage * share,
            height: crowns.height * self.land.canopy_height(&at).clamp(0.02, 1.0),
            ..crowns
        })
    }

    fn sea(&self) -> Option<Sea> {
        self.sea.clone()
    }

    fn water_level(&self, x: f32, z: f32) -> Option<f32> {
        let d = self.chart.direction(f64::from(x), f64::from(z));
        let inland = self.land.water(d, 0.0).map(|w| w.level);
        inland.or_else(|| self.sea.as_ref().map(|s| s.level))
    }

    fn water_width(&self, x: f32, z: f32) -> f32 {
        let d = self.chart.direction(f64::from(x), f64::from(z));
        (self.land.water(d, 0.0)).map_or(f32::INFINITY, |w| w.width_m)
    }

    fn perennial_channel(&self, _: f32, _: f32, _: f32) -> bool {
        true
    }

    fn has_water(&self) -> bool {
        self.sea.is_some() || self.land.has_inland_water()
    }

    fn cliff_face(&self, x: f32, z: f32) -> Option<crate::landform::CliffFace> {
        self.land.cliff_face(&self.seen_from(x, z, 1.0))
    }

    fn wild(&self, x: f32, z: f32) -> f32 {
        self.land.wild(&self.seen_from(x, z, 1.0))
    }

    fn populate(&self, tile: &mut Tile) -> EngineResult<()> {
        self.dress
            .as_ref()
            .map_or(Ok(()), |dress| dress(self, tile))
    }
}

/// Lays walkable ground under the eye wherever it comes down on a planet, and
/// takes it away when it leaves.
///
/// Call [`GlobeGround::follow`] each frame with where the eye is on the
/// planet. It keeps a [`Chart`] under the eye, and below
/// [`GlobeGround::LAY_M`] it lays streamed land on it: ground to walk on and
/// dig, painted and planted by the same rule that made the planet. Until that
/// land is ready the globe itself shows, so nothing waits and nothing pops.
/// Far from the map's anchor a new map is laid.
pub struct GlobeGround {
    settings: StreamSettings,
    terrain: Arc<Terrain>,
    dress: Option<Arc<Dress>>,
    foliage: Option<FarFoliage>,
    sea: Sea,
    chart: Option<Chart>,
    laid: bool,
    place: Option<GlobePlace>,
}

/// What [`GlobeGround::follow`] did.
#[derive(Clone, Copy, Debug)]
pub struct Followed {
    /// The map the world is laid out on.
    pub chart: Chart,
    /// The eye on it.
    pub eye: Vec3,
    /// Set in a frame that laid a new map: where the old map's places are on
    /// the new one. Move what the game itself placed by it.
    pub moved: Option<Mat4>,
}

impl Default for GlobeGround {
    fn default() -> Self {
        Self::new(StreamSettings::default())
    }
}

impl GlobeGround {
    /// Lower than this over the ground, land is laid; it is taken away again
    /// at half as much more.
    pub const LAY_M: f64 = 5_000.0;
    /// A map is used this far from its anchor.
    pub const MAP_M: f64 = 24_000.0;

    pub fn new(settings: StreamSettings) -> Self {
        Self {
            settings,
            terrain: Arc::new(|t| t),
            dress: None,
            foliage: None,
            sea: Sea::calm(0.0).with_surf(Surf::default()).or_open_swell(),
            chart: None,
            laid: false,
            place: None,
        }
    }

    /// Texture sets, grass and flowers of the land
    /// ([`WorldStream::with_terrain`]). The sets' order is the one
    /// [`GlobeGenerator::paint`] answers in.
    pub fn terrain(
        mut self,
        set: impl Fn(VoxelTerrain) -> VoxelTerrain + Send + Sync + 'static,
    ) -> Self {
        self.terrain = Arc::new(set);
        self
    }

    /// What stands on the land ([`WorldGenerator::populate`]).
    pub fn dress(
        mut self,
        dress: impl Fn(&ChartLand, &mut Tile) -> EngineResult<()> + Send + Sync + 'static,
    ) -> Self {
        self.dress = Some(Arc::new(dress));
        self
    }

    /// How the woods of [`GlobeGenerator::canopy`] look where their trees are
    /// no longer drawn one by one.
    pub fn foliage(mut self, crowns: FarFoliage) -> Self {
        self.foliage = Some(crowns);
        self
    }

    /// The sea near by, on a planet that has one. Its level is 0. Waves run
    /// over the planet's sea beyond it everywhere, so one with surf and no
    /// swell gets that of a fair day; a [`crate::water::Swell`] of no height
    /// keeps it smooth. Without this call it is that fair sea, with surf.
    pub fn sea(mut self, sea: Sea) -> Self {
        let sea = Sea { level: 0.0, ..sea };
        // Without surf a swell runs through the simulation, which then never
        // rests: only where it was asked for.
        self.sea = match sea.surf {
            Some(_) => sea.or_open_swell(),
            None => sea,
        };
        self
    }

    /// The map in use.
    pub fn chart(&self) -> Option<&Chart> {
        self.chart.as_ref()
    }

    /// Whether land is laid (it may still be loading:
    /// [`World::stream`]).
    pub fn is_laid(&self) -> bool {
        self.laid
    }

    /// Lay the map round `direction` now, with +Z along `heading_deg`, for
    /// the next [`GlobeGround::follow`]: a landing place known beforehand.
    pub fn anchor(&mut self, globe: &Globe, direction: DVec3, heading_deg: f64) {
        self.chart = Some(Chart::new(globe.radius_m(), direction, heading_deg));
        self.laid = false;
    }

    /// Keep the land under the eye, which is at `eye` metres from the
    /// planet's middle on its own axes. Places the globe too. Set the camera
    /// from what it answers.
    pub fn follow(&mut self, world: &mut World, eye: DVec3) -> EngineResult<Followed> {
        let Some(globe) = world.globe().cloned() else {
            return Err(crate::error::EngineError::InvalidValue(
                "GlobeGround::follow: the world has no globe (World::set_globe)".into(),
            ));
        };
        let old = self.chart;
        let chart = match old {
            None => Chart::new(globe.radius_m(), eye, 0.0),
            Some(c) => {
                let at = c.from_planet(eye);
                if at.x.hypot(at.z) < Self::MAP_M {
                    c
                } else {
                    c.carried_to(eye)
                }
            }
        };
        let on_map = chart.from_planet(eye).as_vec3();
        let place = chart.place(on_map);
        let high = on_map.y as f64 - globe.land.height(eye.normalize(), 30.0).max(0.0);
        let anew = old.is_some_and(|c| c != chart);
        let lay = match self.laid && !anew {
            true => high < Self::LAY_M * 1.5,
            false => high < Self::LAY_M,
        };
        if lay != self.laid || (anew && self.laid) {
            self.laid = lay;
            let stream = lay.then(|| {
                let land = ChartLand {
                    land: globe.land.clone(),
                    chart,
                    sea: globe.land.has_sea().then(|| self.sea.clone()),
                    foliage: self.foliage,
                    dress: self.dress.clone(),
                };
                let set = self.terrain.clone();
                WorldStream::new(land, self.settings.clone()).with_terrain(move |t| set(t))
            });
            world.set_land_curve(lay.then(|| chart.curve()))?;
            world.set_stream(stream)?;
        }
        let moved = match self.place.filter(|_| anew) {
            Some(was) => {
                let moved = was.moved_to(&place);
                world.carry_view(moved)?;
                Some(moved)
            }
            None => None,
        };
        world.place_globe(place)?;
        self.chart = Some(chart);
        self.place = Some(place);
        Ok(Followed {
            chart,
            eye: on_map,
            moved,
        })
    }
}
