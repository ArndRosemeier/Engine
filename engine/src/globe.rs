//! A planet of full size, from orbit to the ground and back up, without a
//! break.
//!
//! [`crate::space_sky`] draws planets as a backdrop, and streamed land
//! ([`crate::stream`]) is what one walks on. A [`Globe`] is what lies between
//! them: the real ground of a whole planet, its height known everywhere by one
//! rule ([`GlobeGenerator`]), drawn in patches that are made finer under the
//! eye as it comes down, with the air and the sea round it. Near the ground a
//! [`Chart`] makes a flat map of the place, on which the same rule gives the
//! streamed land, and the globe makes room for it.
//!
//! Hand it over with [`crate::world::World::set_globe`] and say each frame
//! where it is with [`crate::world::World::place_globe`].

mod airless;
mod atlas;
mod chart;
pub(crate) mod cube;
mod ground;
mod living;
pub(crate) mod noise;
pub(crate) mod patch;
pub mod relief;
pub(crate) mod sky_map;
pub(crate) mod tree;
mod weather;

pub use airless::AirlessGlobe;
pub use atlas::{Atlas, RiverAt};
pub use chart::Chart;
pub use ground::{ChartLand, Followed, GlobeGround};
pub use living::{Climate, LivingGlobe};

use crate::clouds::VolumetricClouds;
use crate::error::{EngineError, EngineResult};
use crate::ground_paint::MAX_GROUND_LAYERS;
use glam::{DQuat, DVec3, Vec3};
use std::sync::Arc;

/// A place on a planet's ground, as [`GlobeGenerator::cover`] is asked about.
#[derive(Clone, Copy, Debug)]
pub struct GroundAt {
    /// From the planet's middle, on its own turning axes (+Y: north pole).
    pub direction: DVec3,
    /// Metres above the planet's radius.
    pub height: f32,
    /// 0 on the level, 0.3 at 45 degrees, 1 on a wall.
    pub slope: f32,
    /// What is smaller than this many metres does not show from here.
    pub finest_m: f32,
}

/// What a place looks like from far away.
#[derive(Clone, Copy, Debug)]
pub struct Cover {
    /// Linear, before any light.
    pub color: Vec3,
    pub roughness: f32,
}

/// Water that stands or runs on the land, above the sea.
#[derive(Clone, Copy, Debug)]
pub struct InlandWater {
    /// Metres above the planet's radius.
    pub level: f32,
    /// How wide it is here, metres: a narrow brook is left off land drawn too
    /// coarsely to hold it.
    pub width_m: f32,
    /// How much of a spot as wide as [`GroundAt::finest_m`] is water, 0 to 1.
    pub share: f32,
}

/// The rule that makes a whole planet's ground.
///
/// It is asked from several threads at once and must give the same answer
/// each time. Directions are from the planet's middle on its own axes, which
/// turn with it: +Y is the north pole.
pub trait GlobeGenerator: Send + Sync + 'static {
    /// The planet's radius in metres; its sea's level if it has one.
    fn radius_m(&self) -> f64;

    /// Metres above the radius. Detail smaller than `finest_m` metres can be
    /// left out (fade it, so that the ground does not jump on the way down);
    /// 0 asks for all there is.
    fn height(&self, direction: DVec3, finest_m: f32) -> f64;

    /// The whole height for the land round the eye where it is drawn from
    /// afar, in cells `cell_m` metres wide. Only cliffs need an answer of
    /// their own: see [`crate::stream::WorldGenerator::far_height`].
    fn far_height(&self, direction: DVec3, _cell_m: f32) -> f64 {
        self.height(direction, 0.0)
    }

    /// Colour and roughness from far away. Below 0 on a planet with a sea it
    /// is the sea's floor.
    fn cover(&self, at: &GroundAt) -> Cover;

    /// Light of its own by night, linear: cities, lava. It shows where the
    /// sun is down. The mean over a spot `finest_m` wide, so that a city does
    /// not flicker from far away. Asked only if [`Self::has_lights`].
    fn lights(&self, _at: &GroundAt) -> Vec3 {
        Vec3::ZERO
    }

    /// Whether [`Self::lights`] is ever above 0.
    fn has_lights(&self) -> bool {
        false
    }

    /// No ground is higher than this, metres above the radius.
    fn highest_m(&self) -> f32;

    /// Whether everything below height 0 is water.
    fn has_sea(&self) -> bool {
        false
    }

    /// Whether anything grows there at all. Without, [`Self::green`] and
    /// [`Self::canopy`] are never asked.
    fn has_plants(&self) -> bool {
        true
    }

    /// The river or lake at a place, where there is one. Its bed is
    /// [`Self::height`]'s to cut: the ground there lies lower than its level.
    /// Asked with a `finest_m` above 0 it answers for a spot that wide, so a
    /// river shows from far away by its share of it.
    fn water(&self, _direction: DVec3, _finest_m: f32) -> Option<InlandWater> {
        None
    }

    /// Whether [`Self::water`] ever answers.
    fn has_inland_water(&self) -> bool {
        false
    }

    /// The colour of that water from far away, linear: as the sediment makes it.
    fn inland_color(&self, _direction: DVec3) -> Vec3 {
        Vec3::new(0.030, 0.040, 0.026)
    }

    /// Rock that stands out of steep ground near by
    /// ([`crate::stream::WorldGenerator::cliff_face`]).
    fn cliff_face(&self, _at: &GroundAt) -> Option<crate::landform::CliffFace> {
        None
    }

    /// Where grass near by grows long, 0 to 1
    /// ([`crate::stream::WorldGenerator::wild`]).
    fn wild(&self, _at: &GroundAt) -> f32 {
        0.0
    }

    /// How green the ground near by is, 0 to 1: where grass grows
    /// ([`crate::stream::WorldGenerator::ground_cover`]).
    fn green(&self, _at: &GroundAt) -> f32 {
        0.0
    }

    /// The share of the ground under trees, 0 to 1: where
    /// [`GlobeGround::dress`] plants them, and woods in the distance.
    fn canopy(&self, _at: &GroundAt) -> f32 {
        0.0
    }

    /// How high those woods stand in the distance, as a share of the height
    /// given to [`GlobeGround::foliage`] (0 to 1). Low in a town: far woods
    /// are drawn as one raised roof, which would bury houses among trees.
    fn canopy_height(&self, _at: &GroundAt) -> f32 {
        1.0
    }

    /// Whether there are clouds ([`Self::clouds`]).
    fn has_clouds(&self) -> bool {
        false
    }

    /// How much of the sky over a place is cloud, 0 to 1. Asked once for the
    /// whole planet, on background threads; [`Globe::clouds`] says what the
    /// clouds are like.
    fn clouds(&self, _direction: DVec3, _finest_m: f32) -> f32 {
        0.0
    }

    /// Shares of the texture sets that paint the ground near by
    /// ([`crate::stream::WorldGenerator::paint`]).
    fn paint(&self, _at: &GroundAt) -> [f32; MAX_GROUND_LAYERS] {
        [0.0; MAX_GROUND_LAYERS]
    }
}

/// Where a planet is: its middle in the world, and how its own axes are
/// turned there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlobePlace {
    pub middle: DVec3,
    pub turn: DQuat,
}

impl GlobePlace {
    pub fn new(middle: impl Into<DVec3>, turn: DQuat) -> Self {
        Self {
            middle: middle.into(),
            turn: turn.normalize(),
        }
    }

    /// A place on the planet (metres from its middle, on its axes) in the
    /// world.
    pub fn to_world(&self, p: DVec3) -> DVec3 {
        self.middle + self.turn * p
    }

    /// How places in a world with the planet here turn into places in one
    /// with it at `new`: what [`crate::world::World::carry_view`] takes.
    pub fn moved_to(&self, new: &Self) -> glam::Mat4 {
        let turn = new.turn * self.turn.conjugate();
        glam::DMat4::from_rotation_translation(turn, new.middle - turn * self.middle).as_mat4()
    }

    /// A place in the world, from the planet's middle and on its axes.
    pub fn to_planet(&self, p: DVec3) -> DVec3 {
        self.turn.conjugate() * (p - self.middle)
    }
}

/// A planet one can come down to. See the [module's text](self).
#[derive(Clone)]
pub struct Globe {
    pub(crate) land: Arc<dyn GlobeGenerator>,
    pub(crate) detail: f32,
    pub(crate) water: Vec3,
    pub(crate) clouds: VolumetricClouds,
}

impl std::fmt::Debug for Globe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Globe")
            .field("radius_m", &self.radius_m())
            .field("detail", &self.detail)
            .finish_non_exhaustive()
    }
}

impl Globe {
    pub fn new(land: impl GlobeGenerator) -> Self {
        Self::shared(Arc::new(land))
    }

    /// From a generator the game holds as well.
    pub fn shared(land: Arc<dyn GlobeGenerator>) -> Self {
        Self {
            land,
            detail: 1.0,
            water: Vec3::new(0.008, 0.028, 0.052),
            clouds: VolumetricClouds::cumulus()
                .bottom(1800.0)
                .thickness(4200.0)
                .size(1700.0),
        }
    }

    /// What the planet's clouds are like: how high they begin, how deep they
    /// are and how large one is. Where they are says
    /// [`GlobeGenerator::clouds`]. They are seen from space, from among them
    /// and from the ground, and take the place of the sky's own.
    pub fn clouds(mut self, like: VolumetricClouds) -> Self {
        self.clouds = like;
        self
    }

    /// How fine the ground is drawn: 1 as it is, 2 twice as fine (and four
    /// times the patches).
    pub fn detail(mut self, detail: f32) -> Self {
        self.detail = detail;
        self
    }

    /// The deep sea's own colour, linear.
    pub fn water_color(mut self, color: crate::color::Color) -> Self {
        self.water = color.to_vec3();
        self
    }

    pub fn radius_m(&self) -> f64 {
        self.land.radius_m()
    }

    /// The rule its ground is made by.
    pub fn land(&self) -> &Arc<dyn GlobeGenerator> {
        &self.land
    }

    /// Metres of ground above the radius under a direction from the planet's
    /// middle, on its own axes: for whatever must not fly into it.
    pub fn ground(&self) -> Arc<dyn Fn(DVec3) -> f64 + Send + Sync> {
        let land = self.land.clone();
        Arc::new(move |direction| {
            let h = land.height(direction.normalize(), 0.0);
            if land.has_sea() {
                h.max(0.0)
            } else {
                h
            }
        })
    }

    pub(crate) fn validate(&self) -> EngineResult<()> {
        let r = self.radius_m();
        if !(10_000.0..=1.0e8).contains(&r) {
            return Err(EngineError::InvalidValue(format!(
                "a globe's radius must be from 10 km to 100,000 km, not {r} m (smaller ones: WorldStream::round)"
            )));
        }
        if !(0.25..=3.0).contains(&self.detail) {
            return Err(EngineError::InvalidValue(format!(
                "a globe's detail must be from 0.25 to 3, not {}",
                self.detail
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
