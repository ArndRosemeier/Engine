//! Modern and future cities planned from a seed: streets that follow a river
//! and a coast, blocks, parks, an old town, towers, and every building down
//! to its mullions and lit rooms, loaded in pieces ([`crate::pieces`]).
//!
//! ```no_run
//! use engine::city::{City, CitySpec};
//! use engine::prelude::*;
//!
//! fn found(world: &mut World) -> EngineResult<City> {
//!     let city = City::plan(CitySpec { seed: 7, radius_m: 3000.0, ..CitySpec::default() });
//!     let id = city.spawn(world, PieceSettings::default().solid_within_m(80.0))?;
//!     world.prepare_pieces(id, 30.0);
//!     city.set_night(world, 0.0)?; // 1: lamps and windows lit
//!     Ok(city)
//! }
//! ```
//!
//! The buildings are one thing in pieces. The ground is the land's own: ask
//! the plan for its height, paint and green ([`CityPlan::height`],
//! [`CityPlan::ground`]) in a [`crate::stream::WorldGenerator`], and for what
//! grows there ([`CityPlan::plants_in`]). It knows nothing of any setting:
//! what a city is like is in its [`CitySpec`].

mod blocks;
mod facade;
mod globe;
mod look;
mod people;
mod plan;
mod props;
mod shape;
mod source;
mod style;
#[cfg(test)]
mod tests;
mod traffic;
mod vehicle;

pub use blocks::{body, Mass, Roof, Skin};
pub use globe::{find_sites, CityPaint, CitySite, GlobeCities, SettledGlobe};
pub use look::CityLook;
pub use people::{CityPeople, Walker};
pub use plan::{
    Basin, Bed, Block, CityGround, CityPlan, CitySpec, Plant, PlantKind, Seat, SeatKind, Street,
    StreetLamp, Zone,
};
pub use source::Buildings;
pub use traffic::CityTraffic;
pub use vehicle::VehicleKind;

/// The kinds of fronts a [`Mass`] can have.
pub mod front {
    pub use super::style::{CURTAIN, FRAMED, GARDEN, HALL, LOGGIA, OLD, PUNCHED, SHOP};
}

use crate::error::EngineResult;
use crate::fast_map::HashMap;
use crate::lamps::{Lamp, LampId};
use crate::pieces::PieceSettings;
use crate::place::Place;
use crate::world::{EntityId, World};
use std::sync::Arc;

/// A planned city. Cheap to clone.
#[derive(Clone)]
pub struct City {
    plan: Arc<CityPlan>,
    look: Arc<std::sync::Mutex<Option<CityLook>>>,
    lamps: Arc<std::sync::Mutex<HashMap<usize, LampId>>>,
    /// Where it stood when those lamps were lit.
    stood: Arc<std::sync::Mutex<glam::Vec3>>,
}

/// From a city's own metres to the world's and back, where it stands moved
/// and turned, but upright.
#[derive(Clone, Copy)]
struct Stand(Place);

impl Stand {
    fn frame(&self) -> crate::flat::Frame<f32> {
        crate::flat::Frame::new(self.0.position, self.0.yaw_degrees)
    }
    fn to_own(self, p: glam::Vec3) -> glam::Vec2 {
        self.frame().to_own(p).into()
    }
    fn to_world(self, p: glam::Vec3) -> glam::Vec3 {
        let [x, z] = self.frame().to_world(p);
        glam::Vec3::new(x, p.y + self.0.position.y, z)
    }
}

impl City {
    /// Lays out the whole city. A second or so for a large one: do it on a
    /// loading thread.
    pub fn plan(spec: CitySpec) -> Self {
        Self {
            plan: Arc::new(CityPlan::new(spec)),
            look: Arc::default(),
            lamps: Arc::default(),
            stood: Arc::default(),
        }
    }

    pub fn plan_of(&self) -> &Arc<CityPlan> {
        &self.plan
    }

    /// Puts its buildings and pavements into the world, in pieces. They are
    /// in the plan's own metres: move the entity to move the city.
    pub fn spawn(&self, world: &mut World, settings: PieceSettings) -> EngineResult<EntityId> {
        let look = CityLook::add(world)?;
        self.spawn_with(world, look, settings)
    }

    /// The same with a look that is there already: one for all cities of a
    /// world.
    pub fn spawn_with(
        &self,
        world: &mut World,
        look: CityLook,
        settings: PieceSettings,
    ) -> EngineResult<EntityId> {
        *self
            .look
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(look.clone());
        world.spawn_in_pieces(source::CityPieces::new(self.plan.clone(), look), settings)
    }

    /// How much of the city's own light is on: 0 by day, 1 at night. Call it
    /// when the sky changes.
    pub fn set_night(&self, world: &mut World, night: f32) -> EngineResult<()> {
        let look = self
            .look
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        look.map_or(Ok(()), |l| l.set_night(world, night))
    }

    /// Lets the street lamps nearest the camera light what stands under them,
    /// at most `most` of them (40 is plenty). Farther ones are bright spots.
    /// Call it every frame at night, with 0 by day.
    pub fn light_streets(&self, world: &mut World, most: usize) -> EngineResult<()> {
        self.light_streets_at(world, Place::default(), most)
    }

    /// The same for a city that stands at `place` (moved and turned, upright).
    pub fn light_streets_at(
        &self,
        world: &mut World,
        place: Place,
        most: usize,
    ) -> EngineResult<()> {
        let eye = world.camera().eye();
        let on = Stand(place);
        let at = on.to_own(eye);
        {
            let mut stood = self
                .stood
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if *stood != place.position {
                *stood = place.position;
                self.clear_lamps(world);
            }
        }
        let mut near: Vec<(f32, usize)> = if most == 0 {
            Vec::new()
        } else {
            self.plan.lamps_near(at, 110.0)
        };
        near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        near.truncate(most);
        let mut lit = self
            .lamps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut gone: Vec<(usize, LampId)> = lit
            .iter()
            .filter(|(i, _)| near.iter().all(|n| n.1 != **i))
            .map(|(i, l)| (*i, *l))
            .collect();
        gone.sort_by_key(|g| g.0);
        for (i, id) in gone {
            world.remove_lamp(id);
            lit.remove(&i);
        }
        for (_, i) in near {
            if let crate::fast_map::Entry::Vacant(free) = lit.entry(i) {
                let l = self.plan.lamp(i);
                let over = glam::Vec3::new(l.over.x, 0.0, l.over.y);
                let lamp = Lamp::point(
                    on.to_world(l.at + over * 1.2 + glam::Vec3::Y * 6.6),
                    crate::color::rgb(255, 214, 170),
                    16.0,
                    24.0,
                );
                free.insert(world.add_lamp(lamp)?);
            }
        }
        Ok(())
    }
    fn clear_lamps(&self, world: &mut World) {
        let mut lit = self
            .lamps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut all: Vec<_> = lit.drain().collect();
        all.sort_by_key(|l| l.0);
        for (_, id) in all {
            world.remove_lamp(id);
        }
    }
}
