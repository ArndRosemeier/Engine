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
mod look;
mod people;
mod plan;
mod props;
mod shape;
mod source;
mod style;
mod traffic;
mod vehicle;
#[cfg(test)]
mod tests;

pub use look::CityLook;
pub use people::{CityPeople, Walker};
pub use traffic::CityTraffic;
pub use vehicle::VehicleKind;
pub use plan::{Basin, Bed, Block, CityGround, CityPlan, CitySpec, Plant, PlantKind, Seat, SeatKind, Street, StreetLamp, Zone};

use crate::error::EngineResult;
use crate::pieces::PieceSettings;
use crate::world::{EntityId, World};
use std::sync::Arc;

/// A planned city. Cheap to clone.
#[derive(Clone)]
pub struct City {
    plan: Arc<CityPlan>,
    look: Arc<std::sync::Mutex<Option<CityLook>>>,
}

impl City {
    /// Lays out the whole city. A second or so for a large one: do it on a
    /// loading thread.
    pub fn plan(spec: CitySpec) -> Self {
        Self {
            plan: Arc::new(CityPlan::new(spec)),
            look: Arc::default(),
        }
    }

    pub fn plan_of(&self) -> &Arc<CityPlan> {
        &self.plan
    }

    /// Puts its buildings and pavements into the world, in pieces. They are
    /// in the plan's own metres: move the entity to move the city.
    pub fn spawn(&self, world: &mut World, settings: PieceSettings) -> EngineResult<EntityId> {
        let look = CityLook::add(world)?;
        *self.look.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(look.clone());
        world.spawn_in_pieces(source::CityPieces::new(self.plan.clone(), look), settings)
    }

    /// How much of the city's own light is on: 0 by day, 1 at night. Call it
    /// when the sky changes.
    pub fn set_night(&self, world: &mut World, night: f32) -> EngineResult<()> {
        let look = self.look.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
        look.map_or(Ok(()), |l| l.set_night(world, night))
    }
}
