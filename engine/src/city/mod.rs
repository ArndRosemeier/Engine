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
mod country;
mod facade;
mod globe;
mod landmarks;
mod lights;
mod look;
mod people;
mod plan;
mod props;
mod shape;
mod source;
mod stand;
mod style;
#[cfg(test)]
mod tests;
mod traffic;
mod vehicle;
mod ways;

pub use blocks::{body, Mass, Roof, Skin};
pub use globe::{find_sites, sites_at, CityPaint, CitySite, GlobeCities, SettledGlobe};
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
use crate::world::{EntityId, World};
use std::sync::Arc;

/// A planned city. Cheap to clone.
#[derive(Clone)]
pub struct City {
    plan: Arc<CityPlan>,
    look: Arc<std::sync::Mutex<Option<CityLook>>>,
    lamps: Arc<std::sync::Mutex<HashMap<usize, LampId>>>,
    /// The entity its pieces hang on, and where that stands.
    stands: Arc<std::sync::Mutex<(Option<EntityId>, stand::Stand)>>,
}

impl City {
    /// Lays out the whole city. A second or so for a large one: do it on a
    /// loading thread.
    pub fn plan(spec: CitySpec) -> Self {
        Self {
            plan: Arc::new(CityPlan::new(spec)),
            look: Arc::default(),
            lamps: Arc::default(),
            stands: Arc::default(),
        }
    }

    pub fn plan_of(&self) -> &Arc<CityPlan> {
        &self.plan
    }

    /// Puts its buildings and pavements into the world, in pieces. They are
    /// in the plan's own metres: [`Self::set_place`] moves the city.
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
        let pieces = source::CityPieces::new(self.plan.clone(), look);
        let id = world.spawn_in_pieces(pieces, settings)?;
        *self
            .stands
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            (Some(id), stand::Stand::default());
        Ok(id)
    }

    /// Puts the whole city somewhere else: on a planet whose map moves, say.
    /// Tell its traffic and its people too ([`CityTraffic::set_place`],
    /// [`CityPeople::set_place`]). The place's scale does not count.
    pub fn set_place(&self, world: &mut World, place: crate::place::Place) -> EngineResult<()> {
        let mut stands = self
            .stands
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let now = stand::Stand::from(place);
        if stands.1 == now {
            return Ok(());
        }
        stands.1 = now;
        if let Some(id) = stands.0 {
            world.set_place(id, place.with_scale(1.0))?;
        }
        // The street lamps near the eye are lit anew where they are now.
        let mut lit = self
            .lamps
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (_, id) in lit.drain() {
            world.remove_lamp(id);
        }
        Ok(())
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
        let stands = self
            .stands
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .1;
        let at = stands.on_plan(world.camera().eye());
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
                    stands.out(l.at + over * 1.2 + glam::Vec3::Y * 6.6),
                    crate::color::rgb(255, 214, 170),
                    16.0,
                    24.0,
                );
                free.insert(world.add_lamp(lamp)?);
            }
        }
        Ok(())
    }
}
