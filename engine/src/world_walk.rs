//! Walls and ceilings to walk on ([`crate::walk_surface`]).

use super::*;
use crate::walk_surface::{Underfoot, WalkSurface, WalkSurfaceId};
use std::sync::Arc;

impl World {
    /// Ground that goes up walls and over ceilings. Every character on it
    /// stands, runs, jumps and falls by its up from the next step on, those
    /// that are made, put down or come there later too; bodies and everything
    /// off it go by the world's own gravity. Its ground is a body of its own
    /// ([`Self::add_body`]). Where two reach, the one added first counts.
    ///
    /// Nobody gets stuck: whoever hangs in the air there without a way out is
    /// put back after 1.5 seconds
    /// ([`CharacterState::put_back`](crate::physics::CharacterState::put_back)).
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # fn f(world: &mut World) -> EngineResult<()> {
    /// let room = RoundedRoom::new((0.0, 8.0, 0.0), (20.0, 16.0, 20.0), 4.0)?;
    /// let ground = world.spawn(room.ground(4.0, |_| false)?);
    /// world.set_place(ground, Place::new(0.0, 8.0, 0.0))?;
    /// world.add_body(ground, Body::fixed().shape(BodyShape::Mesh))?;
    /// world.add_walk_surface(room);
    /// # Ok(())
    /// # }
    /// ```
    pub fn add_walk_surface(&mut self, surface: impl WalkSurface) -> WalkSurfaceId {
        self.physics.walk_surfaces.add(Arc::new(surface))
    }

    /// Takes a surface away: whoever stands on its walls falls.
    pub fn remove_walk_surface(&mut self, id: WalkSurfaceId) -> EngineResult<()> {
        if self.physics.walk_surfaces.remove(id) {
            Ok(())
        } else {
            Err(EngineError::InvalidValue(format!(
                "walk surface {id:?} is not in the world"
            )))
        }
    }

    /// The surface that counts at `p`, for its
    /// [`along`](WalkSurface::along) and [`stand`](WalkSurface::stand).
    pub fn walk_surface_at(&self, p: Vec3) -> Option<&dyn WalkSurface> {
        self.physics.walk_surfaces.at(p).map(|(s, _)| &**s)
    }

    /// The up at `p` on a walk surface and how high it is over that ground.
    /// `None` off every surface.
    pub fn underfoot(&self, p: Vec3) -> Option<Underfoot> {
        self.physics.walk_surfaces.underfoot(p)
    }

    /// The up at `p` on a walk surface, for
    /// [`Upright::follow`](crate::walk_surface::Upright::follow).
    pub fn walk_up_at(&self, p: Vec3) -> Option<Vec3> {
        self.underfoot(p).map(|u| u.up)
    }

    /// `p` put onto the ground of the walk surface there.
    pub fn walk_ground(&self, p: Vec3) -> Option<Vec3> {
        self.physics.walk_surfaces.on_the_ground(p)
    }

    /// On ground too steep to stand on by the world's up.
    pub(crate) fn on_a_wall(&self, p: Vec3) -> bool {
        self.walk_up_at(p).is_some_and(|up| up.y < 0.7)
    }
}
