//! Continuous waterfalls. Prepare geometry on a worker, register the material
//! once per World, then install/unload as a unit. The GPU advances the sheet,
//! foam, droplets and mist. The caller owns the river levels and physics.
mod geometry;
mod join;
mod spray;

use engine::flat;
use engine::prelude::*;

/// What a fall comes from and lands in. With a pool the sheet runs on over
/// its water and is joined to it. Without one it begins in mid-air (out of a
/// mill wheel's buckets, through a gap between planks) or breaks up where it
/// lands (on the wheel, on a ledge).
#[derive(Clone, Copy, Debug, PartialEq, Eq, engine_shelf::Keep)]
pub struct Ends {
    pub pool_above: bool,
    pub pool_below: bool,
}

impl Ends {
    pub const POOLS: Self = Self {
        pool_above: true,
        pool_below: true,
    };
}

impl Default for Ends {
    fn default() -> Self {
        Self::POOLS
    }
}

#[derive(Clone, Copy, Debug, engine_shelf::Keep)]
pub struct Waterfall {
    /// Centre of the spill edge, in world metres.
    pub lip: Vec3,
    /// Horizontal direction (x,z) towards the lower basin.
    pub direction: Vec2,
    pub width: f32,
    pub drop_m: f32,
    /// Horizontal speed over the lip in m/s.
    pub speed: f32,
    pub seed: u32,
    /// `Ends::POOLS` for a fall between two bodies of water.
    pub ends: Ends,
}

const GRAVITY: f32 = 9.81;

impl Waterfall {
    fn checked(mut self) -> EngineResult<Self> {
        self.direction = self.direction.try_normalize().ok_or_else(|| {
            EngineError::InvalidValue("waterfall needs a finite flow direction".into())
        })?;
        if !self.lip.is_finite()
            || !(0.3..=180.).contains(&self.width)
            || !(1.0..=300.).contains(&self.drop_m)
            || !(0.3..=20.).contains(&self.speed)
        {
            return Err(EngineError::InvalidValue(
                "waterfall needs a finite lip, width 0.3..180 m, drop 1..300 m and speed 0.3..20 m/s"
                    .into(),
            ));
        }
        Ok(self)
    }

    fn duration(self) -> f32 {
        (2. * self.drop_m / GRAVITY).sqrt()
    }
    fn place(self) -> EngineResult<Place> {
        Place::at(self.lip.x, self.lip.y, self.lip.z)?.yaw_deg(flat::yaw_of(self.direction))
    }
    fn forward(self) -> Vec3 {
        Vec3::new(self.direction.x, 0., self.direction.y)
    }

    /// Mean contact point. Foam, spray and the curtain all use this trajectory.
    pub fn impact(self) -> EngineResult<Vec3> {
        let s = self.checked()?;
        Ok(s.lip + s.forward() * (s.duration() * s.speed) - Vec3::Y * s.drop_m)
    }

    /// Bake a spreading current and aerated wake into the receiving pool
    /// on the same worker that builds the curtain.
    pub fn plunge_pool(self, pool: StillWater) -> EngineResult<StillWater> {
        Self::join_pool(pool, &[self], &[], |_| (Vec2::ZERO, 0.))
    }

    /// Check the landing and return its wake in world XZ. Combine several
    /// wakes or add a downstream current before baking with `with_surface_flow`.
    pub fn plunge_flow(self, pool: &StillWater) -> EngineResult<impl Fn(Vec2) -> (Vec2, f32)> {
        let s = self.checked()?;
        if !s.ends.pool_below {
            return Err(EngineError::InvalidValue(
                "this waterfall lands on no pool (Ends::pool_below)".into(),
            ));
        }
        let at = s.impact()?;
        if !pool
            .surface_at(at.x, at.z)
            .is_some_and(|y| (y - at.y).abs() <= 0.05)
        {
            return Err(EngineError::InvalidValue(
                "waterfall must land on the pool surface (within 5 cm)".into(),
            ));
        }
        let center = Vec2::new(at.x, at.z);
        // A low spill should aerate the landing, leaving the rest of a bath calm.
        let radius = (s.drop_m.sqrt() * 2.8).min(s.drop_m * 0.9).clamp(0.65, 40.);
        let side = s.direction.perp();
        Ok(move |p: Vec2| {
            let d = p - center;
            let nearest = side * d.dot(side).clamp(-s.width * 0.46, s.width * 0.46);
            let delta = d - nearest;
            let f = (1. - delta.length() / radius).clamp(0., 1.);
            let flow = (delta + s.direction * 1.5).normalize_or_zero() * (f * 2.9);
            (flow, (f * 1.24).min(1.))
        })
    }

    pub fn prepare(self) -> EngineResult<PreparedFall> {
        let s = self.checked()?;
        let place = s.place()?;
        let extent = s.width.max(s.drop_m).max(s.duration() * s.speed);
        let levels = vec![
            (geometry::build(s, false)?.prepare(), extent * 2.5 + 70.),
            (geometry::build(s, true)?.prepare(), extent * 30. + 900.),
        ];
        Ok(PreparedFall {
            fall: s,
            clouds: true,
            levels,
            place,
        })
    }
}

#[derive(engine_shelf::Keep)]
pub struct PreparedFall {
    fall: Waterfall,
    /// Whether clouds of mist hang at its foot.
    clouds: bool,
    levels: Vec<(PreparedMesh, f32)>,
    place: Place,
}

impl PreparedFall {
    /// Leaves out the two clouds of mist at its foot; drops and puffs still
    /// fly. They are the dearest part of a fall close by, so leave them out
    /// where mist of the game's own hangs there, such as one
    /// [`engine::local_fog::LocalFog`] over several falls.
    pub fn without_clouds(self) -> Self {
        Self {
            clouds: false,
            ..self
        }
    }
}

/// Keep one of these per world. Different widths and seeds share a pipeline.
pub struct WaterfallMaterial(CustomMaterialId);

fn shader() -> CustomMaterial {
    CustomMaterial::moving_sheet("Waterfall", include_str!("waterfall.wgsl"))
}

impl WaterfallMaterial {
    pub fn register(world: &mut World) -> EngineResult<Self> {
        Ok(Self(world.add_material(shader())?))
    }

    /// Checks the falls' shader ahead, from a loading or background thread:
    /// [`WaterfallMaterial::register`] in the middle of play then takes next
    /// to no time.
    pub fn check_ahead() -> EngineResult<()> {
        shader().check()
    }
    pub fn install(&self, world: &mut World, fall: PreparedFall) -> EngineResult<ActiveFall> {
        let id = world.spawn_lod_prepared(fall.levels)?;
        // (One steps through the water.)
        for level in world.lod_levels(id)? {
            world.set_name(level, "waterfall");
            world.set_passable(level, true)?;
        }
        let mut active = ActiveFall {
            fall: fall.fall,
            clouds: fall.clouds,
            id,
            emitters: vec![],
            mist: vec![],
        };
        let result = (|| -> EngineResult<()> {
            for level in world.lod_levels(id)? {
                world.set_casts_shadow(level, false)?;
                world.set_custom_material(level, self.0)?;
            }
            world.set_lod_places(id, &[fall.place])?;
            active.spray(world)
        })();
        if let Err(e) = result {
            active.remove(world);
            return Err(e);
        }
        Ok(active)
    }
}

/// Remove this handle's resources when unloading a tile.
#[must_use]
pub struct ActiveFall {
    fall: Waterfall,
    clouds: bool,
    id: LodId,
    emitters: Vec<EmitterId>,
    mist: Vec<FxVolumeId>,
}

impl ActiveFall {
    /// Stands the fall elsewhere, for a land whose map is laid anew under the
    /// eye or that moves as a whole. Its water, its spray and its mist all go
    /// along; asked for the place it has, it does nothing.
    pub fn stand(&mut self, world: &mut World, lip: Vec3, direction: Vec2) -> EngineResult<()> {
        let to = Waterfall {
            lip,
            direction,
            ..self.fall
        }
        .checked()?;
        if to.lip == self.fall.lip && to.direction == self.fall.direction {
            return Ok(());
        }
        world.set_lod_places(self.id, &[to.place()?])?;
        self.fall = to;
        self.still(world);
        self.spray(world)
    }

    fn spray(&mut self, world: &mut World) -> EngineResult<()> {
        let (emitters, mist) = spray::impact(self.fall, self.fall.impact()?);
        self.emitters = world.particles_mut().start_group(emitters)?;
        for v in mist.into_iter().filter(|_| self.clouds) {
            self.mist.push(world.fx_volumes_mut().spawn(v)?);
        }
        Ok(())
    }

    fn still(&mut self, world: &mut World) {
        world.particles_mut().stop_all(&self.emitters);
        self.emitters.clear();
        for id in self.mist.drain(..) {
            world.fx_volumes_mut().remove(id);
        }
    }

    pub fn remove(mut self, world: &mut World) {
        self.still(world);
        world.despawn_lod(self.id);
    }
}

#[cfg(test)]
mod tests;
