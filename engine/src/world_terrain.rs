//! Voxel terrain, streaming, water and shattering meshes.
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::*;

impl World {
    /// Smooth destructible terrain drawn in the default space.
    pub fn voxel_terrain(&self) -> Option<&crate::voxel_terrain::VoxelTerrain> {
        self.voxel_terrain.as_ref()
    }

    /// Edit the voxel terrain; the renderer re-meshes the changed chunks.
    pub fn voxel_terrain_mut(&mut self) -> Option<&mut crate::voxel_terrain::VoxelTerrain> {
        self.voxel_terrain.as_mut()
    }

    pub fn set_voxel_terrain(&mut self, terrain: Option<crate::voxel_terrain::VoxelTerrain>) {
        self.voxel_baseline_rev = terrain.as_ref().map_or(0, |t| t.volume().rev());
        self.voxel_terrain = terrain;
    }

    /// Stream a procedural world around the camera (see [`crate::stream`]).
    /// Replaces the voxel terrain with the stream's; `None` removes the
    /// stream and everything it loaded.
    pub fn set_stream(&mut self, stream: Option<crate::stream::WorldStream>) -> EngineResult<()> {
        if let Some(mut old) = self.stream.take() {
            old.detach(self);
        }
        if let Some(mut stream) = stream {
            stream.attach(self)?;
            self.stream = Some(Box::new(stream));
        }
        Ok(())
    }

    /// Put what the stream's generator lays on the tiles within `reach`
    /// metres of `centre` into the world, all of it before this returns, and
    /// take away the tiles that were there. No ground, no camera and no
    /// renderer: a test can hold a place against the finders
    /// ([`Self::find_floating_with`], [`Self::find_z_fighting_with`]) without
    /// running the game, which streams by itself.
    pub fn lay_stream_tiles(&mut self, centre: glam::Vec2, reach: f32) -> EngineResult<()> {
        let Some(mut stream) = self.stream.take() else {
            return Err(EngineError::InvalidValue("the world has no stream".into()));
        };
        let laid = stream.lay_tiles(self, centre, reach);
        self.stream = Some(stream);
        laid
    }

    /// The streamed land has changed between `min` and `max` (x, z): make what
    /// is loaded of it again, without a hole while that takes. See
    /// [`crate::stream::WorldStream::refresh`]. Nothing without a stream.
    pub fn refresh_land(&mut self, min: impl Into<glam::Vec2>, max: impl Into<glam::Vec2>) {
        if let Some(stream) = self.stream.as_mut() {
            stream.refresh(min.into(), max.into());
        }
    }

    /// The tide: the streamed world's sea stands this many metres above
    /// (below, with a minus) the level its generator gives it. It moves
    /// there at once, so change it a little every frame: two metres in a
    /// minute look like a sea that draws back. Rivers and lakes stay as they
    /// are, and so does everything that asks the generator itself. The sea
    /// never falls so low that the generated seabed has no shape for it: that
    /// is up to the game. Nothing without a stream.
    pub fn set_tide(&mut self, metres: f32) {
        if let Some(stream) = self.stream.as_mut() {
            stream.set_tide(metres);
        }
    }

    /// See [`World::set_tide`].
    pub fn tide(&self) -> f32 {
        self.stream.as_ref().map_or(0.0, |s| s.tide())
    }

    /// Give the world a water surface of the game's own: height at (x, z),
    /// `None` for dry land. Characters that swim ([`crate::physics::Swim`])
    /// float on it. Without one they use the water simulation, then the
    /// streamed world's [`crate::stream::WorldGenerator::water_level`].
    pub fn set_water_level(&mut self, level: Option<WaterLevel>) {
        self.water_level = level;
    }

    /// Water that need not lie flat: a sea round a small moon, a lake in a
    /// drum. Characters that swim ask it how deep their feet are, whichever
    /// way they stand, and nothing else then gives them water. Physics only:
    /// the game draws the surface itself. `None` takes it away.
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # fn sea(world: &mut World) {
    /// let moon = Round::moon(Vec3::ZERO, 90.0);
    /// world.set_water_depth(Some(WaterDepth::new(move |p| Some(-1.5 - moon.altitude(p)))));
    /// # }
    /// ```
    pub fn set_water_depth(&mut self, depth: Option<WaterDepth>) {
        self.water_depth = depth;
    }

    /// The water surface over (x, z) near height `y`, as swimming characters
    /// see it: the game's level, else still water placed there, else the
    /// water simulation's surface, else the streamed world's water level.
    /// `None` where it is dry, and in a cave more than a metre or so under
    /// the streamed ground: water over the land does not reach down into it.
    pub fn water_level_at(&self, x: f32, y: f32, z: f32) -> Option<f32> {
        water_surface(
            self.water_level.as_ref(),
            &self.still_waters,
            self.water.as_ref(),
            self.stream.as_deref(),
            glam::Vec3::new(x, y, z),
        )
    }

    /// How a river carries a swimmer whose feet are at `(x, y, z)` (m/s,
    /// level): the current its surface shows ([`crate::water::Water::river_current`]).
    /// Zero in a lake, in the sea, in still water placed there and where the
    /// game says itself how high the water stands.
    pub fn water_current_at(&self, x: f32, y: f32, z: f32) -> glam::Vec3 {
        if self.water_depth.is_some() {
            return glam::Vec3::ZERO;
        }
        water_current(
            self.water_level.as_ref(),
            &self.still_waters,
            self.water.as_ref(),
            glam::Vec3::new(x, y, z),
        )
    }

    /// Place still water (a pool in a cave, a cistern; see
    /// [`crate::water::StillWater`]). The water pass draws it like the
    /// lakes, and characters that swim wade and float in it. It stays until
    /// [`World::remove_still_water`] or [`World::reset`].
    pub fn add_still_water(
        &mut self,
        water: crate::water::StillWater,
    ) -> EngineResult<crate::water::StillWaterId> {
        if water.is_empty() {
            return Err(EngineError::InvalidValue(
                "still water has no corner under its level".into(),
            ));
        }
        let id = crate::water::StillWaterId(self.next_still_water);
        self.next_still_water += 1;
        self.still_waters.push((id, std::sync::Arc::new(water)));
        Ok(id)
    }

    /// Take still water away again. Unknown ids are an error.
    pub fn remove_still_water(&mut self, id: crate::water::StillWaterId) -> EngineResult<()> {
        let before = self.still_waters.len();
        // seam-ok: water that stands in the land, which physics and swimmers ask for too
        self.still_waters.retain(|(i, _)| *i != id);
        if self.still_waters.len() == before {
            return Err(EngineError::InvalidValue(format!(
                "unknown still water {id:?}"
            )));
        }
        Ok(())
    }

    /// The still water placed now.
    pub fn still_waters(
        &self,
    ) -> &[(
        crate::water::StillWaterId,
        std::sync::Arc<crate::water::StillWater>,
    )] {
        &self.still_waters
    }

    pub fn stream(&self) -> Option<&crate::stream::WorldStream> {
        self.stream.as_deref()
    }

    pub fn stream_mut(&mut self) -> Option<&mut crate::stream::WorldStream> {
        self.stream.as_deref_mut()
    }

    /// The ground map the grass of a streamed world grows on (see
    /// [`crate::ground_map`]), if there is one.
    pub fn ground_map(&self) -> Option<&std::sync::Arc<crate::ground_map::GroundMap>> {
        self.ground_map.as_ref()
    }

    pub(crate) fn set_ground_map(
        &mut self,
        map: Option<std::sync::Arc<crate::ground_map::GroundMap>>,
    ) {
        self.ground_map = map;
    }

    /// The ground map round the first far view (a portal's far end), for
    /// the grass seen through it, if there is one.
    pub fn ground_map_view(&self) -> Option<&std::sync::Arc<crate::ground_map::GroundMap>> {
        self.ground_map_view.as_ref()
    }

    pub(crate) fn set_ground_map_view(
        &mut self,
        map: Option<std::sync::Arc<crate::ground_map::GroundMap>>,
    ) {
        self.ground_map_view = map;
    }

    /// A coarse ground map far round the camera (cells of a few metres):
    /// where the voxel ground takes the colour of the sward beyond the
    /// grass blades (see [`crate::ground_map`]).
    pub fn ground_map_far(&self) -> Option<&std::sync::Arc<crate::ground_map::GroundMap>> {
        self.ground_map_far.as_ref()
    }

    pub(crate) fn set_ground_map_far(
        &mut self,
        map: Option<std::sync::Arc<crate::ground_map::GroundMap>>,
    ) {
        self.ground_map_far = map;
    }

    /// The top of the land round the camera in a streamed world with caves
    /// (see [`crate::ground_map::LandTop`]), if there is one: the lighting
    /// keeps the sun, the sky and the daylight haze out from under it.
    pub fn land_top(&self) -> Option<&std::sync::Arc<crate::ground_map::LandTop>> {
        self.land_top.as_ref()
    }

    pub(crate) fn set_land_top(&mut self, top: Option<std::sync::Arc<crate::ground_map::LandTop>>) {
        self.land_top = top;
        self.land_top_epoch += 1;
    }

    /// Goes up whenever the land's top is set anew.
    pub(crate) fn land_top_epoch(&self) -> u64 {
        self.land_top_epoch
    }

    /// The paint weights of a streamed ground (see [`crate::ground_paint`]):
    /// `[near, far, view]` (view: round the first far view, a portal's far
    /// end), each `None` until it is built.
    pub fn ground_paint(&self) -> &[Option<std::sync::Arc<crate::ground_paint::PaintMap>>; 3] {
        &self.ground_paint
    }

    pub(crate) fn set_ground_paint(
        &mut self,
        level: usize,
        map: Option<std::sync::Arc<crate::ground_paint::PaintMap>>,
    ) {
        self.ground_paint[level] = map;
    }

    /// Load around the camera until the ground is there (or `timeout_s`).
    /// Call it once on the first frame so nothing starts in the void.
    pub fn prepare_stream(&mut self, timeout_s: f32) -> bool {
        let start = crate::platform::time::Instant::now();
        let mut ready = true;
        if let Some(mut stream) = self.stream.take() {
            ready = stream.prepare(self, timeout_s);
            self.stream = Some(stream);
        }
        self.each_land_stream(|stream, world| {
            stream.prepare(world, timeout_s - start.elapsed().as_secs_f32())
        }) && ready
    }

    /// Advance the world stream. The engine calls this every frame.
    pub fn tick_stream(&mut self) {
        if let Some(mut stream) = self.stream.take() {
            stream.update(self);
            self.stream = Some(stream);
        }
        self.each_land_stream(|stream, world| {
            stream.update(world);
            true
        });
    }

    /// Re-read water columns from the voxel terrain (after a stream moved
    /// the water window).
    pub(crate) fn resync_water_columns(&mut self, changed: &[bool]) {
        if let (Some(water), Some(terrain)) = (self.water.as_mut(), self.voxel_terrain.as_ref()) {
            water.resync_columns(terrain, changed);
        }
    }

    /// Spawn a mesh that was built elsewhere (a worker thread).
    pub(crate) fn spawn_prebuilt(
        &mut self,
        built: BuiltMesh,
        packed: crate::render::gpu_mesh::PackedMesh,
        albedo: (
            Option<crate::mesh::AlbedoMap>,
            Option<crate::mesh::MaterialMaps>,
        ),
        place: Place,
    ) -> EngineResult<EntityId> {
        let id = self.spawn_built(built, place.to_matrix());
        if let Err(e) = self.attach_albedo(id, albedo) {
            self.despawn(id);
            return Err(e);
        }
        self.packed_ahead.insert(id, packed);
        Ok(id)
    }

    /// The water simulation, if one is set.
    pub fn water(&self) -> Option<&crate::water::Water> {
        self.water.as_ref()
    }

    /// Pour, add sources, change settings. Terrain edits made through
    /// [`World::voxel_terrain_mut`] reach the water by themselves.
    pub fn water_mut(&mut self) -> Option<&mut crate::water::Water> {
        self.water.as_mut()
    }

    /// Set (or remove) the water. The engine steps it every frame and, when
    /// the voxel terrain is dug or built on, re-reads the changed columns so
    /// water flows into new cavities and out of filled ones.
    pub fn set_water(&mut self, water: Option<crate::water::Water>) {
        self.water = water;
        self.water_terrain_rev = self.voxel_terrain.as_ref().map_or(0, |t| t.volume().rev());
    }

    /// Step the water. The engine calls this every frame.
    pub fn tick_water(&mut self, dt: f32) {
        let Some(water) = self.water.as_mut() else {
            return;
        };
        if let Some(terrain) = self.voxel_terrain.as_ref() {
            let volume = terrain.volume();
            if volume.rev() != self.water_terrain_rev {
                let (keys, _) = volume.changed_since(self.water_terrain_rev);
                self.water_terrain_rev = volume.rev();
                let size = volume.chunk_world_size();
                let mut xz: Vec<glam::IVec2> =
                    keys.iter().map(|k| glam::IVec2::new(k.x, k.z)).collect();
                xz.sort_by_key(|k| (k.x, k.y));
                xz.dedup();
                let region = *water.region();
                let mut changed = vec![false; region.column_count()];
                for k in xz {
                    let min = k.as_vec2() * size;
                    crate::water::mark_columns(
                        &region,
                        min,
                        min + glam::Vec2::splat(size),
                        &mut changed,
                    );
                }
                water.resync_columns(terrain, &changed);
            }
        }
        if dt.is_finite() && dt > 0.0 {
            water.update(dt);
        }
    }

    /// Break a mesh entity into solid pieces that fly away from `impact`
    /// (world space), fall, bounce off the ground and settle. Works on any
    /// ordinary mesh (props, rocks, walls, buildings); the original entity is
    /// removed. Returns the pieces' entity ids.
    pub fn shatter(
        &mut self,
        id: EntityId,
        impact: impl Into<Vec3>,
        settings: crate::debris::Shatter,
    ) -> EngineResult<Vec<EntityId>> {
        settings.validate()?;
        let impact = impact.into();
        crate::place::ensure_finite3(impact, "shatter impact")?;
        self.needs_cpu_mesh(id, "shatter")?;
        let entity = self.entities.get(&id).ok_or(EngineError::UnknownEntity)?;
        if entity.instanced || entity.instance_of.is_some() {
            return Err(EngineError::InvalidValue(
                "shatter works on single (non-instanced) mesh entities".into(),
            ));
        }
        let fragments = crate::fracture::fracture(
            &entity.mesh,
            entity.transform,
            impact,
            settings.fracture_settings(),
        );
        let dust_color = world_effects::mesh_color(&entity.mesh.colors);
        let dust_size = {
            let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
            for p in entity.mesh.positions.iter().step_by(7) {
                let w = entity.transform.transform_point3(*p);
                lo = lo.min(w);
                hi = hi.max(w);
            }
            ((hi - lo).max_element() * 0.35).clamp(0.2, 6.0)
        };
        let (material, albedo, casts_shadow, space) = (
            entity.material,
            entity.albedo,
            entity.casts_shadow,
            entity.space,
        );
        self.despawn(id);
        let prev_space = self.spawn_space;
        self.spawn_space = space;
        let mut rng = settings.seed.wrapping_mul(2_654_435_761) | 1;
        let mut rand =
            move || crate::rng::unit_of_u32(crate::rng::xorshift32(&mut rng)) * 2.0 - 1.0;
        let reach = fragments
            .iter()
            .map(|f| f.centroid.distance(impact))
            .fold(0.0_f32, f32::max)
            .max(0.5);
        let mut ids = Vec::with_capacity(fragments.len());
        for fragment in fragments {
            let piece_id =
                self.spawn_built(fragment.mesh, Mat4::from_translation(fragment.centroid));
            if let Some(e) = self.entities.get_mut(&piece_id) {
                e.material = material;
                e.albedo = albedo;
                e.casts_shadow = casts_shadow;
            }
            let away = (fragment.centroid - impact)
                .try_normalize()
                .unwrap_or(Vec3::Y);
            let falloff = 1.0 - 0.6 * (fragment.centroid.distance(impact) / reach);
            let velocity = (away
                + Vec3::new(rand() * 0.3, 0.35 + rand().abs() * 0.3, rand() * 0.3))
                * settings.speed
                * falloff;
            let spin = Vec3::new(rand(), rand(), rand()) * settings.speed
                / fragment.radius.max(0.15)
                * 0.4;
            let body = crate::physics::Body::dynamic()
                .density(settings.density)
                .friction(0.7)
                .bounce(0.2)
                .velocity(velocity)
                .spin(spin)
                .ccd(fragment.radius < 0.3);
            let positions = &self.entities[&piece_id].mesh.positions;
            let added = self.physics.add(
                piece_id,
                positions,
                Mat4::from_translation(fragment.centroid),
                &body,
                Some(crate::physics::Temporary {
                    keep: settings.keep_seconds.unwrap_or(f32::INFINITY),
                }),
                Vec::new,
            );
            if added.is_err() {
                // Slivers too thin for a hull: drop them rather than leave
                // them hanging in the air.
                self.despawn(piece_id);
                continue;
            }
            ids.push(piece_id);
        }
        self.spawn_space = prev_space;
        self.destruction_burst(impact, dust_size, dust_color, Vec3::Y);
        Ok(ids)
    }

    /// Shattered pieces still in the world (flying, resting or sinking away).
    pub fn debris_count(&self) -> usize {
        self.physics.temporary_count()
    }
}

/// A water surface the game gives the world: height at (x, z), `None` dry.
#[derive(Clone)]
pub struct WaterLevel(std::sync::Arc<dyn Fn(f32, f32) -> Option<f32> + Send + Sync>);

impl WaterLevel {
    pub fn new(level: impl Fn(f32, f32) -> Option<f32> + Send + Sync + 'static) -> Self {
        Self(std::sync::Arc::new(level))
    }
    /// Still water at one height everywhere (a pond test, a flooded level).
    pub fn flat(y: f32) -> Self {
        Self::new(move |_, _| Some(y))
    }
    pub fn at(&self, x: f32, z: f32) -> Option<f32> {
        (self.0)(x, z)
    }
}

/// Water of any shape, given to [`crate::world::World::set_water_depth`]:
/// how far a point is under the surface, metres along up (below 0 over it),
/// `None` where there is no water.
#[derive(Clone)]
pub struct WaterDepth(std::sync::Arc<dyn Fn(glam::Vec3) -> Option<f32> + Send + Sync>);

impl WaterDepth {
    pub fn new(depth: impl Fn(glam::Vec3) -> Option<f32> + Send + Sync + 'static) -> Self {
        Self(std::sync::Arc::new(depth))
    }
    pub fn at(&self, p: glam::Vec3) -> Option<f32> {
        (self.0)(p)
    }
}

impl std::fmt::Debug for WaterDepth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WaterDepth(..)")
    }
}

impl std::fmt::Debug for WaterLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WaterLevel(..)")
    }
}

/// See [`crate::world::World::water_level_at`].
pub(crate) fn water_surface(
    own: Option<&WaterLevel>,
    still: &[(
        crate::water::StillWaterId,
        std::sync::Arc<crate::water::StillWater>,
    )],
    sim: Option<&crate::water::Water>,
    stream: Option<&crate::stream::WorldStream>,
    p: glam::Vec3,
) -> Option<f32> {
    if let Some(f) = own {
        return f.at(p.x, p.z);
    }
    if let Some(level) = still_surface(still, p) {
        return Some(level);
    }
    if let Some(s) = sim
        .and_then(|w| w.surface_at(p + glam::Vec3::Y * 2.0))
        .filter(|s| *s > p.y - 3.0)
    {
        return Some(s);
    }
    let stream = stream?;
    let level = stream_water(stream.generator().as_ref(), p)?;
    Some(stream.with_tide(level))
}

/// [`crate::world::World::water_current_at`], beside [`water_surface`].
pub(crate) fn water_current(
    own: Option<&WaterLevel>,
    still: &[(
        crate::water::StillWaterId,
        std::sync::Arc<crate::water::StillWater>,
    )],
    sim: Option<&crate::water::Water>,
    p: glam::Vec3,
) -> glam::Vec3 {
    if own.is_some() || still_surface(still, p).is_some() {
        return glam::Vec3::ZERO;
    }
    let river = sim.map_or(glam::Vec2::ZERO, |w| w.river_current(p));
    glam::Vec3::new(river.x, 0.0, river.y)
}

/// Still water over `p`, unless `p` is well under its bed (a room on a
/// storey below the pool) or far above it.
fn still_surface(
    still: &[(
        crate::water::StillWaterId,
        std::sync::Arc<crate::water::StillWater>,
    )],
    p: glam::Vec3,
) -> Option<f32> {
    still.iter().find_map(|(_, w)| {
        let depth = w.depth_at(p.x, p.z).filter(|d| *d > 0.0)?;
        let level = w.surface_at(p.x, p.z)?;
        (p.y > level - depth - BURIED_M && p.y < level + 3.0).then_some(level)
    })
}

/// How far under the streamed ground a point may be and still be in that
/// ground's water: a swimmer on a lake bed, a foot in the voxel rough.
const BURIED_M: f32 = 1.5;

/// The streamed world's water at `p`, unless `p` is in a cave under the
/// land: a pond or a river overhead does not flood a vault far below it.
fn stream_water(generator: &dyn crate::stream::WorldGenerator, p: glam::Vec3) -> Option<f32> {
    let level = generator.water_level(p.x, p.z)?;
    (p.y > generator.height(p.x, p.z) - BURIED_M).then_some(level)
}

#[cfg(test)]
mod water_tests {
    struct Fen;
    impl crate::stream::WorldGenerator for Fen {
        fn height(&self, _: f32, _: f32) -> f32 {
            0.0
        }
        fn water_level(&self, _: f32, _: f32) -> Option<f32> {
            Some(1.2)
        }
    }

    #[test]
    fn a_pond_overhead_does_not_flood_a_cave_below() {
        let at = |y| super::stream_water(&Fen, glam::Vec3::new(3.0, y, -2.0));
        assert_eq!(at(0.0), Some(1.2), "wading in the pond");
        assert_eq!(at(-1.0), Some(1.2), "a swimmer down on its bed");
        assert_eq!(at(-21.5), None, "a vault under the pond");
    }

    // A cave pool the game places is water a swimmer finds, but not on a
    // storey below it, and it goes again when taken away or on reset.
    #[test]
    fn still_water_floats_swimmers_in_its_pool_only() {
        use crate::water::StillWater;
        let mut world = crate::world::World::new();
        let floor = |x: f32, z: f32| Some(-3.0 + 0.4 * (x * x + z * z).sqrt());
        let pool = StillWater::fill(
            -1.0,
            glam::Vec2::splat(-8.0),
            glam::Vec2::splat(8.0),
            0.5,
            floor,
        )
        .unwrap();
        let id = world.add_still_water(pool).unwrap();
        assert_eq!(
            world.water_level_at(0.0, -2.5, 0.0),
            Some(-1.0),
            "on the pool's bed"
        );
        assert_eq!(
            world.water_level_at(0.0, -9.0, 0.0),
            None,
            "a room below the pool"
        );
        assert_eq!(
            world.water_level_at(7.0, 0.0, 0.0),
            None,
            "the dry floor round it"
        );
        world.remove_still_water(id).unwrap();
        assert_eq!(world.water_level_at(0.0, -2.5, 0.0), None);
        assert!(world.remove_still_water(id).is_err());
        let dry = StillWater::fill(-1.0, glam::Vec2::ZERO, glam::Vec2::ONE, 0.5, |_, _| {
            Some(0.0)
        })
        .unwrap();
        assert!(
            world.add_still_water(dry).is_err(),
            "nothing under the level"
        );
    }
}
