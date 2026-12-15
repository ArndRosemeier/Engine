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

    /// Give the world a water surface of the game's own: height at (x, z),
    /// `None` for dry land. Characters that swim ([`crate::physics::Swim`])
    /// float on it. Without one they use the water simulation, then the
    /// streamed world's [`crate::stream::WorldGenerator::water_level`].
    pub fn set_water_level(&mut self, level: Option<WaterLevel>) {
        self.water_level = level;
    }

    /// The water surface over (x, z) near height `y`, as swimming characters
    /// see it: the game's level, else the water simulation's surface, else
    /// the streamed world's water level. `None` where it is dry, and in a
    /// cave more than a metre or so under the streamed ground: water over
    /// the land does not reach down into it.
    pub fn water_level_at(&self, x: f32, y: f32, z: f32) -> Option<f32> {
        water_surface(
            self.water_level.as_ref(),
            self.water.as_ref(),
            self.stream.as_deref(),
            glam::Vec3::new(x, y, z),
        )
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
        let Some(mut stream) = self.stream.take() else {
            return true;
        };
        let ready = stream.prepare(self, timeout_s);
        self.stream = Some(stream);
        ready
    }

    /// Advance the world stream. The engine calls this every frame.
    pub fn tick_stream(&mut self) {
        if let Some(mut stream) = self.stream.take() {
            stream.update(self);
            self.stream = Some(stream);
        }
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
        let mut rand = move || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            (rng >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        };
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

impl std::fmt::Debug for WaterLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WaterLevel(..)")
    }
}

/// See [`crate::world::World::water_level_at`].
pub(crate) fn water_surface(
    own: Option<&WaterLevel>,
    sim: Option<&crate::water::Water>,
    stream: Option<&crate::stream::WorldStream>,
    p: glam::Vec3,
) -> Option<f32> {
    if let Some(f) = own {
        return f.at(p.x, p.z);
    }
    if let Some(s) = sim
        .and_then(|w| w.surface_at(p + glam::Vec3::Y * 2.0))
        .filter(|s| *s > p.y - 3.0)
    {
        return Some(s);
    }
    stream.and_then(|s| stream_water(s.generator().as_ref(), p))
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
}
