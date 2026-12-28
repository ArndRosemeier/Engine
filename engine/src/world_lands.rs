//! Lands set down at places of their own ([`crate::lands`]).

use super::*;
use crate::lands::{Land, LandGround, LandId, PlacedLand, Pose};

impl World {
    /// Set down a streamed land at `at`, beside whatever is there: its ground
    /// loads round the camera, is drawn, grown over, stood on and dug like
    /// that of [`Self::set_stream`], and its generator need not know where
    /// it is. `at`'s scale and stretch are left out. See [`crate::lands`].
    pub fn add_land(
        &mut self,
        stream: crate::stream::WorldStream,
        at: Place,
    ) -> EngineResult<LandId> {
        let pose = Pose::of(&at);
        if !(pose.at.is_finite() && pose.turn.is_finite()) {
            return Err(EngineError::InvalidValue(
                "a land's place must be finite".into(),
            ));
        }
        let id = LandId(self.next_land);
        let pivot = self.spawn_pivot(Place::default());
        self.write_matrix(pivot, pose.matrix())?;
        let mut land = PlacedLand {
            id,
            pose,
            before: pose,
            goal: pose,
            speed: Default::default(),
            pivot,
            solids: Default::default(),
            models: Vec::new(),
            bodies: Vec::new(),
            reach: PlacedLand::reach_of(&stream),
            stream: None,
            ground: LandGround::default(),
        };
        let mut stream = Box::new(stream);
        stream.set_down(id, pose);
        self.swap_ground(&mut land.ground);
        let attached = stream.attach(self);
        self.swap_ground(&mut land.ground);
        if let Err(e) = attached {
            self.despawn(pivot);
            return Err(e);
        }
        land.stream = Some(stream);
        self.next_land += 1;
        self.lands.push(land);
        self.tell_land_pulls();
        Ok(id)
    }

    /// Move a land: a moon on its way round, a deck that turns. Set where it
    /// is to be every frame, as for a [`crate::physics::Body::kinematic`]
    /// body; `at`'s scale and stretch are left out. Physics takes it there in
    /// this frame, with everything on it and whoever stands or climbs there.
    /// It passes through whatever does not belong to it.
    pub fn set_land_place(&mut self, id: LandId, at: Place) -> EngineResult<()> {
        let goal = Pose::of(&at);
        if !(goal.at.is_finite() && goal.turn.is_finite()) {
            return Err(EngineError::InvalidValue(
                "a land's place must be finite".into(),
            ));
        }
        let i = self.land_index(id)?;
        self.lands[i].goal = goal;
        Ok(())
    }

    /// Put a model's copies on a land (`Round::stand`, or places on its flat
    /// ground, in the land's own metres): trees and rocks that go where it
    /// goes and leave with it. For a round land, whose generator cannot
    /// place any; a flat one has `WorldGenerator::populate`.
    pub fn spawn_lod_on_land(
        &mut self,
        land: LandId,
        levels: Vec<crate::lod::LodLevel>,
        places: &[Place],
    ) -> EngineResult<crate::lod::LodId> {
        let i = self.land_index(land)?;
        let model = self.spawn_lod_at(levels, places)?;
        let own = crate::lod::instances_from(places);
        self.move_lod_places(model, &own, self.lands[i].pose.matrix());
        self.lands[i].models.push((model, own));
        Ok(model)
    }

    /// Hang an entity on a land at a place of the land's own metres, a house
    /// or the hull under a garden, with `solid` for what bodies and
    /// characters meet there. It goes where the land goes. A thing that is
    /// solid must be hung with this and get no body of its own: only what is
    /// one with the ground carries people as the ground does.
    pub fn put_on_land(
        &mut self,
        land: LandId,
        entity: EntityId,
        at: Place,
        solid: Option<&crate::physics::SolidMesh>,
    ) -> EngineResult<()> {
        let i = self.land_index(land)?;
        self.attach(entity, self.lands[i].pivot, at)?;
        // Put anew: it is solid where it is now.
        for land in &mut self.lands {
            for (_, body) in land.bodies.extract_if(.., |(e, _)| *e == entity) {
                self.physics.remove_land_solid(body);
            }
        }
        let body = solid.and_then(|s| {
            let shape = crate::physics::LandShape::Solid(s);
            self.add_land_solid(land, &at, shape, Some(entity))
        });
        self.lands[i].bodies.extend(body.map(|b| (entity, b)));
        Ok(())
    }

    /// Boxes to bump into on a land, each its middle and turn in the land's
    /// own metres and half its size: the trunks and rocks of
    /// [`Self::spawn_lod_on_land`]. They stay until the land goes.
    pub fn add_land_boxes(&mut self, land: LandId, boxes: &[(Place, Vec3)]) -> EngineResult<()> {
        self.land_index(land)?;
        if let Some((_, half)) = boxes
            .iter()
            .find(|(_, h)| !(h.is_finite() && h.min_element() > 0.0))
        {
            return Err(EngineError::InvalidValue(format!(
                "collider box half extents must be positive, got {half}"
            )));
        }
        for (at, half) in boxes {
            self.add_land_solid(land, at, crate::physics::LandShape::Box(*half), None);
        }
        Ok(())
    }

    /// Let the camera ride on a land that moves (`None`: on none): where the
    /// game set it this frame, seen from the land, it stays while the land
    /// goes on. Without it the picture of a fast land trembles, as the
    /// camera is a frame behind.
    pub fn set_camera_land(&mut self, id: Option<LandId>) {
        self.camera_land = id;
    }

    /// Physics moved the lands: everything on them follows.
    pub(super) fn move_lands(&mut self, went: Vec<crate::lands::LandWent>) {
        for (id, pose, speed) in went {
            let Ok(i) = self.land_index(id) else { continue };
            let land = &mut self.lands[i];
            let gone = |(e, _): &mut (EntityId, _)| !self.entities.contains_key(e);
            for (_, body) in land.bodies.extract_if(.., gone) {
                self.physics.remove_land_solid(body);
            }
            land.before = land.pose;
            land.speed = speed.unwrap_or_default();
            if land.pose == pose {
                continue;
            }
            land.pose = pose;
            let (pivot, way) = (land.pivot, pose.since(land.before));
            if let Some(mut stream) = land.stream.take() {
                stream.set_down(id, pose);
                stream.move_things(self);
                self.lands[i].stream = Some(stream);
            }
            for (model, own) in std::mem::take(&mut self.lands[i].models) {
                if self.lods.contains_key(&model) {
                    self.move_lod_places(model, &own, pose.matrix());
                    self.lands[i].models.push((model, own));
                }
            }
            if self.write_matrix(pivot, pose.matrix()).is_ok() {
                let _ = self.update_subtree(pivot);
            }
            if self.camera_land == Some(id) {
                self.camera = self.camera.carried(way);
            }
        }
    }

    /// Tell gravity which lands there are.
    fn tell_land_pulls(&mut self) {
        let pulls = (self.lands.iter()).map(|l| (l.id, crate::lands::Pull::of(l)));
        self.physics.set_pulls(pulls);
    }

    pub(crate) fn placed_land_mut(&mut self, id: LandId) -> Option<&mut PlacedLand> {
        self.lands.iter_mut().find(|l| l.id == id)
    }

    /// Hang a tile's mesh on its land, with what is solid of it.
    pub(crate) fn hang_on_land(
        &mut self,
        id: LandId,
        mesh: EntityId,
        at: Place,
        solid: Option<crate::physics::SolidMesh>,
    ) -> Option<crate::physics::LandSolid> {
        let pivot = self.placed_land_mut(id)?.pivot;
        let _ = self.attach(mesh, pivot, at);
        let solid = solid?;
        let shape = crate::physics::LandShape::Solid(&solid);
        self.add_land_solid(id, &at, shape, Some(mesh))
    }

    pub(crate) fn hang_lamp_on_land(&mut self, id: LandId, lamp: crate::lamps::LampId, at: Vec3) {
        if let Some(pivot) = self.placed_land_mut(id).map(|l| l.pivot) {
            let _ = self.attach_lamp(lamp, pivot, at);
        }
    }

    pub(crate) fn clear_land_solids(
        &mut self,
        id: Option<LandId>,
        bodies: Vec<crate::physics::LandSolid>,
        solids: Vec<crate::solids::SolidsId>,
    ) {
        for b in bodies {
            self.physics.remove_land_solid(b);
        }
        // A land on its way out has taken its solids along.
        let land = id.and_then(|id| self.placed_land_mut(id));
        if let Some(l) = land {
            for set in solids {
                l.solids.remove(set);
            }
        }
    }

    /// Something solid on a land, at a place of the land's own metres.
    pub(crate) fn add_land_solid(
        &mut self,
        id: LandId,
        at: &Place,
        shape: crate::physics::LandShape<'_>,
        thing: Option<EntityId>,
    ) -> Option<crate::physics::LandSolid> {
        let stands = self.placed_land_mut(id)?.goal;
        let at = Pose::of(at);
        Some(
            self.physics
                .add_land_solid(id, stands, (at.at, at.turn), shape, thing),
        )
    }

    /// Take a land away with everything its stream put on it.
    pub fn remove_land(&mut self, id: LandId) -> EngineResult<()> {
        let i = self.land_index(id)?;
        let mut land = self.lands.remove(i);
        if let Some(mut stream) = land.stream.take() {
            self.swap_ground(&mut land.ground);
            stream.detach(self);
            self.swap_ground(&mut land.ground);
        }
        for (_, body) in land.bodies {
            self.physics.remove_land_solid(body);
        }
        for (model, _) in land.models {
            self.despawn_lod(model);
        }
        self.despawn(land.pivot);
        self.tell_land_pulls();
        Ok(())
    }

    pub fn land(&self, id: LandId) -> Option<Land<'_>> {
        self.lands.iter().find(|l| l.id == id).map(Land)
    }

    /// Every land set down with [`Self::add_land`].
    pub fn lands(&self) -> impl Iterator<Item = Land<'_>> {
        self.lands.iter().map(Land)
    }

    /// The land `p` is on or over: of those that reach it, the one whose
    /// ground is nearest.
    pub fn land_at(&self, p: impl Into<Vec3>) -> Option<Land<'_>> {
        self.placed_land_at(p.into()).map(Land)
    }

    pub(crate) fn placed_land_at(&self, p: Vec3) -> Option<&PlacedLand> {
        (self.lands.iter())
            .filter(|l| l.holds(p))
            .min_by(|a, b| a.altitude(p).abs().total_cmp(&b.altitude(p).abs()))
    }

    /// Gravity for a world of lands, for [`Self::set_gravity_field`]: near one
    /// (as [`Self::land_at`] says) everything falls straight onto it at `mps2`,
    /// between them nothing falls. It knows of lands that come, go and move.
    ///
    /// The ground of a land that spins carries characters round, so this is
    /// all the weight they have. A loose body goes round by its own motion:
    /// inside a hollow land that spins it is pressed to the ground by that
    /// alone, and this pull comes on top.
    pub fn land_gravity(&self, mps2: f32) -> crate::physics::SharedField {
        let pulls = self.physics.pulls();
        std::sync::Arc::new(move |probe: &crate::physics::FieldProbe| {
            let pulls = pulls.read().expect("pulls");
            (pulls.iter())
                .filter_map(|(_, l)| l.at(probe.position))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map_or(Vec3::ZERO, |(_, up)| up * -mps2)
        })
    }

    /// A land's ground, to dig or build on, in its own metres
    /// ([`Land::to_local`]).
    pub fn land_terrain_mut(
        &mut self,
        id: LandId,
    ) -> Option<&mut crate::voxel_terrain::VoxelTerrain> {
        (self.lands.iter_mut().find(|l| l.id == id)).and_then(|l| l.ground.voxel_terrain.as_mut())
    }

    /// Dig a ball of `radius_m` out of a land round `at`, a point of the
    /// world. Nothing for a land that is not there.
    pub fn dig_land(&mut self, id: LandId, at: impl Into<Vec3>, radius_m: f32) {
        let Some(at) = self.land(id).map(|l| l.to_local(at)) else {
            return;
        };
        if let Some(t) = self.land_terrain_mut(id) {
            t.dig_sphere(at, radius_m);
        }
    }

    pub(crate) fn placed_lands(&self) -> &[PlacedLand] {
        &self.lands
    }

    fn land_index(&self, id: LandId) -> EngineResult<usize> {
        (self.lands.iter().position(|l| l.id == id))
            .ok_or_else(|| EngineError::InvalidValue(format!("unknown land {id:?}")))
    }

    /// Change the world's own ground for a land's, or back again.
    fn swap_ground(&mut self, g: &mut LandGround) {
        use std::mem::swap;
        swap(&mut self.voxel_terrain, &mut g.voxel_terrain);
        swap(&mut self.voxel_baseline_rev, &mut g.baseline_rev);
        swap(&mut self.ground_map, &mut g.ground_map);
        swap(&mut self.ground_map_view, &mut g.ground_map_view);
        swap(&mut self.ground_map_far, &mut g.ground_map_far);
        swap(&mut self.land_top, &mut g.land_top);
        swap(&mut self.land_top_epoch, &mut g.land_top_epoch);
        swap(&mut self.ground_paint, &mut g.ground_paint);
        swap(&mut self.round, &mut g.round);
    }

    /// Let every land's stream work, with the world's ground changed for its
    /// own. True when `work` was for all of them.
    pub(super) fn each_land_stream(
        &mut self,
        mut work: impl FnMut(&mut crate::stream::WorldStream, &mut World) -> bool,
    ) -> bool {
        let mut all = true;
        for i in 0..self.lands.len() {
            let Some(mut stream) = self.lands[i].stream.take() else {
                continue;
            };
            let mut ground = std::mem::take(&mut self.lands[i].ground);
            self.swap_ground(&mut ground);
            all &= work(&mut stream, self);
            self.swap_ground(&mut ground);
            self.lands[i].ground = ground;
            self.lands[i].stream = Some(stream);
        }
        all
    }
}
