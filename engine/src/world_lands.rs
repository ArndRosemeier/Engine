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
        let mut land = PlacedLand {
            id,
            pose,
            reach: PlacedLand::reach_of(&stream),
            stream: None,
            ground: LandGround::default(),
        };
        let mut stream = Box::new(stream);
        stream.set_pose(Some(pose));
        self.swap_ground(&mut land.ground);
        let attached = stream.attach(self);
        self.swap_ground(&mut land.ground);
        attached?;
        land.stream = Some(stream);
        self.next_land += 1;
        self.lands.push(land);
        Ok(id)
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
    pub fn land_at(&self, p: impl Into<glam::Vec3>) -> Option<Land<'_>> {
        self.placed_land_at(p.into()).map(Land)
    }

    pub(crate) fn placed_land_at(&self, p: glam::Vec3) -> Option<&PlacedLand> {
        (self.lands.iter())
            .filter(|l| l.holds(p))
            .min_by(|a, b| a.altitude(p).abs().total_cmp(&b.altitude(p).abs()))
    }

    /// Gravity for a world of lands, for [`Self::set_gravity_field`]: near one
    /// (as [`Self::land_at`] says) everything falls straight onto it at `mps2`,
    /// between them nothing falls. It knows the lands there are now, so set
    /// it again after one came or went.
    pub fn land_gravity(&self, mps2: f32) -> crate::physics::SharedField {
        let pulls: Vec<_> = self.lands.iter().map(crate::lands::Pull::of).collect();
        std::sync::Arc::new(move |probe: &crate::physics::FieldProbe| {
            (pulls.iter())
                .filter_map(|l| l.at(probe.position))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map_or(glam::Vec3::ZERO, |(_, up)| up * -mps2)
        })
    }

    /// A land's ground, to dig or build on, in its own metres
    /// ([`Land::to_local`]).
    pub fn land_terrain_mut(
        &mut self,
        id: LandId,
    ) -> Option<&mut crate::voxel_terrain::VoxelTerrain> {
        (self.lands.iter_mut().find(|l| l.id == id))
            .and_then(|l| l.ground.voxel_terrain.as_mut())
    }

    /// Dig a ball of `radius_m` out of a land round `at`, a point of the
    /// world. Nothing for a land that is not there.
    pub fn dig_land(&mut self, id: LandId, at: impl Into<glam::Vec3>, radius_m: f32) {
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
