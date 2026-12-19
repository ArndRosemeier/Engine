//! Detailed LOD meshes that leave the graphics card while nobody is near.
//!
//! A town's buildings carry a close-up level of tens of thousands of
//! vertices each, drawn only within a hundred metres or so, and a far level
//! of a few hundred. Kept on the card at every distance, the close-up
//! levels of one big town fill gigabytes of video memory while the player
//! walks the land around it. A set with [`World::set_lod_detail_unload`]
//! gives a level's mesh back to the card once the camera is well beyond
//! where that level is drawn ([`PARK_AT`] times its distance) and brings it
//! back, a few meshes a frame, once the camera comes within
//! [`BRING_BACK_AT`] times it, well before it is needed. Its mesh stays in
//! the world's memory (as every mesh does), so feet still stand on it and
//! nothing has to be built again; it is packed for the card on a background
//! thread before it comes back, so the main thread only copies it. Until a
//! level is back its instances draw with the next coarser level (after a
//! teleport, say). The copies themselves are in `world_level_copies.rs`.

use super::{EntityId, World};
use crate::error::{EngineError, EngineResult};
use crate::lod::LodId;
use crate::render::gpu_mesh::PackedMesh;
use glam::Vec3;

/// A level leaves the card once every instance is this many times the
/// level's distance away. (Every metre of it counts: in a big town the
/// close-ups between 1.65 and 2.5 times were half of the graphics memory,
/// for nothing that is drawn.)
pub const PARK_AT: f32 = 1.65;
/// A parked level comes back once some instance is within this many times
/// the level's distance. For a town's houses, drawn to 140 m, that leaves
/// 55 m: four seconds at a gallop.
pub const BRING_BACK_AT: f32 = 1.4;
/// Ticks between residency passes.
const PASS_EVERY: u32 = 4;
/// Vertices brought back per pass: packed already, each is a copy on the
/// main thread (and a full renderer sync comes with every pass that
/// changes something).
const BRING_BACK_VERTICES: usize = 250_000;

impl World {
    /// Let the detailed levels of LOD set `id` (all but the last) leave the
    /// graphics card while the camera is far from every instance, and come
    /// back as it nears. Meant for big one-off models drawn in one place,
    /// such as a town's buildings ([`crate::settlement`] turns it on for
    /// them). A set whose meshes other sets draw ([`Self::spawn_lod_like`])
    /// keeps them; asking for it on a like-set is an error.
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # fn demo(world: &mut World, house: Vec<(PreparedMesh, f32)>) -> EngineResult<()> {
    /// let id = world.spawn_lod_prepared(house)?; // close-up to 140 m, far to 3 km
    /// world.set_lod_places(id, &[Place::new(800.0, 0.0, 0.0)])?;
    /// world.set_lod_detail_unload(id, true)?; // close-up off the card past 231 m
    /// # Ok(()) }
    /// ```
    pub fn set_lod_detail_unload(&mut self, id: LodId, on: bool) -> EngineResult<()> {
        let set = self.lods.get(&id).ok_or(EngineError::UnknownEntity)?;
        if on {
            if set.liked {
                return Ok(());
            }
            let like = set.levels.iter().any(|(e, _)| {
                self.entities
                    .get(e)
                    .is_some_and(|e| e.instance_of.is_some())
            });
            if like {
                return Err(EngineError::InvalidValue(format!(
                    "LOD set {}: a like-set draws another set's meshes; turn \
                     detail unloading on for that one",
                    id.0
                )));
            }
        }
        if set.detail_unload == on {
            return Ok(());
        }
        let parked: Vec<EntityId> = set
            .levels
            .iter()
            .map(|(e, _)| *e)
            .filter(|e| self.level_copies.is_parked(*e))
            .collect();
        if let Some(set) = self.lods.get_mut(&id) {
            set.detail_unload = on;
        }
        if on {
            // Off at once when far already: a town handed over in the
            // distance never uploads its close-ups.
            let eyes = self.lod_eyes();
            let mut all = usize::MAX;
            self.residency_pass_on(id, &eyes, &mut all);
        } else {
            for e in parked {
                self.bring_back(e, None);
            }
            self.after_residency_change(&[id]);
        }
        Ok(())
    }

    /// Whether set `id` unloads its detail (see
    /// [`Self::set_lod_detail_unload`]).
    pub fn lod_detail_unload(&self, id: LodId) -> bool {
        self.lods.get(&id).is_some_and(|s| s.detail_unload)
    }

    /// Level meshes off the graphics card now, and their vertices.
    pub fn lod_parked(&self) -> (usize, usize) {
        self.level_copies.parked()
    }

    /// Whether entity `id` is a level a set may park (its mesh then goes in
    /// pages of its own, so parking frees whole pages).
    pub(crate) fn lod_level_may_park(&self, id: EntityId) -> bool {
        let Some((lod, k)) = self.lod_members.get(&id) else {
            return false;
        };
        self.lods
            .get(lod)
            .is_some_and(|s| s.detail_unload && k + 1 < s.levels.len())
    }

    /// The entities whose mesh was parked or brought back since the last
    /// call (the renderer uploads them afresh).
    pub(crate) fn take_remeshed(&mut self) -> Vec<(EntityId, Option<PackedMesh>)> {
        std::mem::take(&mut self.remeshed)
    }

    fn lod_eyes(&self) -> Vec<Vec3> {
        let mut eyes = vec![self.camera.eye()];
        eyes.extend(self.far_views().into_iter().map(|(p, _)| p));
        eyes
    }

    /// Every few ticks: park the levels far from every eye, bring back
    /// those that are near again (nearest first, a budget a pass).
    pub(super) fn tick_lod_residency(&mut self) {
        if self.residency_wait > 0 {
            self.residency_wait -= 1;
            return;
        }
        self.residency_wait = PASS_EVERY;
        if self.level_copies.storing() {
            self.level_copies.store_some();
        }
        let ids: Vec<LodId> = self
            .lods
            .iter()
            .filter(|(_, s)| s.detail_unload)
            .map(|(id, _)| *id)
            .collect();
        if ids.is_empty() {
            return;
        }
        // Packing that nobody waits for any more (parked meshes despawned).
        let copies = &self.level_copies;
        self.packing.retain(|e| copies.is_parked(*e));
        let eyes = self.lod_eyes();
        // Nearest sets first, so the budget goes where it is needed soonest.
        let mut order: Vec<(f32, LodId)> = ids
            .into_iter()
            .map(|id| (self.lod_set_distance(id, &eyes), id))
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1 .0.cmp(&b.1 .0)));
        let mut budget = self.return_budget();
        for (_, id) in order {
            self.residency_pass_on(id, &eyes, &mut budget);
        }
    }

    fn return_budget(&self) -> usize {
        match self.memory_pressure() {
            crate::memory_budget::Pressure::Critical | crate::memory_budget::Pressure::Over => {
                BRING_BACK_VERTICES / 4
            }
            _ => BRING_BACK_VERTICES,
        }
    }

    /// Distance from the nearest eye to the nearest instance of set `id`.
    fn lod_set_distance(&self, id: LodId, eyes: &[Vec3]) -> f32 {
        self.lods
            .get(&id)
            .and_then(|s| s.bounds)
            .map_or(f32::INFINITY, |(c, r)| {
                eyes.iter()
                    .map(|e| (c.distance(*e) - r).max(0.0))
                    .fold(f32::INFINITY, f32::min)
            })
    }

    /// Parks or brings back set `id`'s levels for these eyes; true when one
    /// changed. Bringing back spends `budget` (vertices), at least one mesh.
    fn residency_pass_on(&mut self, id: LodId, eyes: &[Vec3], budget: &mut usize) -> bool {
        let Some(set) = self.lods.get(&id) else {
            return false;
        };
        if !set.detail_unload || set.levels.len() < 2 {
            return false;
        }
        let d = self.lod_set_distance(id, eyes);
        let bias = self.lod_bias;
        let last = set.levels.len() - 1;
        let mut park = Vec::new();
        let mut back = Vec::new();
        for (e, end) in set.levels.iter().take(last) {
            let end = end * bias;
            if !end.is_finite() {
                continue;
            }
            let parked = self.level_copies.is_parked(*e);
            use crate::memory_budget::Pressure;
            let (vertices, indices) = self.level_size(*e);
            let bytes = vertices as u64 * 48 + indices as u64 * 4;
            let (park_at, back_at) = match self.memory_budget.forecast(bytes) {
                Pressure::Normal => (PARK_AT, BRING_BACK_AT),
                Pressure::Guarded => (1.55, 1.3),
                Pressure::Tight => (1.45, 1.2),
                Pressure::Critical => (1.4, 1.15),
                Pressure::Over => (1.3, 1.1),
            };
            if !parked && d > end * park_at {
                park.push(*e);
            } else if parked && d < end * back_at {
                back.push((*e, bytes));
            }
        }
        let mut changed = false;
        for e in park {
            changed |= self.park(e);
        }
        for (e, bytes) in back {
            if *budget == 0 {
                break;
            }
            // Packed on a background thread first; it comes back once that
            // is done (a later pass, unless this is a verify run).
            let Some(copy) = self.level_copies.get(e).cloned() else {
                continue;
            };
            if !self.packing.ready(e, move || copy.packed()) {
                continue;
            }
            let n = self.level_size(e).0;
            if n > *budget && *budget < self.return_budget() {
                *budget = 0;
                break;
            }
            self.memory_budget.charge(bytes);
            *budget = budget.saturating_sub(n);
            let packed = self.packing.take(&e);
            self.bring_back(e, packed);
            changed = true;
        }
        if changed {
            self.after_residency_change(&[id]);
        }
        changed
    }

    /// Both camera-driven and explicit residency changes update the assignment mask.
    fn mark_parked(&mut self, e: EntityId, parked: bool) {
        let &(id, k) = self
            .lod_members
            .get(&e)
            .expect("a resident level belongs to a set");
        let set = self.lods.get_mut(&id).expect("live LOD set");
        let bit = 1 << k.min(63);
        if parked {
            set.parked |= bit;
        } else {
            set.parked &= !bit;
        }
    }

    /// Takes level entity `e`'s mesh off the card (into the world's store).
    fn park(&mut self, e: EntityId) -> bool {
        // One that will let go of its mesh anyway never takes it up again.
        if self.will_release(e) {
            self.store_level(e);
        }
        let Some(ent) = self.entities.get_mut(&e) else {
            return false;
        };
        if let Some(released) = &mut ent.released {
            // (Without a copy it cannot come back.)
            if self.level_copies.get(e).is_none() {
                return false;
            }
            released.vertex_count = 0;
            released.index_count = 0;
        } else {
            // A like-entity has no mesh of its own.
            if ent.instance_of.is_some() || ent.mesh.positions.is_empty() {
                return false;
            }
            let mesh = std::mem::take(&mut ent.mesh);
            self.level_copies.insert(e, mesh, false);
        }
        ent.instances.clear();
        ent.bump_xform();
        self.level_copies.park(e);
        self.mark_parked(e, true);
        self.remeshed.push((e, None));
        true
    }

    /// Puts level entity `e`'s parked mesh back (uploaded with the next
    /// sync, from `packed` when it was packed already).
    fn bring_back(&mut self, e: EntityId, packed: Option<PackedMesh>) {
        if !self.level_copies.is_parked(e) {
            return;
        }
        self.packing.retain(|k| *k != e);
        if let Some(ent) = self.entities.get_mut(&e) {
            let mut packed = packed;
            if let Some(released) = &mut ent.released {
                // Its small copy stays: it may park again.
                let copy = self.level_copies.get(e).expect("a parked level's copy");
                released.vertex_count = copy.vertex_count();
                released.index_count = copy.index_count();
                packed = Some(packed.unwrap_or_else(|| copy.packed()));
                self.level_copies.unpark(e);
            } else if let Some(mesh) = self.level_copies.take_whole(e) {
                ent.mesh = mesh;
            }
            ent.bump_xform();
            self.mark_parked(e, false);
            self.remeshed.push((e, packed));
        }
    }

    /// The sets' levels must be assigned again and the renderer must sync.
    fn after_residency_change(&mut self, ids: &[LodId]) {
        for id in ids {
            if let Some(set) = self.lods.get_mut(id) {
                set.assigned_for = None;
                set.assigned_zone = None;
            }
        }
        // The CPU mesh used for ground tests stays available while parked.
        // GPU batches consume the exact replacements from take_remeshed.
        if self.batched_instances() {
            self.scene_epoch += 1;
        } else {
            self.bump_render_epoch();
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;

    fn house(world: &mut World, at: f32) -> LodId {
        let near = Shape::box_at((0.0, 5.0, 0.0), (10.0, 10.0, 10.0), rgb(200, 190, 170))
            .unwrap()
            .prepare();
        let far = Shape::box_at((0.0, 5.0, 0.0), (10.0, 10.0, 10.0), rgb(200, 190, 170))
            .unwrap()
            .prepare();
        let id = world
            .spawn_lod_prepared(vec![(near, 100.0), (far, 3000.0)])
            .unwrap();
        world
            .set_lod_places(id, &[Place::new(at, 0.0, 0.0)])
            .unwrap();
        world.set_lod_detail_unload(id, true).unwrap();
        id
    }

    #[test]
    fn released_meshes_spare_the_levels_that_come_back() {
        let mut world = World::new();
        world.set_cpu_meshes(CpuMeshes::Release);
        world.look_at_up(Vec3::Y, Vec3::X, Vec3::Y);
        let town = house(&mut world, 8.);
        let [near, far] = world.lod_levels(town).unwrap()[..] else {
            panic!("two levels")
        };
        world.release_uploaded(|_| true);
        let whole = world.level_size(near);
        assert!(!world.entity(near).unwrap().has_cpu_mesh());
        let start = std::time::Instant::now();
        while world.level_copies.storing() {
            assert!(start.elapsed().as_secs() < 20, "never stored");
            world.level_copies.store_some();
        }
        // Out of sight it leaves the card, and comes back from its copy.
        world
            .set_lod_places(town, &[Place::new(900., 0., 0.)])
            .unwrap();
        world.take_remeshed();
        assert!(world.park(near));
        assert_eq!(world.entity(near).unwrap().vertex_count(), 0);
        assert_eq!((world.lod_parked().0, world.level_size(near)), (1, whole));
        assert!(world.take_remeshed()[0].1.is_none());
        world.bring_back(near, None);
        assert_eq!(world.entity(near).unwrap().vertex_count(), whole.0);
        assert!(world.take_remeshed()[0].1.is_some(), "ready for the card");
        assert!(
            !world.entity(far).unwrap().has_cpu_mesh(),
            "the last level never parks"
        );
    }

    #[test]
    fn a_single_copy_pins_its_parked_prototype_just_like_a_whole_set() {
        let mut world = World::new();
        world.look_at_up(Vec3::Y, Vec3::X, Vec3::Y);
        let town = house(&mut world, 900.);
        let near = world.lod_levels(town).unwrap()[0];
        assert_eq!(world.lod_parked().0, 1);
        let copy = world.spawn_instanced_like(near).unwrap();
        assert_eq!(world.lod_parked().0, 0);
        world.set_lod_detail_unload(town, true).unwrap();
        assert!(!world.lod_detail_unload(town));
        world
            .set_lod_places(town, &[Place::new(8., 0., 0.)])
            .unwrap();
        world.tick_lods();
        assert_eq!(world.entity(near).unwrap().instances.len(), 1);
        world.despawn(copy);
        world.despawn_lod(town);
    }

    #[test]
    fn streaming_reports_only_affected_owners_and_levels() {
        let mut world = World::new();
        world.look_at_up(Vec3::Y, Vec3::X, Vec3::Y);
        let epoch = world.render_epoch();
        let town = house(&mut world, 900.);
        let levels = world.lod_levels(town).unwrap();
        assert_eq!(world.take_members().0, levels);
        assert_eq!(world.take_remeshed()[0].0, levels[0]);
        world.set_lod_detail_unload(town, false).unwrap();
        assert_eq!(world.take_remeshed()[0].0, levels[0]);
        let tile = world
            .spawn_lod_like(town, &[Place::new(7., 0., 0.)])
            .unwrap();
        let copies = world.lod_levels(tile).unwrap();
        assert_eq!(world.take_members().0, copies);
        world.despawn_lod(tile);
        let departures = world.take_members().1;
        assert_eq!(departures.len(), levels.len());
        for (i, d) in departures.iter().enumerate() {
            assert_eq!(d.id, copies[i]);
            assert_eq!(d.prototype, Some(levels[i]));
        }
        world.despawn_lod(town);
        assert_eq!(world.take_members().1.len(), levels.len());
        assert_eq!(world.render_epoch(), epoch);
    }

    #[test]
    fn pressure_parks_detail_earlier_but_keeps_the_near_house() {
        let mut world = World::new();
        world.look_at_up(Vec3::Y, Vec3::X, Vec3::Y);
        world.set_gpu_census(crate::census::GpuCensus {
            vram_used_mib: 7000,
            vram_budget_mib: 7188,
            ..Default::default()
        });
        house(&mut world, 100.);
        house(&mut world, 180.);
        assert_eq!(world.lod_parked().0, 1);
    }

    /// Guards the town memory fix: a far town's close-up meshes must leave
    /// the card and come back before the camera reaches them.
    #[test]
    fn detail_leaves_far_away_and_comes_back_near() {
        let mut world = World::new();
        world.look_at_up(Vec3::new(0.0, 2.0, 0.0), Vec3::new(1.0, 2.0, 0.0), Vec3::Y);
        let near_house = house(&mut world, 50.0);
        let far_house = house(&mut world, 1000.0);
        world.tick_lods();
        assert_eq!(
            world.lod_parked().0,
            1,
            "only the far house's close-up parks"
        );
        let far_levels = world.lod_levels(far_house).unwrap();
        assert!(world
            .entity(far_levels[0])
            .unwrap()
            .mesh()
            .positions
            .is_empty());
        // Its instance draws with the far level meanwhile.
        assert_eq!(world.entity(far_levels[1]).unwrap().instances.len(), 1);
        let near_levels = world.lod_levels(near_house).unwrap();
        assert_eq!(world.entity(near_levels[0]).unwrap().instances.len(), 1);

        // Walk to 130 m of the far house: within BRING_BACK_AT times its 100 m.
        world.look_at_up(
            Vec3::new(870.0, 2.0, 0.0),
            Vec3::new(1000.0, 2.0, 0.0),
            Vec3::Y,
        );
        // (Packed on a background thread first: give it a moment.)
        let start = std::time::Instant::now();
        while world
            .entity(far_levels[0])
            .unwrap()
            .mesh()
            .positions
            .is_empty()
        {
            assert!(
                start.elapsed().as_secs() < 10,
                "the close-up never came back"
            );
            world.tick_lods();
            std::thread::yield_now();
        }
        for _ in 0..8 {
            world.tick_lods();
        }
        assert!(!world
            .entity(far_levels[0])
            .unwrap()
            .mesh()
            .positions
            .is_empty());
        assert!(world
            .take_remeshed()
            .iter()
            .any(|(e, packed)| *e == far_levels[0] && packed.is_some()));
        // The house we left is 800 m away now: its close-up parks.
        assert_eq!(world.lod_parked().0, 1);
        assert!(world
            .entity(near_levels[0])
            .unwrap()
            .mesh()
            .positions
            .is_empty());
        // Feet still stand on a parked mesh.
        assert!(world
            .level_copies
            .get(near_levels[0])
            .is_some_and(|c| c.ground().is_some()));
    }
}
