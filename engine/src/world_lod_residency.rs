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
//! teleport, say).

use super::{EntityId, World};
use crate::error::{EngineError, EngineResult};
use crate::lod::{LodId, LodSet};
use crate::render::gpu_mesh::PackedMesh;
use glam::Vec3;
use std::sync::Arc;

/// A level leaves the card once every instance is this many times the
/// level's distance away.
pub const PARK_AT: f32 = 2.5;
/// A parked level comes back once some instance is within this many times
/// the level's distance.
pub const BRING_BACK_AT: f32 = 2.0;
/// Ticks between residency passes.
const PASS_EVERY: u32 = 4;
/// Vertices brought back per pass: packed already, each is a copy on the
/// main thread (and a full renderer sync comes with every pass that
/// changes something).
const BRING_BACK_VERTICES: usize = 250_000;

/// Only sets crossing a threshold need to enter the nearest-first queue.
struct ResidencyChange {
    id: LodId,
    distance: f32,
    park: Vec<(usize, EntityId)>,
    back: Vec<(usize, EntityId)>,
}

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
    /// world.set_lod_detail_unload(id, true)?; // close-up off the card past 350 m
    /// # Ok(()) }
    /// ```
    pub fn set_lod_detail_unload(&mut self, id: LodId, on: bool) -> EngineResult<()> {
        let set = self.lods.get_mut(&id).ok_or(EngineError::UnknownEntity)?;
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
        set.detail_unload = on;
        if on {
            // Off at once when far already: a town handed over in the
            // distance never uploads its close-ups.
            let eyes = self.lod_eyes();
            if let Some(change) = self.residency_change(id, &self.lods[&id], &eyes) {
                let mut all = usize::MAX;
                self.apply_residency_change(change, &mut all);
            }
        } else {
            // Stop lending instances to coarser levels as well as putting
            // the detailed meshes back on the card.
            set.parked = 0;
            let parked: Vec<EntityId> = set
                .levels
                .iter()
                .map(|(e, _)| *e)
                .filter(|e| self.parked_meshes.contains_key(e))
                .collect();
            for e in parked {
                self.bring_back(e, None);
            }
            self.after_residency_change(id);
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
        (
            self.parked_meshes.len(),
            self.parked_meshes.values().map(|m| m.vertex_count()).sum(),
        )
    }

    /// The mesh entity `id` was built with, also while it is parked (what
    /// feet stand on and the ground's bounds read).
    pub(crate) fn resident_or_parked_mesh(&self, id: EntityId) -> Option<&crate::mesh::BuiltMesh> {
        self.parked_meshes
            .get(&id)
            .map(|m| &**m)
            .or_else(|| self.entities.get(&id).map(|e| &e.mesh))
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

    /// Assignment and residency use the same eye and open portal views.
    pub(super) fn lod_eyes(&self) -> Vec<Vec3> {
        let mut eyes = vec![self.camera.eye()];
        eyes.extend(self.far_views().into_iter().map(|(p, _)| p));
        eyes
    }

    /// Every few ticks: park the levels far from every eye, bring back
    /// those that are near again (nearest first, a budget a pass).
    pub(super) fn tick_lod_residency(&mut self, eyes: &[Vec3]) {
        if self.residency_wait > 0 {
            self.residency_wait -= 1;
            return;
        }
        self.residency_wait = PASS_EVERY;
        // Packing that nobody waits for any more (parked meshes despawned).
        let parked = &self.parked_meshes;
        self.packing.retain(|e| parked.contains_key(e));
        // Scan each set once. On a steady pass there is no queue to allocate
        // or sort. Sets own their levels, so planning one cannot affect another.
        let mut order: Vec<_> = self
            .lods
            .iter()
            .filter_map(|(&id, set)| self.residency_change(id, set, eyes))
            .collect();
        order.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance).then(a.id.cmp(&b.id)));
        let mut budget = BRING_BACK_VERTICES;
        for change in order {
            self.apply_residency_change(change, &mut budget);
        }
    }

    fn residency_change(&self, id: LodId, set: &LodSet, eyes: &[Vec3]) -> Option<ResidencyChange> {
        if !set.detail_unload || set.levels.len() < 2 {
            return None;
        }
        let d = set.bounds.map_or(f32::INFINITY, |(c, r)| {
            eyes.iter()
                .map(|e| (c.distance(*e) - r).max(0.0))
                .fold(f32::INFINITY, f32::min)
        });
        let bias = self.lod_bias;
        let last = set.levels.len() - 1;
        let mut park = Vec::new();
        let mut back = Vec::new();
        for (k, (e, end)) in set.levels.iter().enumerate().take(last) {
            let end = end * bias;
            if !end.is_finite() {
                continue;
            }
            let parked = self.parked_meshes.contains_key(e);
            if !parked && d > end * PARK_AT {
                park.push((k, *e));
            } else if parked && d < end * BRING_BACK_AT {
                back.push((k, *e));
            }
        }
        if park.is_empty() && back.is_empty() {
            return None;
        }
        Some(ResidencyChange {
            id,
            distance: d,
            park,
            back,
        })
    }

    fn apply_residency_change(&mut self, change: ResidencyChange, budget: &mut usize) {
        let id = change.id;
        let mut changed = false;
        for (k, e) in change.park {
            if self.park(e) {
                if let Some(set) = self.lods.get_mut(&id) {
                    set.parked |= 1 << k.min(63);
                }
                changed = true;
            }
        }
        for (k, e) in change.back {
            if *budget == 0 {
                break;
            }
            // Packed on a background thread first; it comes back once that
            // is done (a later pass, unless this is a verify run).
            let Some(mesh) = self.parked_meshes.get(&e).cloned() else {
                continue;
            };
            if !self.packing.ready(e, move || PackedMesh::new(&mesh)) {
                continue;
            }
            let n = self.parked_meshes.get(&e).map_or(0, |m| m.vertex_count());
            if n > *budget && *budget < BRING_BACK_VERTICES {
                *budget = 0;
                break;
            }
            *budget = budget.saturating_sub(n);
            let packed = self.packing.take(&e);
            self.bring_back(e, packed);
            if let Some(set) = self.lods.get_mut(&id) {
                set.parked &= !(1 << k.min(63));
            }
            changed = true;
        }
        if changed {
            self.after_residency_change(id);
        }
    }

    /// Takes level entity `e`'s mesh off the card (into the world's store).
    fn park(&mut self, e: EntityId) -> bool {
        let Some(ent) = self.entities.get_mut(&e) else {
            return false;
        };
        // A released CPU copy cannot come back; a like-entity has no mesh
        // of its own.
        if ent.released.is_some() || ent.instance_of.is_some() || ent.mesh.positions.is_empty() {
            return false;
        }
        let mesh = std::mem::take(&mut ent.mesh);
        ent.instances.clear();
        ent.bump_xform();
        self.parked_meshes.insert(e, Arc::new(mesh));
        self.remeshed.push((e, None));
        true
    }

    /// Puts level entity `e`'s parked mesh back (uploaded with the next
    /// sync, from `packed` when it was packed already).
    fn bring_back(&mut self, e: EntityId, packed: Option<PackedMesh>) {
        let Some(mesh) = self.parked_meshes.remove(&e) else {
            return;
        };
        // The normal budgeted path already removed this key with take().
        if packed.is_none() {
            self.packing.retain(|k| *k != e);
        }
        if let Some(ent) = self.entities.get_mut(&e) {
            // The packing job let go of its handle when it finished.
            ent.mesh = Arc::try_unwrap(mesh).unwrap_or_else(|shared| (*shared).clone());
            ent.bump_xform();
            self.remeshed.push((e, packed));
        }
    }

    /// Reassign the levels and sync the renderer. The original mesh is
    /// still available to feet in either store, at exactly the same places.
    fn after_residency_change(&mut self, id: LodId) {
        if let Some(set) = self.lods.get_mut(&id) {
            set.assigned_for = None;
            set.assigned_zone = None;
        }
        self.bump_render_epoch_only();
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
    fn residency_uses_the_nearest_eye_and_keeps_threshold_ties() {
        let mut world = World::new();
        world.look_at_up(Vec3::ZERO, Vec3::X, Vec3::Y);
        world.set_lod_bias(1.0).unwrap();
        let id = house(&mut world, 0.0);
        let at = |distance| Vec3::new(distance, 0.0, 0.0);
        let park_at = 100.0 * super::PARK_AT;
        let back_at = 100.0 * super::BRING_BACK_AT;
        let far = at(park_at + 1.0);
        world.look_at_up(far, Vec3::ZERO, Vec3::Y);
        world.set_far_views(&[at(park_at)]).unwrap();
        world.tick_lods();
        assert_eq!(world.lod_parked().0, 0);
        world.set_far_views(&[]).unwrap();
        for _ in 0..=super::PASS_EVERY {
            world.tick_lods();
        }
        assert_eq!(world.lod_parked().0, 1);
        let request = |eye| world.residency_change(id, &world.lods[&id], &[far, eye]);
        assert!(request(at(back_at)).is_none());
        let near = request(at(back_at - 1.0)).unwrap();
        assert_eq!(near.back, vec![(0, world.lod_levels(id).unwrap()[0])]);
    }

    #[test]
    fn disabling_unload_draws_restored_detail_when_near() {
        let mut world = World::new();
        world.look_at_up(Vec3::ZERO, Vec3::X, Vec3::Y);
        let id = house(&mut world, 1000.0);
        let levels = world.lod_levels(id).unwrap();
        assert_eq!(world.lod_parked().0, 1);
        world.set_lod_detail_unload(id, false).unwrap();
        world.look_at_up(Vec3::new(990.0, 0.0, 0.0), Vec3::ZERO, Vec3::Y);
        world.tick_lods();
        assert_eq!(world.lod_parked().0, 0);
        assert_eq!(world.entity(levels[0]).unwrap().instances.len(), 1);
        assert!(world.entity(levels[1]).unwrap().instances.is_empty());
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

        // Walk to 150 m of the far house: within 2x its 100 m, it comes back.
        world.look_at_up(
            Vec3::new(850.0, 2.0, 0.0),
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
            .resident_or_parked_mesh(near_levels[0])
            .is_some_and(|m| !m.positions.is_empty()));
    }
}
