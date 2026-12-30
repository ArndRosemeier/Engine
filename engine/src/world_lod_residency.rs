//! LOD meshes that leave the graphics card while nobody is near.
//!
//! A town's buildings carry a close-up level of tens of thousands of
//! vertices each, drawn only within a hundred metres or so, and a far level
//! of a few hundred. Kept on the card at every distance, the close-up
//! levels of one big town fill gigabytes of video memory while the player
//! walks the land around it, and so do castles and dungeons kilometres away
//! that nothing draws. A set with [`World::set_lod_detail_unload`] gives a
//! level's mesh back to the card once the camera is well beyond where that
//! level is drawn ([`PARK_AT`]) and brings it back, a few meshes a frame,
//! once the camera comes near ([`BRING_BACK_AT`]), well before it is needed.
//! In a world that lets go of its meshes after the upload
//! ([`super::CpuMeshes::Release`]) that is every set big enough to be worth
//! it, unless the game says otherwise. Its mesh stays in
//! the world's memory (as every mesh does), so feet still stand on it and
//! nothing has to be built again; it is packed for the card on a background
//! thread before it comes back, so the main thread only copies it. Until a
//! level is back its instances draw with the next coarser level (after a
//! teleport, say). The last level, which nothing could stand in for, is
//! back in the frame that needs it (`World::fill_holes`). The copies themselves are in `world_level_copies.rs`.

use super::{EntityId, World};
use crate::error::{EngineError, EngineResult};
use crate::lod::{LodId, LodSet, Residency};
use crate::memory_budget::Pressure;
use crate::render::gpu_mesh::PackedMesh;
use glam::Vec3;

/// A level leaves the card once every instance is this many times the
/// level's distance away (but no more than [`PARK_BEYOND_M`] past it).
/// (Every metre of it counts: in a big town the close-ups between 1.65
/// and 2.5 times were half of the graphics memory, for nothing that is
/// drawn.)
pub const PARK_AT: f32 = 1.65;
/// A parked level comes back once some instance is within this many times
/// the level's distance. For a town's houses, drawn to 140 m, that leaves
/// 55 m: four seconds at a gallop.
pub const BRING_BACK_AT: f32 = 1.4;
/// The way to a level is as long for one drawn to 1 km as for one drawn to
/// 200 m, so it is never parked later or brought back earlier than these
/// many metres before it is drawn (seven seconds at a gallop).
pub const PARK_BEYOND_M: f32 = 160.0;
pub const BRING_BACK_BEFORE_M: f32 = 100.0;
/// Vertices that are worth the way off the card and back: the world lets
/// sets with fewer alone, and so a set's last level with fewer.
const WORTH_LEAVING: usize = 1000;
/// Passes a set has no place in the world before it leaves the card (some
/// ten seconds): a game may take a thing's places away and give them back.
const EMPTY_PASSES: u32 = 150;
/// An eye that moved this far since the last pass was put elsewhere.
const JUMP_M: f32 = 20.0;
/// Ticks between residency passes.
const PASS_EVERY: u32 = 4;
/// Vertices brought back per pass: packed already, each is a copy on the
/// main thread (and a full renderer sync comes with every pass that
/// changes something).
const BRING_BACK_VERTICES: usize = 250_000;

/// What a pass over the LOD sets last decided by: the eyes, and `S`, whatever
/// else it goes by. Mutate only via [`Seen::moved`].
#[derive(Clone, Debug)]
pub(crate) struct Seen<S> {
    eyes: Vec<Vec3>,
    settings: Option<S>,
}

impl<S> Default for Seen<S> {
    fn default() -> Self {
        Self {
            eyes: Vec::new(),
            settings: None,
        }
    }
}

impl<S: PartialEq> Seen<S> {
    /// Whether an eye is somewhere else altogether than at the last pass.
    fn jumped(&self, eyes: &[Vec3]) -> bool {
        self.eyes.len() != eyes.len()
            || (self.eyes.iter().zip(eyes)).any(|(a, b)| a.distance(*b) > JUMP_M)
    }

    /// How far an eye has moved since the last call; infinitely far when
    /// anything else that decides about a level has changed.
    pub(super) fn moved(&mut self, eyes: &[Vec3], settings: S) -> f32 {
        let settings = Some(settings);
        let same = self.settings == settings && self.eyes.len() == eyes.len();
        let moved = match same {
            true => (self.eyes.iter().zip(eyes))
                .map(|(a, b)| a.distance(*b))
                .fold(0.0, f32::max),
            false => f32::INFINITY,
        };
        self.eyes = eyes.to_vec();
        self.settings = settings;
        moved
    }
}

/// Distance from the nearest eye to the nearest instance of `set`.
fn set_distance(set: &LodSet, eyes: &[Vec3]) -> f32 {
    set.bounds.map_or(f32::INFINITY, |(c, r)| {
        eyes.iter()
            .map(|e| (c.distance(*e) - r).max(0.0))
            .fold(f32::INFINITY, f32::min)
    })
}

impl World {
    /// Let the levels of LOD set `id` leave the graphics card while the
    /// camera is far from every instance, and come back as it nears (the
    /// last level too if it is big and ends somewhere). Meant for big
    /// one-off models drawn in one place, such as a town's buildings
    /// ([`crate::settlement`] turns it on for them). With
    /// [`CpuMeshes::Release`](crate::CpuMeshes) it is on for every set of a
    /// thousand vertices or more from when it gets its places, until this
    /// says no. A set whose meshes other sets draw ([`Self::spawn_lod_like`])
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
        let set = self.lods.get_mut(&id).ok_or(EngineError::UnknownEntity)?;
        set.unload_undecided = false;
        set.residency = Residency::default();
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

    /// Turns unloading on for a set that just got places, where nobody has
    /// decided it and the world lets go of meshes anyway. It leaves the card
    /// with the next pass (before its first upload, if it is far).
    pub(super) fn let_lod_leave(&mut self, id: LodId) {
        if self.cpu_meshes() != super::CpuMeshes::Release {
            return;
        }
        let Some(set) = self.lods.get(&id) else {
            return;
        };
        if !set.unload_undecided || set.liked || set.places.is_empty() {
            return;
        }
        let on = self.worth_leaving(set);
        if let Some(set) = self.lods.get_mut(&id) {
            set.unload_undecided = false;
            set.detail_unload = on;
            self.residency_wait = 0;
        }
    }

    /// Whether the set's own meshes are big enough for the way off the card.
    fn worth_leaving(&self, set: &crate::lod::LodSet) -> bool {
        let own = |(e, _): &(EntityId, f32)| {
            (self.entities.get(e)).is_some_and(|e| e.instance_of.is_none())
        };
        let sizes = set.levels.iter().map(|(e, _)| self.level_size(*e).0);
        set.levels.iter().all(own) && sizes.sum::<usize>() >= WORTH_LEAVING
    }

    /// How far entity `id` is drawn if it is a level its set may park (its
    /// mesh then goes in pages of its own, so parking frees whole pages).
    /// So may those of a set that has no places yet but will leave once it
    /// has ([`Self::let_lod_leave`]): its copies are made at the upload.
    pub(crate) fn lod_level_may_park(&self, id: EntityId) -> Option<f32> {
        let (lod, k) = self.lod_members.get(&id)?;
        let will = |s: &crate::lod::LodSet| {
            s.unload_undecided
                && !s.liked
                && self.cpu_meshes() == super::CpuMeshes::Release
                && self.worth_leaving(s)
        };
        let set = (self.lods.get(lod)).filter(|s| s.detail_unload || will(s))?;
        self.level_may_park(set, *k).then_some(set.levels[*k].1)
    }

    /// Whether level `k` of an unloading set leaves the card when far.
    fn level_may_park(&self, set: &crate::lod::LodSet, k: usize) -> bool {
        let (e, end) = set.levels[k];
        // Without a copy a released mesh cannot come back.
        let kept = self.level_copies.get(e).is_some()
            || (self.entities.get(&e)).is_some_and(|e| e.released.is_none());
        // (A level that is parked already is one that may.)
        end.is_finite()
            && kept
            && (k + 1 < set.levels.len()
                || self.level_copies.is_parked(e)
                || self.level_size(e).0 >= WORTH_LEAVING)
    }

    /// The entities whose mesh was parked or brought back since the last
    /// call (the renderer uploads them afresh).
    pub(crate) fn take_remeshed(&mut self) -> Vec<(EntityId, Option<PackedMesh>)> {
        std::mem::take(&mut self.remeshed)
    }

    pub(super) fn lod_eyes(&self) -> Vec<Vec3> {
        let mut eyes = vec![self.camera.eye()];
        eyes.extend(self.far_views().into_iter().map(|(p, _)| p));
        eyes
    }

    /// Every few ticks: park the levels far from every eye, bring back
    /// those that are near again (nearest first, a budget a pass).
    pub(super) fn tick_lod_residency(&mut self) {
        let eyes = self.lod_eyes();
        if self.residency_wait > 0 && !self.residency_seen.jumped(&eyes) {
            self.residency_wait -= 1;
            return;
        }
        self.residency_wait = PASS_EVERY;
        if self.level_copies.storing() {
            self.level_copies.store_some();
        }
        // Packing that nobody waits for any more (parked meshes despawned).
        let copies = &self.level_copies;
        self.packing.retain(|e| copies.is_parked(*e));
        self.levels_coming = false;
        // Only sets a level of which can be due: the world has thousands.
        // (A level's own forecast lies between these two.)
        let pressure = [0, 64 << 20].map(|bytes| self.memory_budget.forecast(bytes));
        let settings = (pressure, self.lod_bias);
        let as_before = self.residency_seen.settings == Some(settings);
        let moved = self.residency_seen.moved(&eyes, settings);
        let mut order: Vec<(f32, LodId)> = Vec::new();
        for (id, set) in self.lods.iter_mut().filter(|(_, s)| s.detail_unload) {
            set.residency.rest -= moved;
            // (A NaN, from an eye nowhere, is looked at too.)
            if set.residency.rest > 0.0 {
                continue;
            }
            // An eye that came or went (a doorway in range) leaves most sets
            // where they were.
            let d = set_distance(set, &eyes);
            if !(as_before && set.residency.quiet_at(d)) {
                order.push((d, *id));
            }
        }
        // Nearest sets first, so the budget goes where it is needed soonest.
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1 .0.cmp(&b.1 .0)));
        self.fill_holes(&order);
        let mut budget = self.return_budget();
        for (_, id) in order {
            self.residency_pass_on(id, &eyes, &mut budget);
        }
    }

    /// Nothing stands in for a set's last level, so one that is off the
    /// card where it is drawn (after a jump, or when the set got new places)
    /// is back in this very frame: packed on the frame's threads, whatever
    /// the budget. `near`: sets and their distance.
    fn fill_holes(&mut self, near: &[(f32, LodId)]) {
        let due: Vec<(EntityId, LodId)> = near
            .iter()
            .filter_map(|(d, id)| {
                let (e, end) = *self.lods.get(id)?.levels.last()?;
                (self.level_copies.is_parked(e) && *d < end * self.lod_bias).then_some((e, *id))
            })
            .collect();
        if due.is_empty() {
            return;
        }
        let copies: Vec<_> = due
            .iter()
            .filter_map(|(e, _)| Some((*e, self.level_copies.get(*e)?.clone())))
            .collect();
        let packed = crate::parallel::frame_map_vec(copies, |(e, copy)| (e, copy.packed()));
        for (e, packed) in packed {
            self.bring_back(e, Some(packed));
        }
        let sets: Vec<LodId> = due.into_iter().map(|(_, id)| id).collect();
        self.after_residency_change(&sets);
    }

    /// Vertices brought back per pass. Behind a loading screen (a teleport)
    /// nobody sees a long frame, only a wall that is missing.
    fn return_budget(&self) -> usize {
        if self.loading_shown() {
            return usize::MAX;
        }
        match self.memory_pressure() {
            crate::memory_budget::Pressure::Critical | crate::memory_budget::Pressure::Over => {
                BRING_BACK_VERTICES / 4
            }
            _ => BRING_BACK_VERTICES,
        }
    }

    /// Parks or brings back set `id`'s levels for these eyes; true when one
    /// changed. Bringing back spends `budget` (vertices), at least one mesh.
    fn residency_pass_on(&mut self, id: LodId, eyes: &[Vec3], budget: &mut usize) -> bool {
        let Some(set) = self.lods.get(&id) else {
            return false;
        };
        if !set.detail_unload {
            return false;
        }
        if set.bounds.is_none() && set.empty_passes < EMPTY_PASSES {
            if let Some(set) = self.lods.get_mut(&id) {
                set.empty_passes += 1;
            }
            return false;
        }
        let d = set_distance(set, eyes);
        let bias = self.lod_bias;
        let mut park = Vec::new();
        let mut back = Vec::new();
        let (mut beyond, mut within) = (f32::NEG_INFINITY, f32::INFINITY);
        for (k, (e, end)) in set.levels.iter().enumerate() {
            if !self.level_may_park(set, k) {
                continue;
            }
            let end = end * bias;
            let parked = self.level_copies.is_parked(*e);
            let (vertices, indices) = self.level_size(*e);
            let bytes = vertices as u64 * 48 + indices as u64 * 4;
            let (park_at, back_at) = match self.memory_budget.forecast(bytes) {
                Pressure::Normal => (PARK_AT, BRING_BACK_AT),
                Pressure::Guarded => (1.55, 1.3),
                Pressure::Tight => (1.45, 1.2),
                Pressure::Critical => (1.4, 1.15),
                Pressure::Over => (1.3, 1.1),
            };
            let past = |times: f32, most: f32| end + (end * (times - 1.0)).min(most);
            if parked {
                let at = past(back_at, BRING_BACK_BEFORE_M);
                beyond = beyond.max(at);
                if d < at {
                    back.push((*e, bytes));
                }
            } else {
                let at = past(park_at, PARK_BEYOND_M);
                within = within.min(at);
                if d > at {
                    park.push(*e);
                }
            }
        }
        if let Some(set) = self.lods.get_mut(&id) {
            // What is due now stays due until it is done.
            set.residency = Residency::default();
            if park.is_empty() && back.is_empty() {
                set.residency = Residency {
                    beyond,
                    within,
                    rest: 0.0,
                };
                set.residency.quiet_at(d);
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
                self.levels_coming = true;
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
                set.forget_levels();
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
    use super::{BRING_BACK_BEFORE_M, EMPTY_PASSES, PASS_EVERY, WORTH_LEAVING};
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
        let start = crate::platform::time::Instant::now();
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
            "a small last level never parks"
        );
    }

    /// Guards the graphics memory of a world full of places: what nothing
    /// draws is not on the card, without the game asking for it.
    #[test]
    fn a_world_that_releases_meshes_lets_every_big_far_set_leave() {
        let mut world = World::new();
        world.look_at_up(Vec3::Y, Vec3::X, Vec3::Y);
        let mut rock = Mesh::new();
        for k in 0..8 {
            let ball = Shape::ball(Vec3::X * k as f32, 2.0, rgb(120, 110, 100));
            rock.append_translated(&ball.unwrap(), Vec3::ZERO).unwrap();
        }
        let rock = rock.prepare(); // once for all four
        let hut = Shape::box_at((0.0, 5.0, 0.0), (9.0, 9.0, 9.0), rgb(120, 110, 100));
        let hut = hut.unwrap().prepare();
        let set = |world: &mut World, big: bool, at: f32| {
            let mesh = if big { &rock } else { &hut }.clone();
            let id = world.spawn_lod_prepared(vec![(mesh, 500.0)]).unwrap();
            world
                .set_lod_places(id, &[Place::new(at, 0.0, 0.0)])
                .unwrap();
            id
        };
        // A world that keeps its meshes leaves them where the game put them.
        let kept = set(&mut world, true, 3000.0);
        world.tick_lods();
        assert!(!world.lod_detail_unload(kept) && world.lod_parked().0 == 0);

        world.set_cpu_meshes(CpuMeshes::Release);
        let keep = set(&mut world, true, 3000.0);
        assert!(world.level_size(world.lod_levels(keep).unwrap()[0]).0 >= WORTH_LEAVING);
        let hut = set(&mut world, false, 3000.0);
        let here = set(&mut world, true, 550.0);
        let pinned = set(&mut world, true, 3000.0);
        world.set_lod_detail_unload(pinned, false).unwrap();
        world.tick_lods();
        let level = |world: &World, id| world.lod_levels(id).unwrap()[0];
        let parked = |world: &World, id| world.level_copies.is_parked(level(world, id));
        assert!(parked(&world, keep), "big, far, its only level: gone");
        assert!(!parked(&world, hut) && !parked(&world, here) && !parked(&world, pinned));
        assert!(world.lod_level_may_park(level(&world, keep)).is_some());
        assert!(world.lod_level_may_park(level(&world, hut)).is_none());

        // Back before it is seen, and not from farther than it takes.
        let walk_to = |world: &mut World, x: f32| {
            world.look_at_up(Vec3::new(x, 1.0, 0.0), Vec3::new(3000.0, 1.0, 0.0), Vec3::Y);
            for _ in 0..8 {
                world.tick_lods();
            }
        };
        walk_to(&mut world, 3000.0 - 500.0 - BRING_BACK_BEFORE_M - 30.0);
        assert!(parked(&world, keep));
        let start = crate::platform::time::Instant::now();
        while parked(&world, keep) {
            assert!(start.elapsed().as_secs() < 10, "it never came back");
            walk_to(&mut world, 3000.0 - 500.0 - BRING_BACK_BEFORE_M + 20.0);
            crate::platform::thread::yield_now();
        }
    }

    /// Guards against things that are missing after a jump: nothing stands
    /// in for a set's last level, so it is there in the frame it is drawn.
    #[test]
    fn a_last_level_is_back_in_the_very_frame_that_needs_it() {
        let mut world = World::new();
        world.set_cpu_meshes(CpuMeshes::Release);
        world.look_at_up(Vec3::Y, Vec3::X, Vec3::Y);
        let mut rock = Mesh::new();
        for k in 0..3 {
            let ball = Shape::ball(Vec3::X * k as f32, 2.0, rgb(120, 110, 100));
            rock.append_translated(&ball.unwrap(), Vec3::ZERO).unwrap();
        }
        let far = [Place::new(3000.0, 0.0, 0.0)];
        // Uploaded and let go of before it has a place anywhere.
        let id = world
            .spawn_lod_prepared(vec![(rock.prepare(), 500.0)])
            .unwrap();
        let e = world.lod_levels(id).unwrap()[0];
        assert!(world.level_size(e).0 >= WORTH_LEAVING);
        world.release_uploaded(|_| true);
        world.set_lod_places(id, &far).unwrap();
        world.tick_lods();
        assert!(world.level_copies.is_parked(e), "it can leave even so");
        // The camera is put beside it.
        let look = |world: &mut World, x: f32| {
            world.look_at_up(
                Vec3::new(x, 1.0, 0.0),
                Vec3::new(x + 9.0, 1.0, 0.0),
                Vec3::Y,
            );
            world.tick_lods();
        };
        look(&mut world, 2900.0);
        assert!(!world.level_copies.is_parked(e), "a hole after a jump");
        look(&mut world, 0.0);
        assert!(world.level_copies.is_parked(e));
        // Or it is put beside the camera.
        let here = [Place::new(5.0, 0.0, 0.0)];
        world.set_lod_places(id, &here).unwrap();
        world.tick_lods();
        assert!(!world.level_copies.is_parked(e), "a hole after a move");
        // Places taken away for a moment send it nowhere; for good, they do.
        world.set_lod_places(id, &[]).unwrap();
        let passes = |world: &mut World, n: u32| {
            for _ in 0..n * (PASS_EVERY + 1) {
                world.tick_lods();
            }
        };
        passes(&mut world, EMPTY_PASSES / 2);
        assert!(!world.level_copies.is_parked(e));
        passes(&mut world, EMPTY_PASSES);
        assert!(world.level_copies.is_parked(e));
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
        let start = crate::platform::time::Instant::now();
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
            crate::platform::thread::yield_now();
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
