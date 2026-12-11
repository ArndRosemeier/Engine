//! Standing on what is drawn: [`World::ground_below`] and the meshes foot
//! IK reads (see [`crate::ground_probe`]).

use super::{EntityId, SurfaceMaterialRef, World};
use crate::ground_probe::{GroundMesh, GroundPatch, Placed};
use crate::mesh::BuiltMesh;
use glam::{Mat4, Vec3};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Cell edge of the persistent ground spatial grid (metres).
const GROUND_CELL_M: f32 = 16.0;
/// Entities spanning more cells than this live in `wide`.
const GROUND_MAX_CELLS: i64 = 64;

#[derive(Debug, Clone, Copy)]
struct GridEntry {
    /// Occupied cell range `(min_cell, max_cell)`, or `None` when in `wide`.
    cells: Option<(glam::IVec2, glam::IVec2)>,
    /// The XZ bounds it was registered with.
    area: (glam::Vec2, glam::Vec2),
}

/// How many ground changes are remembered by place (older ones count as
/// changes everywhere).
const CHANGES_KEPT: usize = 4096;

/// Ground meshes made so far, by the entity owning the mesh, which entities
/// feet ignore, and a persistent 2D spatial hash grid of ground candidates.
#[derive(Debug)]
pub(crate) struct GroundState {
    /// `None`: the mesh has no upward faces.
    meshes: HashMap<EntityId, Option<Arc<GroundMesh>>>,
    /// Bounding sphere of each mesh in its own space.
    spheres: HashMap<EntityId, (Vec3, f32)>,
    /// Entities that are not ground (grass blades, glass, effects).
    ignored: HashSet<EntityId>,
    /// Persistent 2D spatial grid of ground-candidate entities.
    cells: HashMap<(i32, i32), Vec<EntityId>>,
    /// Ground-candidate entities covering more than `GROUND_MAX_CELLS` cells.
    wide: Vec<EntityId>,
    /// Registration record for each indexed entity.
    entries: HashMap<EntityId, GridEntry>,
    /// Entities added or moved since the grid was last updated.
    dirty: Vec<EntityId>,
    /// Full grid rebuild needed (initial state or after `bump_render_epoch`).
    needs_rebuild: bool,
    /// Monotonic revision bumped whenever walkable ground geometry or transforms change.
    world_rev: u64,
    /// Where the places of a big LOD set or instanced entity stand, by grid
    /// square, so a foot asks only the places near it (a town's set holds
    /// thousands). Made on first use, dropped when the entity changes.
    place_grids: HashMap<EntityId, Arc<PlaceGrid>>,
    /// Where the ground changed, by revision (`None`: everywhere), so a
    /// foot's cached patch is kept while things move elsewhere in town.
    changes: std::collections::VecDeque<(u64, Option<(glam::Vec2, glam::Vec2)>)>,
    /// Changes at or before this revision are no longer listed.
    changes_from: u64,
}

/// A LOD set's or instanced entity's places by grid square (see
/// `GroundState::place_grids`).
#[derive(Debug)]
pub(crate) struct PlaceGrid {
    cells: HashMap<(i32, i32), Vec<u32>>,
    /// The largest reach of any place's sphere.
    reach: f32,
}

/// Sets with fewer places are scanned whole.
const PLACE_GRID_MIN: usize = 64;
const PLACE_GRID_M: f32 = 16.0;

fn place_cell(x: f32, z: f32) -> (i32, i32) {
    (
        (x / PLACE_GRID_M).floor() as i32,
        (z / PLACE_GRID_M).floor() as i32,
    )
}

impl PlaceGrid {
    fn build(places: &[crate::place::MeshInstance], sphere: (Vec3, f32)) -> Self {
        let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        let mut reach = 0.0f32;
        for (k, inst) in places.iter().enumerate() {
            let m = &inst.transform;
            let c = m.transform_point3(sphere.0);
            reach = reach.max(sphere.1 * max_scale(m));
            cells
                .entry(place_cell(c.x, c.z))
                .or_default()
                .push(k as u32);
        }
        Self { cells, reach }
    }

    /// The places whose centre lies within `r + reach` of `(x, z)`'s square
    /// range, each once, in ascending order.
    fn near(&self, x: f32, z: f32, r: f32, out: &mut Vec<u32>) {
        let span = r + self.reach;
        let (a, b) = (
            place_cell(x - span, z - span),
            place_cell(x + span, z + span),
        );
        for cx in a.0..=b.0 {
            for cz in a.1..=b.1 {
                if let Some(list) = self.cells.get(&(cx, cz)) {
                    out.extend_from_slice(list);
                }
            }
        }
    }
}

impl Default for GroundState {
    fn default() -> Self {
        Self {
            meshes: HashMap::new(),
            spheres: HashMap::new(),
            ignored: HashSet::new(),
            cells: HashMap::new(),
            wide: Vec::new(),
            entries: HashMap::new(),
            dirty: Vec::new(),
            needs_rebuild: true,
            world_rev: 1,
            place_grids: HashMap::new(),
            changes: std::collections::VecDeque::new(),
            changes_from: 1,
        }
    }
}

pub(crate) fn sphere(mesh: &BuiltMesh) -> (Vec3, f32) {
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for p in &mesh.positions {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    if lo.x > hi.x {
        return (Vec3::ZERO, -1.0);
    }
    ((lo + hi) * 0.5, (hi - lo).length() * 0.5)
}

fn max_scale(m: &Mat4) -> f32 {
    m.x_axis
        .truncate()
        .length()
        .max(m.y_axis.truncate().length())
        .max(m.z_axis.truncate().length())
}

#[inline]
fn ground_cell(x: f32, z: f32) -> glam::IVec2 {
    glam::IVec2::new(
        (x / GROUND_CELL_M).floor() as i32,
        (z / GROUND_CELL_M).floor() as i32,
    )
}

impl GroundState {
    /// Bytes held in ground meshes.
    pub(crate) fn bytes(&self) -> usize {
        self.meshes.values().flatten().map(|m| m.bytes()).sum()
    }

    pub(crate) fn is_ignored(&self, id: EntityId) -> bool {
        self.ignored.contains(&id)
    }

    fn bump_rev(&mut self) {
        self.world_rev = self.world_rev.wrapping_add(1).max(1);
    }

    /// A new revision whose change lies in `area` (`None`: everywhere).
    fn changed(&mut self, area: Option<(glam::Vec2, glam::Vec2)>) {
        self.bump_rev();
        self.changes.push_back((self.world_rev, area));
        while self.changes.len() > CHANGES_KEPT {
            if let Some((rev, _)) = self.changes.pop_front() {
                self.changes_from = rev;
            }
        }
    }

    /// Whether the ground in the disc around `at` may have changed since
    /// revision `since` (call after the grid is up to date).
    fn changed_near(&self, since: u64, at: Vec3, reach: f32) -> bool {
        if since == self.world_rev {
            return false;
        }
        if since < self.changes_from || since > self.world_rev {
            return true;
        }
        let (lo, hi) = (
            glam::Vec2::new(at.x - reach, at.z - reach),
            glam::Vec2::new(at.x + reach, at.z + reach),
        );
        self.changes
            .iter()
            .rev()
            .take_while(|(rev, _)| *rev > since)
            .any(|(_, area)| {
                area.is_none_or(|(a, b)| a.x <= hi.x && b.x >= lo.x && a.y <= hi.y && b.y >= lo.y)
            })
    }

    /// Request a full rebuild of the spatial index on next query.
    pub(crate) fn mark_rebuild(&mut self) {
        self.needs_rebuild = true;
        self.place_grids.clear();
        self.dirty.clear();
        self.changed(None);
    }

    /// Mark one entity as added/moved/changed for incremental grid update.
    /// The revision moves on only if the entity is or was ground, when the
    /// grid takes it in.
    pub(crate) fn mark_dirty(&mut self, id: EntityId) {
        self.place_grids.remove(&id);
        if !self.needs_rebuild {
            self.dirty.push(id);
        }
    }

    /// Remove `id` from the spatial index if present; the area it had.
    fn unregister(&mut self, id: EntityId) -> Option<(glam::Vec2, glam::Vec2)> {
        let entry = self.entries.remove(&id)?;
        let area = entry.area;
        match entry.cells {
            Some((lo, hi)) => {
                for x in lo.x..=hi.x {
                    for z in lo.y..=hi.y {
                        if let Some(list) = self.cells.get_mut(&(x, z)) {
                            list.retain(|e| *e != id);
                            if list.is_empty() {
                                self.cells.remove(&(x, z));
                            }
                        }
                    }
                }
            }
            None => self.wide.retain(|e| *e != id),
        }
        Some(area)
    }

    /// Insert `id` into the spatial index for XZ bounds `(lo, hi)`.
    fn register(&mut self, id: EntityId, lo: glam::Vec2, hi: glam::Vec2) {
        let a = ground_cell(lo.x, lo.y);
        let b = ground_cell(hi.x, hi.y);
        let count = (b.x as i64 - a.x as i64 + 1) * (b.y as i64 - a.y as i64 + 1);
        if count > 0 && count <= GROUND_MAX_CELLS {
            for x in a.x..=b.x {
                for z in a.y..=b.y {
                    self.cells.entry((x, z)).or_default().push(id);
                }
            }
            self.entries.insert(
                id,
                GridEntry {
                    cells: Some((a, b)),
                    area: (lo, hi),
                },
            );
        } else {
            self.wide.push(id);
            self.entries.insert(
                id,
                GridEntry {
                    cells: None,
                    area: (lo, hi),
                },
            );
        }
    }

    /// What feet stand on for an entity whose mesh is about to go.
    pub(crate) fn remember(
        &mut self,
        id: EntityId,
        sphere: (Vec3, f32),
        mesh: Option<Arc<GroundMesh>>,
    ) {
        self.spheres.insert(id, sphere);
        self.meshes.insert(id, mesh);
    }
}

impl World {
    /// Whether feet may stand on entity `id` (default yes). Turn it off
    /// for things drawn over the ground that are not ground: grass blades,
    /// decals, glass, effects.
    pub fn set_walkable(&mut self, id: EntityId, walkable: bool) {
        let changed = if walkable {
            self.ground.ignored.remove(&id)
        } else {
            self.ground.ignored.insert(id)
        };
        if changed {
            self.ground.mark_dirty(id);
        }
    }

    pub(crate) fn forget_ground(&mut self, id: EntityId) {
        self.ground.meshes.remove(&id);
        self.ground.spheres.remove(&id);
        self.ground.ignored.remove(&id);
        self.ground.place_grids.remove(&id);
        if self.ground.needs_rebuild {
            return;
        }
        if let Some(area) = self.ground.unregister(id) {
            self.ground.changed(Some(area));
        }
    }

    /// Height of what is under `p`: the highest drawn surface (any mesh's
    /// upward faces, the terrain, physics bodies) no higher than `p.y` and
    /// no lower than `p.y - depth`.
    pub fn ground_below(&mut self, p: impl Into<Vec3>, depth: f32) -> Option<f32> {
        let p = p.into();
        if !p.is_finite() || depth.is_nan() || depth <= 0.0 {
            return None;
        }
        let patch = self.ground_patches(&[(p, 0.5)]).pop().unwrap_or_default();
        self.ground_below_in(&patch, p, depth, None)
    }

    /// [`Self::ground_below`] with the meshes gathered already. Physics
    /// bodies count too, except `ignore`'s own (a character's capsule
    /// around its feet is not ground).
    pub(crate) fn ground_below_in(
        &self,
        patch: &GroundPatch,
        p: Vec3,
        depth: f32,
        ignore: Option<EntityId>,
    ) -> Option<f32> {
        let drawn = patch.height_below(p, depth);
        let other = self
            .cast_ray_ignoring(p, Vec3::NEG_Y, depth, ignore)
            .map(|h| h.point.y)
            .filter(|y| *y <= p.y + 1e-4);
        match (drawn, other) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        }
    }

    /// Returns `Some(owner)` if `id` is a live, walkable, non-empty ground candidate.
    fn ground_candidate_owner(&self, id: EntityId) -> Option<EntityId> {
        let set = match self.lod_members.get(&id) {
            Some((_, level)) if *level > 0 => return None,
            Some((lod, _)) => self.lods.get(lod),
            None => None,
        };
        if self.ground.ignored.contains(&id) {
            return None;
        }
        let e = self.entities.get(&id)?;
        if matches!(e.material, Some(SurfaceMaterialRef::Water(_))) {
            return None;
        }
        let has_places = match set {
            Some(s) => !s.places.is_empty(),
            None if e.instanced => !e.instances.is_empty(),
            None => true,
        };
        if !has_places {
            return None;
        }
        Some(e.instance_of.unwrap_or(id))
    }

    /// World-space XZ bounds `(lo, hi)` of a candidate entity whose owner's sphere is known.
    fn ground_entity_xz_bounds(
        &self,
        id: EntityId,
        sphere: (Vec3, f32),
    ) -> Option<(glam::Vec2, glam::Vec2)> {
        if sphere.1 < 0.0 {
            return None;
        }
        let set = match self.lod_members.get(&id) {
            Some((_, level)) if *level > 0 => return None,
            Some((lod, _)) => self.lods.get(lod),
            None => None,
        };
        if let Some(s) = set {
            if let Some((c, r)) = s.bounds {
                let rad = r + (sphere.0.length() + sphere.1) * s.max_scale;
                let c2 = glam::Vec2::new(c.x, c.z);
                return Some((c2 - glam::Vec2::splat(rad), c2 + glam::Vec2::splat(rad)));
            }
            return None;
        }
        let e = self.entities.get(&id)?;
        if e.instanced {
            let (mut lo, mut hi) = (
                glam::Vec2::splat(f32::INFINITY),
                glam::Vec2::splat(f32::NEG_INFINITY),
            );
            for inst in &e.instances {
                let m = &inst.transform;
                let c = m.transform_point3(sphere.0);
                let r = sphere.1 * max_scale(m);
                lo = lo.min(glam::Vec2::new(c.x - r, c.z - r));
                hi = hi.max(glam::Vec2::new(c.x + r, c.z + r));
            }
            if lo.x <= hi.x {
                return Some((lo, hi));
            }
            return None;
        }
        let c = e.transform.transform_point3(sphere.0);
        let r = sphere.1 * max_scale(&e.transform);
        Some((
            glam::Vec2::new(c.x - r, c.z - r),
            glam::Vec2::new(c.x + r, c.z + r),
        ))
    }

    /// Keep the persistent 2D spatial grid of ground-candidate entities up to date.
    fn ensure_ground_grid(&mut self) {
        if self.ground.needs_rebuild {
            self.ground.cells.clear();
            self.ground.wide.clear();
            self.ground.entries.clear();
            self.ground.dirty.clear();
            self.ground.needs_rebuild = false;

            let candidates: Vec<(EntityId, EntityId)> = self
                .order
                .iter()
                .filter_map(|&id| self.ground_candidate_owner(id).map(|owner| (id, owner)))
                .collect();
            self.measure_ground_owners(&candidates);
            for (id, owner) in candidates {
                let Some(&sp) = self.ground.spheres.get(&owner) else {
                    continue;
                };
                if let Some((lo, hi)) = self.ground_entity_xz_bounds(id, sp) {
                    self.ground.register(id, lo, hi);
                }
            }
            return;
        }
        if self.ground.dirty.is_empty() {
            return;
        }
        let mut dirty = std::mem::take(&mut self.ground.dirty);
        dirty.sort_unstable();
        dirty.dedup();
        let candidates: Vec<(EntityId, EntityId)> = dirty
            .iter()
            .filter_map(|&id| self.ground_candidate_owner(id).map(|owner| (id, owner)))
            .collect();
        self.measure_ground_owners(&candidates);
        for id in dirty {
            if let Some(area) = self.ground.unregister(id) {
                self.ground.changed(Some(area));
            }
            let Some(owner) = self.ground_candidate_owner(id) else {
                continue;
            };
            let Some(&sp) = self.ground.spheres.get(&owner) else {
                continue;
            };
            if let Some((lo, hi)) = self.ground_entity_xz_bounds(id, sp) {
                self.ground.register(id, lo, hi);
                self.ground.changed(Some((lo, hi)));
            }
        }
    }

    /// For each `(since, at, reach)`, whether the ground in that disc may
    /// have changed since revision `since`; and the revision now.
    pub(crate) fn ground_changed_near(&mut self, asks: &[(u64, Vec3, f32)]) -> (Vec<bool>, u64) {
        self.ensure_ground_grid();
        let out = asks
            .iter()
            .map(|&(since, at, reach)| self.ground.changed_near(since, at, reach))
            .collect();
        (out, self.ground.world_rev)
    }

    /// Index the places of every big LOD set or instanced entity among
    /// `candidates` that has no index yet (see `GroundState::place_grids`).
    fn ensure_place_grids(&mut self, candidates: &[EntityId]) {
        let missing: Vec<EntityId> = candidates
            .iter()
            .copied()
            .filter(|id| !self.ground.place_grids.contains_key(id))
            .filter(|id| {
                self.ground_places(*id)
                    .is_some_and(|(p, _)| p.len() >= PLACE_GRID_MIN)
            })
            .collect();
        if missing.is_empty() {
            return;
        }
        let world = &*self;
        let built: Vec<(EntityId, PlaceGrid)> = crate::parallel::frame_map(&missing, |id| {
            world
                .ground_places(*id)
                .map(|(places, sphere)| (*id, PlaceGrid::build(places, sphere)))
        })
        .into_iter()
        .flatten()
        .collect();
        for (id, grid) in built {
            self.ground.place_grids.insert(id, Arc::new(grid));
        }
    }

    /// The places of a LOD set's first level or an instanced entity, with
    /// its owner's sphere.
    fn ground_places(&self, id: EntityId) -> Option<(&[crate::place::MeshInstance], (Vec3, f32))> {
        let e = self.entities.get(&id)?;
        let owner = e.instance_of.unwrap_or(id);
        let sphere = *self.ground.spheres.get(&owner)?;
        if sphere.1 < 0.0 {
            return None;
        }
        match self.lod_members.get(&id) {
            Some((lod, 0)) => self.lods.get(lod).map(|s| (&s.places[..], sphere)),
            Some(_) => None,
            None if e.instanced => Some((&e.instances[..], sphere)),
            None => None,
        }
    }

    fn measure_ground_owners(&mut self, candidates: &[(EntityId, EntityId)]) {
        let mut to_measure: Vec<EntityId> = candidates
            .iter()
            .map(|&(_, owner)| owner)
            .filter(|o| !self.ground.spheres.contains_key(o))
            .collect();
        if to_measure.is_empty() {
            return;
        }
        to_measure.sort_unstable();
        to_measure.dedup();
        let measured: Vec<(EntityId, (Vec3, f32))> = if to_measure.len() >= 8 {
            let (entities, parked) = (&self.entities, &self.parked_meshes);
            crate::parallel::frame_map(&to_measure, |o| {
                // A parked level's mesh is in the store (see world_lod_residency).
                parked
                    .get(o)
                    .map(|m| &**m)
                    .or_else(|| entities.get(o).map(|e| &e.mesh))
                    .map(|m| (*o, sphere(m)))
            })
            .into_iter()
            .flatten()
            .collect()
        } else {
            to_measure
                .iter()
                .filter_map(|o| self.resident_or_parked_mesh(*o).map(|m| (*o, sphere(m))))
                .collect()
        };
        self.ground.spheres.extend(measured);
    }

    /// For each disc (centre, radius) the ground meshes reaching into it,
    /// queried through the persistent 2D spatial grid.
    pub(crate) fn ground_patches(&mut self, discs: &[(Vec3, f32)]) -> Vec<GroundPatch> {
        let mut out = vec![GroundPatch::default(); discs.len()];
        if discs.is_empty() {
            return out;
        }
        let mut t = std::time::Instant::now();
        self.ensure_ground_grid();
        // Gather only entities whose grid cells overlap at least one disc (plus `wide`).
        let mut candidates: Vec<EntityId> = self.ground.wide.clone();
        for &(at, reach) in discs {
            let a = ground_cell(at.x - reach, at.z - reach);
            let b = ground_cell(at.x + reach, at.z + reach);
            for x in a.x..=b.x {
                for z in a.y..=b.y {
                    if let Some(list) = self.ground.cells.get(&(x, z)) {
                        candidates.extend_from_slice(list);
                    }
                }
            }
        }
        candidates.sort_unstable();
        candidates.dedup();
        if candidates.is_empty() {
            self.step_spans.mark("ground.scan", &mut t);
            return out;
        }

        // The discs by grid square, so each placement asks only the squares
        // it covers (a town holds tens of thousands of props).
        const SQUARE: f32 = 16.0;
        let key = |x: f32, z: f32| ((x / SQUARE).floor() as i32, (z / SQUARE).floor() as i32);
        let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        let mut widest = 0.0f32;
        for (k, (at, reach)) in discs.iter().enumerate() {
            grid.entry(key(at.x, at.z)).or_default().push(k);
            widest = widest.max(*reach);
        }
        let (lo, hi) = discs.iter().fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(lo, hi), (at, reach)| {
                (
                    lo.min(*at - Vec3::splat(*reach)),
                    hi.max(*at + Vec3::splat(*reach)),
                )
            },
        );
        let near = |c: Vec3, r: f32, hits: &mut Vec<usize>| {
            hits.clear();
            if c.x + r < lo.x
                || c.x - r > hi.x
                || c.z + r < lo.z
                || c.z - r > hi.z
                || c.y - r > hi.y + 2.0
            {
                return;
            }
            let test = |k: usize| {
                let (at, reach) = discs[k];
                let d = Vec3::new(c.x - at.x, 0.0, c.z - at.z).length();
                d <= r + reach && c.y - r <= at.y + 2.0
            };
            if r > 4.0 * SQUARE {
                hits.extend((0..discs.len()).filter(|&k| test(k)));
                return;
            }
            let span = r + widest;
            let (a, b) = (key(c.x - span, c.z - span), key(c.x + span, c.z + span));
            for x in a.0..=b.0 {
                for z in a.1..=b.1 {
                    if let Some(ks) = grid.get(&(x, z)) {
                        hits.extend(ks.iter().copied().filter(|&k| test(k)));
                    }
                }
            }
        };
        self.ensure_place_grids(&candidates);
        let scanned: Vec<Scanned> = if candidates.len() >= 16 {
            let world = &*self;
            crate::parallel::frame_map(&candidates, |id| world.ground_scan(*id, discs, &near))
        } else {
            candidates
                .iter()
                .map(|id| self.ground_scan(*id, discs, &near))
                .collect()
        };
        let mut wanted: Vec<(usize, EntityId, Mat4)> = Vec::new();
        for found in scanned {
            if let Scanned::Found(list) = found {
                wanted.extend(list);
            }
        }
        self.step_spans.mark("ground.scan", &mut t);
        // Ground meshes not made yet: all at once on the frame's threads
        // (the first steps into a town reach several big meshes).
        let mut to_build: Vec<EntityId> = wanted
            .iter()
            .map(|(_, owner, _)| *owner)
            .filter(|o| !self.ground.meshes.contains_key(o))
            .collect();
        if !to_build.is_empty() {
            to_build.sort_unstable();
            to_build.dedup();
            let built: Vec<(EntityId, Option<Arc<GroundMesh>>)> = {
                let (entities, parked) = (&self.entities, &self.parked_meshes);
                crate::parallel::frame_map(&to_build, |o| {
                    let g = parked
                        .get(o)
                        .map(|m| &**m)
                        .or_else(|| entities.get(o).map(|e| &e.mesh))
                        .and_then(GroundMesh::build)
                        .map(Arc::new);
                    (*o, g)
                })
            };
            self.ground.meshes.extend(built);
        }
        for (k, owner, m) in wanted {
            let Some(Some(mesh)) = self.ground.meshes.get(&owner).cloned() else {
                continue;
            };
            out[k].placed.push(Placed {
                mesh,
                to_local: m.inverse(),
                to_world: m,
            });
        }
        self.step_spans.mark("ground.build", &mut t);
        out
    }
}

/// What one entity offers the ground under some discs.
enum Scanned {
    Nothing,
    /// (disc, owner, placement) for every placement reaching a disc.
    Found(Vec<(usize, EntityId, Mat4)>),
}

impl World {
    /// The placements of entity `id` that reach a disc (`near` lists the
    /// discs a sphere reaches). Reads only, so many run at once.
    fn ground_scan(
        &self,
        id: EntityId,
        discs: &[(Vec3, f32)],
        near: &(impl Fn(Vec3, f32, &mut Vec<usize>) + Sync),
    ) -> Scanned {
        let set = match self.lod_members.get(&id) {
            Some((_, level)) if *level > 0 => return Scanned::Nothing,
            Some((lod, _)) => self.lods.get(lod),
            None => None,
        };
        if self.ground.ignored.contains(&id) {
            return Scanned::Nothing;
        }
        let Some(e) = self.entities.get(&id) else {
            return Scanned::Nothing;
        };
        if matches!(e.material, Some(SurfaceMaterialRef::Water(_))) {
            return Scanned::Nothing;
        }
        let owner = e.instance_of.unwrap_or(id);
        let Some(&sphere) = self.ground.spheres.get(&owner) else {
            return Scanned::Nothing;
        };
        if sphere.1 < 0.0 {
            return Scanned::Nothing;
        }
        let mut hits = Vec::new();
        if let Some((centre, radius)) = set.and_then(|s| {
            s.bounds
                .map(|(c, r)| (c, r, s.max_scale))
                .map(|(c, r, k)| (c, r + (sphere.0.length() + sphere.1) * k))
        }) {
            near(centre, radius, &mut hits);
            if hits.is_empty() {
                return Scanned::Nothing;
            }
        }
        // The discs the whole set reaches (all of them for an instanced
        // entity, which has no bounds of its own).
        let reached: Vec<usize> = if set.is_some() {
            hits.clone()
        } else {
            (0..discs.len()).collect()
        };
        let mut found = Vec::new();
        let mut test_mat = |m: &Mat4| {
            near(
                m.transform_point3(sphere.0),
                sphere.1 * max_scale(m),
                &mut hits,
            );
            found.extend(hits.iter().map(|&k| (k, owner, *m)));
        };
        let places = match set {
            Some(set) => Some(&set.places),
            None if e.instanced => Some(&e.instances),
            None => None,
        };
        match (places, self.ground.place_grids.get(&id)) {
            (Some(places), Some(grid)) => {
                // Only the places standing near a disc the set reaches.
                let mut ks: Vec<u32> = Vec::new();
                for &k in &reached {
                    let (at, reach) = discs[k];
                    grid.near(at.x, at.z, reach, &mut ks);
                }
                ks.sort_unstable();
                ks.dedup();
                for k in ks {
                    if let Some(inst) = places.get(k as usize) {
                        test_mat(&inst.transform);
                    }
                }
            }
            (Some(places), None) => {
                for inst in places {
                    test_mat(&inst.transform);
                }
            }
            (None, _) => test_mat(&e.transform),
        }
        if found.is_empty() {
            Scanned::Nothing
        } else {
            Scanned::Found(found)
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::lod::LodLevel;
    use crate::prelude::*;

    fn slab(top: f32) -> Mesh {
        Mesh::box_at(
            Vec3::new(0.0, top * 0.5, 0.0),
            Vec3::new(2.0, top, 2.0),
            rgb(90, 90, 90),
        )
        .unwrap()
    }

    /// Feet only look at the LOD sets near them, yet a set spread over a
    /// whole land still offers every place it has, near or far.
    #[test]
    fn feet_skip_far_lod_sets_and_still_stand_on_wide_ones() {
        let mut world = World::default();
        world
            .set_physics_settings(PhysicsSettings {
                ground: PhysicsGround::None,
                ..Default::default()
            })
            .unwrap();
        let wide = world
            .spawn_lod_at(
                vec![LodLevel::new(slab(0.3), 50.0)],
                &[Place::new(0.0, 0.0, 0.0), Place::new(500.0, 0.0, 0.0)],
            )
            .unwrap();
        let far = world
            .spawn_lod_at(
                vec![LodLevel::new(slab(0.5), 50.0)],
                &[Place::new(-300.0, 0.0, 40.0).with_scale(2.0)],
            )
            .unwrap();
        let far_mesh = world.lods[&far].levels[0].0;
        assert_eq!(world.ground_below(Vec3::new(0.5, 1.0, 0.5), 2.0), Some(0.3));
        assert_eq!(
            world.ground_below(Vec3::new(500.5, 1.0, 0.5), 2.0),
            Some(0.3)
        );
        assert!(
            !world.ground.meshes.contains_key(&far_mesh),
            "the far set's ground was made though no foot came near it"
        );
        // Scaled 2x: its top at 1 m, its edge 2 m out.
        let y = world.ground_below(Vec3::new(-301.8, 2.0, 40.0), 2.0);
        assert!(y.is_some_and(|y| (y - 1.0).abs() < 1e-4), "{y:?}");
        let members: Vec<_> = world.lods[&wide].levels.iter().map(|l| l.0).collect();
        world.despawn_lod(wide);
        assert!(members.iter().all(|e| !world.lod_members.contains_key(e)));
        assert_eq!(world.ground_below(Vec3::new(0.5, 1.0, 0.5), 2.0), None);
    }

    /// A town's set of a hundred houses: a foot finds the roof it stands
    /// on through the set's grid of places, at the first house and the last.
    #[test]
    fn feet_find_their_place_in_a_big_set() {
        let mut world = World::default();
        world
            .set_physics_settings(PhysicsSettings {
                ground: PhysicsGround::None,
                ..Default::default()
            })
            .unwrap();
        let places: Vec<Place> = (0..100)
            .map(|k| {
                Place::new(
                    (k % 10) as f32 * 20.0,
                    (k / 10) as f32 * 0.1,
                    (k / 10) as f32 * 20.0,
                )
            })
            .collect();
        let set = world
            .spawn_lod_at(vec![LodLevel::new(slab(0.3), 50.0)], &places)
            .unwrap();
        assert_eq!(world.ground_below(Vec3::new(0.5, 1.0, 0.5), 2.0), Some(0.3));
        let top = world
            .ground_below(Vec3::new(180.5, 2.0, 180.5), 2.0)
            .unwrap();
        assert!((top - 1.2).abs() < 1e-4, "{top}");
        assert_eq!(world.ground_below(Vec3::new(10.0, 1.0, 10.0), 2.0), None);
        let e0 = world.lods[&set].levels[0].0;
        assert!(world.ground.place_grids.contains_key(&e0));
        // The set moves: the grid is made again and the feet follow.
        let moved: Vec<Place> = places
            .iter()
            .map(|p| Place::new(p.position.x + 5.0, p.position.y, p.position.z))
            .collect();
        world.set_lod_places(set, &moved).unwrap();
        assert_eq!(world.ground_below(Vec3::new(0.5, 1.0, 0.5), 2.0), None);
        assert_eq!(world.ground_below(Vec3::new(5.5, 1.0, 0.5), 2.0), Some(0.3));
    }

    /// LOD switches change what draws on the card. Feet still use the
    /// close-up mesh and every placement, even during a residency change.
    #[test]
    fn feet_keep_their_ground_across_lod_changes() {
        for submit in [InstanceSubmit::GpuIndirect, InstanceSubmit::CpuIndexed] {
            let mut world = World::new();
            world.set_instance_submit(submit);
            world.look_at_up(Vec3::new(0.0, 2.0, 5.0), Vec3::ZERO, Vec3::Y);
            let places: Vec<_> = (0..super::PLACE_GRID_MIN)
                .map(|k| Place::new(k as f32 * 4.0, 0.0, 0.0))
                .collect();
            let set = world
                .spawn_lod_at(
                    vec![
                        LodLevel::new(slab(0.5), 50.0),
                        LodLevel::new(slab(0.1), 3000.0),
                    ],
                    &places,
                )
                .unwrap();
            world.tick_lods();
            let level = world.lod_levels(set).unwrap()[0];
            let foot = Vec3::new(0.5, 1.0, 0.5);
            assert_eq!(world.ground_below(foot, 1.0), Some(0.5));
            let grid = world.ground.place_grids[&level].clone();
            let (_, rev) = world.ground_changed_near(&[]);
            let ask = [(rev, foot, 1.0)];
            world.look_at_up(Vec3::new(0.0, 2.0, 1000.0), Vec3::ZERO, Vec3::Y);
            world.tick_lods();
            assert_eq!(world.ground_changed_near(&ask), (vec![false], rev));

            let epoch = world.render_epoch();
            world.set_lod_detail_unload(set, true).unwrap();
            assert_eq!(world.lod_parked().0, 1);
            assert!(world.render_epoch() > epoch);
            assert_eq!(world.ground_changed_near(&ask), (vec![false], rev));
            assert_eq!(world.ground_below(foot, 1.0), Some(0.5));
            assert!(std::sync::Arc::ptr_eq(
                &grid,
                &world.ground.place_grids[&level]
            ));

            // A real move queued before restoring the mesh must survive
            // the renderer resync, without invalidating a distant patch.
            world
                .set_lod_places(set, &[Place::new(0.0, 0.25, 0.0)])
                .unwrap();
            world.set_lod_detail_unload(set, false).unwrap();
            assert_eq!(world.lod_parked().0, 0);
            let distant = (rev, Vec3::new(-1000.0, 0.0, 0.0), 1.0);
            assert_eq!(
                world.ground_changed_near(&[ask[0], distant]).0,
                vec![true, false]
            );
            assert_eq!(world.ground_below(foot, 1.0), Some(0.75));
        }
    }

    /// A foot's cached ground stays good while things move elsewhere, and
    /// not when the ground under it moves.
    #[test]
    fn ground_changes_count_only_where_they_happen() {
        let mut world = World::default();
        let here = world.spawn(slab(0.3));
        let there = world.spawn(slab(0.3));
        world.set_place(there, Place::new(200.0, 0.0, 0.0)).unwrap();
        let (_, rev) = world.ground_changed_near(&[]);
        let ask = [(rev, Vec3::ZERO, 5.5)];
        assert_eq!(world.ground_changed_near(&ask).0, vec![false]);
        world.set_place(there, Place::new(210.0, 0.0, 0.0)).unwrap();
        assert_eq!(world.ground_changed_near(&ask).0, vec![false], "a far move");
        let ghost = world.spawn(slab(0.3));
        world.set_walkable(ghost, false);
        let (_, rev) = world.ground_changed_near(&[]);
        let ask = [(rev, Vec3::ZERO, 5.5)];
        world.set_place(ghost, Place::new(1.0, 0.0, 0.0)).unwrap();
        assert_eq!(world.ground_changed_near(&ask).0, vec![false], "not ground");
        world.set_place(here, Place::new(1.0, 0.0, 0.0)).unwrap();
        assert_eq!(
            world.ground_changed_near(&ask).0,
            vec![true],
            "the ground here"
        );
        world.despawn(there);
        let (_, rev) = world.ground_changed_near(&[]);
        world.despawn(here);
        assert_eq!(
            world.ground_changed_near(&[(rev, Vec3::ZERO, 5.5)]).0,
            vec![true],
            "gone"
        );
    }
}
