//! The GPU scene, culling and draw sources: rows, occlusion, instance culls, textures.
//!
//! Part of `impl Renderer`, split from `render/mod.rs` by topic.

use super::*;
use crate::mesh::{MapBytes, WarmMaps};

/// Materials made in one go from maps unpacked side by side.
const WARM_MATERIALS: usize = 8;

pub(super) fn casts_from_mesh(world: &World, id: EntityId, entity: &Entity, gpu: &GpuMesh) -> bool {
    !world.is_portal_surface(id)
        && !entity.instanced()
        && entity.casts_shadow()
        && material_casts_shadow(entity.material())
        && gpu.instance_count > 0
        && gpu.opaque_index_count > 0
}

/// `ENGINE_SCENE_CHECK=1`: after each sync, compare the GPU scene and the
/// GPU shadow scene with what a rebuild from scratch would hold, and stop
/// with the first difference (the rows patched for moved entities must
/// never drift from the truth). Slow; for tests and verify runs.
pub(super) fn scene_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::flag("ENGINE_SCENE_CHECK", false))
}

// A shared model can span many tiles. Keep the CPU check of the sun's views
// bounded. A lamp asks every tile, but only of a model that has one near any
// lamp (see `select_shadow_culls`).
const SHADOW_SLOT_LIMIT: usize = 128;

/// Decide once whether a shadow view needs both compaction and a draw,
/// a direct draw, or neither. An intersecting union may only cover the
/// empty space between tiles. Keep the GPU's ranges intact if any tile
/// can contribute, including a live slot without a known bound.
fn shadow_batch_submit(
    frustum: &Frustum,
    bounds: Bounds,
    slots: &[BatchSlot],
    has_holes: impl FnOnce() -> bool,
) -> Option<MeshSubmit> {
    match frustum.classify(bounds) {
        Visibility::Outside => None,
        Visibility::Inside if !has_holes() => Some(MeshSubmit::Direct),
        Visibility::Inside => Some(MeshSubmit::Compacted),
        Visibility::Intersecting => {
            let possible = match slots {
                [only] if !frustum.is_lamp() => only.active_count != 0,
                many if many.len() > SHADOW_SLOT_LIMIT && !frustum.is_lamp() => true,
                _ => slots.iter().any(|slot| slot.may_cast_into(frustum)),
            };
            possible.then_some(MeshSubmit::Compacted)
        }
    }
}

/// Keep the serial path for small lists. For a large list, workers read
/// the same immutable view and mark visibility. Compact in source order so
/// material groups, ties in depth sorting and portal draws remain stable.
fn collect_visible(
    source: &[EntityId],
    out: &mut Vec<EntityId>,
    visible: impl Fn(EntityId) -> bool + Sync,
) {
    out.clear();
    if !parallel_draw_list(source.len()) {
        out.extend(source.iter().copied().filter(|&id| visible(id)));
        return;
    }
    let keep = crate::parallel::frame_map(source, |&id| visible(id));
    out.extend(
        source
            .iter()
            .zip(keep)
            .filter_map(|(&id, keep)| keep.then_some(id)),
    );
}

impl Renderer {
    /// Bring the GPU scene's rows up to date with the live space; its row
    /// count, or `None` without a GPU scene.
    pub(super) fn sync_gpu_scene(&mut self, sc: Scene<'_>, space: SpaceId) -> Option<usize> {
        self.sources_are_current();
        let mut scene = self.gpu_scene.take()?;
        let stamp = gpu_scene::SceneStamp {
            render: self.full_syncs,
            resource: self.materials_synced,
            table: self.bindless.as_ref().map_or(0, |b| b.table.version()),
            space,
        };
        let mut rebuild = scene.stamp != Some(stamp);
        scene
            .visibility
            .update(sc, |id| self.scene_touched.push(id));
        let removed = std::mem::take(&mut self.scene_removed);
        let added = std::mem::take(&mut self.scene_added);
        let mut written = 0;
        if !rebuild && (!removed.is_empty() || !added.is_empty()) {
            // Plain meshes that came or went: drop and add just their rows.
            let rows: Vec<gpu_scene::SceneRow> = added
                .iter()
                .filter(|id| !scene.slots.contains_key(id))
                .filter_map(|&id| self.scene_row(sc, space, id))
                .collect();
            if scene.worn() || !self.occlusion.fits(scene.ids.len() + rows.len()) {
                rebuild = true;
            } else {
                for &id in &removed {
                    if let Some(slot) = scene.remove(id) {
                        self.occlusion.write_rows(
                            &self.queue,
                            slot,
                            &scene.rows[slot..slot + 1],
                            false,
                        );
                        written += 1;
                    }
                }
                if !self.source_opaque_direct.is_empty() && !removed.is_empty() {
                    let gone: HashSet<EntityId> = removed.iter().copied().collect();
                    self.source_opaque_direct.retain(|id| !gone.contains(id));
                }
                let start = scene.ids.len();
                for row in rows {
                    scene.add(row);
                }
                for &id in &added {
                    if !scene.slots.contains_key(&id) && !self.source_opaque_direct.contains(&id) {
                        self.source_opaque_direct.push(id);
                    }
                }
                let end = scene.ids.len();
                if end > start {
                    self.occlusion.write_row_groups_at(
                        &self.queue,
                        start,
                        &scene.row_groups_from(start),
                    );
                    self.occlusion
                        .write_rows(&self.queue, start, &scene.rows[start..end], true);
                    written += end - start;
                }
            }
        }
        if !rebuild {
            // Only moves and new instance lists since the last sync: patch
            // those rows (rebuilding every row each frame cost milliseconds
            // in a town where something moves every frame).
            let mut touched = std::mem::take(&mut self.scene_touched);
            touched.sort_unstable();
            touched.dedup();
            for &id in &touched {
                let row = self.scene_row(sc, space, id);
                let patched = match &row {
                    Some(row) => scene.patch(row),
                    // It has a row but no longer makes one: build again.
                    None if scene.slots.contains_key(&id) => Err(()),
                    None => Ok(None),
                };
                match patched {
                    Ok(Some(slot)) => {
                        self.occlusion.write_rows(
                            &self.queue,
                            slot,
                            &scene.rows[slot..slot + 1],
                            false,
                        );
                        written += 1;
                    }
                    Ok(None) => {}
                    Err(()) => {
                        rebuild = true;
                        break;
                    }
                }
            }
            scene.written = written;
        }
        if rebuild {
            self.gpu_stats
                .rebuilds
                .note(crate::rebuilds::Table::GpuScene);
            self.scene_touched.clear();
            let rows = self.scene_rows(sc, space);
            let all = self.occlusion.reserve_rows(&self.device, rows.len());
            let writes = scene.apply(rows, all);
            if scene.regrouped {
                self.occlusion
                    .write_row_groups(&self.queue, &scene.row_groups());
            }
            for w in writes {
                self.occlusion.write_rows(
                    &self.queue,
                    w.start,
                    &scene.rows[w.start..w.start + w.len],
                    w.reset_seen,
                );
            }
            scene.stamp = Some(stamp);
            self.source_opaque_direct.clear();
            self.source_opaque_direct.extend(
                self.source_opaque
                    .iter()
                    .copied()
                    .filter(|id| !scene.slots.contains_key(id)),
            );
        }
        if scene_check() {
            if let Err(e) = scene.check(&self.scene_rows(sc, space)) {
                panic!("ENGINE_SCENE_CHECK: the GPU scene differs from a rebuild: {e}");
            }
            let want_direct: Vec<EntityId> = self
                .source_opaque
                .iter()
                .copied()
                .filter(|id| !scene.slots.contains_key(id))
                .collect();
            assert_eq!(
                self.source_opaque_direct, want_direct,
                "ENGINE_SCENE_CHECK: source_opaque_direct drifted from source_opaque minus gpu_scene"
            );
        }
        let rows = scene.ids.len();
        self.gpu_scene = Some(scene);
        Some(rows)
    }

    /// Every opaque single mesh of `space` as a GPU scene row (a mesh a
    /// room hides draws no instances).
    pub(super) fn scene_rows(&self, sc: Scene<'_>, space: SpaceId) -> Vec<gpu_scene::SceneRow> {
        // Seed the retained layout near to far. Keep the same rows on
        // camera moves: sorting again would discard the visibility history.
        self.source_opaque
            .iter()
            .filter_map(|&id| self.scene_row(sc, space, id))
            .collect()
    }

    /// Entity `id`'s GPU scene row, or `None` if it has none.
    fn scene_row(
        &self,
        sc: Scene<'_>,
        space: SpaceId,
        id: EntityId,
    ) -> Option<gpu_scene::SceneRow> {
        let table = self.bindless.as_ref().map(|b| &b.table);
        let entity = *self.draw_records.get(&id)?;
        if entity.space != space {
            return None;
        }
        let gpu = self.gpu_meshes.get(&id)?;
        let aabb = gpu.world_box?;
        if gpu.instance_count == 0 {
            return None;
        }
        let table_bind = gpu
            .material
            .filter(|&m| Some(m) == self.material_slot(entity.albedo))
            .and_then(|_| table.and_then(|t| t.bind()));
        let bind = table_bind.unwrap_or_else(|| {
            entity
                .albedo
                .and_then(|tid| self.gpu_mesh_albedo.get(&tid))
                .unwrap_or(&self.pipelines.white_albedo)
        });
        let solid_depth = gpu.is_solid_depth(
            entity
                .albedo
                .is_some_and(|tid| self.non_opaque_albedo.contains(&tid)),
        );
        let instance_count = if sc.not_drawn(id) {
            0
        } else {
            u32::try_from(gpu.instance_count).expect("instance count exceeds u32")
        };
        let eye = sc.view().scene_camera().eye();
        Some(gpu_scene::SceneRow {
            id,
            // Non-negative IEEE floats retain their order as unsigned bits.
            order: eye
                .distance_squared(eye.clamp(aabb.min, aabb.max))
                .to_bits(),
            key: gpu_scene::GroupKey {
                bindless: table_bind.is_some(),
                solid_depth,
                bind: bind.clone(),
                vertex: gpu.vertex_buf.clone(),
                extras: gpu.extras_buf.clone(),
                index: gpu.index_buf.clone(),
                index_format: gpu.index_format,
                instances: gpu.instance_buf.clone(),
            },
            mesh: occlusion::CandidateMesh {
                id,
                aabb,
                opaque_index_count: u32::try_from(gpu.opaque_index_count)
                    .expect("index count exceeds u32"),
                index_count: u32::try_from(gpu.index_count).expect("index count exceeds u32"),
                instance_count,
                first_index: gpu.first_index,
                base_vertex: gpu.base_vertex,
                first_instance: gpu.first_instance,
            },
        })
    }

    /// The GPU scene's groups as depth-prepass multi-draws over `region`.
    pub(super) fn scene_prepass(
        &self,
        sc: Scene<'_>,
        main_cull: &MainCullSelection,
        region: occlusion::ArgsRegion,
    ) -> Option<MultiDraw> {
        let scene = self.gpu_scene.as_ref()?;
        let frame = main_cull.occlusion.as_ref()?;
        let solid_prepass = sc.view().debug_shading() & 8192 == 0;
        Some(MultiDraw {
            pipeline: Some(self.pipelines.depth_prepass.clone()),
            bindless_pipeline: self
                .bindless
                .as_ref()
                .map(|b| b.pipes.depth_prepass.clone()),
            solid_prepass_pipeline: solid_prepass
                .then(|| self.pipelines.depth_prepass_solid.clone()),
            groups: scene_groups(scene, frame, region, solid_prepass).collect(),
            occlusion_args: Some(frame.args.clone()),
            draw_counts: frame.draw_counts.clone(),
            ..MultiDraw::default()
        })
    }

    /// This frame's occlusion candidates: single meshes the main view draws.
    /// The meshes the occlusion test runs for, ordered by what a
    /// multi-draw shares (texture, geometry page, instance page) so each
    /// such group's packed draws sit side by side.
    pub(super) fn occlusion_candidates(&self, sc: Scene<'_>, space: SpaceId) -> Vec<EntityId> {
        let mut ids: Vec<EntityId> = self
            .draw_opaque
            .iter()
            .copied()
            .filter(|&id| {
                entity_in_space(&self.draw_records, sc, id, space)
                    && self
                        .gpu_meshes
                        .get(&id)
                        .is_some_and(|gpu| gpu.world_box.is_some() && gpu.instance_count > 0)
            })
            .collect();
        if self.multi_draw {
            ids.sort_by_cached_key(|id| {
                let gpu = &self.gpu_meshes[id];
                let albedo = self
                    .draw_records
                    .get(id)
                    .and_then(|e| e.albedo)
                    .filter(|t| self.gpu_mesh_albedo.contains_key(t));
                // With texture arrays the multi-draw groups ignore the texture.
                let texture = match self.material_slot(albedo) {
                    Some(_) => (0, 0),
                    None => (1, albedo.map_or(0, |t| t.0)),
                };
                (texture, gpu.geometry.draw_page(), gpu.instance_page())
            });
        }
        ids
    }

    pub(super) fn begin_occlusion(&mut self, ids: &[EntityId]) -> occlusion::OcclusionFrame {
        let rows: Vec<_> = ids
            .iter()
            .map(|id| {
                let gpu = self
                    .gpu_meshes
                    .get(id)
                    .expect("occlusion candidate is synced");
                occlusion::CandidateMesh {
                    id: *id,
                    aabb: gpu.world_box.expect("occlusion candidate has a box"),
                    opaque_index_count: u32::try_from(gpu.opaque_index_count)
                        .expect("index count exceeds u32"),
                    index_count: u32::try_from(gpu.index_count).expect("index count exceeds u32"),
                    instance_count: u32::try_from(gpu.instance_count)
                        .expect("instance count exceeds u32"),
                    first_index: gpu.first_index,
                    base_vertex: gpu.base_vertex,
                    first_instance: gpu.first_instance,
                }
            })
            .collect();
        let counts = self.occlusion.counts();
        self.gpu_stats.occlusion_tested = counts.tested;
        self.gpu_stats.occlusion_hidden = counts.hidden;
        self.occlusion.begin(&self.device, &self.queue, &rows)
    }

    pub(super) fn select_main_culls(&mut self, frustum: &Frustum) -> MainCullSelection {
        MainCullSelection {
            pack: self.main_pack(),
            ..self.select_culls(frustum)
        }
    }

    /// Which of the collected batches a view culls on the GPU.
    pub(super) fn select_culls(&mut self, frustum: &Frustum) -> MainCullSelection {
        let mut seen = HashSet::default();
        let mut ids = Vec::new();
        let mut compacted = HashSet::default();
        for list in [
            &self.batch_opaque,
            &self.batch_terrain,
            &self.batch_transparent,
            &self.batch_water,
        ] {
            for &prototype in list {
                if !seen.insert(prototype) {
                    continue;
                }
                let batch = self
                    .gpu_instance_batches
                    .get(&prototype)
                    .expect("batch draw list is synced");
                let gpu = &batch.gpu;
                let bounds = gpu
                    .bounds
                    .unwrap_or_else(|| panic!("instance batch {prototype} has no bounds"));
                match frustum.classify(bounds) {
                    Visibility::Outside => {
                        panic!("draw list contains outside instance batch {prototype}")
                    }
                    Visibility::Intersecting => {
                        ids.push(prototype);
                        compacted.insert(prototype);
                    }
                    Visibility::Inside if batch.has_holes() => {
                        ids.push(prototype);
                        compacted.insert(prototype);
                    }
                    Visibility::Inside => self.gpu_stats.direct_inside_batches += 1,
                }
            }
        }
        MainCullSelection {
            ids,
            compacted,
            occlusion: None,
            pack: None,
        }
    }

    /// Rows for the opaque batches' args in the order multi-draws group
    /// them (texture, vertex and index pages, compact page), so each group
    /// is one run. Only with multi-draws.
    fn main_pack(&mut self) -> Option<MainPack> {
        if !self.multi_draw || self.batch_opaque.is_empty() {
            return None;
        }
        type Key = (u64, u32, u32);
        let mut groups: HashMap<Key, Vec<EntityId>> = HashMap::default();
        let mut order: Vec<Key> = Vec::new();
        let mut seen = HashSet::default();
        for &prototype in &self.batch_opaque {
            if !seen.insert(prototype) {
                continue;
            }
            let gpu = &self
                .gpu_instance_batches
                .get(&prototype)
                .expect("batch draw list is synced")
                .gpu;
            let Some(target) = gpu.cull_target.as_ref() else {
                continue;
            };
            let albedo_key = self
                .draw_records
                .get(&prototype)
                .and_then(|e| e.albedo)
                .filter(|tid| self.gpu_mesh_albedo.contains_key(tid))
                .map_or(0, |tid| tid.0 + 1);
            let key: Key = (albedo_key, gpu.geometry.draw_page(), target.page());
            groups
                .entry(key)
                .or_insert_with(|| {
                    order.push(key);
                    Vec::new()
                })
                .push(prototype);
        }
        let count: usize = groups.values().map(Vec::len).sum();
        if count == 0 {
            return None;
        }
        let (args, first) = self.instance_cull.reserve_packed(&self.device, count);
        let mut rows = crate::fast_map::map_with_capacity(count);
        let mut next = first;
        for key in order {
            for id in groups.remove(&key).expect("every key has its batches") {
                rows.insert(id, next);
                next += 1;
            }
        }
        Some(MainPack { args, rows })
    }

    pub(super) fn select_shadow_culls(
        &mut self,
        sc: Scene<'_>,
        vw: &View,
        light_frustums: &[Frustum],
    ) -> Vec<ShadowCullSelection> {
        self.sources_are_current();
        let mut selections: Vec<ShadowCullSelection> = light_frustums
            .iter()
            .map(|_| ShadowCullSelection {
                draws: Vec::new(),
                batch_draws: Vec::new(),
                compact_batches: Vec::new(),
            })
            .collect();
        // With the GPU shadow scene the GPU picks each view's mesh casters.
        let mesh_sources = if self.shadow_scene.is_some() {
            &[][..]
        } else {
            &self.shadow_mesh_sources[..]
        };
        for (source, &id) in mesh_sources.iter().enumerate() {
            let group = (source / SHADOW_GROUP) as u32;
            if !entity_in_space(&self.draw_records, sc, id, vw.living_in()) {
                continue;
            }
            let gpu = self
                .gpu_meshes
                .get(&id)
                .expect("shadow mesh source is synced");
            let Some(bounds) = gpu.bounds else {
                continue;
            };
            let albedo = self.draw_records.get(&id).and_then(|e| e.albedo);
            for (selection, frustum) in selections.iter_mut().zip(light_frustums) {
                match frustum.classify(bounds) {
                    Visibility::Outside => {}
                    Visibility::Inside | Visibility::Intersecting => {
                        selection.draws.push(ShadowDraw {
                            id,
                            group,
                            submit: MeshSubmit::Direct,
                            albedo,
                        });
                    }
                }
            }
        }
        // Round all the lamps' views: few of the models have a copy there.
        let lamps = light_frustums
            .iter()
            .filter(|f| f.is_lamp())
            .map(Frustum::reach)
            .reduce(frustum::Aabb::union);
        for &prototype in &self.shadow_batch_sources {
            if !entity_in_space(&self.draw_records, sc, prototype, vw.living_in()) {
                continue;
            }
            let batch = self
                .gpu_instance_batches
                .get(&prototype)
                .expect("shadow batch source is synced");
            let gpu = &batch.gpu;
            let Some(bounds) = gpu.bounds else {
                continue;
            };
            let albedo = self.draw_records.get(&prototype).and_then(|e| e.albedo);
            let near_lamps = lamps.is_some_and(|l| {
                l.meets(bounds.space)
                    && (batch.slots.iter())
                        .any(|s| s.active_count != 0 && s.bounds.is_none_or(|b| l.meets(b.space)))
            });
            for (selection, frustum) in selections.iter_mut().zip(light_frustums) {
                if frustum.is_lamp() && !near_lamps {
                    continue;
                }
                let Some(submit) =
                    shadow_batch_submit(frustum, bounds, &batch.slots, || batch.has_holes())
                else {
                    continue;
                };
                match submit {
                    MeshSubmit::Direct => self.gpu_stats.direct_inside_batches += 1,
                    MeshSubmit::Compacted => selection.compact_batches.push(prototype),
                }
                selection.batch_draws.push(ShadowDraw {
                    id: prototype,
                    group: 0,
                    submit,
                    albedo,
                });
            }
        }
        selections
    }

    /// Whether a caster has not changed lately (the static shadow cache).
    pub(super) fn caster_settled(&self, id: EntityId) -> bool {
        self.moved_at
            .get(&id)
            .is_none_or(|&at| self.frame_no.saturating_sub(at) > STATIC_SHADOW_SETTLE)
    }

    /// Bring the GPU shadow scene up to date; the bounds of static casters
    /// that came, went or changed.
    pub(super) fn sync_shadow_scene(&mut self, sc: Scene<'_>, vw: &View) -> Vec<Bounds> {
        let Some(mut scene) = self.shadow_scene.take() else {
            return Vec::new();
        };
        let space = vw.living_in();
        let stamp = shadow_scene::ShadowStamp {
            render: self.full_syncs,
            resource: self.materials_synced,
            space,
        };
        let mut rebuild = scene.stamp != Some(stamp);
        scene
            .visibility
            .update(sc, |id| self.shadow_touched.push(id));
        let mut changed = Vec::new();
        let removed = std::mem::take(&mut self.shadow_removed);
        let added = std::mem::take(&mut self.shadow_added);
        if !rebuild && (!removed.is_empty() || !added.is_empty()) {
            // Casters that came or went: drop and add just their rows.
            let rows: Vec<shadow_scene::ShadowRow> = added
                .iter()
                .filter(|&&id| !scene.has(id))
                .filter_map(|&id| self.shadow_row(sc, space, id, 0))
                .collect();
            if scene.worn() || !scene.fits(rows.len()) {
                rebuild = true;
            } else {
                for id in removed {
                    scene.remove(&self.queue, id, &mut changed);
                }
                for row in rows {
                    scene.add(&self.queue, row, &mut changed);
                }
            }
        }
        if !rebuild {
            // Only moves and new instance lists: patch those rows (see
            // `sync_gpu_scene`).
            let mut touched = std::mem::take(&mut self.shadow_touched);
            touched.sort_unstable();
            touched.dedup();
            for &id in &touched {
                let patched = match self.shadow_row(sc, space, id, 0) {
                    Some(row) => scene.patch(&self.queue, &row, &mut changed),
                    None if scene.has(id) => Err(()),
                    None => Ok(()),
                };
                if patched.is_err() {
                    rebuild = true;
                    break;
                }
            }
        }
        if rebuild {
            self.gpu_stats
                .rebuilds
                .note(crate::rebuilds::Table::ShadowScene);
            self.shadow_touched.clear();
            let rows = self.shadow_rows(sc, space);
            scene.stamp = Some(stamp);
            changed = scene.apply(&self.device, &self.queue, rows);
        } else {
            // Only casters whose last change has just settled can turn
            // static; one changed since is turned moving by its patch.
            let mut due = Vec::new();
            while let Some(&(at, id)) = self.settling.front() {
                if self.frame_no.saturating_sub(at) <= STATIC_SHADOW_SETTLE {
                    break;
                }
                self.settling.pop_front();
                // Due unless it moved again since (a later entry follows).
                // No entry: it was forgotten as long settled (`sync_world`
                // prunes `moved_at` every 512 frames, possibly this very
                // frame), so it is due too.
                if self.moved_at.get(&id).is_none_or(|&m| m == at) {
                    due.push(id);
                }
            }
            changed.extend(scene.refresh_fixed(&self.queue, &due, |id| {
                if !self.caster_settled(id) {
                    shadow_scene::StaticKind::Moving
                } else if self.gpu_meshes.get(&id).is_some_and(|g| g.sways) {
                    shadow_scene::StaticKind::Swaying
                } else {
                    shadow_scene::StaticKind::Static
                }
            }));
        }
        if scene_check() {
            if let Err(e) = scene.check(&self.shadow_rows(sc, space)) {
                panic!("ENGINE_SCENE_CHECK: the GPU shadow scene differs from a rebuild: {e}");
            }
        }
        self.shadow_scene = Some(scene);
        changed
    }

    /// Every shadow-casting mesh of `space` as a GPU shadow row.
    pub(super) fn shadow_rows(
        &self,
        sc: Scene<'_>,
        space: SpaceId,
    ) -> Vec<shadow_scene::ShadowRow> {
        self.shadow_mesh_sources
            .iter()
            .enumerate()
            .filter_map(|(order, &id)| {
                let order = u32::try_from(order).expect("shadow source exceeds u32");
                self.shadow_row(sc, space, id, order)
            })
            .collect()
    }

    /// Caster `id`'s GPU shadow row (`order`: its place among the shadow
    /// sources), or `None` if it has none.
    fn shadow_row(
        &self,
        sc: Scene<'_>,
        space: SpaceId,
        id: EntityId,
        order: u32,
    ) -> Option<shadow_scene::ShadowRow> {
        let entity = *self.draw_records.get(&id)?;
        if entity.space != space {
            return None;
        }
        let gpu = self.gpu_meshes.get(&id)?;
        let bounds = gpu.bounds?;
        let albedo = entity.albedo.and_then(|tid| self.cutout_albedo.get(&tid));
        let static_kind = if !self.caster_settled(id) {
            shadow_scene::StaticKind::Moving
        } else if gpu.sways {
            shadow_scene::StaticKind::Swaying
        } else {
            shadow_scene::StaticKind::Static
        };
        Some(shadow_scene::ShadowRow {
            id,
            order,
            key: shadow_scene::ShadowKey {
                cutout: albedo.is_some(),
                albedo: albedo.cloned(),
                vertex: gpu.vertex_buf.clone(),
                extras: gpu.extras_buf.clone(),
                index: gpu.index_buf.clone(),
                index_format: gpu.index_format,
                instances: gpu.instance_buf.clone(),
            },
            bounds,
            args: DrawIndexedArgs {
                index_count: u32::try_from(gpu.opaque_index_count)
                    .expect("index count exceeds u32"),
                instance_count: u32::try_from(gpu.instance_count)
                    .expect("instance count exceeds u32"),
                first_index: gpu.first_index,
                base_vertex: gpu.base_vertex,
                first_instance: gpu.first_instance,
            },
            far: gpu.shadow_lod,
            visible: !sc.not_drawn(id),
            static_kind,
        })
    }

    /// The lists of what each pass draws, made anew when a full sync left
    /// them behind. Sync calls this once it has the meshes and batches, so
    /// the drawing code finds the lists current and never reads the
    /// world's entities for them.
    pub(super) fn bring_sources_current(&mut self, world: &World) {
        if self.draw_source_epoch != self.full_syncs {
            self.rebuild_draw_sources(world);
            self.draw_source_epoch = self.full_syncs;
        }
        if self.shadow_source_epoch != self.full_syncs {
            self.rebuild_shadow_sources(world);
            self.shadow_source_epoch = self.full_syncs;
        }
    }

    /// Drawing starts from current lists: see [`Self::bring_sources_current`].
    pub(super) fn sources_are_current(&self) {
        assert!(
            self.draw_source_epoch == self.full_syncs
                && self.shadow_source_epoch == self.full_syncs,
            "the draw lists are older than the last full sync: sync brings them up to date \
             before anything is drawn"
        );
    }

    pub(super) fn rebuild_shadow_sources(&mut self, world: &World) {
        self.gpu_stats
            .rebuilds
            .note(crate::rebuilds::Table::ShadowSources);
        self.shadow_mesh_sources.clear();
        self.shadow_batch_sources.clear();
        for (id, entity) in world.entities() {
            if self
                .gpu_meshes
                .get(&id)
                .is_some_and(|gpu| casts_from_mesh(world, id, entity, gpu))
            {
                self.shadow_mesh_sources.push(id);
            }
        }
        self.rebuild_shadow_batch_sources(world);
    }

    /// The instance batches that cast shadows (their instances change
    /// without a full sync).
    pub(super) fn rebuild_shadow_batch_sources(&mut self, world: &World) {
        self.gpu_stats
            .rebuilds
            .note(crate::rebuilds::Table::ShadowSources);
        self.shadow_batch_sources.clear();
        for &prototype in self.gpu_instance_batches.keys() {
            if self.batch_casts_shadow(world, prototype) {
                self.shadow_batch_sources.push(prototype);
            }
        }
    }

    /// Whether the batch of `prototype` casts a shadow now (false without a
    /// batch): the one rule for the list of casting batches.
    fn batch_casts_shadow(&self, world: &World, prototype: EntityId) -> bool {
        let Some(batch) = self.gpu_instance_batches.get(&prototype) else {
            return false;
        };
        let entity = world
            .entity(prototype)
            .unwrap_or_else(|_| panic!("instance batch prototype {prototype} disappeared"));
        entity.casts_shadow()
            && material_casts_shadow(entity.material())
            && batch.gpu.instance_count > 0
            && batch.gpu.opaque_index_count > 0
    }

    /// Bring the list of casting batches up to date for the batches of
    /// `prototypes`, the only ones that changed: a batch that emptied
    /// leaves it, one that filled joins it. (Going through every batch for
    /// that cost a pass over all of them in each frame in which an
    /// instanced thing moved, which with small life about is every frame.)
    pub(super) fn update_shadow_batch_sources(&mut self, world: &World, prototypes: &[EntityId]) {
        for &prototype in prototypes {
            let casts = self.batch_casts_shadow(world, prototype);
            let at = self
                .shadow_batch_sources
                .iter()
                .position(|&id| id == prototype);
            match (casts, at) {
                (true, None) => self.shadow_batch_sources.push(prototype),
                (false, Some(at)) => {
                    self.shadow_batch_sources.swap_remove(at);
                }
                _ => {}
            }
        }
    }

    pub(super) fn dispatch_instance_cull(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        frustum: &Frustum,
        ids: &[EntityId],
        view: CullView,
        hiz: Option<&wgpu::BindGroup>,
        pack: Option<&HashMap<EntityId, u32>>,
    ) {
        // Each batch once: its args are reset once per view.
        let mut seen = crate::fast_map::set_with_capacity(ids.len());
        let jobs: Vec<CullJob<'_>> = ids
            .iter()
            .filter(|id| seen.insert(**id))
            .map(|id| {
                let batch = self
                    .gpu_instance_batches
                    .get(id)
                    .expect("instance batch cull list is synced");
                let gpu = &batch.gpu;
                if gpu.instance_count == 0 {
                    panic!("instance cull list included batch {id} with no instances");
                }
                let local = gpu.local_sphere().unwrap_or_else(|| {
                    panic!("instance batch {id} has instances but no local sphere")
                });
                let draws = match view {
                    CullView::Main if gpu.opaque_index_count < gpu.index_count => {
                        CullDraws::OpaqueAndTranslucent
                    }
                    CullView::Main | CullView::Shadow | CullView::ShadowFar => {
                        CullDraws::OpaqueOnly
                    }
                };
                CullJob {
                    gpu,
                    coarse: view == CullView::ShadowFar,
                    local,
                    draws,
                    active_ranges: &batch.active_ranges,
                    pack: pack.and_then(|rows| rows.get(id).copied()),
                }
            })
            .collect();
        if jobs.is_empty() {
            return;
        }
        let dispatches =
            self.instance_cull
                .dispatch(&self.device, &self.queue, encoder, frustum, &jobs, hiz);
        let job_count = u32::try_from(jobs.len()).expect("cull dispatch count exceeds u32");
        self.gpu_stats.compute_culls += job_count;
        self.gpu_stats.cull_views += 1;
        self.gpu_stats.cull_dispatches += dispatches;
        self.gpu_stats.boundary_batches += job_count;
        for job in jobs {
            for range in job.active_ranges {
                self.gpu_stats.cull_instances += u64::from(range.count);
                self.gpu_stats.cull_workgroups += u64::from(range.count).div_ceil(WORKGROUP as u64);
            }
        }
    }

    /// Size this frame's cull tables and give every batch its place in the
    /// shared compact pages and draw args. Runs before any bundle that
    /// draws a culled batch is recorded.
    pub(super) fn begin_instance_cull_frame(&mut self, vw: &View) {
        let sun = if vw.shadows().is_some() {
            shadow::CASCADE_COUNT
        } else {
            0
        };
        // The main view culls twice with occlusion on: frustum, then depth.
        let main = if self.occlusion_active { 2 } else { 1 };
        let feed = usize::from(vw.camera_feed().is_some());
        let views = main + feed + sun + self.shadow.lamps.frame_views.len();
        if self
            .instance_cull
            .begin_frame(&self.device, views, &mut self.gpu_instance_batches)
        {
            self.invalidate_shadow_bundles();
        }
    }

    pub(super) fn prepare_terrain_bundle(&mut self) {
        if self.terrain_bundle_ids == self.draw_terrain {
            return;
        }
        self.terrain_bundle_ids.clone_from(&self.draw_terrain);
        if self.draw_terrain.is_empty() {
            self.terrain_bundle = [None, None];
            return;
        }

        self.terrain_bundle = std::array::from_fn(|phase| {
            let mut bundle =
                self.device
                    .create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                        label: Some("visible-terrain-bundle"),
                        color_formats: &[Some(HDR_FORMAT)],
                        depth_stencil: Some(wgpu::RenderBundleDepthStencil {
                            format: depth_format(),
                            depth_read_only: false,
                            stencil_read_only: true,
                        }),
                        sample_count: stencil::scene_samples(),
                        multiview: None,
                    });
            bundle.set_bind_group(0, self.pipelines.scene_bind_group_for_phase(0, phase), &[]);
            bundle.set_pipeline(&self.terrain.opaque);
            for &id in &self.draw_terrain {
                let entity = self.record(id);
                let Some(SurfaceMaterialRef::Terrain(material_id)) = entity.material else {
                    panic!("terrain bundle entity {id} lost its terrain material");
                };
                let material = self
                    .gpu_materials
                    .get(&material_id)
                    .unwrap_or_else(|| panic!("terrain bundle entity {id} material is not synced"));
                let gpu = self
                    .gpu_meshes
                    .get(&id)
                    .unwrap_or_else(|| panic!("terrain bundle entity {id} is not synced"));
                let instance_count =
                    u32::try_from(gpu.instance_count).expect("terrain instance count exceeds u32");
                let opaque_index_count = u32::try_from(gpu.opaque_index_count)
                    .expect("terrain opaque index count exceeds u32");
                bundle.set_bind_group(1, &material.bind_group, &[]);
                bundle.set_vertex_buffer(0, gpu.vertex_buf.slice(..));
                bundle.set_vertex_buffer(2, gpu.extras_buf.slice(..));
                bundle.set_vertex_buffer(1, gpu.instance_slice());
                bundle.set_index_buffer(gpu.index_buf.slice(..), gpu.index_format);
                bundle.draw_indexed(
                    gpu.indices(0..opaque_index_count),
                    gpu.base_vertex,
                    0..instance_count,
                );
            }
            Some(bundle.finish(&wgpu::RenderBundleDescriptor {
                label: Some("visible-terrain-bundle"),
            }))
        });
    }

    /// Bring the unified GPU instance mega-buffer descriptors and multi-draw
    /// buckets up to date for `space`. Returns `true` when mega-buffer GPU
    /// instancing owns `batch_source_opaque` for this frame's main view.
    pub(super) fn sync_mega_instances(&mut self, sc: Scene<'_>, vw: &View, space: SpaceId) -> bool {
        self.sources_are_current();
        let Some(mut mega) = self.mega_instances.take() else {
            return false;
        };
        if mega.is_full() {
            return give_up_mega(&mega);
        }
        let stamp = mega_instance::MegaStamp {
            full_syncs: self.full_syncs,
            materials_synced: self.materials_synced,
            table_version: self.bindless.as_ref().map_or(0, |b| b.table.version()),
            space,
        };
        mega.note_visibility(sc);
        let need = mega.need(stamp);
        if need == mega_instance::Need::Nothing && !scene_check() {
            self.mega_instances = Some(mega);
            return true;
        }
        // Fast paths: only what is drawn of each batch changed, so the
        // layout holds. Some batches' ranges (small life every frame): only
        // those are read. Another space in view: every batch is
        // read for new jobs, and the meter counts the table as made anew.
        if need != mega_instance::Need::Layout {
            let gpu_batches = &self.gpu_instance_batches;
            let in_space = draw_membership(&self.draw_records, sc, space);
            let ranges_of = |id| {
                if in_space(id) {
                    gpu_batches
                        .get(&id)
                        .map_or(&[][..], |b| &b.active_ranges[..])
                } else {
                    &[]
                }
            };
            let fades = |id| fades(gpu_batches, id);
            match need {
                mega_instance::Need::Ranges => {
                    mega.sync_changed(&self.device, &self.queue, ranges_of, fades);
                }
                mega_instance::Need::Jobs => {
                    self.gpu_stats
                        .rebuilds
                        .note(crate::rebuilds::Table::BatchJobs);
                    mega.sync_ranges_only(&self.device, &self.queue, stamp, ranges_of, fades);
                }
                _ => {}
            }
            // Also in a frame that had nothing to do: a batch that changed
            // without telling the table shows here.
            if scene_check() {
                assert!(
                    mega.jobs_match(ranges_of, fades),
                    "the instanced batches' jobs differ from a read of every batch: a \
                     batch changed what it draws and the table was not told"
                );
            }
            self.mega_instances = Some(mega);
            return true;
        }

        self.gpu_stats
            .rebuilds
            .note(crate::rebuilds::Table::BatchLayout);
        // Ensure every batch in `batch_source_opaque` owns a matching slice in
        // the unified mega-buffer, and release any that left `batch_source_opaque`.
        let wanted: HashSet<EntityId> = self.batch_source_opaque.iter().copied().collect();
        mega.retain_batches(&wanted);
        for &prototype in &self.batch_source_opaque {
            let batch = self
                .gpu_instance_batches
                .get(&prototype)
                .expect("opaque batch source is synced");
            let cap = u32::try_from(batch.gpu.instance_capacity.max(1))
                .expect("batch instance capacity exceeds u32");
            let needs_adopt = mega.slice_of(prototype).is_none_or(|s| s.capacity != cap);
            if needs_adopt {
                mega.upsert_batch_from_buffer(
                    &self.device,
                    &self.queue,
                    prototype,
                    batch.gpu.instance_capacity,
                    &batch.gpu.instance_buf,
                    batch.gpu.first_instance,
                );
            }
        }

        if mega.is_full() {
            return give_up_mega(&mega);
        }

        let table = self.bindless.as_ref().map(|b| &b.table);
        let mut inputs = Vec::with_capacity(self.batch_source_opaque.len());
        for &prototype in &self.batch_source_opaque {
            let Some(&entity) = self.draw_records.get(&prototype) else {
                continue;
            };
            let Some(batch) = self.gpu_instance_batches.get(&prototype) else {
                continue;
            };
            let gpu = &batch.gpu;
            let Some(local) = gpu.local_sphere() else {
                continue;
            };
            let Some(slice) = mega.slice_of(prototype) else {
                continue;
            };
            let non_opaque_albedo = entity
                .albedo
                .is_some_and(|tid| self.non_opaque_albedo.contains(&tid));
            let solid_depth = gpu.mesh_solid_depth && !non_opaque_albedo;
            let mat_slot = self
                .material_slot(entity.albedo)
                .filter(|_| table.is_some_and(|t| t.bind().is_some()));
            let (bindless, bind_key, material_slot) = match mat_slot {
                Some(slot) => (true, 0, slot),
                None => {
                    let albedo_key = entity
                        .albedo
                        .filter(|tid| self.gpu_mesh_albedo.contains_key(tid))
                        .map_or(0, |tid| tid.0 + 1);
                    (false, albedo_key, 0)
                }
            };
            inputs.push(mega_instance::MegaBatchInput {
                id: prototype,
                near_m: gpu.bounds.map_or(u32::MAX, |b| {
                    (b.centre.distance(vw.scene_camera().eye()) - b.radius).max(0.) as u32
                }),
                solid_depth,
                fading: fades(&self.gpu_instance_batches, prototype),
                bindless,
                bind_key,
                geom_page: gpu.geometry.draw_page(),
                material_slot,
                visible: entity_in_space(&self.draw_records, sc, prototype, space),
                centre: local.centre.into(),
                radius: local.radius,
                half: gpu.cull_half(local),
                index_count: u32::try_from(gpu.opaque_index_count)
                    .expect("opaque index count exceeds u32"),
                first_index: gpu.first_index,
                base_vertex: gpu.base_vertex,
                mega_base: slice.base,
                coarser: entity.coarser,
            });
        }

        let gpu_batches = &self.gpu_instance_batches;
        let draw_records = &self.draw_records;
        let gpu_mesh_albedo = &self.gpu_mesh_albedo;
        let white_albedo = &self.pipelines.white_albedo;
        let bindless = self.bindless.as_ref();
        mega.sync_layout(
            &self.device,
            &self.queue,
            stamp,
            &inputs,
            |id| {
                gpu_batches
                    .get(&id)
                    .map_or(&[][..], |b| &b.active_ranges[..])
            },
            |id| {
                let entity = draw_records[&id];
                let gpu = &gpu_batches[&id].gpu;
                let table_bind = bindless.and_then(|b| {
                    match entity.albedo {
                        Some(tid) if gpu_mesh_albedo.contains_key(&tid) => b.table.slot(Some(tid)),
                        _ => b.table.slot(None),
                    }?;
                    b.table.bind()
                });
                let albedo = table_bind.unwrap_or_else(|| {
                    entity
                        .albedo
                        .and_then(|tid| gpu_mesh_albedo.get(&tid))
                        .unwrap_or(white_albedo)
                });
                mega_instance::MegaBatchGpuHandles {
                    albedo: Some(albedo.clone()),
                    vertex: gpu.vertex_buf.clone(),
                    extras: gpu.extras_buf.clone(),
                    index: gpu.index_buf.clone(),
                    index_format: gpu.index_format,
                }
            },
        );
        if scene_check() {
            assert_eq!(
                mega.tracked_batch_count(),
                self.batch_source_opaque.len(),
                "ENGINE_SCENE_CHECK: mega-instance batch count drifted from batch_source_opaque"
            );
            for &proto in &self.batch_source_opaque {
                let cap = u32::try_from(
                    self.gpu_instance_batches[&proto]
                        .gpu
                        .instance_capacity
                        .max(1),
                )
                .expect("batch capacity exceeds u32");
                assert_eq!(
                    mega.slice_of(proto).map(|s| s.capacity),
                    Some(cap),
                    "ENGINE_SCENE_CHECK: mega-instance slice for {proto} drifted"
                );
            }
        }
        self.mega_instances = Some(mega);
        true
    }

    /// Run the single-pass GPU compute cull & compaction across all
    /// mega-buffered opaque instanced batches (frustum-only or frustum + Hi-Z).
    /// `occluding`: the main view's first pass, which a Hi-Z one follows.
    pub(super) fn dispatch_mega_instances(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        frustum: &Frustum,
        hiz: Option<&wgpu::BindGroup>,
        occluding: bool,
        detail: mega_instance::Detail,
    ) {
        let Some(mega) = self.mega_instances.as_mut() else {
            return;
        };
        let stats = mega.dispatch(
            &self.device,
            &self.queue,
            encoder,
            frustum,
            hiz,
            occluding,
            detail,
        );
        if stats.dispatches > 0 {
            self.gpu_stats.compute_culls += stats.batches;
            self.gpu_stats.cull_views += 1;
            self.gpu_stats.cull_dispatches += stats.dispatches;
            self.gpu_stats.boundary_batches += stats.batches;
            self.gpu_stats.cull_instances += stats.instances;
            self.gpu_stats.cull_workgroups += stats.workgroups;
            self.gpu_stats.mega_batches = stats.batches;
        }
    }

    pub(super) fn collect_draws(
        &mut self,
        sc: Scene<'_>,
        space: SpaceId,
        frustum_cull: bool,
        skip_gpu_scene: bool,
        skip_mega: bool,
    ) {
        self.sources_are_current();

        let mut t = crate::platform::time::Instant::now();
        let in_space = draw_membership(&self.draw_records, sc, space);
        let frustum = self.frustum;
        let visible = |gpu: &GpuMesh| {
            gpu.instance_count > 0
                && (!frustum_cull || gpu.bounds.is_some_and(|b| frustum.intersects(b)))
        };
        let opaque_sources = if skip_gpu_scene && self.gpu_scene.is_some() {
            &self.source_opaque_direct
        } else {
            &self.source_opaque
        };
        let mesh_visible = |id| in_space(id) && visible(&self.gpu_meshes[&id]);
        collect_visible(opaque_sources, &mut self.draw_opaque, mesh_visible);
        // Rough front-to-back order reduces Early-Z / prepass overdraw with
        // zero extra draw calls.
        if self.draw_opaque.len() > 1 {
            let eye = self.view_eye;
            let gpu_meshes = &self.gpu_meshes;
            self.draw_opaque.sort_by_cached_key(|&id| {
                let d2 = gpu_meshes[&id]
                    .bounds
                    .map_or(0.0, |b| b.centre.distance_squared(eye));
                d2.to_bits()
            });
        }
        self.cpu_spans.mark("draws.opaque", &mut t);
        collect_visible(&self.source_terrain, &mut self.draw_terrain, mesh_visible);
        collect_visible(
            &self.source_transparent,
            &mut self.draw_transparent,
            mesh_visible,
        );
        collect_visible(&self.source_water, &mut self.draw_water, mesh_visible);
        let batch_visible = |id| in_space(id) && visible(&self.gpu_instance_batches[&id].gpu);
        let opaque = if skip_mega {
            &[][..]
        } else {
            &self.batch_source_opaque
        };
        collect_visible(opaque, &mut self.batch_opaque, batch_visible);
        collect_visible(
            &self.batch_source_terrain,
            &mut self.batch_terrain,
            batch_visible,
        );
        collect_visible(
            &self.batch_source_transparent,
            &mut self.batch_transparent,
            batch_visible,
        );
        collect_visible(
            &self.batch_source_water,
            &mut self.batch_water,
            batch_visible,
        );
        self.draw_custom.clear();
        for &draw in &self.source_custom {
            let (id, gpu) = match draw {
                TransparentDraw::Strands(_) => unreachable!("custom materials are static meshes"),
                TransparentDraw::Mesh(id) => (id, self.gpu_meshes.get(&id)),
                TransparentDraw::Batch(id) => {
                    (id, self.gpu_instance_batches.get(&id).map(|b| &b.gpu))
                }
            };
            if in_space(id) && gpu.is_some_and(visible) {
                self.draw_custom.push(draw);
            }
        }
        drop(in_space);
        self.cpu_spans.mark("draws.others", &mut t);
        self.sort_transparent(sc, space, frustum_cull);
        self.cpu_spans.mark("draws.transparent", &mut t);
    }

    /// See-through draws far to near, so each blends over what is behind it.
    fn sort_transparent(&mut self, sc: Scene<'_>, space: SpaceId, frustum_cull: bool) {
        use super::{back_to_front, TransparentDraw};
        let centre = |gpu: &GpuMesh| gpu.bounds.map_or(glam::Vec3::ZERO, |b| b.centre);
        let mut keyed: Vec<(glam::Vec3, TransparentDraw)> = self
            .draw_transparent
            .iter()
            .map(|&id| (centre(&self.gpu_meshes[&id]), TransparentDraw::Mesh(id)))
            .chain(self.batch_transparent.iter().map(|&id| {
                (
                    centre(&self.gpu_instance_batches[&id].gpu),
                    TransparentDraw::Batch(id),
                )
            }))
            .collect();
        for anim in sc.animated() {
            let id = anim.id;
            if anim.space() != space || sc.not_drawn(id) || self.veiled.contains(&id) {
                continue;
            }
            let Some(gpu) = self.posed_skin(&id) else {
                continue;
            };
            if (!frustum_cull || self.frustum.intersects(gpu.bounds))
                && gpu.meshes.iter().any(|m| m.fringe)
            {
                keyed.push((gpu.bounds.centre, TransparentDraw::Strands(id)));
            }
        }
        back_to_front(self.view_eye, &mut keyed);
        self.transparent_order.clear();
        self.transparent_order
            .extend(keyed.into_iter().map(|(_, d)| d));
    }

    /// Rebuild material/pass membership only when static world state changes.
    pub(super) fn rebuild_draw_sources(&mut self, world: &World) {
        self.gpu_stats
            .rebuilds
            .note(crate::rebuilds::Table::DrawSources);
        self.source_opaque.clear();
        self.source_custom.clear();
        self.source_terrain.clear();
        self.source_transparent.clear();
        self.source_water.clear();
        self.batch_source_opaque.clear();
        self.batch_source_terrain.clear();
        self.batch_source_transparent.clear();
        self.batch_source_water.clear();

        for (id, entity) in world.entities() {
            if !world.is_portal_surface(id) && !entity.instanced() {
                self.add_draw_source(world, id, entity, false);
            }
        }
        // Prototypes precede their copies in spawn order.
        for (id, entity) in world.entities() {
            if entity.instanced() && entity.instance_of.is_none() {
                self.add_draw_source(world, id, entity, true);
            }
        }
    }

    /// The same pass selection for initial sync, streamed arrivals and returning
    /// close-ups. A returning level can precede an already visible sibling.
    pub(super) fn add_draw_source(
        &mut self,
        world: &World,
        id: EntityId,
        entity: &Entity,
        batch: bool,
    ) {
        let (gpu, opaque, terrain, transparent, water, draw) = if batch {
            (
                &self.gpu_instance_batches[&id].gpu,
                &mut self.batch_source_opaque,
                &mut self.batch_source_terrain,
                &mut self.batch_source_transparent,
                &mut self.batch_source_water,
                TransparentDraw::Batch(id),
            )
        } else {
            let Some(gpu) = self.gpu_meshes.get(&id) else {
                return;
            };
            (
                gpu,
                &mut self.source_opaque,
                &mut self.source_terrain,
                &mut self.source_transparent,
                &mut self.source_water,
                TransparentDraw::Mesh(id),
            )
        };
        let add = |list: &mut Vec<EntityId>| {
            if list.last().is_none_or(|&last| last < id) {
                list.push(id);
            } else if let Err(index) = list.binary_search(&id) {
                list.insert(index, id);
            }
        };
        let solid = gpu.opaque_index_count > 0;
        let glass = gpu.opaque_index_count < gpu.index_count;
        match entity.material {
            None | Some(SurfaceMaterialRef::Terrain(_)) => {
                if solid {
                    add(if entity.material.is_none() {
                        opaque
                    } else {
                        terrain
                    });
                }
                if glass {
                    add(transparent);
                }
            }
            Some(SurfaceMaterialRef::Water(_)) => {
                if glass {
                    add(water);
                }
            }
            Some(SurfaceMaterialRef::Custom(mid)) => {
                if world.custom_material(mid).is_some_and(|m| m.see_through) {
                    add(transparent);
                } else {
                    // In the order a rebuild gives: meshes, then batches.
                    let order = |d: &TransparentDraw| match *d {
                        TransparentDraw::Strands(id) | TransparentDraw::Mesh(id) => (false, id),
                        TransparentDraw::Batch(id) => (true, id),
                    };
                    let list = &mut self.source_custom;
                    if let Err(at) = list.binary_search_by_key(&order(&draw), order) {
                        list.insert(at, draw);
                    }
                }
            }
        }
    }

    pub(super) fn sync_textures_and_materials(
        &mut self,
        world: &World,
        vw: &View,
        slice: &mut super::renderer_sync::UploadSlice,
    ) -> bool {
        let mut cost = MaterialsCost::start();
        let done = self.textures_and_materials(world, vw, slice, &mut cost);
        cost.report(&mut self.cpu_spans, &mut self.gpu_stats);
        done
    }

    /// The maps still to go up for the materials to be made for `tids`.
    fn maps_to_upload(&mut self, world: &World, tids: &[TextureId]) -> Vec<MapBytes> {
        let mut out = Vec::new();
        for &tid in tids.iter().collect::<HashSet<_>>() {
            if self.gpu_mesh_albedo.contains_key(&tid) {
                continue;
            }
            // (Without a set the plain copy on the card serves.)
            let Some(maps) = world.surface_maps(tid) else {
                continue;
            };
            let all = material::map_slots(world.textures().get(&tid), maps);
            for (map, kind) in all.into_iter().flatten() {
                if self.material_maps.held(map, kind).is_none() {
                    out.push(map.rgba.clone());
                }
            }
        }
        out
    }

    fn textures_and_materials(
        &mut self,
        world: &World,
        vw: &View,
        slice: &mut super::renderer_sync::UploadSlice,
        cost: &mut MaterialsCost,
    ) -> bool {
        // Textures that terrain materials sample as they are.
        let terrain: HashSet<TextureId> = world
            .materials()
            .values()
            .flat_map(|m| {
                let d = &m.desc;
                [
                    d.grass,
                    d.grass_dry,
                    d.grass_moor,
                    d.mud,
                    d.tundra,
                    d.scree,
                    d.sand,
                    d.rock,
                ]
            })
            .collect();
        // A picture that lost its material here: any thing may show it.
        let mut remade = false;
        for (id, cpu) in world.textures() {
            let live = world.texture_is_live(*id);
            // Rewritten by the game since it went up compressed: store it
            // again, uncompressed, and remake its material with the new view.
            let compressed = self
                .gpu_textures
                .get(id)
                .is_some_and(|g| g.texture.format() != wgpu::TextureFormat::Rgba8UnormSrgb);
            if live && compressed {
                self.gpu_textures.remove(id);
                remade |= self.gpu_mesh_albedo.remove(id).is_some();
            }
            if self.gpu_textures.contains_key(id) {
                continue;
            }
            // An imported material set's albedo goes up mipmapped with its
            // maps below; a plain copy of it would sit unused on the card.
            if world.surface_maps(*id).is_some() && !terrain.contains(id) {
                continue;
            }
            if !slice.admit() {
                return false;
            }
            if let Some(size) = world.feed_size(*id) {
                let feed = renderer_feed::feed_texture(&self.device, size);
                self.gpu_textures.insert(*id, feed);
                continue;
            }
            let t = crate::platform::time::Instant::now();
            let gpu = upload_texture(
                &self.device,
                &self.queue,
                cpu.width,
                cpu.height,
                &cpu.rgba.texels(),
                live,
            );
            self.gpu_textures.insert(*id, gpu);
            cost.textures(t);
        }
        self.gpu_textures
            .retain(|id, _| world.textures().contains_key(id));

        // The pictures that may lack their material. Usually only the
        // things spawned since the last sync can bring one, so only they
        // are read. Every thing is read when one may have got another
        // picture after its first sync (that moves the render epoch) or
        // when a material was dropped above.
        let all = remade || self.synced_render_epoch != world.render_epoch();
        let unmade = |tid: &TextureId| !self.gpu_mesh_albedo.contains_key(tid);
        let wanted: Vec<TextureId> = if all {
            let shown = world.entities().filter_map(|(_, e)| e.albedo);
            shown.filter(unmade).collect()
        } else {
            world.fresh_albedos().filter(unmade).collect()
        };
        // In play a frame's maps are unpacked side by side, a few materials
        // at a time (behind a loading screen a frame may stop at any one).
        let mut warm = None;
        for (i, &tid) in wanted.iter().enumerate() {
            if i % WARM_MATERIALS == 0 && !slice.may_stop() {
                drop(warm.take());
                let next = &wanted[i..wanted.len().min(i + WARM_MATERIALS)];
                let t = crate::platform::time::Instant::now();
                warm = Some(WarmMaps::of(self.maps_to_upload(world, next)));
                cost.maps_ms += MaterialsCost::ms(t);
            }
            if self.gpu_mesh_albedo.contains_key(&tid) {
                continue;
            }
            if !slice.admit() {
                return false;
            }
            let p = &self.pipelines;
            let t = crate::platform::time::Instant::now();
            let (gpu_material, repeat) = if let Some(maps) = world.surface_maps(tid) {
                // Imported material sets: mipmapped, repeating, full PBR.
                // Maps another material has already are not put up again:
                // one stone with more or less moss on it is several
                // materials over the same pictures.
                let (material, held) = material::GpuMaterial::shared(
                    &self.device,
                    &self.queue,
                    &p.albedo_layout,
                    &p.material_sampler,
                    &p.neutral_maps,
                    &mut self.material_maps,
                    Some(&world.textures()[&tid]),
                    maps,
                );
                self.held_maps.insert(tid, held);
                (material, true)
            } else {
                let gpu = self
                    .gpu_textures
                    .get(&tid)
                    .expect("mesh albedo missing on GPU");
                let material = material::GpuMaterial::new(
                    &self.device,
                    &self.queue,
                    &p.albedo_layout,
                    &p.albedo_sampler,
                    &p.neutral_maps,
                    Some(&gpu.view),
                    None,
                );
                (material, false)
            };
            cost.material(t);
            let t = crate::platform::time::Instant::now();
            if let Some(b) = self.bindless.as_mut() {
                b.table
                    .insert(&self.queue, Some(tid), &gpu_material, repeat);
            }
            cost.table(t);
            let bind = gpu_material.bind;
            let t = crate::platform::time::Instant::now();
            let alpha = world.textures()[&tid].rgba.texel_alpha();
            cost.alpha(t);
            if alpha.cutout {
                self.cutout_albedo.insert(tid, bind.clone());
            } else {
                self.cutout_albedo.remove(&tid);
            }
            if alpha.non_opaque {
                self.non_opaque_albedo.insert(tid);
            } else {
                self.non_opaque_albedo.remove(&tid);
            }
            self.gpu_mesh_albedo.insert(tid, bind);
        }
        if !all && scene_check() {
            let missed = world
                .entities()
                .filter_map(|(_, e)| e.albedo)
                .find(|tid| !self.gpu_mesh_albedo.contains_key(tid));
            assert!(
                missed.is_none(),
                "a thing shows picture {missed:?} that has no material: it got the picture \
                 without being new and without the render epoch moving"
            );
        }
        self.gpu_mesh_albedo
            .retain(|id, _| world.textures().contains_key(id));
        self.held_maps
            .retain(|id, _| self.gpu_mesh_albedo.contains_key(id));
        self.cutout_albedo
            .retain(|id, _| self.gpu_mesh_albedo.contains_key(id));
        self.non_opaque_albedo
            .retain(|id| self.gpu_mesh_albedo.contains_key(id));
        let t = crate::platform::time::Instant::now();
        if let Some(b) = self.bindless.as_mut() {
            b.table.retain(|id| world.textures().contains_key(&id));
            let p = &self.pipelines;
            b.table.flush(
                &self.device,
                &p.neutral_maps,
                [&p.albedo_sampler, &p.material_sampler],
            );
        }
        cost.table(t);

        for (id, mat) in world.materials() {
            if self.gpu_materials.contains_key(id) {
                continue;
            }
            let grass = self
                .gpu_textures
                .get(&mat.desc.grass)
                .expect("terrain grass texture missing on GPU");
            let grass_dry = self
                .gpu_textures
                .get(&mat.desc.grass_dry)
                .expect("terrain dry-grass texture missing on GPU");
            let grass_moor = self
                .gpu_textures
                .get(&mat.desc.grass_moor)
                .expect("terrain moor texture missing on GPU");
            let mud = self
                .gpu_textures
                .get(&mat.desc.mud)
                .expect("terrain mud texture missing on GPU");
            let tundra = self
                .gpu_textures
                .get(&mat.desc.tundra)
                .expect("terrain tundra texture missing on GPU");
            let scree = self
                .gpu_textures
                .get(&mat.desc.scree)
                .expect("terrain scree texture missing on GPU");
            let sand = self
                .gpu_textures
                .get(&mat.desc.sand)
                .expect("terrain sand texture missing on GPU");
            let rock = self
                .gpu_textures
                .get(&mat.desc.rock)
                .expect("terrain rock texture missing on GPU");
            let gpu = build_terrain_material(
                &self.device,
                &self.terrain.mat_bind_layout,
                &self.terrain.sampler,
                [grass, grass_dry, grass_moor, mud, tundra, scree, sand, rock],
                &mat.desc,
                vw.render_origin(),
            );
            self.gpu_materials.insert(*id, gpu);
        }
        self.gpu_materials
            .retain(|id, _| world.materials().contains_key(id));

        for (id, mat) in world.water_materials() {
            if self.gpu_water_materials.contains_key(id) {
                continue;
            }
            let gpu = build_water_material(
                &self.device,
                &self.water.mat_bind_layout,
                &mat.desc,
                vw.render_origin(),
            );
            self.gpu_water_materials.insert(*id, gpu);
        }
        self.gpu_water_materials
            .retain(|id, _| world.water_materials().contains_key(id));

        // Rebase moved render space under the terrain; re-phase the tiling so
        // the ground texture and the waves stay locked to world coordinates.
        if vw.render_origin() != self.terrain_origin {
            self.terrain_origin = vw.render_origin();
            for mat in self.gpu_materials.values() {
                mat.write_origin(&self.queue, self.terrain_origin);
            }
            for mat in self.gpu_water_materials.values() {
                mat.write_origin(&self.queue, self.terrain_origin);
            }
        }
        true
    }
}

/// Where the time of one pass over the textures and materials went. The
/// hitch log and the CPU trace name the parts (`materials.*`), so a long
/// `sync.materials` says by itself what it was: uploads, the table of the
/// instanced draws, a first look at a texture's alpha, or the walk itself.
struct MaterialsCost {
    began: crate::platform::time::Instant,
    textures_ms: f32,
    maps_ms: f32,
    table_ms: f32,
    alpha_ms: f32,
    new: u32,
}

impl MaterialsCost {
    fn start() -> Self {
        Self {
            began: crate::platform::time::Instant::now(),
            textures_ms: 0.0,
            maps_ms: 0.0,
            table_ms: 0.0,
            alpha_ms: 0.0,
            new: 0,
        }
    }

    fn ms(since: crate::platform::time::Instant) -> f32 {
        since.elapsed().as_secs_f32() * 1000.0
    }

    /// A plain texture went up.
    fn textures(&mut self, since: crate::platform::time::Instant) {
        self.textures_ms += Self::ms(since);
        self.new += 1;
    }

    /// A mesh's material was made, with its maps.
    fn material(&mut self, since: crate::platform::time::Instant) {
        self.maps_ms += Self::ms(since);
        self.new += 1;
    }

    fn table(&mut self, since: crate::platform::time::Instant) {
        self.table_ms += Self::ms(since);
    }

    fn alpha(&mut self, since: crate::platform::time::Instant) {
        self.alpha_ms += Self::ms(since);
    }

    fn report(self, spans: &mut crate::cpu_trace::Spans, stats: &mut GpuFrameStats) {
        stats.materials_new += self.new;
        let parts = [self.textures_ms, self.maps_ms, self.table_ms, self.alpha_ms];
        let walk = Self::ms(self.began) - parts.iter().sum::<f32>();
        let named = [
            ("materials.textures", self.textures_ms),
            ("materials.maps", self.maps_ms),
            ("materials.table", self.table_ms),
            ("materials.alpha", self.alpha_ms),
            ("materials.walk", walk),
        ];
        for (name, ms) in named {
            if ms >= 0.2 {
                spans.note(name, ms);
            }
        }
    }
}

/// Whether an instance of the batch is see-through just now (a level of
/// detail that fades over).
fn fades(batches: &HashMap<EntityId, GpuInstanceBatch>, id: EntityId) -> bool {
    (batches.get(&id)).is_some_and(|b| !b.gpu.instances_solid_depth)
}

/// The opaque instanced batches no longer fit one mega-buffer under the
/// device's buffer limit: the mega-buffer is dropped (the caller does not put
/// it back) and every batch is drawn the plain instanced way from now on.
fn give_up_mega(mega: &mega_instance::MegaInstances) -> bool {
    eprintln!(
        "[engine] the opaque instance batches ({} of them) no longer fit one GPU \
         buffer under this card's limit; drawing them without GPU-driven \
         instancing from now on",
        mega.tracked_batch_count()
    );
    false
}

#[cfg(test)]
mod shadow_batch_tests {
    use super::*;
    use glam::{Mat4, Vec3};

    fn sphere(x: f32) -> Bounds {
        Bounds::ball(Vec3::new(x, 0.0, 0.5), 0.25)
    }

    fn slot(x: f32) -> BatchSlot {
        BatchSlot {
            id: EntityId::test(1),
            xform_rev: 1,
            start: 0,
            capacity: 1,
            active_count: 1,
            bounds: Some(sphere(x)),
            parts: Vec::new(),
            solid_depth: true,
        }
    }

    #[test]
    fn shadow_batch_rejects_empty_gaps_but_keeps_tangent_and_unknown_casters() {
        let view = Frustum::from_view_projection(Mat4::IDENTITY);
        let union = sphere(-3.).union(sphere(3.));
        assert_eq!(view.classify(union), Visibility::Intersecting);
        let select = |slots: &[BatchSlot]| {
            shadow_batch_submit(&view, union, slots, || {
                panic!("only fully inside batches check holes")
            })
        };
        let mut slots = [slot(-3.), slot(3.), slot(0.)];
        assert_eq!(select(&slots[..2]), None);
        assert_eq!(select(&slots), Some(MeshSubmit::Compacted));
        slots[2].bounds = Some(sphere(1.25));
        assert_eq!(select(&slots), Some(MeshSubmit::Compacted));
        slots[2].bounds = None;
        assert_eq!(select(&slots), Some(MeshSubmit::Compacted));
        slots[2].active_count = 0;
        assert_eq!(select(&slots), None);
    }

    #[test]
    fn shadow_batch_preserves_direct_draws_holes_and_bounded_fallback() {
        let view = Frustum::from_view_projection(Mat4::IDENTITY);
        let submit = |bounds, slots: &[BatchSlot], holes| {
            shadow_batch_submit(&view, bounds, slots, || holes)
        };
        assert_eq!(
            submit(sphere(0.), &[slot(0.)], false),
            Some(MeshSubmit::Direct)
        );
        assert_eq!(
            submit(sphere(0.), &[slot(0.)], true),
            Some(MeshSubmit::Compacted)
        );
        assert_eq!(submit(sphere(2.), &[slot(2.)], false), None);
        assert_eq!(
            submit(sphere(1.), &[slot(1.)], false),
            Some(MeshSubmit::Compacted)
        );
        let slots: Vec<_> = (0..=SHADOW_SLOT_LIMIT)
            .map(|i| slot(if i % 2 == 0 { -3. } else { 3. }))
            .collect();
        let union = sphere(-3.).union(sphere(3.));
        assert_eq!(submit(union, &slots[..SHADOW_SLOT_LIMIT], false), None);
        assert_eq!(submit(union, &slots, false), Some(MeshSubmit::Compacted));
    }

    #[test]
    fn shadow_batch_draw_and_compute_share_one_selection() {
        let source = include_str!("renderer_gpu_sync.rs");
        let batches = source
            .split_once("for &prototype in &self.shadow_batch_sources")
            .unwrap()
            .1
            .split_once("fn caster_settled")
            .unwrap()
            .0;
        assert_eq!(batches.matches("shadow_batch_submit(").count(), 1);
        assert_eq!(
            batches.matches("selection.compact_batches.push(").count(),
            1
        );
        assert_eq!(batches.matches("selection.batch_draws.push(").count(), 1);
        assert!(!batches.contains("frustum.classify("));
    }

    #[test]
    #[ignore = "full"]
    fn visibility_keeps_source_order_and_clears_previous_results() {
        let source: Vec<_> = (0..7374).rev().map(EntityId::test).collect();
        let mut draws = vec![EntityId::test(10000)];
        for n in [7374, 17, 2048, 0] {
            let visible = |id: EntityId| id.raw() % 3 == 1;
            collect_visible(&source[..n], &mut draws, visible);
            let expected: Vec<_> = source[..n]
                .iter()
                .copied()
                .filter(|&id| visible(id))
                .collect();
            assert_eq!(draws, expected);
        }
    }
}
