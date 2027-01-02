//! Sun shadow cascades: bundles, multi-draw planning and the shadow pass.
//!
//! Part of `impl Renderer`, split from `render/mod.rs` by topic.

use super::*;

/// The first sun cascade whose swaying casters (trees, bushes) go into
/// the static shadow cache as still: 2 by default (from 40 m on with the
/// default cascades), `ENGINE_SHADOW_STILL_SWAY_FROM=N` to compare (0 to 3;
/// 4 = never, the old way).
fn shadow_still_sway_from() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| crate::env::number("ENGINE_SHADOW_STILL_SWAY_FROM").unwrap_or(2))
}

/// See [`Renderer::lamp_layer_key`].
type LampLayerKey = (shadow::StaticShadowKey, Vec<(EntityId, u64)>, bool, bool);

impl Renderer {
    /// Record the shadow bundles whose casters changed, all at once on the
    /// frame's threads. A view's meshes are bundled per source group and
    /// its instance batches in one more bundle; only bundles whose own
    /// casters changed are recorded. Each reads only shared, unchanging
    /// renderer state and goes to its own place; all are done before any
    /// pass uses them.
    pub(super) fn prepare_shadow_bundles(
        &mut self,
        slots: &[usize],
        selections: &[ShadowCullSelection],
    ) {
        // (slot, group, draws, batches); `group` is the place in the
        // view's new group list (unused for batches).
        let mut jobs: Vec<(usize, usize, &[ShadowDraw], bool)> = Vec::new();
        let mut kept: Vec<Vec<Option<ShadowGroupBundle>>> = Vec::new();
        // Views whose mesh casters go out as multi-draws made anew.
        let mut multi_jobs: Vec<(usize, &[ShadowDraw])> = Vec::new();
        for (&slot, selection) in slots.iter().zip(selections) {
            let use_multi = self.multi_draw && selection.draws.len() >= SHADOW_MULTI_MIN_DRAWS;
            let view = &mut self.shadow_bundles[slot];
            let mut old: HashMap<u32, ShadowGroupBundle> = std::mem::take(&mut view.groups)
                .into_iter()
                .map(|g| (g.group, g))
                .collect();
            let mut list = Vec::new();
            if use_multi {
                if view
                    .multi
                    .as_ref()
                    .is_none_or(|m| m.draws != selection.draws)
                {
                    view.multi = None;
                    multi_jobs.push((slot, &selection.draws));
                }
            } else {
                view.multi = None;
                for run in selection.draws.chunk_by(|a, b| a.group == b.group) {
                    let reuse = old.remove(&run[0].group).filter(|g| g.draws == run);
                    if reuse.is_none() {
                        jobs.push((slot, list.len(), run, false));
                    }
                    list.push(reuse);
                }
            }
            kept.push(list);
            if view.batch_draws != selection.batch_draws {
                view.batch_draws.clone_from(&selection.batch_draws);
                view.batches = None;
                if !selection.batch_draws.is_empty() {
                    jobs.push((slot, 0, &selection.batch_draws, true));
                }
            }
        }
        let ctx = ShadowBundleCtx {
            device: &self.device,
            shadow: &self.shadow,
            gpu_meshes: &self.gpu_meshes,
            cutout_albedo: &self.cutout_albedo,
            gpu_instance_batches: &self.gpu_instance_batches,
        };
        let record = |&(slot, _, draws, batches): &(usize, usize, &[ShadowDraw], bool)| {
            ctx.record(slot, draws, batches)
        };
        let recorded: Vec<wgpu::RenderBundle> = if jobs.len() > 1 {
            crate::parallel::gpu::map(&jobs, record)
        } else {
            jobs.iter().map(record).collect()
        };
        let index: HashMap<usize, usize> = slots.iter().enumerate().map(|(i, &s)| (s, i)).collect();
        for ((slot, place, draws, batches), bundle) in jobs.into_iter().zip(recorded) {
            if batches {
                self.shadow_bundles[slot].batches = Some(bundle);
            } else {
                kept[index[&slot]][place] = Some(ShadowGroupBundle {
                    group: draws[0].group,
                    draws: draws.to_vec(),
                    bundle,
                });
            }
        }
        for (&slot, list) in slots.iter().zip(kept) {
            self.shadow_bundles[slot].groups = list
                .into_iter()
                .map(|g| g.expect("every shadow group is kept or recorded"))
                .collect();
        }
        let made: Vec<(usize, ShadowMulti)> = multi_jobs
            .into_iter()
            .map(|(slot, draws)| (slot, self.plan_shadow_multi(slot, draws)))
            .collect();
        for (slot, multi) in made {
            self.shadow_bundles[slot].multi = Some(multi);
        }
    }

    /// A shadow view's mesh casters as multi-draws: untextured casters
    /// first, then the alpha-tested ones, each grouped by texture and
    /// buffers in order of first appearance.
    pub(super) fn plan_shadow_multi(&self, slot: usize, draws: &[ShadowDraw]) -> ShadowMulti {
        type Key = (
            bool,
            Option<wgpu::BindGroup>,
            wgpu::Buffer,
            wgpu::Buffer,
            wgpu::Buffer,
            wgpu::IndexFormat,
            wgpu::Buffer,
        );
        // wgpu handles hash by their id, which never changes.
        #[allow(clippy::mutable_key_type)]
        let mut index: HashMap<Key, usize> = HashMap::default();
        let mut keys: Vec<Key> = Vec::new();
        let mut lists: Vec<Vec<DrawIndexedArgs>> = Vec::new();
        let mut rest: Vec<ShadowDraw> = Vec::new();
        let far = super::shadow_view_of(slot) == shadow::FAR_CASCADE;
        for cutout in [false, true] {
            for d in draws {
                let albedo = d.albedo.and_then(|tid| self.cutout_albedo.get(&tid));
                if albedo.is_some() != cutout {
                    continue;
                }
                if d.submit == MeshSubmit::Compacted {
                    rest.push(*d);
                    continue;
                }
                let g = self
                    .gpu_meshes
                    .get(&d.id)
                    .expect("shadow multi-draw caster is synced");
                let key: Key = (
                    cutout,
                    albedo.cloned(),
                    g.vertex_buf.clone(),
                    g.index_buf.clone(),
                    g.instance_buf.clone(),
                    g.index_format,
                    g.extras_buf.clone(),
                );
                let at = *index.entry(key.clone()).or_insert_with(|| {
                    keys.push(key);
                    lists.push(Vec::new());
                    keys.len() - 1
                });
                let indices = g.shadow_indices(far);
                lists[at].push(DrawIndexedArgs {
                    index_count: indices.len() as u32,
                    instance_count: g.instance_count as u32,
                    first_index: indices.start,
                    base_vertex: g.base_vertex,
                    first_instance: g.first_instance,
                });
            }
        }
        let stride = std::mem::size_of::<DrawIndexedArgs>() as u64;
        let mut args: Vec<DrawIndexedArgs> = Vec::new();
        let mut groups = Vec::new();
        for ((cutout, albedo, vertex, index, instances, index_format, extras), list) in
            keys.into_iter().zip(lists)
        {
            groups.push(ShadowMultiGroup {
                cutout,
                albedo,
                vertex,
                extras,
                index,
                index_format,
                instances,
                offset: args.len() as u64 * stride,
                count: list.len() as u32,
            });
            args.extend(list);
        }
        if args.is_empty() {
            args.push(DrawIndexedArgs::empty_range(0, 0, 0));
        }
        use wgpu::util::DeviceExt;
        let args = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("shadow-multi-draw-args"),
                contents: bytemuck::cast_slice(&args),
                usage: wgpu::BufferUsages::INDIRECT,
            });
        let rest = (!rest.is_empty()).then(|| {
            ShadowBundleCtx {
                device: &self.device,
                shadow: &self.shadow,
                gpu_meshes: &self.gpu_meshes,
                cutout_albedo: &self.cutout_albedo,
                gpu_instance_batches: &self.gpu_instance_batches,
            }
            .record(slot, &rest, false)
        });
        ShadowMulti {
            draws: draws.to_vec(),
            groups,
            args,
            rest,
        }
    }

    /// The shadow views (sun cascades, lamp layers), each in its own
    /// command buffer, recorded side by side on the frame's threads.
    ///
    /// Order is kept by construction: the commands `encoder` holds so far
    /// are closed into `recorded` first, then each view's buffer follows in
    /// view order, and `encoder` starts afresh for what comes after. The
    /// queue runs them in that order. Each view's instance cull (which
    /// shares buffers between views) is put in its own view's buffer, ahead
    /// of its pass, here on this thread; the threads only add the passes,
    /// reading renderer state that nothing changes meanwhile.
    pub(super) fn encode_shadow_pass(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        recorded: &mut Vec<wgpu::CommandBuffer>,
        sc: Scene<'_>,
        vw: &View,
    ) {
        let sun = vw.shadows().is_some();
        let lamp_views = self.shadow.lamps.frame_views.clone();
        let lamp_ignores = self.shadow.lamps.frame_ignores.clone();
        // What a layer without a lamp holds is followed no longer.
        self.shadow.lamps.clean[lamp_views.len()..].fill(None);
        if !sun && lamp_views.is_empty() {
            return;
        }
        // Characters cast into the near cascades only.
        let [near, _, far] = vw
            .shadows()
            .map_or([12.0, 40.0, 120.0], |s| s.cascade_end_m);
        const CASCADES: usize = shadow::CASCADE_COUNT;
        let focus = shadow::cascade_focus(vw.camera(), near);
        let view_focus = self.shadow.view_cascade_focus();
        // One frustum per view: the sun's cascades (when on), then lamp layers.
        let mut frustums: Vec<Frustum> = Vec::new();
        let mut slots: Vec<usize> = Vec::new();
        if sun {
            for cascade in (0..CASCADES).filter(|&c| self.shadow_draw[c]) {
                frustums.push(
                    self.shadow
                        .cascade_frustum(cascade, self.shadow_vp[cascade]),
                );
                slots.push(cascade);
            }
        }
        self.gpu_stats.shadow_cascades_drawn =
            self.shadow_draw.iter().filter(|d| **d).count() as u32 * u32::from(sun);
        // Lamp faces take turns (World::set_lamp_shadow_refresh); one whose
        // layer keeps its last map is not drawn.
        let every = shadow::refresh_override().unwrap_or(vw.lamp_shadow_refresh());
        let frame_no = self.frame_no;
        for (i, vp) in lamp_views.iter().enumerate() {
            if !self.shadow.lamps.due(i, *vp, frame_no, every) {
                continue;
            }
            frustums.push(Frustum::lamp(*vp));
            slots.push(CASCADES + i);
        }
        if frustums.is_empty() {
            return;
        }
        let mut t = crate::platform::time::Instant::now();
        // A wall hidden from the eye can still cast into a visible room.
        // Light frustums own mesh visibility. Explicitly unseen stays hidden.
        let light_scene = sc.every_room();
        let mut selections = self.select_shadow_culls(light_scene, vw, &frustums);
        let changed_statics = self.sync_shadow_scene(light_scene, vw);
        if !changed_statics.is_empty() {
            // Invalidate even faces not due in this frame.
            for (layer, vp) in lamp_views.iter().enumerate() {
                let view = Frustum::lamp(*vp);
                if self.passes_by(layer) {
                    continue; // all of these stand outside
                }
                let clean = &mut self.shadow.lamps.clean[layer];
                if changed_statics.iter().any(|b| view.intersects(*b)) {
                    *clean = None;
                }
            }
            for (c, gen) in self.static_caster_gen.iter_mut().enumerate() {
                let frustum = self.shadow.cascade_frustum(c, self.shadow_vp[c]).whole();
                if changed_statics.iter().any(|b| frustum.intersects(*b)) {
                    *gen += 1;
                }
            }
        }
        self.cpu_spans.mark("shadows.select", &mut t);
        let default_space = vw.living_in() == SpaceId::DEFAULT;
        let voxel_on = default_space && self.land_is_drawn();
        // Collect visible skinned casters per view up front so the static
        // cache knows whether a cached cascade has zero dynamic casters
        // (allowing the dynamic LoadOp::Load pass — and on repeated clean hits,
        // the depth copy itself — to be skipped completely).
        let skinned_per_view: Vec<Vec<EntityId>> = frustums
            .iter()
            .zip(&slots)
            .map(|(frustum, &slot)| {
                sc.animated()
                    .iter()
                    .map(|anim| (&anim.id, anim))
                    .filter(|(id, anim)| {
                        anim.space() == vw.living_in()
                            && !sc.not_drawn(**id)
                            && !self.veiled.contains(*id)
                    })
                    // A lamp's carrier does not block its own lamp.
                    .filter(|(id, _)| {
                        slot < CASCADES
                            || lamp_ignores.get(slot - CASCADES).copied().flatten() != Some(**id)
                    })
                    .filter(|(id, anim)| {
                        let t = anim.transform().w_axis.truncate();
                        // Not posed yet: nothing to draw this frame anyway.
                        let Some(bounds) = self.gpu_skinned.get(*id).map(|g| g.bounds) else {
                            return false;
                        };
                        if !frustum.intersects(bounds) {
                            return false;
                        }
                        // A caster outside a cascade's box cannot shade
                        // anything inside it: the box runs along the light.
                        slot >= CASCADES
                            || (slot == shadow::VIEW_CASCADE
                                && view_focus.is_some_and(|v| t.distance(v) <= far + 16.0))
                            || (slot < shadow::FAR_CASCADE && t.distance(focus) <= far + 16.0)
                    })
                    .map(|(id, _)| *id)
                    .collect()
            })
            .collect();
        // Sun cascades with the static cache: static casters (not changed
        // lately, not swaying) go to their own selection, drawn into the
        // cache layer only when it is out of date.
        let caching = sun && shadow_cache_env().unwrap_or(vw.shadow_cache());
        let mut uses = vec![ShadowCacheUse::Plain; slots.len()];
        let mut has_dynamics = vec![true; slots.len()];
        let mut still_sways = vec![false; slots.len()];
        let mut statics: Vec<(usize, ShadowCullSelection)> = Vec::new();
        if caching {
            let size = self.shadow.depth_texture.width();
            if self
                .shadow
                .static_cache
                .as_ref()
                .is_none_or(|c| c.texture.width() != size)
            {
                self.shadow.static_cache = Some(shadow::StaticShadowCache::new(&self.device, size));
            }
            let wind_active = vw.wind().abs() > 1e-4;
            for (i, &slot) in slots.iter().enumerate() {
                if slot >= CASCADES {
                    continue;
                }
                // Calm scenes (wind == 0) and far cascades (where sway is
                // sub-texel) cache swaying vegetation as still.
                let still_sway = !wind_active || slot >= shadow_still_sway_from();
                still_sways[i] = still_sway;
                let (fixed, moving) = self.split_static_casters(&selections[i], still_sway);
                let scene_static = self
                    .shadow_scene
                    .as_ref()
                    .map_or(0, |s| s.static_count(still_sway));
                let voxel_in_cascade =
                    voxel_on && (slot != shadow::FAR_CASCADE || !self.lands.is_empty());
                let has_static = !fixed.draws.is_empty()
                    || !fixed.batch_draws.is_empty()
                    || scene_static > 0
                    || voxel_in_cascade;
                // Copying a depth layer + LoadOp::Load breaks hardware fast-clear
                // Hi-Z for subsequent draws. In a windy near cascade dominated by
                // alpha-tested swaying forest batches with sparse static geometry,
                // drawing plain with LoadOp::Clear is faster on modern GPUs.
                let moving_sway_batches = if still_sway {
                    0
                } else {
                    moving
                        .batch_draws
                        .iter()
                        .filter(|d| {
                            self.gpu_instance_batches
                                .get(&d.id)
                                .is_some_and(|b| b.gpu.sways)
                        })
                        .count()
                };
                let worth_caching = has_static
                    && !(moving_sway_batches > 0
                        && scene_static < 32
                        && fixed.draws.len() < 32
                        && fixed.batch_draws.len() <= moving_sway_batches);
                let moving_mode = if still_sway {
                    shadow_scene::ViewMode::MovingNoSway
                } else {
                    shadow_scene::ViewMode::Moving
                };
                let scene_has_moving = self
                    .shadow_scene
                    .as_ref()
                    .is_some_and(|s| s.has_draws_for_mode(moving_mode));
                let has_dynamic = !moving.draws.is_empty()
                    || !moving.batch_draws.is_empty()
                    || !skinned_per_view[i].is_empty()
                    || (slot < shadow::FAR_CASCADE
                        && default_space
                        && self.crowd.has_shadow_casters(slot))
                    || scene_has_moving;
                let key = shadow::StaticShadowKey {
                    vp: self.shadow_vp[slot].to_cols_array().map(f32::to_bits),
                    epoch: self.static_shadow_epoch,
                    voxel_epoch: if voxel_in_cascade {
                        self.land_shadow_epoch()
                    } else {
                        u64::MAX
                    },
                    still_sway,
                    casters: caster_hash(&fixed, vw.living_in())
                        ^ self.static_caster_gen[slot].wrapping_mul(0x9E37_79B9_7F4A_7C15),
                };
                let cache = self
                    .shadow
                    .static_cache
                    .as_mut()
                    .expect("static shadow cache made above");
                let action = self.shadow_cache_policy.decide(
                    slot,
                    key,
                    worth_caching,
                    has_dynamic,
                    cache.keys[slot],
                    cache.active_clean[slot],
                );
                match action {
                    ShadowCacheUse::Plain => {
                        cache.active_clean[slot] = None;
                        self.gpu_stats.shadow_cache_plain += 1;
                    }
                    ShadowCacheUse::HitSkip => {
                        uses[i] = ShadowCacheUse::HitSkip;
                        has_dynamics[i] = false;
                        selections[i] = moving;
                        self.gpu_stats.shadow_cache_hits += 1;
                        self.gpu_stats.shadow_cache_skips += 1;
                    }
                    ShadowCacheUse::Hit => {
                        uses[i] = ShadowCacheUse::Hit;
                        has_dynamics[i] = has_dynamic;
                        selections[i] = moving;
                        cache.active_clean[slot] = (!has_dynamic).then_some(key);
                        self.gpu_stats.shadow_cache_hits += 1;
                    }
                    ShadowCacheUse::Miss => {
                        uses[i] = ShadowCacheUse::Miss;
                        has_dynamics[i] = has_dynamic;
                        selections[i] = moving;
                        cache.keys[slot] = Some(key);
                        cache.active_clean[slot] = (!has_dynamic).then_some(key);
                        self.gpu_stats.shadow_cache_fills += 1;
                        statics.push((i, fixed));
                    }
                }
            }
        } else {
            self.shadow.static_cache = None;
            self.shadow_cache_policy.reset_all();
        }
        // Bundles: every view's (moving) casters, and the static casters of
        // the cascades drawn into the cache this frame.
        // The live lamp array also contains the rain view. Reuse an
        // unchanged layer only while it contains *exclusively* static
        // geometry. A moving light or dynamic overlay always draws.
        let clean_scene = shadow_cache_env().unwrap_or(vw.shadow_cache());
        for (i, &slot) in slots.iter().enumerate() {
            let Some(layer) = super::lamp_layer_of(slot) else {
                continue;
            };
            self.gpu_stats.lamp_layers += 1;
            let previous = self.shadow.lamps.clean[layer].take();
            if !clean_scene || !skinned_per_view[i].is_empty() {
                continue;
            }
            let Some((key, riders, land, things)) =
                self.lamp_layer_key(layer, &frustums[i], &selections[i], vw)
            else {
                self.gpu_stats.lamp_layers_moving += 1;
                continue;
            };
            self.shadow.lamps.clean[layer] = Some(key);
            if !self.riders_hold(layer, &riders, previous == Some(key)) {
                self.gpu_stats.lamp_layers_land += u32::from(land);
                self.gpu_stats.lamp_layers_things += u32::from(things);
            } else {
                self.gpu_stats.lamp_layers_kept += 1;
                uses[i] = ShadowCacheUse::HitSkip;
                has_dynamics[i] = false;
            }
        }
        let mut bundle_slots = slots.clone();
        let mut bundle_selections: Vec<ShadowCullSelection> = Vec::new();
        bundle_selections.append(&mut selections);
        let mut static_compact: HashMap<usize, Vec<EntityId>> = HashMap::default();
        for (i, fixed) in statics {
            bundle_slots.push(STATIC_SHADOW_SLOT + slots[i]);
            static_compact.insert(i, fixed.compact_batches.clone());
            self.gpu_stats.indirect_draws += fixed
                .batch_draws
                .iter()
                .filter(|draw| draw.submit == MeshSubmit::Compacted)
                .count() as u32;
            bundle_selections.push(fixed);
        }
        self.prepare_shadow_bundles(&bundle_slots, &bundle_selections);
        self.cpu_spans.mark("shadows.bundles", &mut t);
        let selections = &bundle_selections[..slots.len()];
        if let Some(scene) = self.shadow_scene.as_mut() {
            let mut views: Vec<Option<(Frustum, shadow_scene::ViewMode)>> =
                vec![None; shadow_scene::MAX_VIEWS];
            for (i, &slot) in slots.iter().enumerate() {
                match uses[i] {
                    ShadowCacheUse::Plain => {
                        views[slot] = Some((frustums[i], shadow_scene::ViewMode::All));
                    }
                    ShadowCacheUse::HitSkip => {}
                    ShadowCacheUse::Hit | ShadowCacheUse::Miss => {
                        let moving_mode = if still_sways[i] {
                            shadow_scene::ViewMode::MovingNoSway
                        } else {
                            shadow_scene::ViewMode::Moving
                        };
                        if has_dynamics[i] && scene.has_draws_for_mode(moving_mode) {
                            views[slot] = Some((frustums[i], moving_mode));
                        }
                        if uses[i] == ShadowCacheUse::Miss {
                            let static_mode = if still_sways[i] {
                                shadow_scene::ViewMode::StaticWithSway
                            } else {
                                shadow_scene::ViewMode::Static
                            };
                            if scene.has_draws_for_mode(static_mode) {
                                views[STATIC_SHADOW_SLOT + slot] = Some((frustums[i], static_mode));
                            }
                        }
                    }
                }
            }
            scene.encode(&self.device, &self.queue, encoder, &views);
        }

        let new_encoder = |device: &wgpu::Device, label| {
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
        };
        let before = std::mem::replace(encoder, new_encoder(&self.device, "after-shadows"));
        recorded.push(before.finish());
        self.cpu_spans.mark("shadows.scene", &mut t);
        let mut views = Vec::new();
        if let Some(profiler) = self.gpu_profiler.as_ref() {
            profiler.shadow_cache_stats(gpu_profile::ShadowCacheFrameStats {
                hits: self.gpu_stats.shadow_cache_hits,
                skips: self.gpu_stats.shadow_cache_skips,
                fills: self.gpu_stats.shadow_cache_fills,
                plain: self.gpu_stats.shadow_cache_plain,
            });
            profiler.shadow_views(
                slots
                    .iter()
                    .zip(&uses)
                    .map(|(&slot, &used)| match super::lamp_layer_of(slot) {
                        None => ShadowViewKind::Cascade(slot),
                        Some(_) if used == ShadowCacheUse::HitSkip => ShadowViewKind::LampKept,
                        Some(_) => ShadowViewKind::Lamp,
                    })
                    .collect(),
            );
        }
        for (i, ((frustum, selection), &slot)) in
            frustums.iter().zip(selections).zip(&slots).enumerate()
        {
            let mut view_encoder = new_encoder(&self.device, "shadow-view");
            if i == 0 {
                if let Some(profiler) = self.gpu_profiler.as_ref() {
                    profiler.shadow_view_stamp(&mut view_encoder, 0);
                }
            }
            if uses[i] != ShadowCacheUse::HitSkip {
                // A cache miss also draws the static batches: cull them too.
                let mut compact = selection.compact_batches.clone();
                if let Some(more) = static_compact.get(&i) {
                    compact.extend_from_slice(more);
                }
                self.dispatch_instance_cull(
                    &mut view_encoder,
                    frustum,
                    &compact,
                    if slot == shadow::FAR_CASCADE {
                        CullView::ShadowFar
                    } else {
                        CullView::Shadow
                    },
                    None,
                    None,
                );
            }
            self.gpu_stats.indirect_draws += u32::try_from(
                selection
                    .batch_draws
                    .iter()
                    .filter(|draw| draw.submit == MeshSubmit::Compacted)
                    .count(),
            )
            .expect("shadow indirect draw count exceeds u32");
            // Voxel ground is static: drawn with the static casters when the
            // cache is used, so not again on a hit.
            // Not into the far cascade: land far off is height-marched. (Lands
            // set down in the world are not.)
            let voxel = (voxel_on
                && !matches!(uses[i], ShadowCacheUse::Hit | ShadowCacheUse::HitSkip))
            .then(|| {
                let mut draws = self.land_draws(|b, relief| frustum.intersects_land(b, relief));
                if slot == shadow::FAR_CASCADE {
                    draws.own.clear();
                }
                draws
            });
            views.push((
                i,
                slot,
                uses[i],
                has_dynamics[i],
                view_encoder,
                skinned_per_view[i].clone(),
                voxel,
            ));
        }
        self.cpu_spans.mark("shadows.views", &mut t);
        let this = &*self;
        let views: Vec<ShadowViewWork<'_>> = views
            .into_iter()
            .map(
                |(index, slot, cache, has_dynamic, encoder, skinned, voxel)| ShadowViewWork {
                    index,
                    slot,
                    cache,
                    has_dynamic,
                    encoder,
                    skinned: skinned
                        .iter()
                        .filter_map(|id| this.posed_skin(id))
                        .collect(),
                    voxel,
                },
            )
            .collect();
        let record = |work: ShadowViewWork<'_>| -> wgpu::CommandBuffer {
            let ShadowViewWork {
                index,
                slot,
                cache,
                has_dynamic,
                mut encoder,
                skinned,
                voxel,
            } = work;
            // Clean cache hit with zero dynamic casters: live layer already
            // holds the exact depth map — zero copy, zero render pass!
            if cache == ShadowCacheUse::HitSkip {
                if let Some(profiler) = this.gpu_profiler.as_ref() {
                    profiler.shadow_view_stamp(&mut encoder, index + 1);
                }
                return encoder.finish();
            }
            let (target, view_bind) = match super::lamp_layer_of(slot) {
                None => (
                    &this.shadow.layer_views[slot],
                    &this.shadow.cascade_binds[slot],
                ),
                Some(layer) => (
                    &this.shadow.lamps.layer_views[layer],
                    &this.shadow.lamps.layer_binds[layer],
                ),
            };
            let draw_voxel = |pass: &mut wgpu::RenderPass<'_>| {
                if let Some(draws) = voxel.as_ref() {
                    pass.set_pipeline(&this.shadow.voxel_pipeline);
                    pass.set_bind_group(0, view_bind, &[]);
                    this.draw_lands(pass, draws, false);
                }
            };
            let depth_pass = |encoder: &'_ mut wgpu::CommandEncoder,
                              view: &wgpu::TextureView,
                              load: wgpu::LoadOp<f32>,
                              label: &'static str| {
                encoder
                    .begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some(label),
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view,
                            depth_ops: Some(wgpu::Operations {
                                load,
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        occlusion_query_set: None,
                        timestamp_writes: None,
                    })
                    .forget_lifetime()
            };
            let mut load = wgpu::LoadOp::Clear(1.0);
            if cache != ShadowCacheUse::Plain {
                let cached = this
                    .shadow
                    .static_cache
                    .as_ref()
                    .expect("static shadow cache in use");
                if cache == ShadowCacheUse::Miss {
                    // The static casters into the cache layer first.
                    let mut pass = depth_pass(
                        &mut encoder,
                        &cached.views[slot],
                        wgpu::LoadOp::Clear(1.0),
                        "shadow-csm-static",
                    );
                    if let Some(scene) = this.shadow_scene.as_ref() {
                        draw_shadow_scene(
                            &mut pass,
                            scene,
                            STATIC_SHADOW_SLOT + slot,
                            &this.shadow,
                            view_bind,
                        );
                    }
                    let view = &this.shadow_bundles[STATIC_SHADOW_SLOT + slot];
                    if let Some(multi) = view.multi.as_ref() {
                        multi.encode(&mut pass, &this.shadow, view_bind);
                    }
                    pass.execute_bundles(
                        view.groups
                            .iter()
                            .map(|g| &g.bundle)
                            .chain(view.batches.as_ref()),
                    );
                    draw_voxel(&mut pass);
                    drop(pass);
                }
                shadow::copy_layer(
                    &mut encoder,
                    &cached.texture,
                    &this.shadow.depth_texture,
                    slot as u32,
                );
                if !has_dynamic {
                    if let Some(profiler) = this.gpu_profiler.as_ref() {
                        profiler.shadow_view_stamp(&mut encoder, index + 1);
                    }
                    return encoder.finish();
                }
                load = wgpu::LoadOp::Load;
            }
            let mut pass = depth_pass(
                &mut encoder,
                target,
                load,
                if slot < CASCADES {
                    "shadow-csm"
                } else {
                    "shadow-lamp"
                },
            );
            if let Some(scene) = this.shadow_scene.as_ref() {
                draw_shadow_scene(&mut pass, scene, slot, &this.shadow, view_bind);
            }
            let view = &this.shadow_bundles[slot];
            if let Some(multi) = view.multi.as_ref() {
                multi.encode(&mut pass, &this.shadow, view_bind);
            }
            pass.execute_bundles(
                view.groups
                    .iter()
                    .map(|g| &g.bundle)
                    .chain(view.batches.as_ref()),
            );
            if cache == ShadowCacheUse::Plain {
                draw_voxel(&mut pass);
            }
            if !skinned.is_empty() {
                // A sun cascade's texel decides how coarse a character may be
                // drawn into it; lamp faces take the main view's level.
                let texel = if slot < CASCADES {
                    this.shadow.cascade_texel(slot)
                } else {
                    None
                };
                // Solid submeshes stay on the fast depth-only pipeline; cutout
                // submeshes (hair cards, lashes, torn cloth) discard alpha < 0.35
                // so transparent card regions never cast solid rectangular shadows.
                let cutout_pipe = this.shadow.skinned_cutout_pipeline.as_ref();
                let mut active_cutout: Option<bool> = None;
                for gpu in skinned {
                    let level = match texel {
                        Some(texel) => skinned::skin_level(texel),
                        None => this.skin_level_of(gpu.bounds),
                    };
                    pass.set_vertex_buffer(1, gpu.instance_buf.slice(..));
                    for mesh in &gpu.meshes {
                        let want_cutout = !mesh.solid && cutout_pipe.is_some();
                        if active_cutout != Some(want_cutout) {
                            if want_cutout {
                                pass.set_pipeline(cutout_pipe.expect("checked above"));
                            } else {
                                pass.set_pipeline(&this.shadow.skinned_pipeline);
                            }
                            pass.set_bind_group(0, view_bind, &[]);
                            active_cutout = Some(want_cutout);
                        }
                        pass.set_vertex_buffer(0, gpu.deformed_cur_slice(mesh));
                        if want_cutout {
                            pass.set_vertex_buffer(2, mesh.vertex_buf.slice(..));
                            pass.set_bind_group(1, &mesh.albedo_bind, &[]);
                        }
                        pass.set_index_buffer(mesh.index_buf.slice(..), mesh.index_format);
                        pass.draw_indexed(mesh.level(level), 0, 0..1);
                    }
                }
            }
            if slot < shadow::FAR_CASCADE && default_space {
                this.crowd.draw_shadow(&mut pass, view_bind, slot);
            }
            drop(pass);
            if let Some(profiler) = this.gpu_profiler.as_ref() {
                profiler.shadow_view_stamp(&mut encoder, index + 1);
            }
            encoder.finish()
        };
        // The buffers come back in the views' order whatever thread finished first.
        let buffers: Vec<wgpu::CommandBuffer> = crate::parallel::gpu::map_vec(views, record);
        recorded.extend(buffers);
        self.cpu_spans.mark("shadows.record", &mut t);
    }

    /// Whether all that does not ride along with the lamp of layer `layer` only
    /// passes by: the lamp is in a room of something under way. A tower it
    /// flies past casts nothing into that room, so it asks for no new map.
    fn passes_by(&self, layer: usize) -> bool {
        (self.shadow.lamps.frame_rides[layer])
            .is_some_and(|r| r.indoors && self.carried.under_way(r.carrier, self.frame_no))
    }

    /// What lamp layer `layer` holds once it is drawn, and what casts into it
    /// of those that ride along with its lamp, if that stays right
    /// until the key changes; none while something in `view` moves. Beside it
    /// whether land, and whether things that do not ride along with the
    /// lamp, cast into the view (for the frame log).
    ///
    /// Of a lamp that moves along with a carrier, such as one in a ship, the
    /// key tells its view and its casters in the carrier's own metres: a ship
    /// under way keeps the shadows of its rooms, whatever it flies past.
    fn lamp_layer_key(
        &self,
        layer: usize,
        view: &Frustum,
        casters: &ShadowCullSelection,
        vw: &View,
    ) -> Option<LampLayerKey> {
        let calm = vw.wind().abs() <= 1e-4;
        let world_view = self.shadow.lamps.frame_views[layer];
        let ride = self.shadow.lamps.frame_rides[layer];
        let passes_by = self.passes_by(layer);
        let rides = |id| self.carried.moved_aboard(id, ride?.carrier);
        let aboard = |id: EntityId, sways: bool| {
            let moved = rides(id)?;
            (calm || !sways).then_some(moved)
        };
        let mut riders = Vec::new();
        // Whether something that does not ride along casts into the view.
        let mut outside = false;
        if let Some(scene) = &self.shadow_scene {
            for id in scene.moving(view, calm) {
                if passes_by && rides(id).is_none() {
                    continue;
                }
                let sways = self.gpu_meshes.get(&id).is_some_and(|g| g.sways);
                riders.push((id, aboard(id, sways)?));
            }
            outside |= ride.is_some() && !passes_by && scene.stands_in(view, calm);
        }
        let sways = |batch: bool, id: &EntityId| match batch {
            true => (self.gpu_instance_batches.get(id)).is_some_and(|b| b.gpu.sways),
            false => self.gpu_meshes.get(id).is_some_and(|g| g.sways),
        };
        let mut fixed = 0u64;
        for (draws, batch) in [(&casters.draws, false), (&casters.batch_draws, true)] {
            for d in draws {
                // (A list of very many places is drawn without asking this.)
                let reaches = |b: &GpuInstanceBatch| b.slots.iter().any(|s| s.may_cast_into(view));
                if batch && !self.gpu_instance_batches.get(&d.id).is_some_and(reaches) {
                    continue;
                }
                if passes_by && rides(d.id).is_none() {
                    continue;
                }
                let sways = sways(batch, &d.id);
                if let Some(moved) = aboard(d.id, sways) {
                    riders.push((d.id, moved));
                } else if self.caster_settled(d.id) && (calm || !sways) {
                    outside = true;
                    fixed = fixed.wrapping_add(hash_of(&(d.id, d.albedo)));
                } else {
                    return None;
                }
            }
        }
        let land = !passes_by && vw.living_in() == SpaceId::DEFAULT && self.land_is_drawn() && {
            let land = self.land_draws(|b, relief| view.intersects_land(b, relief));
            !land.own.is_empty() || land.placed.iter().any(|l| !l.is_empty())
        };
        let things = outside;
        outside |= land;
        let bits = |m: glam::Mat4| m.to_cols_array().map(f32::to_bits);
        // The world stands still for a carrier only while that does too.
        let held = ride.map(|r| (r.carrier, outside.then(|| bits(world_view))));
        let key = shadow::StaticShadowKey {
            vp: bits(ride.map_or(world_view, |r| r.view)),
            epoch: self.lamp_shadow_epoch,
            voxel_epoch: if land {
                self.land_shadow_epoch()
            } else {
                u64::MAX
            },
            still_sway: calm,
            casters: hash_of(&(vw.living_in(), held, fixed, passes_by)),
        };
        Some((key, riders, land, things))
    }

    /// Whether lamp layer `layer` still shows what stands aboard with its
    /// lamp (see [`super::carried::Riders`]); `same`: and all else is as it was.
    fn riders_hold(&mut self, layer: usize, now: &[(EntityId, u64)], same: bool) -> bool {
        let lamps = &mut self.shadow.lamps;
        let riders = &mut lamps.riders[layer];
        if !same {
            riders.clear();
        }
        let carrier = lamps.frame_rides[layer].map(|r| r.carrier);
        let (carried, batches) = (&self.carried, &self.gpu_instance_batches);
        let scene = self.shadow_scene.as_ref();
        let held = riders.hold(now, |id, moved| {
            carrier.is_some_and(|c| carried.moved_aboard(id, c) == Some(moved))
                && match batches.get(&id) {
                    Some(batch) => batch.slots.iter().any(|s| s.active_count != 0),
                    None => scene.is_some_and(|s| s.casts(id)),
                }
        });
        held && same
    }

    /// Split a cascade's casters into static ones (unchanged for
    /// `STATIC_SHADOW_SETTLE` frames, not swaying in the wind) and moving
    /// ones. Order within each part is kept.
    pub(super) fn split_static_casters(
        &self,
        selection: &ShadowCullSelection,
        still_sway: bool,
    ) -> (ShadowCullSelection, ShadowCullSelection) {
        let settled = |id: &EntityId| {
            self.moved_at
                .get(id)
                .is_none_or(|&at| self.frame_no.saturating_sub(at) > STATIC_SHADOW_SETTLE)
        };
        let mesh_static = |d: &ShadowDraw| {
            settled(&d.id)
                && self
                    .gpu_meshes
                    .get(&d.id)
                    .is_some_and(|g| still_sway || !g.sways)
        };
        let batch_static = |id: &EntityId| {
            settled(id)
                && self
                    .gpu_instance_batches
                    .get(id)
                    .is_some_and(|b| still_sway || !b.gpu.sways)
        };
        let empty = || ShadowCullSelection {
            draws: Vec::new(),
            batch_draws: Vec::new(),
            compact_batches: Vec::new(),
        };
        let (mut fixed, mut moving) = (empty(), empty());
        for d in &selection.draws {
            if mesh_static(d) {
                fixed.draws.push(*d);
            } else {
                moving.draws.push(*d);
            }
        }
        for d in &selection.batch_draws {
            if batch_static(&d.id) {
                fixed.batch_draws.push(*d);
            } else {
                moving.batch_draws.push(*d);
            }
        }
        for id in &selection.compact_batches {
            if batch_static(id) {
                fixed.compact_batches.push(*id);
            } else {
                moving.compact_batches.push(*id);
            }
        }
        (fixed, moving)
    }

    pub fn size(&self) -> PhysicalSize<u32> {
        self.size
    }
}
