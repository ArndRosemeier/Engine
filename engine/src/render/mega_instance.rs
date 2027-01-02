//! Mega-buffer GPU-driven indirect instancing for opaque instanced prop batches.
//!
//! Instead of fragmenting opaque instanced props across `InstanceArena` pages
//! and issuing separate `draw_indexed_indirect` / per-texture `multi_draw` calls
//! with per-frame CPU visibility loops and pack passes:
//!
//! - Every eligible opaque instanced batch owns a contiguous slice in one
//!   unified GPU source instance mega-buffer (`src_buf`), allocated with
//!   [`RangeAlloc`] and patched incrementally when streamed tiles load, unload,
//!   or update their LODs. Growing the mega-buffer copies existing batches on
//!   the GPU (`copy_buffer_to_buffer`) so unrelated tiles are never re-uploaded.
//! - Batch descriptors (`MegaBatchDesc`) stay GPU-resident in multi-draw bucket
//!   order: solid batches first (grouped by geometry arena page so the solid
//!   depth prepass collapses every texture onto one `depth_prepass_solid`
//!   multi-draw per page), followed by cutout / LOD-fading batches (grouped by
//!   geometry page and material/bindless bucket).
//! - One GPU compute pass (`reset` + single `compact` dispatch, frustum-only or
//!   frustum + Hi-Z occlusion) tests all active instances, drops hidden-room
//!   batches and dead padding slots, stamps the bindless material-table slot on
//!   the fly, compacts surviving `InstanceRaw` rows into one shared output
//!   buffer (`dst_buf`), and writes `DrawIndexedIndirectArgs` directly in bucket
//!   order (`first_instance = out_base`) — no separate pack pass required.

use super::frustum::Frustum;
use super::geometry::RangeAlloc;
use super::instance_cull::{ActiveInstanceRange, INDIRECT_STRIDE, WORKGROUP};
use super::{GroupArgs, MultiGroup, MultiPipe};
use crate::fast_map::{HashMap, HashSet};
use crate::mesh::InstanceRaw;
use crate::portal::SpaceId;
use crate::render::gpu_kit as kit;
use crate::world::EntityId;
use bytemuck::{Pod, Zeroable};

/// Initial instance slots in the unified mega-buffer (16 384 × 96 B = 1.5 MiB).
pub(crate) const INITIAL_MEGA_INSTANCES: u32 = 16 * 1024;
/// WebGPU maximum workgroups per single dispatch along X.
const MAX_GROUPS: u32 = 65_535;
const INSTANCE_SIZE: u64 = std::mem::size_of::<InstanceRaw>() as u64;

/// Whether mega-buffer GPU-driven instancing is switched off
/// (`ENGINE_MEGA_INSTANCES=0`).
pub(crate) fn disabled_by_env() -> bool {
    !crate::env::flag("ENGINE_MEGA_INSTANCES", true)
}

/// What, when unchanged (and no batch was patched), means the GPU descriptor
/// and job tables need zero CPU work or GPU uploads this frame.
///
/// The first three say which batches there are and how they draw: a change
/// asks for a new layout. `space` only says which of them are
/// in view: a change asks for new jobs ([`MegaInstances::need`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct MegaStamp {
    pub full_syncs: u64,
    pub materials_synced: u64,
    pub table_version: u64,
    pub space: SpaceId,
}

impl MegaStamp {
    /// The part a layout is made from.
    fn layout(&self) -> (u64, u64, u64) {
        (self.full_syncs, self.materials_synced, self.table_version)
    }
}

/// What the tables need before this frame's draws: the least that brings
/// them up to date. Only [`MegaInstances::need`] decides it, from what
/// changed; nobody outside can ask for more.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Need {
    Nothing,
    /// Some batches draw other ranges than before
    /// ([`MegaInstances::sync_changed`]): only those are read; every other
    /// batch keeps the jobs it has.
    Ranges,
    /// What is in view changed, another space or other rooms
    /// ([`MegaInstances::sync_ranges_only`]): every batch is read once for
    /// new jobs, and the drawn buckets are picked again.
    Jobs,
    /// Order, descriptors, buckets and jobs
    /// ([`MegaInstances::sync_layout`]): every batch is sorted and uploaded.
    Layout,
}

/// One batch's contiguous slice in the unified source/output mega-buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MegaSlice {
    pub base: u32,
    pub capacity: u32,
}

/// One live slice that a repack moves to a new place in fresh buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SliceMove {
    pub from: u32,
    pub to: u32,
    pub len: u32,
}

/// What the backing buffers must do after [`MegaPool::allocate_or_resize`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PoolChange {
    /// The slice fit in the buffers as they are.
    Fits,
    /// The buffers grow to this many instances; every slice keeps its place.
    Grow(u32),
    /// Growing at the end would pass the device's binding limit, so every live
    /// slice is packed tightly into fresh buffers of `capacity` instances.
    Repack {
        capacity: u32,
        moves: Vec<SliceMove>,
    },
}

/// Pure CPU slice allocator for the unified instance mega-buffer (unit-tested
/// independently of GPU buffers).
#[derive(Debug)]
pub(crate) struct MegaPool {
    alloc: RangeAlloc,
    slices: HashMap<EntityId, MegaSlice>,
    /// Most instances one buffer may hold: the device's storage binding and
    /// buffer size limits. Growth never passes it.
    max_capacity: u64,
    /// Instances held by all slices together.
    live: u64,
}

/// Instances a pool of `capacity` grows to: small pools double, big ones
/// (tens of megabytes, and there are two buffers of them) add a quarter.
fn grown(capacity: u64) -> u64 {
    capacity + (capacity / 4).max(capacity.min(1 << 16))
}

impl MegaPool {
    pub fn new(initial_capacity: u32, max_capacity: u32) -> Self {
        let max_capacity = u64::from(max_capacity.max(1));
        Self {
            alloc: RangeAlloc::new(u64::from(initial_capacity.max(1)).min(max_capacity)),
            slices: HashMap::default(),
            max_capacity,
            live: 0,
        }
    }

    #[cfg(test)]
    pub fn capacity(&self) -> u32 {
        u32::try_from(self.alloc.capacity).expect("mega instance pool capacity exceeds u32")
    }

    pub fn len(&self) -> usize {
        self.slices.len()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.slices.is_empty()
    }

    pub fn slice(&self, id: EntityId) -> Option<MegaSlice> {
        self.slices.get(&id).copied()
    }

    /// Allocate or resize `id`'s contiguous slice to hold at least `capacity`
    /// instances. Reuses the existing slice in place when its capacity already
    /// matches `capacity`. When the free space is too broken up, the backing
    /// buffers grow ([`grown`]) or, where growing would pass the
    /// device limit, every slice is repacked tightly. `None` (and nothing
    /// changed) when all slices together cannot fit under the limit.
    pub fn allocate_or_resize(
        &mut self,
        id: EntityId,
        capacity: u32,
    ) -> Option<(MegaSlice, PoolChange)> {
        let wanted = u64::from(capacity.max(1));
        let existing = self.slices.get(&id).copied();
        if let Some(existing) = existing {
            if u64::from(existing.capacity) == wanted {
                return Some((existing, PoolChange::Fits));
            }
        }
        let others = self.live - existing.map_or(0, |s| u64::from(s.capacity));
        if others + wanted > self.max_capacity {
            return None;
        }
        if existing.is_some() {
            self.remove(id);
        }
        let (range, change) = match self.alloc.alloc(wanted) {
            Some(r) => (r, PoolChange::Fits),
            None if self.alloc.capacity + wanted <= self.max_capacity => {
                let new_cap = grown(self.alloc.capacity)
                    .max(self.alloc.capacity + wanted)
                    .min(self.max_capacity);
                self.alloc.grow(new_cap);
                let r = self
                    .alloc
                    .alloc(wanted)
                    .expect("grown mega pool holds requested slice");
                (r, PoolChange::Grow(to_u32(new_cap)))
            }
            None => {
                let new_cap = grown(others + wanted)
                    .max(self.alloc.capacity)
                    .min(self.max_capacity);
                let moves = self.repack(new_cap);
                let r = self
                    .alloc
                    .alloc(wanted)
                    .expect("repacked mega pool holds requested slice");
                (
                    r,
                    PoolChange::Repack {
                        capacity: to_u32(new_cap),
                        moves,
                    },
                )
            }
        };
        let slice = MegaSlice {
            base: to_u32(range.start),
            capacity: to_u32(wanted),
        };
        self.slices.insert(id, slice);
        self.live += wanted;
        Some((slice, change))
    }

    /// Lay every slice out from 0 in its current order, in a pool of
    /// `capacity` instances; returns where each one moved from and to.
    fn repack(&mut self, capacity: u64) -> Vec<SliceMove> {
        let mut order: Vec<(EntityId, MegaSlice)> =
            self.slices.iter().map(|(id, s)| (*id, *s)).collect();
        order.sort_by_key(|(_, s)| s.base);
        let mut moves = Vec::with_capacity(order.len());
        let mut cursor = 0u32;
        for (id, slice) in order {
            moves.push(SliceMove {
                from: slice.base,
                to: cursor,
                len: slice.capacity,
            });
            self.slices.insert(
                id,
                MegaSlice {
                    base: cursor,
                    capacity: slice.capacity,
                },
            );
            cursor += slice.capacity;
        }
        self.alloc = RangeAlloc::new(capacity);
        if cursor > 0 {
            self.alloc
                .alloc(u64::from(cursor))
                .expect("repacked slices fit the new pool");
        }
        moves
    }

    /// Release `id`'s slice back to the pool for coalesced reuse.
    pub fn remove(&mut self, id: EntityId) -> Option<MegaSlice> {
        let slice = self.slices.remove(&id)?;
        self.alloc
            .release(u64::from(slice.base)..u64::from(slice.base) + u64::from(slice.capacity));
        self.live -= u64::from(slice.capacity);
        Some(slice)
    }

    /// Retain only batches in `keep`, freeing all others. Returns `true` if any
    /// batch was removed.
    pub fn retain_only(&mut self, keep: &HashSet<EntityId>) -> bool {
        let gone: Vec<EntityId> = self
            .slices
            .keys()
            .copied()
            .filter(|id| !keep.contains(id))
            .collect();
        if gone.is_empty() {
            return false;
        }
        for id in gone {
            self.remove(id);
        }
        true
    }

    /// Drop all slices while preserving the current buffer capacity.
    pub fn clear(&mut self) {
        self.slices.clear();
        self.live = 0;
        self.alloc = RangeAlloc::new(self.alloc.capacity);
    }
}

/// Pipeline kind for a mega-buffer multi-draw bucket (mirrors [`MultiPipe`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum MegaPipe {
    SolidPrepass,
    Plain,
    Bindless,
}

impl From<MegaPipe> for MultiPipe {
    fn from(p: MegaPipe) -> Self {
        match p {
            MegaPipe::SolidPrepass => MultiPipe::SolidPrepass,
            MegaPipe::Plain => MultiPipe::Plain,
            MegaPipe::Bindless => MultiPipe::Bindless,
        }
    }
}

/// Pure CPU description of one eligible opaque instanced batch entering
/// [`plan_mega_layout`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MegaBatchInput {
    /// Nearest extent at layout build, ordered only within a material run.
    pub near_m: u32,
    pub id: EntityId,
    /// True when guaranteed never to discard in `fs_depth` while no instance
    /// fades (solid mesh + opaque albedo texture).
    pub solid_depth: bool,
    /// True while an instance is see-through (a level of detail fading over).
    /// It changes from frame to frame, so it has no say in the order: see
    /// [`MegaLayoutPlan::set_fading`].
    pub fading: bool,
    /// True when drawn through the texture-array material table.
    pub bindless: bool,
    /// 0 for bindless, or albedo texture key for plain.
    pub bind_key: u64,
    /// Geometry arena page index (`GpuGeometry::page`).
    pub geom_page: u32,
    /// Material-table slot stamped onto compacted instances when `bindless`.
    pub material_slot: u32,
    /// True when the batch is in the live space and not hidden by room culling.
    pub visible: bool,
    /// Local bounding sphere centre & radius.
    pub centre: [f32; 3],
    pub radius: f32,
    pub half: [f32; 3],
    pub index_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    /// First instance slot in `src_buf` / `dst_buf`.
    pub mega_base: u32,
    /// The batch of its next coarser level ([`Detail::Coarser`]).
    pub coarser: Option<EntityId>,
}

/// How fine a view's models are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Detail {
    /// The levels the main view has chosen.
    Main,
    /// Each one level coarser, in a picture much smaller than the main view.
    Coarser,
}

/// A contiguous range of sorted batches that issue as ONE
/// `multi_draw_indexed_indirect` call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MegaBucketSpan {
    pub pipe: MegaPipe,
    pub bind_key: u64,
    pub geom_page: u32,
    /// First draw slot in `args_buf`.
    pub start: u32,
    /// Number of consecutive draws in this multi-draw call.
    pub count: u32,
    /// Index of the representative batch in the sorted order (for GPU handles).
    pub first_batch: usize,
}

/// Uniform parameters for one mega-instance cull dispatch (144 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct MegaCullParams {
    pub planes: [[f32; 4]; 6],
    pub batch_count: u32,
    pub job_count: u32,
    pub group_base: u32,
    pub phase: u32,
    /// How the land curves, and the eye (`Frustum::curve_raw`).
    pub curve: [[f32; 4]; 2],
}

/// GPU-resident descriptor for one opaque instanced batch, stored in bucket
/// order so slot `i` matches `draws[i]` directly (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct MegaBatchDesc {
    pub half: [f32; 3],
    _align: f32,
    pub centre: [f32; 3],
    pub radius: f32,
    pub index_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub out_base: u32,
    pub material_slot: u32,
    pub visible: u32,
    pub stamp_material: u32,
    pub _pad: u32,
}

/// One active range of instances inside `src_buf`, sorted by ascending
/// `group_start` so compute workgroups locate their job via binary search
/// (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub(crate) struct MegaJobRaw {
    pub source: u32,
    pub count: u32,
    pub batch_idx: u32,
    pub group_start: u32,
}

/// What decides which multi-draws a batch joins.
#[derive(Clone, Copy, Debug, PartialEq)]
struct BatchKind {
    solid_depth: bool,
    fading: bool,
    bindless: bool,
    bind_key: u64,
    geom_page: u32,
}

impl BatchKind {
    /// Whether both are drawn with the same things bound.
    fn goes_with(&self, other: &Self) -> bool {
        (self.bindless, self.bind_key, self.geom_page)
            == (other.bindless, other.bind_key, other.geom_page)
    }

    fn pipe(&self, solid_prepass: bool) -> (MegaPipe, u64) {
        if solid_prepass && self.solid_depth && !self.fading {
            (MegaPipe::SolidPrepass, 0)
        } else if self.bindless {
            (MegaPipe::Bindless, self.bind_key)
        } else {
            (MegaPipe::Plain, self.bind_key)
        }
    }
}

/// The runs of neighbours in `kinds` that draw as one.
fn buckets(kinds: &[BatchKind], solid_prepass: bool) -> Vec<MegaBucketSpan> {
    let mut out: Vec<MegaBucketSpan> = Vec::new();
    for (slot, kind) in kinds.iter().enumerate() {
        let (pipe, bind_key) = kind.pipe(solid_prepass);
        match out.last_mut() {
            Some(last)
                if last.pipe == pipe
                    && last.bind_key == bind_key
                    && last.geom_page == kind.geom_page =>
            {
                last.count += 1;
            }
            _ => out.push(MegaBucketSpan {
                pipe,
                bind_key,
                geom_page: kind.geom_page,
                start: slot as u32,
                count: 1,
                first_batch: slot,
            }),
        }
    }
    // A fading batch stands among the solid ones: drawn after them all, it
    // costs a draw of its own but no change of pipeline to and fro.
    out.sort_by_key(|span| span.pipe != MegaPipe::SolidPrepass);
    out
}

/// Pure CPU output of [`plan_mega_layout`].
#[derive(Clone, Debug, Default)]
pub(crate) struct MegaLayoutPlan {
    /// Sorted prototype IDs matching `descs` and `draws[0..N]`.
    pub order: Vec<EntityId>,
    /// Where each batch stands in `order`.
    slot_of: HashMap<EntityId, u32>,
    pub descs: Vec<MegaBatchDesc>,
    /// Beside `descs`.
    kinds: Vec<BatchKind>,
    /// The slot each batch takes its mesh from in a [`Detail::Coarser`] view:
    /// its own where the coarser one goes out in another multi-draw.
    coarser: Vec<u32>,
    pub jobs: Vec<MegaJobRaw>,
    pub total_groups: u32,
    pub total_instances: u64,
    /// Batches that are visible and have at least one active instance range.
    pub active_batches: u32,
    /// Multi-draw buckets for the depth prepass with `depth_prepass_solid` on.
    pub prepass_solid_buckets: Vec<MegaBucketSpan>,
    /// Multi-draw buckets for the world pass (and prepass with solid prepass off).
    pub world_buckets: Vec<MegaBucketSpan>,
    /// Every bucket of the two passes, drawn or not, in draw order. The
    /// lists above are picked from these ([`Self::pick_drawn`]), so a batch
    /// that goes empty or comes back costs no new layout.
    pub all_prepass_solid_buckets: Vec<MegaBucketSpan>,
    pub all_world_buckets: Vec<MegaBucketSpan>,
}

/// Sort opaque instanced batches into contiguous multi-draw buckets, build the
/// GPU descriptor and workgroup job tables, and collapse both solid depth
/// prepass and world pass buckets.
pub(crate) fn plan_mega_layout<'a>(
    inputs: &[MegaBatchInput],
    ranges_of: impl Fn(EntityId) -> &'a [ActiveInstanceRange],
) -> MegaLayoutPlan {
    if inputs.is_empty() {
        return MegaLayoutPlan::default();
    }
    let mut indices: Vec<usize> = (0..inputs.len()).collect();
    // Primary: solid batches first so all solid batches on each geometry arena
    // page form ONE contiguous run for `depth_prepass_solid` (but for those
    // that fade just now).
    // Secondary: geometry page, then pipeline (Plain vs Bindless), then bind
    // key (texture id for plain), then distance and ID for deterministic order.
    indices.sort_unstable_by_key(|&i| {
        let b = &inputs[i];
        (
            !b.solid_depth,
            b.geom_page,
            b.bindless,
            b.bind_key,
            b.near_m,
            b.id.raw(),
        )
    });

    let mut plan = MegaLayoutPlan {
        order: Vec::with_capacity(indices.len()),
        descs: Vec::with_capacity(indices.len()),
        kinds: Vec::with_capacity(indices.len()),
        ..Default::default()
    };
    plan.slot_of.reserve(indices.len());
    for &idx in &indices {
        let b = &inputs[idx];
        let slot = u32::try_from(plan.order.len()).expect("mega batch count exceeds u32");
        plan.slot_of.insert(b.id, slot);
        plan.order.push(b.id);
        plan.kinds.push(BatchKind {
            solid_depth: b.solid_depth,
            fading: b.fading,
            bindless: b.bindless,
            bind_key: b.bind_key,
            geom_page: b.geom_page,
        });
        plan.descs.push(MegaBatchDesc {
            centre: b.centre,
            radius: b.radius,
            half: b.half,
            _align: 0.,
            index_count: b.index_count,
            first_index: b.first_index,
            base_vertex: b.base_vertex,
            out_base: b.mega_base,
            material_slot: b.material_slot,
            visible: 0,
            stamp_material: u32::from(b.bindless),
            _pad: 0,
        });
    }

    plan.coarser = (indices.iter().zip(0u32..))
        .map(|(&idx, slot)| {
            let there = inputs[idx].coarser.and_then(|id| plan.slot_of.get(&id));
            let (own, all) = (plan.kinds[slot as usize], &plan.kinds);
            (there.copied())
                .filter(|&c| own.goes_with(&all[c as usize]))
                .unwrap_or(slot)
        })
        .collect();

    plan.fill_jobs(indices.iter().map(|&idx| {
        let b = &inputs[idx];
        if b.visible {
            ranges_of(b.id)
        } else {
            &[]
        }
    }));

    plan.all_prepass_solid_buckets = buckets(&plan.kinds, true);
    plan.all_world_buckets = buckets(&plan.kinds, false);
    plan.pick_drawn();
    plan
}

impl MegaLayoutPlan {
    /// The descriptors for a [`Detail::Coarser`] view: the same batches in
    /// the same places, with the meshes of their coarser levels.
    fn coarser_descs(&self) -> Vec<MegaBatchDesc> {
        (self.descs.iter().zip(&self.coarser))
            .map(|(own, &from)| {
                let mesh = &self.descs[from as usize];
                MegaBatchDesc {
                    index_count: mesh.index_count,
                    first_index: mesh.first_index,
                    base_vertex: mesh.base_vertex,
                    material_slot: mesh.material_slot,
                    ..*own
                }
            })
            .collect()
    }

    /// Resolve entity and range lookups independently. Job offsets are a
    /// prefix sum, so publish them in the same sorted order on every path.
    ///
    /// Returns the slots between the first and the last batch that went
    /// empty or came back, with the drawn buckets already picked again
    /// (the caller uploads those descriptors); `None` when none did.
    fn update_ranges<'a>(
        &mut self,
        ranges: impl Fn(EntityId) -> &'a [ActiveInstanceRange] + Sync,
    ) -> Option<std::ops::Range<usize>> {
        let flipped = if super::parallel_draw_list(self.order.len()) {
            let rows = crate::parallel::frame_map(&self.order, |&id| ranges(id));
            self.fill_jobs(rows)
        } else {
            let order = std::mem::take(&mut self.order);
            let flipped = self.fill_jobs(order.iter().copied().map(ranges));
            self.order = order;
            flipped
        };
        if flipped.is_some() {
            self.pick_drawn();
        }
        flipped
    }

    /// [`Self::update_ranges`] for the batches in `changed` alone: only they
    /// are read (`ranges`), every other batch keeps its jobs. The jobs a
    /// batch has are its ranges as they were last read, so the table stands
    /// in for that read: a frame in which sixty of five thousand batches
    /// change looks up sixty, not five thousand.
    ///
    /// The caller answers for `changed` naming every batch whose ranges
    /// differ since the last read, and for nothing else having changed
    /// what is in view (`ENGINE_SCENE_CHECK=1` compares with a full read).
    fn patch_ranges<'a>(
        &mut self,
        changed: &[EntityId],
        ranges: impl Fn(EntityId) -> &'a [ActiveInstanceRange],
    ) -> Option<std::ops::Range<usize>> {
        let mut slots: Vec<usize> = changed
            .iter()
            .filter_map(|id| self.slot_of.get(id).map(|&slot| slot as usize))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        // The jobs as each batch's ranges, and where each batch's end.
        let mut kept: Vec<ActiveInstanceRange> = Vec::with_capacity(self.jobs.len());
        let mut ends: Vec<usize> = Vec::with_capacity(self.descs.len());
        let mut jobs = self.jobs.iter().peekable();
        for (slot, desc) in self.descs.iter().enumerate() {
            while let Some(job) = jobs.next_if(|job| job.batch_idx as usize == slot) {
                kept.push(ActiveInstanceRange {
                    start: job.source - desc.out_base,
                    count: job.count,
                });
            }
            ends.push(kept.len());
        }
        let order = std::mem::take(&mut self.order);
        let mut next = slots.iter().copied().peekable();
        let rows = (0..order.len()).map(|slot| -> &[ActiveInstanceRange] {
            if next.next_if_eq(&slot).is_some() {
                ranges(order[slot])
            } else {
                let start = if slot == 0 { 0 } else { ends[slot - 1] };
                &kept[start..ends[slot]]
            }
        });
        let flipped = self.fill_jobs(rows);
        self.order = order;
        if flipped.is_some() {
            self.pick_drawn();
        }
        flipped
    }

    /// Take in which of `ids` fade now. Only the depth prepass draws them
    /// another way, so its runs are found again (true: they changed); the
    /// order, the descriptors and the world pass hold.
    ///
    /// While one walks, some of thousands of batches begin or end a fade in
    /// every other frame. Sorting and uploading them all for that took 3 ms
    /// of those frames in a town of Solvane.
    fn set_fading(&mut self, ids: &[EntityId], fades: impl Fn(EntityId) -> bool) -> bool {
        let mut changed = false;
        for id in ids {
            let Some(&slot) = self.slot_of.get(id) else {
                continue;
            };
            let kind = &mut self.kinds[slot as usize];
            let now = fades(*id);
            changed |= kind.solid_depth && kind.fading != now;
            kind.fading = now;
        }
        if changed {
            self.all_prepass_solid_buckets = buckets(&self.kinds, true);
            self.pick_drawn();
        }
        changed
    }

    /// Whether a bucket has a batch to draw. A bucket without one is left
    /// out of its pass: it would be a multi-draw of nothing.
    fn bucket_drawn(&self, span: &MegaBucketSpan) -> bool {
        let slots = span.start as usize..(span.start + span.count) as usize;
        self.descs[slots].iter().any(|desc| desc.visible != 0)
    }

    /// Pick the buckets of each pass that have something to draw.
    fn pick_drawn(&mut self) {
        let pick = |all: &[MegaBucketSpan]| -> Vec<MegaBucketSpan> {
            all.iter()
                .filter(|span| self.bucket_drawn(span))
                .copied()
                .collect()
        };
        let (prepass, world) = (
            pick(&self.all_prepass_solid_buckets),
            pick(&self.all_world_buckets),
        );
        self.prepass_solid_buckets = prepass;
        self.world_buckets = world;
    }

    /// The initial layout and later LOD updates use the same job builder.
    /// Empty ranges include batches outside the live space or visible rooms.
    /// Returns the slots from the first to the last batch whose activity
    /// changed: which buckets are drawn has to be picked again for them.
    fn fill_jobs<'a>(
        &mut self,
        rows: impl IntoIterator<Item = &'a [ActiveInstanceRange]>,
    ) -> Option<std::ops::Range<usize>> {
        self.jobs.clear();
        self.active_batches = 0;
        self.total_groups = 0;
        self.total_instances = 0;
        let mut changed: Option<std::ops::Range<usize>> = None;
        for (slot, (desc, ranges)) in self.descs.iter_mut().zip(rows).enumerate() {
            let active = u32::from(!ranges.is_empty());
            if desc.visible != active {
                changed = Some(changed.map_or(slot, |c| c.start)..slot + 1);
            }
            desc.visible = active;
            self.active_batches += active;
            let batch_idx = u32::try_from(slot).expect("mega batch count exceeds u32");
            for r in ranges {
                debug_assert!(r.count > 0, "mega active instance range must not be empty");
                self.jobs.push(MegaJobRaw {
                    source: desc.out_base + r.start,
                    count: r.count,
                    batch_idx,
                    group_start: self.total_groups,
                });
                self.total_groups = self
                    .total_groups
                    .checked_add(r.count.div_ceil(WORKGROUP))
                    .expect("mega instance workgroup count overflow");
                self.total_instances += u64::from(r.count);
            }
        }
        changed
    }
}

/// What an update of one batch in place asks of the mega buffer's tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BatchChange {
    /// The instances moved inside the same ranges: jobs and buckets hold.
    Nothing,
    /// Other ranges are drawn, the batch went empty or came back, or an
    /// instance began or stopped to fade: this batch is read again, and the
    /// drawn buckets are picked again; the layout (order, descriptors) holds.
    Read,
}

/// The one place that decides how much of the tables a batch's update in
/// place costs. `solid` is whether every instance writes depth, before and
/// after; the slices are the ranges drawn before and after.
///
/// Small life changes its batches every frame: wings move in place, and a
/// kind with nobody in sight goes empty and comes back. Asking a new layout
/// for that sorted and uploaded every batch again each frame, 2 ms a frame
/// in a fight in Solvane, so no change in place asks for one.
pub(super) fn batch_change(
    solid: (bool, bool),
    before: &[ActiveInstanceRange],
    after: &[ActiveInstanceRange],
) -> BatchChange {
    if solid.0 != solid.1 || before != after {
        BatchChange::Read
    } else {
        BatchChange::Nothing
    }
}

const MEGA_CULL_SHADER: &str = r#"
struct MegaCullParams {
    planes: array<vec4<f32>, 6>,
    batch_count: u32,
    job_count: u32,
    group_base: u32,
    phase: u32,
    // The land's curve and the eye (Frustum::curve_raw).
    curve: vec4<f32>,
    eye: vec4<f32>,
};

struct DrawArgs {
    index_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct Instance {
    // The model matrix's top three rows (`InstanceRaw::rows`).
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
    // Tint as four half floats.
    tint: vec2<u32>,
    // extra.x holds the material-table slot (`InstanceRaw::material`),
    // extra.y is 1 outside the land's curve.
    extra: vec2<u32>,
};

struct BatchDesc {
    half_extent: vec3<f32>,
    _align: f32,
    centre: vec3<f32>,
    radius: f32,
    index_count: u32,
    first_index: u32,
    base_vertex: i32,
    out_base: u32,
    material_slot: u32,
    visible: u32,
    stamp_material: u32,
    _pad: u32,
};

struct Job {
    source: u32,
    count: u32,
    batch_idx: u32,
    group_start: u32,
};

@group(0) @binding(0) var<uniform> params: MegaCullParams;
@group(1) @binding(0) var<storage, read> src: array<Instance>;
@group(1) @binding(1) var<storage, read_write> dst: array<Instance>;
@group(1) @binding(2) var<storage, read_write> draws: array<DrawArgs>;
@group(1) @binding(3) var<storage, read> batches: array<BatchDesc>;
@group(1) @binding(4) var<storage, read> jobs: array<Job>;

fn intersects_sphere(centre: vec3<f32>, radius: f32) -> bool {
    for (var i = 0; i < 6; i++) {
        let p = params.planes[i];
        if dot(p.xyz, centre) + p.w < -radius {
            return false;
        }
    }
    return true;
}

// Reset every mega batch's draw args directly in multi-draw bucket order
// (`first_instance = out_base`, `instance_count = 0`).
@compute @workgroup_size(64)
fn reset(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.batch_count {
        return;
    }
    let b = batches[i];
    // First half always counts the whole frustum (for the tally) or
    // the final shaded draws. Second half is depth only. Previous visibility
    // is a hint: on a camera cut, slot reuse or resize a missed seed ALWAYS
    // gets a current-frame test and recovery draw before AO.
    let depth = params.batch_count + i;
    var emit = true;
    if params.phase == 1u {
        emit = atomicLoad(&draws[i].instance_count) != 0u;
    } else if params.phase == 2u {
        emit = draws[depth].index_count == 0u;
    }
    draws[depth].index_count = select(0u, b.index_count, emit);
    atomicStore(&draws[depth].instance_count, 0u);
    draws[depth].first_index = b.first_index;
    draws[depth].base_vertex = b.base_vertex;
    draws[depth].first_instance = b.out_base;
    draws[i].index_count = b.index_count;
    atomicStore(&draws[i].instance_count, 0u);
    draws[i].first_index = b.first_index;
    draws[i].base_vertex = b.base_vertex;
    draws[i].first_instance = b.out_base;
}

// Single-pass frustum (+ optional Hi-Z) cull & compaction across the unified
// mega-buffer: stamps bindless material slot on the fly and writes directly
// into each batch's contiguous output slice in `dst`.
@compute @workgroup_size(64)
fn compact(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let group = params.group_base + wg.x;
    var lo = 0u;
    var hi = params.job_count;
    while hi - lo > 1u {
        let mid = (lo + hi) / 2u;
        if jobs[mid].group_start <= group {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let job = jobs[lo];
    let i = (group - job.group_start) * 64u + lane;
    if i >= job.count {
        return;
    }
    let b = batches[job.batch_idx];
    if b.visible == 0u {
        return;
    }
    var inst = src[job.source + i];
    let model = instance_model(inst.r0, inst.r1, inst.r2);
    let scale = max(
        length(model[0].xyz),
        max(length(model[1].xyz), length(model[2].xyz)),
    );
    // Drop dead/freed padding slots (`DEAD_INSTANCE` has zero scale).
    if scale <= 0.0 {
        return;
    }
    var world_c = (model * vec4<f32>(b.centre, 1.0)).xyz;
    var world_r = b.radius * scale;
    if inst.extra.y == 0u {
        let ball = land_bend_ball(world_c, world_r, params.eye.xyz, params.curve);
        world_c = ball.xyz;
        world_r = ball.w;
    }
    // What is a speck in the view (Frustum::without_specks) is left out.
    let speck = world_r < params.eye.w * distance(world_c, params.eye.xyz);
    if speck || !intersects_sphere(world_c, world_r) {
        return;
    }
    EXTRA_TEST
    if b.stamp_material != 0u {
        inst.extra.x = b.material_slot;
    }
    let slot = atomicAdd(&draws[job.batch_idx].instance_count, 1u);
    let depth = params.batch_count + job.batch_idx;
    if draws[depth].index_count != 0u {
        atomicAdd(&draws[depth].instance_count, 1u);
    }
    dst[b.out_base + slot] = inst;
}
"#;

const HIZ_TEST: &str = r#"
    let h = b.half_extent;
    let extent = abs(model[0].xyz) * h.x + abs(model[1].xyz) * h.y + abs(model[2].xyz) * h.z;
    if !may_show(world_c - extent, world_c + extent) {
        return;
    }
"#;

const HIZ_BINDINGS: &str = r#"
@group(2) @binding(0) var<uniform> occ: Params;
@group(2) @binding(1) var pyramid: texture_2d<f32>;
"#;

/// GPU resources for a batch bucket resolved to concrete wgpu handles.
pub(crate) struct MegaBatchGpuHandles {
    pub albedo: Option<wgpu::BindGroup>,
    pub vertex: wgpu::Buffer,
    pub extras: wgpu::Buffer,
    pub index: wgpu::Buffer,
    pub index_format: wgpu::IndexFormat,
}

/// Statistics returned by [`MegaInstances::dispatch`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MegaDispatchStats {
    pub dispatches: u32,
    pub batches: u32,
    pub instances: u64,
    pub workgroups: u64,
}

/// Unified GPU mega-buffer & indirect multi-draw manager for opaque instanced
/// prop batches.
pub(crate) struct MegaInstances {
    pub(super) visibility: crate::scene::VisibilityChanges,
    reset_pipeline: wgpu::ComputePipeline,
    compact_pipeline: wgpu::ComputePipeline,
    hiz_pipeline: wgpu::ComputePipeline,
    params_layout: wgpu::BindGroupLayout,
    tables_layout: wgpu::BindGroupLayout,
    hiz_layout: wgpu::BindGroupLayout,
    hiz_cache: Option<(wgpu::Buffer, wgpu::TextureView, wgpu::BindGroup)>,
    params_stride: u64,
    params_buf: wgpu::Buffer,
    params_capacity: usize,
    params_cursor: usize,
    params_bind: wgpu::BindGroup,
    params_scratch: Vec<u8>,
    /// Unified source instance buffer (all eligible opaque instanced batches).
    src_buf: wgpu::Buffer,
    /// Mirror compacted output instance buffer bound at vertex slot 1.
    dst_buf: wgpu::Buffer,
    /// GPU-resident batch descriptor table in multi-draw bucket order.
    batches_buf: wgpu::Buffer,
    batches_capacity: usize,
    /// The same table for a [`Detail::Coarser`] view, with its bind group;
    /// made when there is one.
    coarser_batches: Option<(wgpu::Buffer, wgpu::BindGroup)>,
    /// GPU-resident active-range job table.
    jobs_buf: wgpu::Buffer,
    jobs_capacity: usize,
    /// Indirect draw arguments buffer (`multi_draw_indexed_indirect`).
    args_buf: wgpu::Buffer,
    args_capacity: usize,
    /// The args as the main view left them, while another view uses them.
    main_args: Option<wgpu::Buffer>,
    /// Cached bind group for group 1 (`src`, `dst`, `draws`, `batches`, `jobs`).
    tables_bind: Option<wgpu::BindGroup>,
    pool: MegaPool,
    /// A batch did not fit under the device's buffer limit even after a
    /// repack; the renderer then draws without the mega-buffer.
    full: bool,
    stamp: Option<MegaStamp>,
    layout_dirty: bool,
    /// Batches whose ranges or fades changed since the jobs were last made
    /// ([`Self::note`]); a batch may be named more than once.
    changed: Vec<EntityId>,
    /// Cached CPU mirror of the last planned layout.
    plan: MegaLayoutPlan,
    /// Cached `MultiGroup`s for depth prepass (`solid_prepass = true`).
    prepass_solid_groups: Vec<MultiGroup>,
    /// Cached `MultiGroup`s for world pass (and prepass with solid prepass off).
    world_groups: Vec<MultiGroup>,
    /// The groups of every bucket, drawn or not, beside the plan's
    /// `all_*_buckets`: the two lists above are picked from these.
    all_prepass_solid_groups: Vec<MultiGroup>,
    all_world_groups: Vec<MultiGroup>,
}

impl MegaInstances {
    pub fn new(device: &wgpu::Device) -> Self {
        let params_size = std::mem::size_of::<MegaCullParams>() as u64;
        let align = device.limits().min_uniform_buffer_offset_alignment as u64;
        let params_stride = params_size.div_ceil(align) * align;

        let params_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mega-instance-params"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(params_size),
                },
                count: None,
            }],
        });
        let storage = |binding: u32, read_only: bool| {
            kit::storage(binding, wgpu::ShaderStages::COMPUTE, read_only)
        };
        let tables_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mega-instance-tables"),
            entries: &[
                storage(0, true),
                storage(1, false),
                storage(2, false),
                storage(3, true),
                storage(4, true),
            ],
        });
        let hiz_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mega-instance-hiz"),
            entries: &[
                kit::uniform(0, wgpu::ShaderStages::COMPUTE),
                kit::texture_of(
                    1,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::TextureSampleType::Float { filterable: false },
                    wgpu::TextureViewDimension::D2,
                ),
            ],
        });

        let build = |label: &str, src: String, entry: &str, layouts: &[&wgpu::BindGroupLayout]| {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(
                    format!(
                        "{}{}{src}",
                        crate::mesh::INSTANCE_MODEL_WGSL,
                        crate::land_curve::land_curve_wgsl!()
                    )
                    .into(),
                ),
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: layouts,
                push_constant_ranges: &[],
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: crate::render::pipeline_cache::get(device).as_ref(),
            })
        };

        let plain_src = MEGA_CULL_SHADER.replace("EXTRA_TEST", "");
        let reset_pipeline = build(
            "mega-instance-reset",
            plain_src.clone(),
            "reset",
            &[&params_layout, &tables_layout],
        );
        let compact_pipeline = build(
            "mega-instance-compact",
            plain_src,
            "compact",
            &[&params_layout, &tables_layout],
        );
        let hiz_src = format!(
            "{}{HIZ_BINDINGS}{}",
            MEGA_CULL_SHADER.replace("EXTRA_TEST", HIZ_TEST),
            super::occlusion::BOX_TEST_WGSL
        );
        let hiz_pipeline = build(
            "mega-instance-hiz",
            hiz_src,
            "compact",
            &[&params_layout, &tables_layout, &hiz_layout],
        );

        let params_capacity = 16;
        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mega-instance-params"),
            size: params_stride * params_capacity as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params_bind = make_params_bind(device, &params_layout, &params_buf);

        let (src_buf, dst_buf) = make_instance_buffers(
            device,
            INITIAL_MEGA_INSTANCES.min(max_mega_instances(device)),
        );
        let batches_capacity = 64;
        let batches_buf = make_storage_buf(
            device,
            "mega-instance-batches",
            batches_capacity,
            std::mem::size_of::<MegaBatchDesc>() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let jobs_capacity = 128;
        let jobs_buf = make_storage_buf(
            device,
            "mega-instance-jobs",
            jobs_capacity,
            std::mem::size_of::<MegaJobRaw>() as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let args_capacity = 64;
        let args_buf = make_storage_buf(
            device,
            "mega-instance-args",
            args_capacity,
            2 * INDIRECT_STRIDE,
            wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );

        Self {
            reset_pipeline,
            compact_pipeline,
            hiz_pipeline,
            params_layout,
            tables_layout,
            hiz_layout,
            hiz_cache: None,
            params_stride,
            params_buf,
            params_capacity,
            params_cursor: 0,
            params_bind,
            params_scratch: Vec::new(),
            src_buf,
            dst_buf,
            batches_buf,
            batches_capacity,
            coarser_batches: None,
            jobs_buf,
            jobs_capacity,
            args_buf,
            args_capacity,
            main_args: None,
            tables_bind: None,
            pool: MegaPool::new(INITIAL_MEGA_INSTANCES, max_mega_instances(device)),
            full: false,
            visibility: Default::default(),
            stamp: None,
            layout_dirty: true,
            changed: Vec::new(),
            plan: MegaLayoutPlan::default(),
            prepass_solid_groups: Vec::new(),
            world_groups: Vec::new(),
            all_prepass_solid_groups: Vec::new(),
            all_world_groups: Vec::new(),
        }
    }

    /// Make room for `id`'s slice of `capacity` instances, growing or
    /// repacking the buffers on the GPU as the pool says. `None` marks the
    /// mega-buffer full (see [`Self::is_full`]).
    fn place_slice(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: EntityId,
        capacity: u32,
    ) -> Option<MegaSlice> {
        if self.full {
            return None;
        }
        let Some((slice, change)) = self.pool.allocate_or_resize(id, capacity) else {
            self.full = true;
            return None;
        };
        match change {
            PoolChange::Fits => {}
            PoolChange::Grow(new_capacity) => {
                // Every slice keeps its place: copy the whole old buffer.
                let whole = SliceMove {
                    from: 0,
                    to: 0,
                    len: to_u32(self.src_buf.size() / INSTANCE_SIZE),
                };
                self.replace_instance_buffers(device, queue, new_capacity, &[whole]);
            }
            PoolChange::Repack { capacity, moves } => {
                self.replace_instance_buffers(device, queue, capacity, &moves);
            }
        }
        Some(slice)
    }

    /// New `src_buf` and `dst_buf` of `new_capacity` instances, with the
    /// listed ranges of the old source copied over on the GPU.
    fn replace_instance_buffers(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        new_capacity: u32,
        moves: &[SliceMove],
    ) {
        let (new_src, new_dst) = make_instance_buffers(device, new_capacity);
        if moves.iter().any(|m| m.len > 0) {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("mega-instance-grow-copy"),
            });
            for m in moves.iter().filter(|m| m.len > 0) {
                encoder.copy_buffer_to_buffer(
                    &self.src_buf,
                    u64::from(m.from) * INSTANCE_SIZE,
                    &new_src,
                    u64::from(m.to) * INSTANCE_SIZE,
                    u64::from(m.len) * INSTANCE_SIZE,
                );
            }
            // Submitting flushes any prior staged writes to `self.src_buf`
            // before copying them into `new_src`.
            queue.submit(std::iter::once(encoder.finish()));
        }
        self.src_buf = new_src;
        self.dst_buf = new_dst;
        self.tables_bind = None;
        self.layout_dirty = true;
    }

    /// A batch could not fit under the device's buffer limit: the renderer
    /// must stop drawing through the mega-buffer.
    pub fn is_full(&self) -> bool {
        self.full
    }

    /// Insert or replace one batch's full instance slice (e.g. first creation
    /// or single-batch growth). Unrelated batches are never re-uploaded.
    pub fn upsert_batch_full(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: EntityId,
        capacity: usize,
        instances: &[InstanceRaw],
    ) {
        let cap_u32 = u32::try_from(capacity.max(instances.len()).max(1))
            .expect("mega batch capacity exceeds u32");
        let Some(slice) = self.place_slice(device, queue, id, cap_u32) else {
            return;
        };
        if !instances.is_empty() {
            queue.write_buffer(
                &self.src_buf,
                u64::from(slice.base) * INSTANCE_SIZE,
                bytemuck::cast_slice(instances),
            );
        }
        self.layout_dirty = true;
    }

    /// Populate a batch's slice by GPU-to-GPU copy from its existing
    /// `GpuInstanceBatch` buffer (used if a batch becomes mega-eligible without
    /// rebuilding its CPU instance scratch).
    pub fn upsert_batch_from_buffer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: EntityId,
        capacity: usize,
        src_buf: &wgpu::Buffer,
        src_first_instance: u32,
    ) {
        let cap_u32 = u32::try_from(capacity.max(1)).expect("mega batch capacity exceeds u32");
        let Some(slice) = self.place_slice(device, queue, id, cap_u32) else {
            return;
        };
        let copy_bytes = u64::from(cap_u32) * INSTANCE_SIZE;
        let src_offset = u64::from(src_first_instance) * INSTANCE_SIZE;
        let dst_offset = u64::from(slice.base) * INSTANCE_SIZE;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mega-instance-adopt-copy"),
        });
        encoder.copy_buffer_to_buffer(src_buf, src_offset, &self.src_buf, dst_offset, copy_bytes);
        queue.submit(std::iter::once(encoder.finish()));
        self.layout_dirty = true;
    }

    /// Incrementally patch ONLY a single tile/slot's changed instances inside
    /// an already-placed batch (zero hitches during streaming or LOD updates).
    ///
    /// This writes instances only and leaves the tables alone: the jobs name
    /// ranges, not instances, so things that move in place need no new jobs.
    /// The caller says what else changed with [`Self::note`] once the batch's
    /// ranges are final.
    pub fn patch_instances(
        &mut self,
        queue: &wgpu::Queue,
        id: EntityId,
        start: usize,
        instances: &[InstanceRaw],
    ) {
        if instances.is_empty() {
            return;
        }
        let Some(slice) = self.pool.slice(id) else {
            return;
        };
        let end = start
            .checked_add(instances.len())
            .expect("mega instance patch range overflow");
        assert!(
            end <= slice.capacity as usize,
            "mega instance patch {start}..{end} exceeds slice capacity {}",
            slice.capacity
        );
        queue.write_buffer(
            &self.src_buf,
            (u64::from(slice.base) + start as u64) * INSTANCE_SIZE,
            bytemuck::cast_slice(instances),
        );
    }

    fn mark_layout_dirty(&mut self) {
        self.layout_dirty = true;
    }

    /// Take in what changed of batch `id`: an update in place, or another
    /// space it is drawn in.
    pub(super) fn note(&mut self, id: EntityId, change: BatchChange) {
        match change {
            BatchChange::Nothing => {}
            BatchChange::Read => self.changed.push(id),
        }
    }

    /// Release just the streamed prototype, without scanning every other slice.
    pub(super) fn remove_batch(&mut self, id: EntityId) {
        if self.pool.remove(id).is_some() {
            self.mark_layout_dirty();
        }
    }

    /// Free slices belonging to prototypes no longer present.
    pub fn retain_batches(&mut self, keep: &HashSet<EntityId>) {
        if self.pool.retain_only(keep) {
            self.layout_dirty = true;
        }
    }

    /// Release baked vertex/index handles while keeping all live slices.
    pub(super) fn forget_page_bindings(&mut self) {
        self.mark_layout_dirty();
        self.prepass_solid_groups.clear();
        self.world_groups.clear();
        self.all_prepass_solid_groups.clear();
        self.all_world_groups.clear();
    }

    /// Clear all batches (e.g. on `World::request_gpu_reupload`).
    pub fn clear(&mut self) {
        self.pool.clear();
        self.stamp = None;
        self.forget_page_bindings();
        self.changed.clear();
        self.plan = MegaLayoutPlan::default();
    }

    pub fn slice_of(&self, id: EntityId) -> Option<MegaSlice> {
        self.pool.slice(id)
    }

    pub fn has_batch(&self, id: EntityId) -> bool {
        self.pool.slice(id).is_some()
    }

    pub fn tracked_batch_count(&self) -> usize {
        self.pool.len()
    }

    /// Camera movement changes ranges, never the batch layout or job table.
    pub(super) fn note_visibility(&mut self, sc: crate::scene::Scene<'_>) {
        self.visibility.update(sc, |id| {
            if self.pool.slice(id).is_some() {
                self.changed.push(id);
            }
        });
    }

    /// The least that brings the tables up to date for `stamp`.
    pub fn need(&self, stamp: MegaStamp) -> Need {
        if self.layout_dirty || self.stamp.map(|s| s.layout()) != Some(stamp.layout()) {
            Need::Layout
        } else if self.stamp != Some(stamp) {
            Need::Jobs
        } else if !self.changed.is_empty() {
            Need::Ranges
        } else {
            Need::Nothing
        }
    }

    /// The jobs of the batches [`Self::note`] named, read again; every
    /// other batch keeps its own. Where a batch went empty or came back,
    /// its flag goes to the GPU and the drawn buckets are picked again, as
    /// in [`Self::sync_ranges_only`].
    pub fn sync_changed<'a>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ranges_of: impl Fn(EntityId) -> &'a [ActiveInstanceRange],
        fades: impl Fn(EntityId) -> bool,
    ) {
        let changed = std::mem::take(&mut self.changed);
        let refaded = self.plan.set_fading(&changed, fades);
        let flipped = self.plan.patch_ranges(&changed, ranges_of);
        self.publish_jobs(device, queue, flipped, refaded);
        // Keep the list's room for the next frame.
        self.changed = changed;
        self.changed.clear();
    }

    /// Whether the jobs are what a read of every batch gives: the proof
    /// that [`Self::sync_changed`] was told of every batch that changed
    /// (`ENGINE_SCENE_CHECK=1`).
    pub fn jobs_match<'a>(
        &self,
        ranges_of: impl Fn(EntityId) -> &'a [ActiveInstanceRange] + Sync,
        fades: impl Fn(EntityId) -> bool,
    ) -> bool {
        let mut read = self.plan.clone();
        read.set_fading(&self.plan.order, fades);
        read.update_ranges(ranges_of);
        read.jobs == self.plan.jobs
            && read.descs == self.plan.descs
            && read.world_buckets == self.plan.world_buckets
            && read.prepass_solid_buckets == self.plan.prepass_solid_buckets
    }

    /// Send the jobs, and the flags of the batches between the first and
    /// the last that went empty or came back (`flipped`). `refaded`: the
    /// prepass has other buckets.
    fn publish_jobs(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        flipped: Option<std::ops::Range<usize>>,
        refaded: bool,
    ) {
        if refaded {
            self.group_prepass();
        }
        if refaded || flipped.is_some() {
            self.pick_groups();
        }
        if let Some(flipped) = flipped {
            queue.write_buffer(
                &self.batches_buf,
                (flipped.start * std::mem::size_of::<MegaBatchDesc>()) as u64,
                bytemuck::cast_slice(&self.plan.descs[flipped]),
            );
        }
        self.upload_jobs(device, queue);
    }

    /// Fast path: rebuild and upload only `jobs_buf`. Where a batch went
    /// empty or came back, also upload the flags of those batches and pick
    /// the drawn buckets again from the ones the layout made. The order, the
    /// descriptors and the buckets themselves hold, so no new layout.
    /// `ranges_of` gives nothing for a batch out of view (`stamp`'s space
    /// and rooms).
    pub fn sync_ranges_only<'a>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        stamp: MegaStamp,
        ranges_of: impl Fn(EntityId) -> &'a [ActiveInstanceRange] + Sync,
        fades: impl Fn(EntityId) -> bool,
    ) {
        debug_assert_eq!(self.need(stamp), Need::Jobs);
        let refaded = self.plan.set_fading(&self.changed, fades);
        let flipped = self.plan.update_ranges(ranges_of);
        self.publish_jobs(device, queue, flipped, refaded);
        self.stamp = Some(stamp);
        self.changed.clear();
    }

    /// The depth prepass's groups. A bucket of it has the buffers of the
    /// world pass's group its first batch is in.
    fn group_prepass(&mut self) {
        let world = &self.plan.all_world_buckets;
        self.all_prepass_solid_groups = (self.plan.all_prepass_solid_buckets.iter())
            .map(|s| {
                let at = world.partition_point(|w| w.start <= s.start) - 1;
                let mut group = self.all_world_groups[at].clone();
                group.pipe = MultiPipe::from(s.pipe);
                if group.pipe == MultiPipe::SolidPrepass {
                    group.albedo = None;
                }
                group.offset = u64::from(s.start) * INDIRECT_STRIDE;
                group.count = s.count;
                group
            })
            .collect();
    }

    /// The groups of the drawn buckets, picked from those of every bucket.
    fn pick_groups(&mut self) {
        let plan = &self.plan;
        let pick = |spans: &[MegaBucketSpan], groups: &[MultiGroup]| -> Vec<MultiGroup> {
            debug_assert_eq!(spans.len(), groups.len());
            spans
                .iter()
                .zip(groups)
                .filter(|(span, _)| plan.bucket_drawn(span))
                .map(|(_, group)| group.clone())
                .collect()
        };
        self.prepass_solid_groups = pick(
            &plan.all_prepass_solid_buckets,
            &self.all_prepass_solid_groups,
        );
        self.world_groups = pick(&plan.all_world_buckets, &self.all_world_groups);
    }

    /// Full layout & descriptor sync (only runs when batches/materials/rooms
    /// actually change — O(1) skipped on steady frames).
    pub fn sync_layout<'a>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        stamp: MegaStamp,
        inputs: &[MegaBatchInput],
        ranges_of: impl Fn(EntityId) -> &'a [ActiveInstanceRange],
        handles_of: impl Fn(EntityId) -> MegaBatchGpuHandles,
    ) {
        let plan = plan_mega_layout(inputs, ranges_of);
        self.plan = plan;
        self.upload_descs_and_args(device, queue);
        self.upload_jobs(device, queue);

        self.all_world_groups = (self.plan.all_world_buckets.iter())
            .map(|s| {
                let handles = handles_of(self.plan.order[s.first_batch]);
                MultiGroup {
                    albedo: handles.albedo,
                    pipe: MultiPipe::from(s.pipe),
                    vertex: handles.vertex,
                    extras: handles.extras,
                    index: handles.index,
                    index_format: handles.index_format,
                    instances: self.dst_buf.clone(),
                    source: GroupArgs::Mega,
                    offset: u64::from(s.start) * INDIRECT_STRIDE,
                    count: s.count,
                    draw_count: None,
                }
            })
            .collect();
        self.group_prepass();
        self.pick_groups();
        self.stamp = Some(stamp);
        self.layout_dirty = false;
        self.changed.clear();
    }

    fn upload_descs_and_args(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let n = self.plan.descs.len();
        if n > self.batches_capacity {
            self.batches_capacity = n
                .max(self.batches_capacity * 2)
                .checked_next_power_of_two()
                .expect("mega batch buffer capacity overflow");
            self.batches_buf = make_storage_buf(
                device,
                "mega-instance-batches",
                self.batches_capacity,
                std::mem::size_of::<MegaBatchDesc>() as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            self.tables_bind = None;
        }
        if n > self.args_capacity {
            self.args_capacity = n
                .max(self.args_capacity * 2)
                .checked_next_power_of_two()
                .expect("mega args buffer capacity overflow");
            self.args_buf = make_storage_buf(
                device,
                "mega-instance-args",
                self.args_capacity,
                2 * INDIRECT_STRIDE,
                wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            );
            self.tables_bind = None;
        }
        if n > 0 {
            queue.write_buffer(&self.batches_buf, 0, bytemuck::cast_slice(&self.plan.descs));
        }
    }

    fn upload_jobs(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let n = self.plan.jobs.len();
        if n > self.jobs_capacity {
            self.jobs_capacity = n
                .max(self.jobs_capacity * 2)
                .checked_next_power_of_two()
                .expect("mega jobs buffer capacity overflow");
            self.jobs_buf = make_storage_buf(
                device,
                "mega-instance-jobs",
                self.jobs_capacity,
                std::mem::size_of::<MegaJobRaw>() as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            self.tables_bind = None;
        }
        if n > 0 {
            queue.write_buffer(&self.jobs_buf, 0, bytemuck::cast_slice(&self.plan.jobs));
        }
    }

    /// Reset the per-frame dynamic uniform cursor (called once per frame before
    /// the frustum and optional Hi-Z dispatches).
    pub fn begin_frame(&mut self) {
        self.params_cursor = 0;
    }

    fn args_bytes(&self) -> u64 {
        2 * self.plan.descs.len() as u64 * INDIRECT_STRIDE
    }

    /// Put aside what the main view drew last, by which it guesses what
    /// hides things, before another view is culled into the same args.
    /// [`Self::give_back`] follows when that view has been drawn.
    pub fn put_aside(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder) {
        let bytes = self.args_bytes();
        if bytes == 0 {
            return;
        }
        let kept = self.main_args.take().filter(|b| b.size() >= bytes);
        let kept = kept.unwrap_or_else(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mega-instance-args-aside"),
                size: self.args_buf.size(),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });
        encoder.copy_buffer_to_buffer(&self.args_buf, 0, &kept, 0, bytes);
        self.main_args = Some(kept);
    }

    pub fn give_back(&self, encoder: &mut wgpu::CommandEncoder) {
        let bytes = self.args_bytes();
        if let Some(kept) = self.main_args.as_ref().filter(|_| bytes > 0) {
            encoder.copy_buffer_to_buffer(kept, 0, &self.args_buf, 0, bytes);
        }
    }

    /// Cached Hi-Z bind group (group 2) for the occlusion-enabled compact pass.
    pub fn hiz_bind(
        &mut self,
        device: &wgpu::Device,
        test: &wgpu::Buffer,
        pyramid: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        if let Some((cached_test, cached_pyramid, bind)) = &self.hiz_cache {
            if cached_test == test && cached_pyramid == pyramid {
                return bind.clone();
            }
        }
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mega-instance-hiz"),
            layout: &self.hiz_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: test.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(pyramid),
                },
            ],
        });
        self.hiz_cache = Some((test.clone(), pyramid.clone(), bind.clone()));
        bind
    }

    fn ensure_tables_bind(&mut self, device: &wgpu::Device) -> wgpu::BindGroup {
        if let Some(bind) = &self.tables_bind {
            return bind.clone();
        }
        // It holds the same buffers.
        self.coarser_batches = None;
        let bind = self.bind_tables(device, &self.batches_buf);
        self.tables_bind = Some(bind.clone());
        bind
    }

    /// The tables with this frame's [`MegaLayoutPlan::coarser_descs`].
    fn coarser_tables(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::BindGroup {
        self.ensure_tables_bind(device);
        let (buf, bind) = self.coarser_batches.take().unwrap_or_else(|| {
            let buf = make_storage_buf(
                device,
                "mega-instance-coarser-batches",
                self.batches_capacity,
                std::mem::size_of::<MegaBatchDesc>() as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let bind = self.bind_tables(device, &buf);
            (buf, bind)
        });
        let descs = self.plan.coarser_descs();
        queue.write_buffer(&buf, 0, bytemuck::cast_slice(&descs));
        self.coarser_batches = Some((buf, bind.clone()));
        bind
    }

    fn bind_tables(&self, device: &wgpu::Device, batches: &wgpu::Buffer) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mega-instance-tables"),
            layout: &self.tables_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.dst_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.args_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: batches.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.jobs_buf.as_entire_binding(),
                },
            ],
        })
    }

    /// Run ONE compute pass (`reset` + unified `compact`) across the entire
    /// mega-buffer. Writes `DrawIndexedIndirectArgs` directly in bucket order.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frustum: &Frustum,
        hiz: Option<&wgpu::BindGroup>,
        occluding: bool,
        detail: Detail,
    ) -> MegaDispatchStats {
        let phase = if hiz.is_some() {
            2
        } else {
            u32::from(occluding)
        };
        let batch_count = u32::try_from(self.plan.descs.len()).expect("mega batches exceed u32");
        if batch_count == 0 {
            return MegaDispatchStats::default();
        }
        let job_count = u32::try_from(self.plan.jobs.len()).expect("mega jobs exceed u32");
        let total_groups = self.plan.total_groups;
        let compact_chunks = if job_count > 0 && total_groups > 0 {
            total_groups.div_ceil(MAX_GROUPS) as usize
        } else {
            0
        };
        let dispatches = 1 + compact_chunks;

        // Reserve dynamic uniform rows for this dispatch (never overwriting an
        // earlier dispatch in the same encoder).
        if self.params_cursor + dispatches > self.params_capacity {
            let new_cap = (self.params_cursor + dispatches)
                .max(self.params_capacity * 2)
                .checked_next_power_of_two()
                .expect("mega params capacity overflow");
            self.params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mega-instance-params"),
                size: self.params_stride * new_cap as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.params_capacity = new_cap;
            self.params_cursor = 0;
            self.params_bind = make_params_bind(device, &self.params_layout, &self.params_buf);
        }

        let planes = frustum.planes().map(|p| [p.x, p.y, p.z, p.w]);
        let stride = self.params_stride as usize;
        self.params_scratch.clear();
        self.params_scratch.resize(stride * dispatches, 0);
        let write_row = |scratch: &mut [u8], at: usize, row: MegaCullParams| {
            let bytes = bytemuck::bytes_of(&row);
            scratch[at * stride..at * stride + bytes.len()].copy_from_slice(bytes);
        };
        write_row(
            &mut self.params_scratch,
            0,
            MegaCullParams {
                planes,
                batch_count,
                job_count,
                group_base: 0,
                phase,
                curve: frustum.curve_raw(),
            },
        );
        let mut chunks: Vec<u32> = Vec::with_capacity(compact_chunks);
        if compact_chunks > 0 {
            let mut base = 0u32;
            while base < total_groups {
                let chunk = (total_groups - base).min(MAX_GROUPS);
                write_row(
                    &mut self.params_scratch,
                    1 + chunks.len(),
                    MegaCullParams {
                        planes,
                        batch_count,
                        job_count,
                        group_base: base,
                        phase,
                        curve: frustum.curve_raw(),
                    },
                );
                chunks.push(chunk);
                base += chunk;
            }
        }
        let first_row = self.params_cursor;
        queue.write_buffer(
            &self.params_buf,
            first_row as u64 * self.params_stride,
            &self.params_scratch,
        );
        self.params_cursor += dispatches;

        let tables_bind = match detail {
            Detail::Main => self.ensure_tables_bind(device),
            Detail::Coarser => self.coarser_tables(device, queue),
        };
        let offset = |row: usize| {
            u32::try_from((first_row + row) as u64 * self.params_stride)
                .expect("mega dynamic uniform offset exceeds u32")
        };

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("mega-instance-cull"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.reset_pipeline);
        pass.set_bind_group(0, &self.params_bind, &[offset(0)]);
        pass.set_bind_group(1, &tables_bind, &[]);
        pass.dispatch_workgroups(batch_count.div_ceil(WORKGROUP), 1, 1);

        if !chunks.is_empty() {
            match hiz {
                Some(bind) => {
                    pass.set_pipeline(&self.hiz_pipeline);
                    pass.set_bind_group(2, bind, &[]);
                }
                None => pass.set_pipeline(&self.compact_pipeline),
            }
            for (k, &groups) in chunks.iter().enumerate() {
                pass.set_bind_group(0, &self.params_bind, &[offset(1 + k)]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
        }
        drop(pass);

        MegaDispatchStats {
            dispatches: u32::try_from(dispatches).expect("dispatch count exceeds u32"),
            batches: self.plan.active_batches,
            instances: self.plan.total_instances,
            workgroups: u64::from(total_groups),
        }
    }

    pub fn has_active_groups(&self) -> bool {
        !self.world_groups.is_empty() || !self.prepass_solid_groups.is_empty()
    }

    pub fn active_batch_count(&self) -> usize {
        self.plan.active_batches as usize
    }

    pub fn world_draw_count(&self) -> u32 {
        self.world_groups.len() as u32
    }

    pub fn prepass_draw_count(&self, solid_prepass: bool) -> u32 {
        if solid_prepass {
            self.prepass_solid_groups.len() as u32
        } else {
            self.world_groups.len() as u32
        }
    }

    pub fn groups(&self, world_pass: bool, solid_prepass: bool) -> &[MultiGroup] {
        if !world_pass && solid_prepass {
            &self.prepass_solid_groups
        } else {
            &self.world_groups
        }
    }

    pub fn depth_groups(&self, solid: bool) -> impl Iterator<Item = MultiGroup> + '_ {
        let offset = self.plan.descs.len() as u64 * INDIRECT_STRIDE;
        self.groups(false, solid)
            .iter()
            .cloned()
            .map(move |mut group| {
                group.offset += offset;
                group
            })
    }

    pub fn args_buf(&self) -> &wgpu::Buffer {
        &self.args_buf
    }

    /// Indirect args buffer and active byte range for [`super::instance_tally::InstanceTally`].
    pub fn args_in_use(&self) -> (&wgpu::Buffer, u64) {
        (
            &self.args_buf,
            self.plan.descs.len() as u64 * INDIRECT_STRIDE,
        )
    }

    /// Draw slot indices of every active batch (for `InstanceTally` with stride 1).
    pub fn active_batch_slots(&self) -> Vec<u32> {
        self.plan
            .descs
            .iter()
            .enumerate()
            .filter_map(|(i, d)| (d.visible != 0).then_some(i as u32))
            .collect()
    }

    /// Video memory held by the mega-buffer and its tables (bytes).
    pub fn reserved_bytes(&self) -> u64 {
        self.src_buf.size()
            + self.dst_buf.size()
            + self.batches_buf.size()
            + self.jobs_buf.size()
            + self.args_buf.size()
            + self.params_buf.size()
    }
}

fn to_u32(n: u64) -> u32 {
    u32::try_from(n).expect("mega instance pool exceeds u32")
}

/// Most instances one mega-buffer may hold on `device`: both buffers are bound
/// whole as storage, so the binding limit counts as well as the buffer size.
fn max_mega_instances(device: &wgpu::Device) -> u32 {
    let limits = device.limits();
    let bytes = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
    u32::try_from(bytes / INSTANCE_SIZE).unwrap_or(u32::MAX)
}

fn make_instance_buffers(device: &wgpu::Device, capacity: u32) -> (wgpu::Buffer, wgpu::Buffer) {
    let bytes = u64::from(capacity.max(1)) * INSTANCE_SIZE;
    let src = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mega-instance-src"),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let dst = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("mega-instance-dst"),
        size: bytes,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    (src, dst)
}

fn make_storage_buf(
    device: &wgpu::Device,
    label: &str,
    capacity: usize,
    stride: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: capacity.max(1) as u64 * stride,
        usage,
        mapped_at_creation: false,
    })
}

fn make_params_bind(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    kit::buffer_bind(
        device,
        "mega-instance-params-bind",
        layout,
        buffer,
        wgpu::BufferSize::new(std::mem::size_of::<MegaCullParams>() as u64),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_input(
        id: u64,
        solid_depth: bool,
        bindless: bool,
        bind_key: u64,
        geom_page: u32,
        mega_base: u32,
        visible: bool,
    ) -> MegaBatchInput {
        MegaBatchInput {
            near_m: 0,
            id: EntityId::test(id),
            solid_depth,
            fading: false,
            bindless,
            bind_key,
            geom_page,
            material_slot: bind_key as u32,
            visible,
            centre: [0.0, 1.0, 0.0],
            radius: 2.0,
            half: [1.; 3],
            index_count: 36,
            first_index: 0,
            base_vertex: 0,
            mega_base,
            coarser: None,
        }
    }

    #[test]
    fn a_small_picture_takes_the_coarser_mesh_where_one_draw_holds_both() {
        let level = |id, page, count, coarser| MegaBatchInput {
            index_count: count,
            first_index: count * 10,
            coarser,
            ..sample_input(id, true, true, 0, page, id as u32 * 64, true)
        };
        let next = |id| Some(EntityId::test(id));
        // 1 -> 2 on one page; 2 -> 3 on another; 3 -> one that is not here.
        let inputs = [
            level(1, 0, 900, next(2)),
            level(2, 0, 90, next(3)),
            level(3, 1, 9, next(4)),
        ];
        let plan = plan_mega_layout(&inputs, |_| &[]);
        let drawn = plan.coarser_descs();
        let of = |id: u64| {
            let slot = plan.slot_of[&EntityId::test(id)] as usize;
            (
                drawn[slot].index_count,
                drawn[slot].first_index,
                drawn[slot].out_base,
            )
        };
        assert_eq!(of(1), (90, 900, 64), "its own places, the coarser mesh");
        assert_eq!(of(2), (90, 900, 128));
        assert_eq!(of(3), (9, 90, 192));
    }

    #[test]
    fn mega_pool_allocates_updates_grows_and_reuses_without_leaks() {
        let mut pool = MegaPool::new(64, 1 << 20);
        assert_eq!(pool.capacity(), 64);
        assert!(pool.is_empty());

        let (a, grew) = pool
            .allocate_or_resize(EntityId::test(1), 24)
            .expect("fits");
        assert_eq!(
            a,
            MegaSlice {
                base: 0,
                capacity: 24
            }
        );
        assert_eq!(grew, PoolChange::Fits);

        let (b, grew) = pool
            .allocate_or_resize(EntityId::test(2), 24)
            .expect("fits");
        assert_eq!(
            b,
            MegaSlice {
                base: 24,
                capacity: 24
            }
        );
        assert_eq!(grew, PoolChange::Fits);

        // Same-capacity update reuses exact slice in place.
        let (a2, grew) = pool
            .allocate_or_resize(EntityId::test(1), 24)
            .expect("fits");
        assert_eq!(a2, a);
        assert_eq!(grew, PoolChange::Fits);

        // Removing tile batch A returns 0..24; a new batch C of 24 reuses it immediately.
        assert_eq!(pool.remove(EntityId::test(1)), Some(a));
        let (c, grew) = pool
            .allocate_or_resize(EntityId::test(3), 24)
            .expect("fits");
        assert_eq!(
            c,
            MegaSlice {
                base: 0,
                capacity: 24
            }
        );
        assert_eq!(grew, PoolChange::Fits);

        // Removing both C and B coalesces 0..64 so a 64-slot batch fits without growth.
        pool.remove(EntityId::test(3));
        pool.remove(EntityId::test(2));
        assert!(pool.is_empty());
        let (d, grew) = pool
            .allocate_or_resize(EntityId::test(4), 64)
            .expect("fits");
        assert_eq!(
            d,
            MegaSlice {
                base: 0,
                capacity: 64
            }
        );
        assert_eq!(grew, PoolChange::Fits);

        // Adding E triggers amortized power-of-two growth (64 -> 128) without moving D.
        let (e, grew) = pool
            .allocate_or_resize(EntityId::test(5), 32)
            .expect("fits");
        assert_eq!(grew, PoolChange::Grow(128));
        assert_eq!(pool.capacity(), 128);
        assert_eq!(pool.slice(EntityId::test(4)), Some(d));
        assert_eq!(
            e,
            MegaSlice {
                base: 64,
                capacity: 32
            }
        );

        // Retain drops E and keeps D.
        let keep: HashSet<EntityId> = [EntityId::test(4)].into_iter().collect();
        assert!(pool.retain_only(&keep));
        assert_eq!(pool.len(), 1);
        assert_eq!(pool.slice(EntityId::test(5)), None);
        assert_eq!(pool.slice(EntityId::test(4)), Some(d));
    }

    #[test]
    fn big_pools_grow_by_a_quarter() {
        assert_eq!([64, 1 << 16, 1 << 19].map(grown), [128, 1 << 17, 655_360]);
    }

    #[test]
    fn mega_pool_repacks_instead_of_growing_past_the_device_limit() {
        // Streaming in after a doorway: old batches leave holes, and a batch
        // that grows cannot fit any hole. Doubling would pass the limit (the
        // crash: a 192 MiB binding over a 128 MiB limit), so the pool packs
        // every slice tightly and stays within it.
        let mut pool = MegaPool::new(64, 100);
        for i in 0..4 {
            pool.allocate_or_resize(EntityId::test(i), 16)
                .expect("fits");
        }
        pool.remove(EntityId::test(0));
        pool.remove(EntityId::test(2));
        // 32 live in two holes of 16; a 40-slot batch needs a repack.
        let (slice, change) = pool
            .allocate_or_resize(EntityId::test(9), 40)
            .expect("fits");
        let PoolChange::Repack { capacity, moves } = change else {
            panic!("expected a repack, got {change:?}");
        };
        assert!(capacity <= 100, "capacity {capacity} passes the limit");
        assert_eq!(
            moves,
            vec![
                SliceMove {
                    from: 16,
                    to: 0,
                    len: 16
                },
                SliceMove {
                    from: 48,
                    to: 16,
                    len: 16
                },
            ]
        );
        assert_eq!(
            pool.slice(EntityId::test(1)),
            Some(MegaSlice {
                base: 0,
                capacity: 16
            })
        );
        assert_eq!(
            pool.slice(EntityId::test(3)),
            Some(MegaSlice {
                base: 16,
                capacity: 16
            })
        );
        assert_eq!(
            slice,
            MegaSlice {
                base: 32,
                capacity: 40
            }
        );
        // More than the limit holds at all: refused, nothing changed.
        assert!(pool.allocate_or_resize(EntityId::test(10), 40).is_none());
        assert_eq!(pool.len(), 3);
        // Resizing one's own slice counts only the others against the limit.
        let (s, _) = pool
            .allocate_or_resize(EntityId::test(9), 60)
            .expect("fits");
        assert_eq!(s.capacity, 60);
        assert!(pool.capacity() <= 100);
    }

    #[test]
    fn solid_vs_cutout_routing_and_draw_call_collapsing() {
        // 6 solid batches across 3 different plain textures + bindless on geom_page 0,
        // plus 4 cutout/foliage batches (2 bindless, 2 plain) on geom_page 0.
        let inputs = vec![
            sample_input(10, true, true, 0, 0, 0, true),
            sample_input(11, true, true, 1, 0, 100, true),
            sample_input(12, true, false, 7, 0, 200, true),
            sample_input(13, true, true, 0, 0, 300, true),
            sample_input(14, true, false, 7, 0, 400, true),
            sample_input(15, true, true, 1, 0, 500, true),
            // Cutout foliage / LOD-fading batches (must NOT use SolidPrepass)
            sample_input(20, false, true, 0, 0, 600, true),
            sample_input(21, false, true, 0, 0, 700, true),
            sample_input(22, false, false, 9, 0, 800, true),
            sample_input(23, false, false, 9, 0, 900, true),
        ];
        let range = [ActiveInstanceRange {
            start: 0,
            count: 50,
        }];
        let plan = plan_mega_layout(&inputs, |_| &range);

        assert_eq!(plan.descs.len(), 10);
        assert_eq!(plan.active_batches, 10);
        assert_eq!(plan.total_instances, 500);

        // Depth prepass (solid_prepass = true):
        // - ALL 6 solid batches across ALL materials collapse into 1 SolidPrepass multi-draw!
        // - The 2 plain cutout batches collapse into 1 Plain multi-draw!
        // - The 2 bindless cutout batches collapse into 1 Bindless multi-draw!
        assert_eq!(plan.prepass_solid_buckets.len(), 3);
        assert_eq!(
            plan.prepass_solid_buckets[0],
            MegaBucketSpan {
                pipe: MegaPipe::SolidPrepass,
                bind_key: 0,
                geom_page: 0,
                start: 0,
                count: 6,
                first_batch: 0,
            }
        );
        assert_eq!(plan.prepass_solid_buckets[1].pipe, MegaPipe::Plain);
        assert_eq!(plan.prepass_solid_buckets[1].count, 2);
        assert_eq!(plan.prepass_solid_buckets[2].pipe, MegaPipe::Bindless);
        assert_eq!(plan.prepass_solid_buckets[2].count, 2);

        // World pass: N batches sharing (pipe, bind_key, geom_page) collapse into 1 bucket each.
        // Solid part: Plain(7) x2, Bindless(0) x2, Bindless(1) x2 -> 3 buckets.
        // Cutout part: Plain(9) x2, Bindless(0) x2 -> 2 buckets.
        // Total: 10 batches -> 5 multi-draws!
        assert_eq!(plan.world_buckets.len(), 5);
        assert!(plan
            .world_buckets
            .iter()
            .all(|b| b.pipe != MegaPipe::SolidPrepass && b.count == 2));
    }

    #[test]
    fn many_bindless_batches_collapse_into_one_multi_draw() {
        // 64 separate prop/LOD batches sharing the material table on geom page 0.
        let inputs: Vec<MegaBatchInput> = (0..64)
            .map(|i| sample_input(100 + i, true, true, 0, 0, (i * 32) as u32, true))
            .collect();
        let range = [ActiveInstanceRange {
            start: 0,
            count: 16,
        }];
        let plan = plan_mega_layout(&inputs, |_| &range);

        assert_eq!(plan.prepass_solid_buckets.len(), 1);
        assert_eq!(plan.prepass_solid_buckets[0].count, 64);
        assert_eq!(plan.prepass_solid_buckets[0].pipe, MegaPipe::SolidPrepass);

        assert_eq!(plan.world_buckets.len(), 1);
        assert_eq!(plan.world_buckets[0].count, 64);
        assert_eq!(plan.world_buckets[0].pipe, MegaPipe::Bindless);
    }

    #[test]
    fn grouped_depth_starts_with_near_batches_without_splitting_materials() {
        let mut inputs = [
            sample_input(1, true, true, 0, 0, 0, true),
            sample_input(2, true, true, 0, 0, 100, true),
            sample_input(3, true, true, 1, 0, 200, true),
        ];
        inputs[0].near_m = 80;
        inputs[1].near_m = 12;
        let range = [ActiveInstanceRange {
            start: 0,
            count: 10,
        }];
        let plan = plan_mega_layout(&inputs, |_| &range);
        assert_eq!(plan.order, [inputs[1].id, inputs[0].id, inputs[2].id]);
        assert_eq!(plan.prepass_solid_buckets.len(), 1);
        assert_eq!(plan.world_buckets.len(), 2);
    }

    #[test]
    fn hidden_room_batches_emit_zero_jobs_and_skip_empty_buckets() {
        let inputs = vec![
            sample_input(1, true, true, 0, 0, 0, false),
            sample_input(2, true, true, 0, 0, 100, false),
            sample_input(3, false, true, 0, 0, 200, true),
        ];
        let range = [ActiveInstanceRange {
            start: 0,
            count: 10,
        }];
        let plan = plan_mega_layout(&inputs, |_| &range);

        // Only batch 3 is visible -> only 1 job, 1 active batch, solid bucket skipped!
        assert_eq!(plan.active_batches, 1);
        assert_eq!(plan.jobs.len(), 1);
        assert_eq!(plan.jobs[0].source, 200);
        assert_eq!(plan.descs[0].visible, 0);
        assert_eq!(plan.descs[1].visible, 0);
        assert_eq!(plan.descs[2].visible, 1);
        assert_eq!(plan.prepass_solid_buckets.len(), 1);
        assert_eq!(plan.prepass_solid_buckets[0].pipe, MegaPipe::Bindless);
        assert_eq!(plan.prepass_solid_buckets[0].start, 2);
        assert_eq!(plan.prepass_solid_buckets[0].count, 1);
    }

    #[test]
    fn binary_search_visits_every_active_instance_exactly_once() {
        let inputs = vec![
            sample_input(1, true, true, 0, 0, 0, true),
            sample_input(2, true, true, 0, 0, 500, true),
            sample_input(3, false, true, 0, 0, 1000, true),
        ];
        let r1 = [
            ActiveInstanceRange { start: 0, count: 1 },
            ActiveInstanceRange {
                start: 10,
                count: 130,
            },
        ];
        let r2 = [ActiveInstanceRange {
            start: 4,
            count: 64,
        }];
        let r3 = [ActiveInstanceRange {
            start: 0,
            count: 70,
        }];
        let plan = plan_mega_layout(&inputs, |id| match id.raw() {
            1 => &r1[..],
            2 => &r2[..],
            3 => &r3[..],
            _ => &[],
        });

        // Mirror the WGSL binary search on the CPU.
        let mut seen: HashMap<u32, u32> = HashMap::default();
        for group in 0..plan.total_groups {
            let (mut lo, mut hi) = (0usize, plan.jobs.len());
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if plan.jobs[mid].group_start <= group {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let job = plan.jobs[lo];
            for lane in 0..WORKGROUP {
                let i = (group - job.group_start) * WORKGROUP + lane;
                if i < job.count {
                    *seen.entry(job.source + i).or_default() += 1;
                }
            }
        }
        assert_eq!(seen.len(), 1 + 130 + 64 + 70);
        assert!(seen.values().all(|&c| c == 1));
    }

    #[test]
    fn instances_that_move_in_place_leave_the_jobs_alone() {
        let r = |start, count| ActiveInstanceRange { start, count };
        let drawn = [r(0, 64), r(128, 12)];
        // A butterfly flew on: same ranges, same depth pass.
        assert_eq!(
            batch_change((true, true), &drawn, &drawn),
            BatchChange::Nothing
        );
        // A flock grew or a tile left: other ranges, the same buckets.
        assert_eq!(
            batch_change((true, true), &drawn, &drawn[..1]),
            BatchChange::Read
        );
        assert_eq!(
            batch_change((true, true), &drawn, &[r(0, 65), r(128, 12)]),
            BatchChange::Read
        );
        // Nobody of a kind in sight, then one again: still no new layout.
        assert_eq!(batch_change((true, true), &drawn, &[]), BatchChange::Read);
        assert_eq!(batch_change((true, true), &[], &drawn), BatchChange::Read);
        // One fades now: the prepass draws the batch another way.
        assert_eq!(
            batch_change((true, false), &drawn, &drawn),
            BatchChange::Read
        );
        assert_eq!(batch_change((false, false), &[], &[]), BatchChange::Nothing);
    }

    #[test]
    fn a_batch_that_fades_leaves_the_solid_draw_and_comes_back() {
        let mut inputs: Vec<_> = (0..6u32)
            .map(|n| sample_input(u64::from(n), n < 5, true, 0, 0, n * 64, true))
            .collect();
        let range = [ActiveInstanceRange { start: 0, count: 9 }];
        let solid = plan_mega_layout(&inputs, |_| &range);
        let mut plan = solid.clone();
        assert!(plan.set_fading(&[inputs[2].id], |_| true));
        inputs[2].fading = true;
        let fresh = plan_mega_layout(&inputs, |_| &range);
        assert_same_as_new_layout(&plan, &fresh);
        let prepass: Vec<_> = (plan.prepass_solid_buckets.iter())
            .map(|b| (b.pipe, b.start, b.count))
            .collect();
        use MegaPipe::{Bindless, SolidPrepass};
        assert_eq!(
            prepass,
            [
                (SolidPrepass, 0, 2),
                (SolidPrepass, 3, 2),
                (Bindless, 2, 1),
                (Bindless, 5, 1)
            ]
        );
        assert_eq!(plan.world_buckets, solid.world_buckets);
        // A leaf that fades was never drawn solid: nothing to change.
        assert!(!plan.set_fading(&[inputs[5].id], |_| true));
        assert!(plan.set_fading(&[inputs[2].id, inputs[5].id], |_| false));
        assert_same_as_new_layout(&plan, &solid);
    }

    /// What a new layout would make of the same batches with these ranges.
    fn assert_same_as_new_layout(plan: &MegaLayoutPlan, expected: &MegaLayoutPlan) {
        assert_eq!(plan.order, expected.order);
        assert_eq!(plan.descs, expected.descs);
        assert_eq!(plan.jobs, expected.jobs);
        assert_eq!(plan.total_instances, expected.total_instances);
        assert_eq!(plan.total_groups, expected.total_groups);
        assert_eq!(plan.active_batches, expected.active_batches);
        assert_eq!(plan.prepass_solid_buckets, expected.prepass_solid_buckets);
        assert_eq!(plan.world_buckets, expected.world_buckets);
    }

    #[test]
    fn a_batch_that_goes_empty_and_comes_back_needs_no_new_layout() {
        // Four buckets in the world pass (two pages, solid and see-through),
        // three batches in each.
        let inputs: Vec<_> = (0..12u32)
            .map(|n| sample_input(u64::from(n), n % 2 == 0, true, 0, n % 4 / 2, n * 256, true))
            .collect();
        let some = [ActiveInstanceRange { start: 0, count: 9 }];
        // Who has something to draw, step by step: all, one batch gone, a
        // whole bucket gone (batches 1, 5, 9), all of it back, nothing left.
        let steps: [&(dyn Fn(u64) -> bool + Sync); 5] = [
            &|_| true,
            &|id| id != 4,
            &|id| id % 4 != 1,
            &|_| true,
            &|_| false,
        ];
        let ranges = |on: bool| if on { &some[..] } else { &[] };
        let mut plan = plan_mega_layout(&inputs, |id| ranges(steps[0](id.raw())));
        assert_eq!(plan.world_buckets.len(), 4);
        let mut flips = Vec::new();
        for step in &steps[1..] {
            flips.push(plan.update_ranges(|id| ranges(step(id.raw()))));
            let expected = plan_mega_layout(&inputs, |id| ranges(step(id.raw())));
            assert_same_as_new_layout(&plan, &expected);
        }
        assert_eq!(plan.world_buckets, []);
        // The slots whose flags go to the GPU: every change lies inside.
        assert!(flips.iter().all(|f| f.is_some()), "{flips:?}");
        assert_eq!(flips[3], Some(0..12));
        assert_eq!(flips[0].as_ref().map(|f| f.len()), Some(1));
    }

    #[test]
    fn reading_only_the_changed_batches_gives_the_jobs_of_a_full_read() {
        // Small life in a fight: every frame a few batches draw other
        // ranges, go empty or come back. Only those may be read, and the
        // jobs must be the ones a read of every batch gives.
        let inputs: Vec<_> = (0..40u32)
            .map(|n| sample_input(u64::from(n), n % 2 == 0, true, 0, n % 4 / 2, n * 256, true))
            .collect();
        let range = |start, count| ActiveInstanceRange { start, count };
        let shapes: [&[ActiveInstanceRange]; 4] = [
            &[],
            &[range(0, 9)],
            &[range(3, 70)],
            &[range(0, 5), range(64, 130), range(200, 1)],
        ];
        let mut rng = crate::rng::SplitMix64::new(7);
        let mut now: Vec<usize> = (0..40).map(|_| rng.int(0, 3) as usize).collect();
        let mut plan = plan_mega_layout(&inputs, |id| shapes[now[id.raw() as usize]]);
        for _ in 0..60 {
            let changed: Vec<EntityId> = (0..rng.int(0, 5))
                .map(|_| {
                    let n = rng.int(0, 39) as usize;
                    now[n] = rng.int(0, 3) as usize;
                    inputs[n].id
                })
                .collect();
            let read = std::cell::RefCell::new(Vec::new());
            plan.patch_ranges(&changed, |id| {
                read.borrow_mut().push(id);
                shapes[now[id.raw() as usize]]
            });
            let expected = plan_mega_layout(&inputs, |id| shapes[now[id.raw() as usize]]);
            assert_same_as_new_layout(&plan, &expected);
            let read = read.into_inner();
            assert!(read.len() <= changed.len(), "read more than changed");
            assert!(read.iter().all(|id| changed.contains(id)), "read {read:?}");
        }
    }

    #[test]
    fn a_batch_the_layout_does_not_hold_changes_no_job() {
        let inputs: Vec<_> = (0..4u32)
            .map(|n| sample_input(u64::from(n), true, true, 0, 0, n * 256, true))
            .collect();
        let some = [ActiveInstanceRange { start: 0, count: 9 }];
        let mut plan = plan_mega_layout(&inputs, |_| &some);
        let expected = plan_mega_layout(&inputs, |_| &some);
        let flipped = plan.patch_ranges(&[EntityId::test(77)], |_| &[]);
        assert_eq!(flipped, None);
        assert_same_as_new_layout(&plan, &expected);
    }

    #[test]
    #[ignore = "full"]
    fn dense_range_update_matches_full_layout_in_bucket_order() {
        let inputs: Vec<_> = (0..7374u32)
            .rev()
            .map(|n| {
                sample_input(
                    u64::from(n),
                    n % 2 == 1,
                    true,
                    0,
                    n % 5,
                    n * 256,
                    n % 3 != 1,
                )
            })
            .collect();
        let ranges = [
            ActiveInstanceRange {
                start: 5,
                count: 70,
            },
            ActiveInstanceRange {
                start: 90,
                count: 12,
            },
        ];
        let mut plan = plan_mega_layout(&inputs, |_| &ranges[..1]);
        let expected = plan_mega_layout(&inputs, |_| &ranges);
        let flipped = plan.update_ranges(|id| if id.raw() % 3 != 1 { &ranges } else { &[] });
        assert_eq!(flipped, None);
        assert_same_as_new_layout(&plan, &expected);
    }

    #[test]
    fn incremental_job_update_tracks_lod_ranges_and_room_visibility() {
        let inputs = vec![
            sample_input(1, true, true, 0, 0, 100, true),
            sample_input(2, false, true, 0, 0, 300, true),
        ];
        let r1_a = [ActiveInstanceRange {
            start: 0,
            count: 20,
        }];
        let r2_a = [ActiveInstanceRange {
            start: 5,
            count: 40,
        }];
        let mut plan = plan_mega_layout(&inputs, |id| match id.raw() {
            1 => &r1_a[..],
            _ => &r2_a[..],
        });
        assert_eq!(plan.active_batches, 2);
        assert_eq!(plan.total_instances, 60);

        // Streamed tile LOD changes: batch 1 grows to 2 ranges, batch 2 hidden by room culling.
        let r1_b = [
            ActiveInstanceRange {
                start: 0,
                count: 70,
            },
            ActiveInstanceRange {
                start: 80,
                count: 10,
            },
        ];
        let flipped = plan.update_ranges(|id| if id.raw() == 1 { &r1_b } else { &r2_a });
        assert_eq!(flipped, None);
        assert_eq!(plan.total_instances, 120);
        let flipped = plan.update_ranges(|id| if id.raw() == 1 { &r1_b } else { &[] });
        assert_eq!(flipped, Some(1..2));
        assert_eq!(plan.active_batches, 1);
        assert_eq!(plan.total_instances, 80);
        assert_eq!(plan.total_groups, 2 + 1);
        assert_eq!(plan.jobs.len(), 2);
        assert_eq!(plan.jobs[0].source, 100);
        assert_eq!(plan.jobs[1].source, 180);
        assert_eq!(plan.descs[0].visible, 1);
        assert_eq!(plan.descs[1].visible, 0);
    }

    #[test]
    fn gpu_structs_match_wgsl_layout() {
        assert_eq!(std::mem::size_of::<MegaCullParams>(), 144);
        assert_eq!(std::mem::size_of::<MegaBatchDesc>(), 64);
        assert_eq!(std::mem::size_of::<MegaJobRaw>(), 16);
    }

    #[test]
    fn mega_cull_shaders_validate() {
        let plain = MEGA_CULL_SHADER.replace("EXTRA_TEST", "");
        let model = [
            crate::mesh::INSTANCE_MODEL_WGSL,
            crate::land_curve::land_curve_wgsl!(),
        ]
        .concat();
        super::super::assert_valid_wgsl(&format!("{model}{plain}"));
        let hiz = format!(
            "{model}{}{HIZ_BINDINGS}{}",
            MEGA_CULL_SHADER.replace("EXTRA_TEST", HIZ_TEST),
            super::super::occlusion::BOX_TEST_WGSL
        );
        super::super::assert_valid_wgsl(&hiz);
    }
}
