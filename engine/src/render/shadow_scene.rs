//! The GPU shadow scene: every shadow-casting mesh of the live space as a
//! row kept on the GPU, like the opaque GPU scene (`gpu_scene.rs`). One
//! compute pass tests every row against every shadow view drawn this frame
//! (sun cascades, their static-cache layers, lamp faces) and writes each
//! view's draws, packed and counted per multi-draw group, so the shadow
//! passes draw with `multi_draw_indexed_indirect_count` and the CPU no
//! longer walks the casters for each view.
//!
//! The view test is the CPU one (`Frustum::classify` on the mesh's bounding
//! sphere), so the same casters draw. Rows carry whether a mesh counts as
//! static for the sun's shadow cache; a cached cascade's live view draws
//! only the moving rows and its cache layer only the static ones.

use super::frustum::{Bounds, Frustum};
use super::instance_cull::DrawIndexedArgs;
use crate::fast_map::HashMap;
use crate::portal::SpaceId;
use crate::render::gpu_kit as kit;
use crate::world::EntityId;
use bytemuck::{Pod, Zeroable};

/// Whether GPU shadow culling is switched off (`ENGINE_GPU_SHADOWS=0`).
pub fn disabled_by_env() -> bool {
    !crate::env::flag("ENGINE_GPU_SHADOWS", true)
}

/// Shadow views a frame can draw: the bundle slots of `mod.rs` (cascades,
/// lamp layers, then the cascades' static layers).
pub const MAX_VIEWS: usize = 2 * super::shadow::CASCADE_COUNT + super::lights::SHADOW_LAYERS;

/// How a shadow-casting mesh behaves for the sun's static shadow cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum StaticKind {
    /// Moved recently: never cached in the static layer.
    Moving = 0,
    /// Settled, but vertices sway in wind: cached as static when wind is zero
    /// or in far cascades where sway is sub-texel.
    Swaying = 1,
    /// Settled and rigid: always cached in the static layer.
    Static = 2,
}

impl StaticKind {
    fn moves_in(self, view: &Frustum, bounds: Bounds, calm: bool) -> bool {
        self.moves(calm) && view.intersects(bounds)
    }

    fn moves(self, calm: bool) -> bool {
        self == Self::Moving || (self == Self::Swaying && !calm)
    }

    pub fn is_cached(self) -> bool {
        self != Self::Moving
    }
}

/// What a view draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ViewMode {
    All = 0,
    /// A cached cascade's live view (wind active, near cascade): moving + swaying rows (`fixed < 2`).
    Moving = 1,
    /// A cascade's static layer (wind active, near cascade): strictly static rows (`fixed == 2`).
    Static = 2,
    /// A cached cascade's live view (still-sway cascade or zero wind): moving rows only (`fixed == 0`).
    MovingNoSway = 4,
    /// A cascade's static layer (still-sway cascade or zero wind): static + swaying rows (`fixed >= 1`).
    StaticWithSway = 5,
}

/// One row as the GPU reads it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub struct GpuRow {
    sphere: [f32; 4],
    index_count: u32,
    /// 0 when a room hides the mesh.
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
    /// [`StaticKind`] (`0` moving, `1` swaying static, `2` strictly static).
    fixed: u32,
    group: u32,
    group_start: u32,
    /// The box round it, which has to reach into a light's view.
    low: [f32; 4],
    high: [f32; 4],
    /// First index and count of its coarser cut ([`ShadowRow::far`]), or 0.
    far: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    rows: u32,
    views: u32,
    capacity: u32,
    _pad: u32,
    planes: [[f32; 4]; MAX_VIEWS * 6],
    /// Per view its `ViewMode`, or 3: not drawn this frame.
    modes: [[u32; 4]; MAX_VIEWS.div_ceil(4)],
    min_radius: [[f32; 4]; MAX_VIEWS.div_ceil(4)],
    /// Per view how the land curves in it and round where
    /// ([`Frustum::curve_raw`]).
    bends: [[[f32; 4]; 2]; MAX_VIEWS],
    /// Per view the box a caster has to meet ([`Frustum::reach`]).
    reach: [[[f32; 4]; 2]; MAX_VIEWS],
    /// Per view whether it is the far sun cascade's.
    far: [[u32; 4]; MAX_VIEWS.div_ceil(4)],
}

const SKIP: u32 = 3;
const GROUP: u32 = 64;

const CULL: &str = r#"
struct Row {
    sphere: vec4<f32>,
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
    fixed: u32,
    group: u32,
    group_start: u32,
    low: vec4<f32>,
    high: vec4<f32>,
    far: vec4<u32>,
};

struct DrawArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct Params {
    rows: u32,
    views: u32,
    capacity: u32,
    _pad: u32,
    planes: array<vec4<f32>, PLANES>,
    modes: array<vec4<u32>, MODES>,
    min_radius: array<vec4<f32>, MODES>,
    bends: array<vec4<f32>, BENDS>,
    reach: array<vec4<f32>, BENDS>,
    far: array<vec4<u32>, MODES>,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> rows: array<Row>;
@group(0) @binding(2) var<storage, read_write> draws: array<DrawArgs>;
@group(0) @binding(3) var<storage, read_write> counts: array<atomic<u32>>;

// The ball, or the box round `centre` with `room` about it, lies past a plane.
fn outside(v: u32, ball: vec4<f32>, centre: vec3<f32>, half: vec3<f32>, room: f32) -> bool {
    let wide = half + room;
    var out = any(centre + wide < p.reach[v * 2u].xyz) || any(centre - wide > p.reach[v * 2u + 1u].xyz);
    for (var k = 0u; k < 6u; k++) {
        let plane = p.planes[v * 6u + k];
        if dot(plane.xyz, ball.xyz) + plane.w < -ball.w
            || dot(plane.xyz, centre) + plane.w < -(dot(abs(plane.xyz), half) + room)
        {
            out = true;
        }
    }
    return out;
}

// The same bent with the land (Frustum::holds_box).
fn outside_bent(v: u32, ball: vec4<f32>, centre: vec3<f32>, half: vec3<f32>, curve: vec4<f32>) -> bool {
    let eye = p.bends[v * 2u + 1u].xyz;
    let r = length(half);
    let bent = land_bend_ball(centre, r, eye, curve);
    let turned = r * distance(eye.xz, centre.xz) * abs(curve.x);
    return outside(v, land_bend_ball(ball.xyz, ball.w, eye, curve), bent.xyz, half,
        SWAY_ROOM + bent.w - r + turned);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= p.rows {
        return;
    }
    let r = rows[i];
    if r.instance_count == 0u {
        return;
    }
    for (var v = 0u; v < p.views; v++) {
        let mode = p.modes[v / 4u][v % 4u];
        if r.sphere.w < p.min_radius[v / 4u][v % 4u] || mode == 3u
            || (mode == 1u && r.fixed == 2u)
            || (mode == 2u && r.fixed != 2u)
            || (mode == 4u && r.fixed != 0u)
            || (mode == 5u && r.fixed == 0u)
        {
            continue;
        }
        // Where the land curves it counts bent, and as it stands: it may
        // stand outside the curve.
        let curve = p.bends[v * 2u];
        let centre = 0.5 * (r.low.xyz + r.high.xyz);
        let half = 0.5 * (r.high.xyz - r.low.xyz);
        if outside(v, r.sphere, centre, half, SWAY_ROOM)
            && (curve.x == 0.0 || outside_bent(v, r.sphere, centre, half, curve))
        {
            continue;
        }
        // The far cascade draws the coarser cut of what has one.
        let far = p.far[v / 4u][v % 4u] != 0u && r.far.y != 0u;
        let first = select(r.first_index, r.far.x, far);
        let count = select(r.index_count, r.far.y, far);
        let at = atomicAdd(&counts[v * p.capacity + r.group], 1u);
        draws[v * p.capacity + r.group_start + at] = DrawArgs(
            count, r.instance_count, first, r.base_vertex, r.first_instance);
    }
}
"#;

fn cull_wgsl() -> String {
    CULL.replace("PLANES", &(MAX_VIEWS * 6).to_string())
        .replace("MODES", &MAX_VIEWS.div_ceil(4).to_string())
        .replace("BENDS", &(MAX_VIEWS * 2).to_string())
        .replace("SWAY_ROOM", &format!("{:?}", super::frustum::SWAY_ROOM_M))
        + crate::land_curve::land_curve_wgsl!()
}

/// What one shadow multi-draw shares.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct ShadowKey {
    /// Through the alpha-tested pipeline with `albedo`.
    pub cutout: bool,
    pub albedo: Option<wgpu::BindGroup>,
    pub vertex: wgpu::Buffer,
    pub extras: wgpu::Buffer,
    pub index: wgpu::Buffer,
    pub index_format: wgpu::IndexFormat,
    pub instances: wgpu::Buffer,
}

/// A caster as the CPU worked it out this frame.
pub struct ShadowRow {
    pub id: EntityId,
    /// Its place among the shadow sources.
    pub order: u32,
    pub key: ShadowKey,
    pub bounds: Bounds,
    pub args: DrawIndexedArgs,
    /// First index and count of the coarser cut the far cascade draws.
    pub far: Option<(u32, u32)>,
    pub visible: bool,
    pub static_kind: StaticKind,
}

#[derive(Clone, Debug)]
pub struct ShadowGroup {
    pub key: ShadowKey,
    pub start: u32,
    pub len: u32,
    /// Non-removed rows in this group (`len - removed`).
    pub live: u32,
    /// How many live rows are strictly static (`StaticKind::Static`).
    pub strict_fixed: u32,
    /// How many live rows are settled swaying (`StaticKind::Swaying`).
    pub sway_fixed: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ShadowStamp {
    pub render: u64,
    pub resource: u64,
    pub space: SpaceId,
}

pub struct ShadowScene {
    pub(super) visibility: crate::scene::VisibilityChanges,
    pub stamp: Option<ShadowStamp>,
    ids: Vec<EntityId>,
    /// Each id's row.
    slots: HashMap<EntityId, usize>,
    /// Bounds and static classification per row, for the cache's change test.
    meta: Vec<(Bounds, StaticKind)>,
    /// Live moving and swaying rows only. Cache tests skip all rigid geometry.
    dynamic: crate::fast_map::HashSet<usize>,
    gpu_rows: Vec<GpuRow>,
    pub groups: Vec<ShadowGroup>,
    capacity: usize,
    rows_buf: wgpu::Buffer,
    pub args: wgpu::Buffer,
    pub counts: wgpu::Buffer,
    /// Each view's mode at the last [`Self::encode`] (3: not drawn).
    view_modes: [u32; MAX_VIEWS],
    /// Rows of casters removed since the last [`Self::apply`] (see
    /// `GpuScene`): they draw nothing and have no slot.
    dead: usize,
    /// Groups at the last [`Self::apply`].
    base_groups: usize,
    params: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    bind: Option<wgpu::BindGroup>,
}

impl ShadowScene {
    /// Release buffers even if shadows stay off. Keep the old caster rows
    /// and bounds so apply can still invalidate the right static layers.
    pub(super) fn forget_page_bindings(&mut self) {
        self.stamp = None;
        self.groups.clear();
    }

    pub fn new(device: &wgpu::Device) -> Self {
        let storage =
            |binding, read_only| kit::storage(binding, wgpu::ShaderStages::COMPUTE, read_only);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow-scene-cull"),
            entries: &[
                kit::uniform_sized(
                    0,
                    wgpu::ShaderStages::COMPUTE,
                    wgpu::BufferSize::new(std::mem::size_of::<Params>() as u64),
                ),
                storage(1, true),
                storage(2, false),
                storage(3, false),
            ],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow-scene-cull"),
            source: wgpu::ShaderSource::Wgsl(cull_wgsl().into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow-scene-cull"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("shadow-scene-cull"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: crate::render::pipeline_cache::get(device).as_ref(),
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shadow-scene-params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (rows_buf, args, counts) = buffers(device, 1);
        Self {
            visibility: Default::default(),
            dynamic: Default::default(),
            stamp: None,
            ids: Vec::new(),
            slots: HashMap::default(),
            meta: Vec::new(),
            gpu_rows: Vec::new(),
            groups: Vec::new(),
            capacity: 1,
            rows_buf,
            args,
            counts,
            view_modes: [3; MAX_VIEWS],
            dead: 0,
            base_groups: 0,
            params,
            layout,
            pipeline,
            bind: None,
        }
    }

    /// Take this frame's casters (any order); write the rows that changed.
    /// Returns the bounds of static casters that came, went or changed (the
    /// cached cascade layers they touch are out of date).
    pub fn apply(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rows: Vec<ShadowRow>,
    ) -> Vec<Bounds> {
        // Plain casters first, then the cutouts; groups in the order of
        // their first caster, casters in source order.
        #[allow(clippy::mutable_key_type)]
        let mut first: HashMap<&ShadowKey, u32> = HashMap::default();
        for r in &rows {
            let at = first.entry(&r.key).or_insert(r.order);
            *at = (*at).min(r.order);
        }
        let mut sort: Vec<(bool, u32, u32, usize)> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| (r.key.cutout, first[&r.key], r.order, i))
            .collect();
        drop(first);
        sort.sort_unstable();
        let mut taken: Vec<Option<ShadowRow>> = rows.into_iter().map(Some).collect();
        let rows: Vec<ShadowRow> = sort
            .into_iter()
            .map(|(.., i)| taken[i].take().expect("each row once"))
            .collect();

        let mut groups: Vec<ShadowGroup> = Vec::new();
        let mut group_of = Vec::with_capacity(rows.len());
        for (i, r) in rows.iter().enumerate() {
            match groups.last_mut() {
                Some(g) if g.key == r.key => {
                    g.len += 1;
                    g.live += 1;
                }
                _ => groups.push(ShadowGroup {
                    key: r.key.clone(),
                    start: i as u32,
                    len: 1,
                    live: 1,
                    strict_fixed: 0,
                    sway_fixed: 0,
                }),
            }
            let g = groups.len() - 1;
            groups[g].add_kind(r.static_kind);
            group_of.push((g as u32, groups[g].start));
        }
        let gpu_rows: Vec<GpuRow> = rows
            .iter()
            .zip(&group_of)
            .map(|(r, &(group, group_start))| gpu_row(r, group, group_start))
            .collect();

        // Static casters that changed, by id: old and new places.
        let old: HashMap<EntityId, (GpuRow, (Bounds, StaticKind))> = self
            .ids
            .iter()
            .zip(self.gpu_rows.iter().zip(&self.meta))
            .map(|(id, (row, meta))| (*id, (*row, *meta)))
            .collect();
        let mut changed = Vec::new();
        let mut kept = 0;
        for (r, row) in rows.iter().zip(&gpu_rows) {
            match old.get(&r.id) {
                Some((was, (bounds, was_kind))) => {
                    kept += 1;
                    let same = drawn_same(was, row);
                    if (was_kind.is_cached() || r.static_kind.is_cached())
                        && (!same || *was_kind != r.static_kind)
                    {
                        changed.push(*bounds);
                        changed.push(r.bounds);
                    }
                }
                None if r.static_kind.is_cached() => changed.push(r.bounds),
                None => {}
            }
        }
        if kept < old.len() {
            let now: crate::fast_map::HashSet<EntityId> = rows.iter().map(|r| r.id).collect();
            for (id, (_, (bounds, was_kind))) in &old {
                if was_kind.is_cached() && !now.contains(id) {
                    changed.push(*bounds);
                }
            }
        }

        let all = if gpu_rows.len() > self.capacity {
            self.capacity = gpu_rows
                .len()
                .checked_next_power_of_two()
                .expect("shadow row capacity overflow");
            (self.rows_buf, self.args, self.counts) = buffers(device, self.capacity);
            self.bind = None;
            true
        } else {
            false
        };
        let stride = std::mem::size_of::<GpuRow>();
        let mut i = 0;
        while i < gpu_rows.len() {
            if !all && self.gpu_rows.get(i) == Some(&gpu_rows[i]) {
                i += 1;
                continue;
            }
            let start = i;
            while i < gpu_rows.len() && (all || self.gpu_rows.get(i) != Some(&gpu_rows[i])) {
                i += 1;
            }
            queue.write_buffer(
                &self.rows_buf,
                (start * stride) as u64,
                bytemuck::cast_slice(&gpu_rows[start..i]),
            );
        }
        self.ids = rows.iter().map(|r| r.id).collect();
        self.slots = self
            .ids
            .iter()
            .enumerate()
            .map(|(i, id)| (*id, i))
            .collect();
        self.meta = rows.iter().map(|r| (r.bounds, r.static_kind)).collect();
        self.dynamic.clear();
        self.dynamic.extend(
            self.meta
                .iter()
                .enumerate()
                .filter_map(|(i, &(_, kind))| (kind != StaticKind::Static).then_some(i)),
        );
        self.gpu_rows = gpu_rows;
        self.groups = groups;
        self.dead = 0;
        self.base_groups = self.groups.len();
        changed
    }

    /// Whether casters added and removed one by one have left it untidy
    /// enough to build again (see `GpuScene::worn`).
    pub fn worn(&self) -> bool {
        self.dead * 4 > self.ids.len() || self.groups.len() > self.base_groups * 3 / 2 + 64
    }

    /// Whether `more` rows fit without new buffers.
    pub fn fits(&self, more: usize) -> bool {
        self.ids.len() + more <= self.capacity
    }

    /// Adds a caster after the others (in the last group if it shares its
    /// key) and writes its row; a static one adds its bounds to `changed`.
    /// The caller checks [`Self::fits`] first.
    pub fn add(&mut self, queue: &wgpu::Queue, row: ShadowRow, changed: &mut Vec<Bounds>) {
        let slot = self.ids.len();
        assert!(slot < self.capacity, "shadow scene add past its capacity");
        let at = u32::try_from(slot).expect("shadow rows exceed u32");
        match self.groups.last_mut() {
            Some(g) if g.key == row.key => {
                g.len += 1;
                g.live += 1;
            }
            _ => self.groups.push(ShadowGroup {
                key: row.key.clone(),
                start: at,
                len: 1,
                live: 1,
                strict_fixed: 0,
                sway_fixed: 0,
            }),
        }
        let group = self.groups.len() - 1;
        let g = &mut self.groups[group];
        g.add_kind(row.static_kind);
        let gpu = gpu_row(
            &row,
            u32::try_from(group).expect("shadow groups exceed u32"),
            g.start,
        );
        if row.static_kind.is_cached() {
            changed.push(row.bounds);
        }
        let stride = std::mem::size_of::<GpuRow>();
        queue.write_buffer(
            &self.rows_buf,
            (slot * stride) as u64,
            bytemuck::bytes_of(&gpu),
        );
        self.ids.push(row.id);
        self.slots.insert(row.id, slot);
        self.meta.push((row.bounds, row.static_kind));
        self.gpu_rows.push(gpu);
        self.track_dynamic(slot, row.static_kind);
    }

    /// Drops caster `id`'s row: it stays in place drawing nothing until the
    /// next [`Self::apply`]. A static one adds its bounds to `changed`.
    pub fn remove(&mut self, queue: &wgpu::Queue, id: EntityId, changed: &mut Vec<Bounds>) {
        let Some(slot) = self.slots.remove(&id) else {
            return;
        };
        let (bounds, was_kind) = self.meta[slot];
        let row = &mut self.gpu_rows[slot];
        let g = &mut self.groups[row.group as usize];
        g.live -= 1;
        g.remove_kind(was_kind);
        if was_kind.is_cached() {
            changed.push(bounds);
        }
        self.meta[slot].1 = StaticKind::Moving;
        row.fixed = StaticKind::Moving as u32;
        row.instance_count = 0;
        let stride = std::mem::size_of::<GpuRow>();
        queue.write_buffer(
            &self.rows_buf,
            (slot * stride) as u64,
            bytemuck::bytes_of(row),
        );
        self.dynamic.remove(&slot);
        self.dead += 1;
    }

    /// Whether the scene holds exactly `rows` (any order), as a rebuild from
    /// them would: the check of `ENGINE_SCENE_CHECK=1`.
    pub fn check(&self, rows: &[ShadowRow]) -> Result<(), String> {
        if rows.len() != self.slots.len() {
            return Err(format!(
                "{} casters held, {} wanted",
                self.slots.len(),
                rows.len()
            ));
        }
        let mut next = 0;
        for (i, g) in self.groups.iter().enumerate() {
            let (start, end) = (g.start as usize, (g.start + g.len) as usize);
            let rows_ok = self.gpu_rows[start..end]
                .iter()
                .all(|r| r.group as usize == i && r.group_start == g.start);
            let strict_fixed = self.gpu_rows[start..end]
                .iter()
                .filter(|r| r.fixed == StaticKind::Static as u32)
                .count() as u32;
            let sway_fixed = self.gpu_rows[start..end]
                .iter()
                .filter(|r| r.fixed == StaticKind::Swaying as u32)
                .count() as u32;
            let live = (start..end)
                .filter(|&slot| self.slots.get(&self.ids[slot]) == Some(&slot))
                .count() as u32;
            if start != next
                || !rows_ok
                || strict_fixed != g.strict_fixed
                || sway_fixed != g.sway_fixed
                || live != g.live
            {
                return Err(format!("group {i} at row {start} does not match its rows"));
            }
            next = end;
        }
        if next != self.ids.len() {
            return Err(format!("groups cover {next} of {} rows", self.ids.len()));
        }
        for (slot, (id, row)) in self.ids.iter().zip(&self.gpu_rows).enumerate() {
            if self.slots.get(id) != Some(&slot) && (row.instance_count != 0 || row.fixed != 0) {
                return Err(format!("dead row {slot} still draws"));
            }
        }
        for r in rows {
            let Some(&slot) = self.slots.get(&r.id) else {
                return Err(format!("caster {} has no row", r.id));
            };
            let g = self.gpu_rows[slot];
            let group = &self.groups[g.group as usize];
            if group.key != r.key {
                return Err(format!("caster {}: another group", r.id));
            }
            let sphere = [
                r.bounds.centre.x,
                r.bounds.centre.y,
                r.bounds.centre.z,
                r.bounds.radius,
            ];
            let count = if r.visible { r.args.instance_count } else { 0 };
            if g.sphere != sphere
                || g.index_count != r.args.index_count
                || g.instance_count != count
                || g.first_index != r.args.first_index
                || g.base_vertex != r.args.base_vertex
                || g.first_instance != r.args.first_instance
                || g.fixed != r.static_kind as u32
                || self.meta[slot] != (r.bounds, r.static_kind)
            {
                return Err(format!(
                    "caster {}: row {g:?}, wanted {:?} static_kind {:?}",
                    r.id, r.bounds, r.static_kind
                ));
            }
        }
        let strict: u32 = self.groups.iter().map(|g| g.strict_fixed).sum();
        let want_strict = rows
            .iter()
            .filter(|r| r.static_kind == StaticKind::Static)
            .count() as u32;
        let sway: u32 = self.groups.iter().map(|g| g.sway_fixed).sum();
        let want_sway = rows
            .iter()
            .filter(|r| r.static_kind == StaticKind::Swaying)
            .count() as u32;
        if strict != want_strict || sway != want_sway {
            return Err(format!(
                "groups count ({strict}, {sway}) static/sway casters, ({want_strict}, {want_sway}) wanted"
            ));
        }
        Ok(())
    }

    /// Whether caster `id` has a row.
    pub fn has(&self, id: EntityId) -> bool {
        self.slots.contains_key(&id)
    }

    /// Updates the row of a caster that moved or got a new instance list
    /// (see `World::touch`), and adds to `changed` the bounds it had and
    /// has if it is or was a static caster. `Err` when the row cannot be
    /// patched in place (another group now): build the scene again with
    /// [`Self::apply`].
    pub fn patch(
        &mut self,
        queue: &wgpu::Queue,
        row: &ShadowRow,
        changed: &mut Vec<Bounds>,
    ) -> Result<(), ()> {
        // No row: not a caster the scene holds (see `GpuScene::patch`).
        let Some(&slot) = self.slots.get(&row.id) else {
            return Ok(());
        };
        let was = self.gpu_rows[slot];
        if self.groups[was.group as usize].key != row.key {
            return Err(());
        }
        let now = gpu_row(row, was.group, was.group_start);
        let (bounds, was_kind) = self.meta[slot];
        if (was_kind.is_cached() || row.static_kind.is_cached())
            && (!drawn_same(&was, &now) || was_kind != row.static_kind)
        {
            changed.push(bounds);
            changed.push(row.bounds);
        }
        if was_kind != row.static_kind {
            self.track_dynamic(slot, row.static_kind);
            let g = &mut self.groups[was.group as usize];
            g.remove_kind(was_kind);
            g.add_kind(row.static_kind);
        }
        self.meta[slot] = (row.bounds, row.static_kind);
        if was != now {
            self.gpu_rows[slot] = now;
            let stride = std::mem::size_of::<GpuRow>();
            queue.write_buffer(
                &self.rows_buf,
                (slot * stride) as u64,
                bytemuck::bytes_of(&now),
            );
        }
        Ok(())
    }

    /// Recheck the static classification of `ids`; returns the bounds of those
    /// that changed (see [`Self::apply`]).
    pub fn refresh_fixed(
        &mut self,
        queue: &wgpu::Queue,
        ids: &[EntityId],
        mut kind_of: impl FnMut(EntityId) -> StaticKind,
    ) -> Vec<Bounds> {
        let mut changed = Vec::new();
        let stride = std::mem::size_of::<GpuRow>();
        for id in ids {
            let Some(&i) = self.slots.get(id) else {
                continue;
            };
            let was = self.meta[i].1;
            let now = kind_of(*id);
            if now != was {
                self.track_dynamic(i, now);
                self.meta[i].1 = now;
                self.gpu_rows[i].fixed = now as u32;
                let g = &mut self.groups[self.gpu_rows[i].group as usize];
                g.remove_kind(was);
                g.add_kind(now);
                changed.push(self.meta[i].0);
                queue.write_buffer(
                    &self.rows_buf,
                    (i * stride) as u64,
                    bytemuck::bytes_of(&self.gpu_rows[i]),
                );
            }
        }
        changed
    }

    /// Test every row against the views (`views[slot]`: its frustum and
    /// mode, `None` when not drawn) and write their draws.
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        views: &[Option<(Frustum, ViewMode)>],
    ) {
        let mut params = Params::zeroed();
        params.rows = u32::try_from(self.ids.len()).expect("shadow rows exceed u32");
        params.views = u32::try_from(views.len().min(MAX_VIEWS)).expect("view count");
        params.capacity = u32::try_from(self.capacity).expect("shadow capacity exceeds u32");
        for (v, view) in views.iter().take(MAX_VIEWS).enumerate() {
            let mode = match view {
                Some((frustum, mode)) => {
                    params.min_radius[v / 4][v % 4] = frustum.min_radius;
                    params.bends[v] = frustum.curve_raw();
                    let reach = frustum.reach();
                    params.reach[v] = [reach.min, reach.max].map(|p| p.extend(0.0).to_array());
                    for (k, plane) in frustum.planes().iter().enumerate() {
                        params.planes[v * 6 + k] = plane.to_array();
                    }
                    *mode as u32
                }
                None => SKIP,
            };
            params.modes[v / 4][v % 4] = mode;
            params.far[v / 4][v % 4] =
                u32::from(super::shadow_view_of(v) == super::shadow::FAR_CASCADE);
            self.view_modes[v] = mode;
        }
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        encoder.clear_buffer(&self.counts, 0, None);
        if self.ids.is_empty() {
            return;
        }
        let bind = self.bind.get_or_insert_with(|| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow-scene-cull"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.rows_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.args.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.counts.as_entire_binding(),
                    },
                ],
            })
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("shadow-scene-cull"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &*bind, &[]);
        pass.dispatch_workgroups(params.rows.div_ceil(GROUP), 1, 1);
    }

    /// Whether group `g` can have draws in `view` this frame: a view of
    /// moving casters skips all-static groups, a static view all-moving
    /// ones, so a cached cascade records only what can move.
    pub fn draws(&self, view: usize, g: &ShadowGroup) -> bool {
        group_draws_for_mode(self.view_modes.get(view).copied().unwrap_or(SKIP), g)
    }

    /// Whether any group can emit draws for `mode` (used to skip empty dynamic
    /// shadow passes completely on cache hits).
    pub fn has_draws_for_mode(&self, mode: ViewMode) -> bool {
        let raw = mode as u32;
        self.groups.iter().any(|g| group_draws_for_mode(raw, g))
    }

    fn track_dynamic(&mut self, slot: usize, kind: StaticKind) {
        if kind == StaticKind::Static {
            self.dynamic.remove(&slot);
        } else {
            self.dynamic.insert(slot);
        }
    }

    /// What may cast into `view` and has not stood still for a while.
    pub fn moving<'a>(
        &'a self,
        view: &'a Frustum,
        calm: bool,
    ) -> impl Iterator<Item = EntityId> + 'a {
        (self.dynamic.iter())
            .filter(move |&&i| self.drawn(i) && self.moves_in(i, view, calm))
            .map(|&i| self.ids[i])
    }

    /// Whether anything that stands still may cast into `view`.
    pub fn stands_in(&self, view: &Frustum, calm: bool) -> bool {
        (self.meta.iter().enumerate()).any(|(i, (bounds, kind))| {
            kind.is_cached() && !kind.moves(calm) && view.intersects(*bounds) && self.drawn(i)
        })
    }

    /// Whether `id` casts a shadow now.
    pub fn casts(&self, id: EntityId) -> bool {
        self.slots.get(&id).is_some_and(|&slot| self.drawn(slot))
    }

    fn drawn(&self, slot: usize) -> bool {
        self.gpu_rows[slot].instance_count != 0
    }

    fn moves_in(&self, slot: usize, view: &Frustum, calm: bool) -> bool {
        let (bounds, kind) = self.meta[slot];
        kind.moves_in(view, bounds, calm)
    }

    /// Number of live rows counted as static in this scene (`still_sway`
    /// includes settled swaying meshes).
    pub fn static_count(&self, still_sway: bool) -> u32 {
        self.groups
            .iter()
            .map(|g| {
                if still_sway {
                    g.strict_fixed + g.sway_fixed
                } else {
                    g.strict_fixed
                }
            })
            .sum()
    }

    /// Byte offsets of view `view`'s group `g`: its first draw and its count.
    pub fn offsets(&self, view: usize, g: &ShadowGroup, index: usize) -> (u64, u64) {
        let base = (view * self.capacity) as u64;
        let stride = std::mem::size_of::<DrawIndexedArgs>() as u64;
        (
            (base + u64::from(g.start)) * stride,
            (base + index as u64) * 4,
        )
    }
}

impl ShadowGroup {
    fn add_kind(&mut self, kind: StaticKind) {
        match kind {
            StaticKind::Moving => {}
            StaticKind::Swaying => self.sway_fixed += 1,
            StaticKind::Static => self.strict_fixed += 1,
        }
    }

    fn remove_kind(&mut self, kind: StaticKind) {
        match kind {
            StaticKind::Moving => {}
            StaticKind::Swaying => self.sway_fixed -= 1,
            StaticKind::Static => self.strict_fixed -= 1,
        }
    }
}

fn mode_draws_counts(mode: u32, live: u32, strict_fixed: u32, sway_fixed: u32) -> bool {
    if live == 0 {
        return false;
    }
    match mode {
        0 => true,
        1 => strict_fixed < live,
        2 => strict_fixed > 0,
        4 => strict_fixed + sway_fixed < live,
        5 => strict_fixed + sway_fixed > 0,
        _ => false,
    }
}

fn group_draws_for_mode(mode: u32, g: &ShadowGroup) -> bool {
    mode_draws_counts(mode, g.live, g.strict_fixed, g.sway_fixed)
}

fn gpu_row(row: &ShadowRow, group: u32, group_start: u32) -> GpuRow {
    GpuRow {
        sphere: row.bounds.centre.extend(row.bounds.radius).to_array(),
        index_count: row.args.index_count,
        instance_count: if row.visible {
            row.args.instance_count
        } else {
            0
        },
        first_index: row.args.first_index,
        base_vertex: row.args.base_vertex,
        first_instance: row.args.first_instance,
        fixed: row.static_kind as u32,
        group,
        group_start,
        low: row.bounds.space.min.extend(0.0).to_array(),
        high: row.bounds.space.max.extend(0.0).to_array(),
        far: row
            .far
            .map_or([0; 4], |(first, count)| [first, count, 0, 0]),
    }
}

/// Whether two rows draw the same (the group fields aside).
fn drawn_same(a: &GpuRow, b: &GpuRow) -> bool {
    a.sphere == b.sphere
        && (a.low, a.high, a.far) == (b.low, b.high, b.far)
        && a.index_count == b.index_count
        && a.instance_count == b.instance_count
        && a.first_index == b.first_index
        && a.base_vertex == b.base_vertex
        && a.first_instance == b.first_instance
}

fn buffers(device: &wgpu::Device, capacity: usize) -> (wgpu::Buffer, wgpu::Buffer, wgpu::Buffer) {
    let rows = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shadow-scene-rows"),
        size: (capacity * std::mem::size_of::<GpuRow>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let args = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shadow-scene-draws"),
        size: (capacity * MAX_VIEWS * std::mem::size_of::<DrawIndexedArgs>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
        mapped_at_creation: false,
    });
    let counts = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shadow-scene-counts"),
        size: (capacity * MAX_VIEWS * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::INDIRECT
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    (rows, args, counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lamp_reuse_depends_on_motion_inside_its_own_face() {
        let view = Frustum::from_view_projection(glam::Mat4::IDENTITY);
        let b = Bounds::ball(glam::Vec3::Z * 0.5, 0.2);
        assert!(StaticKind::Moving.moves_in(&view, b, true));
        assert!(StaticKind::Swaying.moves_in(&view, b, false));
        assert!(!StaticKind::Swaying.moves_in(&view, b, true));
        assert!(!StaticKind::Static.moves_in(&view, b, false));
        let far = Bounds::ball(glam::Vec3::X * 50., b.radius);
        assert!(!StaticKind::Moving.moves_in(&view, far, false));
        assert!(!StaticKind::Swaying.moves_in(&view, far, false));
    }

    #[test]
    fn cull_shader_is_valid_wgsl() {
        crate::render::assert_valid_wgsl(&cull_wgsl());
    }

    #[test]
    fn group_mode_filtering_matches_static_swaying_and_moving_counts() {
        // All strictly static: skips Moving and MovingNoSway, draws Static and StaticWithSway.
        assert!(!mode_draws_counts(ViewMode::Moving as u32, 4, 4, 0));
        assert!(!mode_draws_counts(ViewMode::MovingNoSway as u32, 4, 4, 0));
        assert!(mode_draws_counts(ViewMode::Static as u32, 4, 4, 0));
        assert!(mode_draws_counts(ViewMode::StaticWithSway as u32, 4, 4, 0));

        // All swaying-static trees: draws in Moving (near windy cascade), skipped in MovingNoSway
        // (far/calm cascade), skipped in Static, drawn in StaticWithSway.
        assert!(mode_draws_counts(ViewMode::Moving as u32, 4, 0, 4));
        assert!(!mode_draws_counts(ViewMode::MovingNoSway as u32, 4, 0, 4));
        assert!(!mode_draws_counts(ViewMode::Static as u32, 4, 0, 4));
        assert!(mode_draws_counts(ViewMode::StaticWithSway as u32, 4, 0, 4));

        // Mixed static + swaying + 1 moving row: draws in all active modes.
        assert!(mode_draws_counts(ViewMode::Moving as u32, 5, 2, 2));
        assert!(mode_draws_counts(ViewMode::MovingNoSway as u32, 5, 2, 2));
        assert!(mode_draws_counts(ViewMode::Static as u32, 5, 2, 2));
        assert!(mode_draws_counts(ViewMode::StaticWithSway as u32, 5, 2, 2));

        // Dead group (live == 0): never draws.
        assert!(!mode_draws_counts(ViewMode::All as u32, 0, 0, 0));
        assert!(!mode_draws_counts(ViewMode::Moving as u32, 0, 0, 0));
        assert!(!mode_draws_counts(SKIP, 4, 2, 1));
    }
}
