//! The GPU scene: every opaque single mesh of the live space as a row that
//! stays on the GPU from frame to frame, as professional engines keep their
//! scene. The CPU writes a row only when its mesh changes; each frame the
//! GPU tests every row (view, and the depth pyramid when occlusion culling
//! is on) and writes the draw arguments itself (see `occlusion.rs`).
//!
//! Rows are sorted by what a multi-draw shares (texture or material-table
//! group, geometry and instance buffers), so each such group is one range
//! of rows and goes out as one `multi_draw_indexed_indirect` per pass.

use super::occlusion::CandidateMesh;
use crate::fast_map::HashMap;
use crate::portal::SpaceId;
use crate::world::EntityId;
use std::sync::Arc;

/// Whether the GPU scene is switched off (`ENGINE_GPU_SCENE=0`).
pub fn disabled_by_env() -> bool {
    !crate::env::flag("ENGINE_GPU_SCENE", true)
}

/// Whether multi-draws take their count from the GPU is switched off
/// (`ENGINE_DRAW_COUNT=0`: every row is drawn, hidden ones with no
/// instances).
pub fn draw_count_disabled_by_env() -> bool {
    !crate::env::flag("ENGINE_DRAW_COUNT", true)
}

/// Whether multi-draws may take their count from the GPU on this adapter.
/// Not on Mesa's software driver (lavapipe, the verify runs' and CI's
/// GPU): it carries a draw-count multi-draw's count over to the plain
/// indirect draws after it, so after an empty group (nothing of it in view)
/// the GPU-culled instanced props drew nothing.
pub fn draw_counts_trusted(info: &wgpu::AdapterInfo) -> bool {
    !(info.backend == wgpu::Backend::Vulkan && info.driver.eq_ignore_ascii_case("llvmpipe"))
}

/// What one multi-draw shares.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct GroupKey {
    /// Drawn through the texture-array pipeline (`bind` is the table).
    pub bindless: bool,
    /// Eligible for fragment-less `depth_prepass_solid` in the depth prepass.
    pub solid_depth: bool,
    pub bind: wgpu::BindGroup,
    pub vertex: wgpu::Buffer,
    pub extras: wgpu::Buffer,
    pub index: wgpu::Buffer,
    pub index_format: wgpu::IndexFormat,
    pub instances: wgpu::Buffer,
}

/// A range of rows that share a [`GroupKey`].
#[derive(Clone, Debug)]
pub struct SceneGroup {
    pub key: GroupKey,
    pub start: u32,
    pub len: u32,
}

/// What, when unchanged, means no row needs looking at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SceneStamp {
    pub render: u64,
    pub resource: u64,
    pub table: u64,
    pub space: SpaceId,
}

/// One row as the CPU worked it out.
pub struct SceneRow {
    pub id: EntityId,
    /// Nearest distance key at layout build. Groups start with the
    /// nearest member and keep source order on ties.
    pub order: u32,
    pub key: GroupKey,
    pub mesh: CandidateMesh,
}

/// Rows to write after a sync: `start..start + len`, and whether their
/// "seen last frame" flags must be set again (a different mesh now).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowWrite {
    pub start: usize,
    pub len: usize,
    pub reset_seen: bool,
}

#[derive(Default)]
pub struct GpuScene {
    pub(super) visibility: crate::scene::VisibilityChanges,
    pub stamp: Option<SceneStamp>,
    pub ids: Vec<EntityId>,
    pub slots: Arc<HashMap<EntityId, u32>>,
    pub rows: Vec<CandidateMesh>,
    keys: Vec<GroupKey>,
    pub groups: Vec<SceneGroup>,
    /// Rows written last sync (for the frame stats).
    pub written: usize,
    /// The last sync changed which rows form which group.
    pub regrouped: bool,
    /// Rows of meshes removed since the last [`Self::apply`]: they draw no
    /// instances and no longer have a slot.
    dead: usize,
    /// Groups at the last [`Self::apply`] (rows added one by one may
    /// start new ones).
    base_groups: usize,
}

impl GpuScene {
    /// Tombstones still own page buffers through both keys and groups.
    /// Keep row identity and visibility history for the next apply.
    pub(super) fn forget_page_bindings(&mut self) {
        self.stamp = None;
        self.keys.clear();
        self.groups.clear();
    }

    /// Take this frame's rows (any order); returns the ranges to write.
    /// `all` asks for every row to be written again (new GPU buffers).
    pub fn apply(&mut self, rows: Vec<SceneRow>, all: bool) -> Vec<RowWrite> {
        // wgpu handles hash by their id, which never changes.
        #[allow(clippy::mutable_key_type)]
        let mut first: HashMap<&GroupKey, (u32, usize)> = HashMap::default();
        for (i, r) in rows.iter().enumerate() {
            let at = first.entry(&r.key).or_insert((r.order, i));
            at.0 = at.0.min(r.order);
        }
        let mut sort: Vec<_> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| {
                (
                    !r.key.solid_depth,
                    r.key.bindless,
                    first[&r.key],
                    r.order,
                    i,
                )
            })
            .collect();
        drop(first);
        sort.sort_unstable();
        let mut taken: Vec<Option<SceneRow>> = rows.into_iter().map(Some).collect();
        let rows: Vec<SceneRow> = sort
            .into_iter()
            .map(|(.., i)| taken[i].take().expect("each row once"))
            .collect();
        let same_order = !all
            && rows.len() == self.ids.len()
            && rows.len() == self.keys.len()
            && rows
                .iter()
                .zip(&self.ids)
                .zip(&self.keys)
                .all(|((r, id), k)| r.id == *id && r.key == *k);
        let mut dirty: Vec<(usize, bool)> = Vec::new();
        for (i, r) in rows.iter().enumerate() {
            let same_id = !all && self.ids.get(i) == Some(&r.id);
            let same_mesh = same_id && self.rows.get(i) == Some(&r.mesh);
            if !same_mesh {
                dirty.push((i, !same_id));
            }
        }
        let writes = runs(&dirty);
        self.written = dirty.len();
        self.regrouped = !same_order;
        if !same_order {
            self.ids = rows.iter().map(|r| r.id).collect();
            self.slots = Arc::new(
                self.ids
                    .iter()
                    .enumerate()
                    .map(|(i, id)| (*id, u32::try_from(i).expect("scene row exceeds u32")))
                    .collect(),
            );
            self.keys = rows.iter().map(|r| r.key.clone()).collect();
            self.groups.clear();
            for (i, key) in self.keys.iter().enumerate() {
                match self.groups.last_mut() {
                    Some(g) if g.key == *key => g.len += 1,
                    _ => self.groups.push(SceneGroup {
                        key: key.clone(),
                        start: i as u32,
                        len: 1,
                    }),
                }
            }
        }
        self.rows = rows.into_iter().map(|r| r.mesh).collect();
        self.dead = 0;
        self.base_groups = self.groups.len();
        writes
    }

    /// Whether rows added and removed one by one have left it untidy
    /// enough to build again (dead rows, groups split up).
    pub fn worn(&self) -> bool {
        self.dead * 4 > self.ids.len() || self.groups.len() > self.base_groups * 3 / 2 + 64
    }

    /// Adds a row after the others (in the last group if it shares its
    /// key); its slot. The caller writes it and its row group.
    pub fn add(&mut self, row: SceneRow) -> usize {
        let slot = self.ids.len();
        let at = u32::try_from(slot).expect("scene row exceeds u32");
        match self.groups.last_mut() {
            Some(g) if g.key == row.key => g.len += 1,
            _ => self.groups.push(SceneGroup {
                key: row.key.clone(),
                start: at,
                len: 1,
            }),
        }
        self.ids.push(row.id);
        Arc::make_mut(&mut self.slots).insert(row.id, at);
        self.keys.push(row.key);
        self.rows.push(row.mesh);
        slot
    }

    /// Each row's group index and that group's first row from `start` (see
    /// [`Self::row_groups`]).
    pub fn row_groups_from(&self, start: usize) -> Vec<[u32; 2]> {
        let mut out = Vec::with_capacity(self.ids.len().saturating_sub(start));
        for (i, g) in self.groups.iter().enumerate() {
            let end = (g.start + g.len) as usize;
            if end <= start {
                continue;
            }
            let at = [u32::try_from(i).expect("group count exceeds u32"), g.start];
            let from = (g.start as usize).max(start);
            out.extend(std::iter::repeat_n(at, end - from));
        }
        out
    }

    /// Drops entity `id`'s row: it stays in place drawing nothing until the
    /// next [`Self::apply`]. Its slot, to write, if it had one.
    pub fn remove(&mut self, id: EntityId) -> Option<usize> {
        let slot = Arc::make_mut(&mut self.slots).remove(&id)? as usize;
        self.rows[slot].instance_count = 0;
        self.dead += 1;
        Some(slot)
    }

    /// Updates the row of an entity that moved or got a new instance list
    /// (see `World::touch`). `Err` when the row cannot be patched in place
    /// (it now belongs to another group): the scene must be built again. `Ok(Some(slot))` when the row changed and must
    /// be written, `Ok(None)` when it is the same.
    pub fn patch(&mut self, row: &SceneRow) -> Result<Option<usize>, ()> {
        // No row: not a mesh the scene draws (which meshes it draws changes
        // only with the render epoch, and then the scene is built again).
        let Some(&slot) = self.slots.get(&row.id) else {
            return Ok(None);
        };
        let slot = slot as usize;
        if self.keys.get(slot) != Some(&row.key) {
            return Err(());
        }
        if self.rows[slot] == row.mesh {
            return Ok(None);
        }
        self.rows[slot] = row.mesh;
        Ok(Some(slot))
    }

    /// Whether the scene holds exactly `rows` (any order), as a rebuild from
    /// them would: the check of `ENGINE_SCENE_CHECK=1`. Names the first
    /// difference.
    pub fn check(&self, rows: &[SceneRow]) -> Result<(), String> {
        if rows.len() != self.slots.len() {
            return Err(format!(
                "{} rows held, {} wanted",
                self.slots.len(),
                rows.len()
            ));
        }
        let mut next = 0;
        for g in &self.groups {
            let (start, end) = (g.start as usize, (g.start + g.len) as usize);
            if start != next || self.keys[start..end].iter().any(|k| *k != g.key) {
                return Err(format!("group at row {start} is not one run of its key"));
            }
            next = end;
        }
        if next != self.ids.len() {
            return Err(format!("groups cover {next} of {} rows", self.ids.len()));
        }
        for (slot, (id, row)) in self.ids.iter().zip(&self.rows).enumerate() {
            if self.slots.get(id) != Some(&(slot as u32)) && row.instance_count != 0 {
                return Err(format!("dead row {slot} still draws"));
            }
        }
        for r in rows {
            let Some(&slot) = self.slots.get(&r.id) else {
                return Err(format!("entity {} has no row", r.id));
            };
            let slot = slot as usize;
            if self.keys[slot] != r.key {
                return Err(format!("entity {}: another group", r.id));
            }
            if self.rows[slot] != r.mesh {
                return Err(format!(
                    "entity {}: row {:?}, wanted {:?}",
                    r.id, self.rows[slot], r.mesh
                ));
            }
        }
        Ok(())
    }

    /// Each row's group index and that group's first row (for the GPU's
    /// per-group compaction).
    pub fn row_groups(&self) -> Vec<[u32; 2]> {
        let mut out = Vec::with_capacity(self.ids.len());
        for (i, g) in self.groups.iter().enumerate() {
            let at = [u32::try_from(i).expect("group count exceeds u32"), g.start];
            out.extend(std::iter::repeat_n(at, g.len as usize));
        }
        out
    }
}

/// Consecutive dirty rows with the same flag, as ranges.
fn runs(dirty: &[(usize, bool)]) -> Vec<RowWrite> {
    let mut out: Vec<RowWrite> = Vec::new();
    for &(i, reset_seen) in dirty {
        match out.last_mut() {
            Some(w) if w.start + w.len == i && w.reset_seen == reset_seen => w.len += 1,
            _ => out.push(RowWrite {
                start: i,
                len: 1,
                reset_seen,
            }),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_split_on_gaps_and_flags() {
        let w = runs(&[(0, false), (1, false), (2, true), (5, true), (6, true)]);
        assert_eq!(
            w,
            vec![
                RowWrite {
                    start: 0,
                    len: 2,
                    reset_seen: false
                },
                RowWrite {
                    start: 2,
                    len: 1,
                    reset_seen: true
                },
                RowWrite {
                    start: 5,
                    len: 2,
                    reset_seen: true
                },
            ]
        );
    }

    /// Draw a full-screen triangle with a plain indirect draw, right after
    /// a draw-count multi-draw whose count is zero when `after_count`; true
    /// when it shows.
    fn plain_draw_shows(device: &wgpu::Device, queue: &wgpu::Queue, after_count: bool) -> bool {
        use wgpu::util::DeviceExt;
        const SHADER: &str = r#"
@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
    return vec4<f32>(p, 0.5, 1.0);
}
@fragment
fn fs() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 1.0, 1.0, 1.0);
}
"#;
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            multiview: None,
            cache: None,
        });
        let indirect = wgpu::BufferUsages::INDIRECT;
        let buffer = |data: &[u32], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(data),
                usage,
            })
        };
        let index = buffer(&[0, 1, 2], wgpu::BufferUsages::INDEX);
        // One triangle, one instance.
        let args = buffer(&[3, 1, 0, 0, 0], indirect);
        let counts = buffer(&[0], indirect);
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256 * 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_index_buffer(index.slice(..), wgpu::IndexFormat::Uint32);
            if after_count {
                pass.multi_draw_indexed_indirect_count(&args, 0, &counts, 0, 1);
            }
            pass.draw_indexed_indirect(&args, 0);
        }
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &read,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(4),
                },
            },
            wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(enc.finish()));
        read.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        device.poll(wgpu::PollType::Wait).expect("poll");
        let px = read.slice(..).get_mapped_range()[256 + 4];
        px == 255
    }

    /// Some drivers (Mesa's lavapipe) carry a draw-count multi-draw's count
    /// over to the plain indirect draws after it, so those draw nothing
    /// when it was zero: the GPU scene's empty groups then hid the instanced
    /// props drawn after them. Draw counts are used only on drivers where
    /// plain draws after them still show.
    #[test]
    fn plain_draws_after_draw_counts_show_where_draw_counts_are_used() {
        if !crate::gpu_field::verify::gpu_tests_enabled() {
            return;
        }
        let instance = wgpu::Instance::default();
        let adapter =
            pollster::block_on(instance.request_adapter(&Default::default())).expect("adapter");
        let wanted =
            wgpu::Features::MULTI_DRAW_INDIRECT | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT;
        if !adapter.features().contains(wanted) {
            return;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wanted,
            ..Default::default()
        }))
        .expect("device");
        assert!(
            plain_draw_shows(&device, &queue, false),
            "the test draw shows"
        );
        let info = adapter.get_info();
        if draw_counts_trusted(&info) {
            assert!(
                plain_draw_shows(&device, &queue, true),
                "{info:?} uses draw counts, yet a plain draw after an empty one draws nothing"
            );
        }
    }
}
