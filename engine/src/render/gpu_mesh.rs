use super::frustum::{Aabb, Bounds};
use super::geometry::{CardMesh, GpuGeometry, GpuInstances, MeshArenas};
use super::instance_cull::CullTarget;
use super::surface_rows::{self, RowLease};
use crate::mesh::{BuiltMesh, GpuVertex, InstanceRaw, Vertex};
use glam::Mat4;
use std::ops::Range;
use std::sync::Arc;

/// Geometry and counts one `GpuMesh` is built from.
struct MeshGpuSource {
    geometry: Arc<GpuGeometry>,
    index_count: usize,
    opaque_index_count: usize,
    vertex_count: usize,
    local_bounds: Option<Bounds>,
    local_box: Option<Aabb>,
    sways: bool,
    mesh_solid_depth: bool,
    shadow_lod: Option<(u32, u32)>,
}

/// A mesh made ready for the GPU on the CPU: its packed vertices, its
/// indices (the far shadow cut after its own) and what a draw needs to
/// know of it. Making one is most of an upload's CPU time and needs no
/// device, so it can run on worker threads.
#[derive(Clone)]
pub(crate) struct PackedMesh {
    pub(super) card: CardMesh,
    /// Keeps the surfaces the vertices name in the shared table.
    pub(super) rows: Arc<RowLease>,
    pub(super) index_count: usize,
    pub(super) opaque_index_count: usize,
    pub(super) shadow_lod_len: usize,
    pub(super) local_bounds: Option<Bounds>,
    pub(super) local_box: Option<Aabb>,
    pub(super) sways: bool,
    pub(super) mesh_solid_depth: bool,
}

impl std::fmt::Debug for PackedMesh {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "PackedMesh({} vertices, {} indices)",
            self.card.vertices.len(),
            self.card.index_count()
        )
    }
}

/// The vertices as the card stores them, and the lease on their surfaces.
fn pack_vertices(
    all: &[Vertex],
    own_color: impl Fn(usize) -> bool,
) -> (Vec<GpuVertex>, Arc<RowLease>) {
    let mut wanted = Vec::new();
    let mut at = crate::fast_map::HashMap::default();
    // Each vertex's place in `wanted`: mostly the one before it has too.
    let places: Vec<usize> = all
        .iter()
        .enumerate()
        .scan(None, |last, (i, v)| {
            let row = v.surface_row(own_color(i));
            let place = match *last {
                Some((r, place)) if r == row => place,
                _ => *at.entry(row).or_insert_with(|| {
                    wanted.push(row);
                    wanted.len() - 1
                }),
            };
            *last = Some((row, place));
            Some(place)
        })
        .collect();
    let (numbers, lease) = surface_rows::lease(&wanted);
    let vertices = all
        .iter()
        .zip(places)
        .map(|(v, p)| v.to_gpu(numbers[p]))
        .collect();
    (vertices, lease)
}

impl PackedMesh {
    /// Reuse the box measured during packing for geometry page ownership.
    pub(super) fn centre(&self) -> Option<glam::Vec3> {
        self.local_box.as_ref().map(|b| (b.min + b.max) * 0.5)
    }

    /// Roughly the milliseconds its upload takes of a frame (the copy, and
    /// now and then a new page), for the frame's spare time.
    pub(crate) fn upload_ms(&self) -> f32 {
        const BYTES_PER_MS: f32 = 2.5e6;
        self.card.bytes() as f32 / BYTES_PER_MS
    }

    pub(crate) fn new(mesh: &BuiltMesh) -> Self {
        let interleaved = mesh.to_interleaved();
        let (vertices, rows) = pack_vertices(&interleaved, |i| {
            mesh.surface_overrides.at_or(i, mesh.surface).own_color
        });
        let indices = if mesh.shadow_lod.is_empty() {
            mesh.indices.clone()
        } else {
            let mut all = Vec::with_capacity(mesh.indices.len() + mesh.shadow_lod.len());
            all.extend_from_slice(&mesh.indices);
            all.extend_from_slice(&mesh.shadow_lod);
            all
        };
        let sways = interleaved.iter().any(|v| vertex_sways(v.surface3[3]));
        let opaque_index_count = mesh.opaque_index_count.min(mesh.indices.len());
        let mesh_solid_depth = if opaque_index_count == mesh.indices.len() {
            !interleaved
                .iter()
                .any(|v| vertex_may_discard_depth(v.color[3], v.surface3[3]))
        } else {
            !mesh.indices[..opaque_index_count].iter().any(|&idx| {
                interleaved
                    .get(idx as usize)
                    .is_some_and(|v| vertex_may_discard_depth(v.color[3], v.surface3[3]))
            })
        };
        Self {
            card: CardMesh::new(&vertices, indices),
            rows,
            index_count: mesh.indices.len(),
            opaque_index_count,
            shadow_lod_len: mesh.shadow_lod.len(),
            local_bounds: Bounds::around(&mesh.positions),
            local_box: Aabb::around(&mesh.positions),
            sways,
            mesh_solid_depth,
        }
    }
}

/// Whether a vertex sways, in the wind (vegetation profiles 8 to 10) or in
/// the current ([`crate::mesh::PROFILE_IN_CURRENT`]), as the scene and shadow
/// vertex shaders test `surface3.w`.
pub(crate) fn vertex_sways(profile: f32) -> bool {
    profile > 7.5 && profile < 11.5
}

/// Whether a vertex's alpha or surface profile can cause `fs_depth` to discard
/// (vertex alpha < 0.999, broadleaf/needled foliage 6..7, leaf cards 8, or far
/// vegetation silhouettes 10).
pub(crate) fn vertex_may_discard_depth(color_a: f32, profile: f32) -> bool {
    color_a < 0.999 || (profile > 5.5 && profile < 10.5 && !(8.5..=9.5).contains(&profile))
}

pub struct GpuMesh {
    /// The arena page's vertex buffer: draw with [`Self::base_vertex`].
    pub vertex_buf: wgpu::Buffer,
    /// The page's point extras ([`crate::mesh::CardExtra`]), vertex slot 2.
    pub extras_buf: wgpu::Buffer,
    /// The arena page's index buffer: draw with [`Self::indices`].
    pub index_buf: wgpu::Buffer,
    /// The format to bind `index_buf` with (16-bit for most meshes).
    pub index_format: wgpu::IndexFormat,
    /// Where this mesh's vertices start in `vertex_buf`.
    pub base_vertex: i32,
    /// Where this mesh's indices start in `index_buf`.
    pub first_index: u32,
    /// Its place in the shared geometry arena (shared by meshes made with
    /// [`Self::share_vertices`]).
    pub geometry: Arc<GpuGeometry>,
    /// The instance arena page holding this mesh's instances, from slot
    /// [`Self::first_instance`]: bind [`Self::instance_slice`] for a draw
    /// of its own, or the whole page with `first_instance`.
    pub instance_buf: wgpu::Buffer,
    pub first_instance: u32,
    instance_slots: GpuInstances,
    /// Where the GPU cull writes the instances it keeps and the draw args
    /// (instance batches culled on the GPU; see `instance_cull.rs`).
    pub cull_target: Option<CullTarget>,
    pub index_count: usize,
    pub opaque_index_count: usize,
    pub vertex_count: usize,
    pub instance_count: usize,
    pub instance_capacity: usize,
    /// Local sphere around the vertices, before any instance transform.
    local_bounds: Option<Bounds>,
    /// What the draw actually covers: the local sphere at every instance.
    pub bounds: Option<Bounds>,
    /// Local box around the vertices, before any instance transform.
    local_box: Option<Aabb>,
    /// The local box at every instance: what occlusion culling tests.
    pub world_box: Option<Aabb>,
    /// `Entity::xform_rev` at the last instance upload.
    pub xform_rev: u64,
    /// Some vertices sway in the wind: its shadow changes every frame.
    pub sways: bool,
    /// True when no opaque vertex has alpha < 0.999 or a discarding foliage /
    /// vegetation profile, so it can use `depth_prepass_solid` when its
    /// instances and albedo are also solid.
    pub mesh_solid_depth: bool,
    /// True when every active instance has `tint[3] >= 0.999` (no alpha fade
    /// and no negative LOD cross-fade code).
    pub instances_solid_depth: bool,
    /// The far sun cascade's coarser cut of the mesh ([`crate::mesh::BuiltMesh::shadow_lod`]):
    /// first index in `index_buf` and index count.
    pub shadow_lod: Option<(u32, u32)>,
    /// The transform of its one instance at the last upload (not for
    /// instance batches): where a moving thing was a frame ago, for motion
    /// vectors (see `super::motion`).
    pub last_model: Option<Mat4>,
    /// The material-table slot its instances carry (texture arrays), if
    /// they were written with one.
    pub material: Option<u32>,
}

impl GpuMesh {
    /// Uploads a mesh packed with [`PackedMesh::new`] (on a worker thread
    /// where it can: the packing is most of an upload's CPU time).
    pub fn upload_packed(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        arenas: &MeshArenas,
        packed: PackedMesh,
        instances: &[InstanceRaw],
        group: u64,
    ) -> Self {
        let PackedMesh {
            card,
            rows,
            index_count,
            opaque_index_count,
            shadow_lod_len,
            local_bounds,
            local_box,
            sways,
            mesh_solid_depth,
        } = packed;
        let g = arenas.geometry.upload(device, queue, &card, rows, group);
        // The far cascade's coarser cut goes right after the mesh's own
        // indices, over the same vertices.
        let shadow_lod = (shadow_lod_len > 0).then(|| {
            let at = g.first_index + u32::try_from(index_count).expect("index count exceeds u32");
            let count = u32::try_from(shadow_lod_len).expect("index count exceeds u32");
            (at, count)
        });
        Self::with_buffers(
            device,
            queue,
            arenas,
            MeshGpuSource {
                geometry: g,
                index_count,
                opaque_index_count,
                vertex_count: card.vertices.len(),
                local_bounds,
                local_box,
                sways,
                mesh_solid_depth,
                shadow_lod,
            },
            instances,
        )
    }

    /// Same vertex/index buffers as `src`; a new instance buffer.
    pub fn share_vertices(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        arenas: &MeshArenas,
        src: &Self,
        instances: &[InstanceRaw],
    ) -> Self {
        Self::with_buffers(
            device,
            queue,
            arenas,
            MeshGpuSource {
                geometry: src.geometry.clone(),
                index_count: src.index_count,
                opaque_index_count: src.opaque_index_count,
                vertex_count: src.vertex_count,
                local_bounds: src.local_bounds,
                local_box: src.local_box,
                sways: src.sways,
                mesh_solid_depth: src.mesh_solid_depth,
                shadow_lod: src.shadow_lod,
            },
            instances,
        )
    }

    fn with_buffers(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        arenas: &MeshArenas,
        mesh: MeshGpuSource,
        instances: &[InstanceRaw],
    ) -> Self {
        let MeshGpuSource {
            geometry,
            index_count,
            opaque_index_count,
            vertex_count,
            local_bounds,
            local_box,
            sways,
            mesh_solid_depth,
            shadow_lod,
        } = mesh;
        let instances_solid_depth = instances.iter().all(|i| i.alpha() >= 0.999);
        let instance_slots = arenas
            .instances
            .alloc(device, queue, instances, instances.len());
        Self {
            vertex_buf: geometry.vertex_buf.clone(),
            extras_buf: geometry.extras_buf.clone(),
            index_buf: geometry.index_buf.clone(),
            index_format: geometry.index_format,
            base_vertex: geometry.base_vertex,
            first_index: geometry.first_index,
            geometry,
            instance_buf: instance_slots.buffer.clone(),
            first_instance: instance_slots.first,
            instance_slots,
            cull_target: None,
            index_count,
            opaque_index_count,
            vertex_count,
            instance_count: instances.len(),
            instance_capacity: instances.len().max(1),
            local_bounds,
            bounds: spread_over(local_bounds, instances),
            local_box,
            world_box: box_over(local_box, instances),
            xform_rev: 0,
            sways,
            mesh_solid_depth,
            instances_solid_depth,
            shadow_lod,
            last_model: None,
            material: None,
        }
    }

    /// True when this draw is guaranteed never to `discard` in `fs_depth`, so
    /// it can use the fragment-less `depth_prepass_solid` pipeline.
    pub fn is_solid_depth(&self, has_non_opaque_albedo: bool) -> bool {
        self.mesh_solid_depth && self.instances_solid_depth && !has_non_opaque_albedo
    }

    /// Its instance slots in the arena page, in bytes (all of its room).
    pub fn instance_bytes(&self) -> Range<u64> {
        self.instance_slots.byte_offset(0)
            ..self
                .instance_slots
                .byte_offset(self.instance_slots.capacity as usize)
    }

    /// Which instance arena page its instances are in.
    pub fn instance_page(&self) -> u32 {
        self.instance_slots.page
    }

    /// This mesh's own instance slots, to bind for a draw of its own.
    pub fn instance_slice(&self) -> wgpu::BufferSlice<'_> {
        self.instance_slots.slice()
    }

    /// Its instance slots from `slot` on.
    pub fn instance_slice_from(&self, slot: usize) -> wgpu::BufferSlice<'_> {
        self.instance_buf.slice(
            self.instance_slots.byte_offset(slot)
                ..self
                    .instance_slots
                    .byte_offset(self.instance_slots.capacity as usize),
        )
    }

    /// `range` of this mesh's own indices, as a range of `index_buf`.
    pub fn indices(&self, range: Range<u32>) -> Range<u32> {
        range.start + self.first_index..range.end + self.first_index
    }

    /// The indices a shadow view draws: the coarser cut for the far sun
    /// cascade (`far`) when the mesh has one, else its opaque indices.
    pub fn shadow_indices(&self, far: bool) -> Range<u32> {
        match self.shadow_lod {
            Some((first, count)) if far => first..first + count,
            _ => self.opaque_indices(),
        }
    }

    /// Its opaque indices in `index_buf`.
    pub fn opaque_indices(&self) -> Range<u32> {
        self.indices(0..self.opaque_index_count as u32)
    }

    /// Same centre as Bounds::around. Wind can displace the rest pose,
    /// so retain the old conservative envelope for swaying vertices.
    pub fn cull_half(&self, sphere: Bounds) -> [f32; 3] {
        match self.local_box {
            Some(b) if !self.sways => ((b.max - b.min) * 0.5).to_array(),
            _ => [sphere.radius; 3],
        }
    }

    pub fn local_sphere(&self) -> Option<Bounds> {
        self.local_bounds
    }

    pub fn bounds_for_instances(&self, instances: &[InstanceRaw]) -> Option<Bounds> {
        spread_over(self.local_bounds, instances)
    }

    /// Boxes round `instances` by their height, where together they stand
    /// over a tall cliff: one box would fill the air before it. None for a
    /// low lot.
    pub fn parts_of_instances(
        &self,
        whole: Option<Bounds>,
        instances: &[InstanceRaw],
    ) -> Vec<Aabb> {
        let (Some(local), Some(whole)) = (self.local_bounds, whole) else {
            return Vec::new();
        };
        by_height(
            whole.space,
            instances.iter().map(|i| local.transformed(i.model()).space),
        )
    }

    pub fn write_instances_at(&self, queue: &wgpu::Queue, start: usize, instances: &[InstanceRaw]) {
        let end = start
            .checked_add(instances.len())
            .expect("partial instance write range overflow");
        if end > self.instance_capacity {
            panic!(
                "partial instance write {start}..{end} exceeds capacity {}",
                self.instance_capacity
            );
        }
        if instances.is_empty() {
            return;
        }
        queue.write_buffer(
            &self.instance_buf,
            self.instance_slots.byte_offset(start),
            bytemuck::cast_slice(instances),
        );
    }

    /// Draw nothing without touching the (non-empty) instance buffer.
    pub fn clear_instances(&mut self) {
        self.instance_count = 0;
        self.instances_solid_depth = true;
        self.bounds = None;
        self.world_box = None;
    }

    pub fn update_instances(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        arenas: &MeshArenas,
        instances: &[InstanceRaw],
    ) -> bool {
        let reallocated = instances.len() > self.instance_capacity;
        if reallocated {
            self.instance_slots = arenas
                .instances
                .alloc(device, queue, instances, instances.len());
            self.instance_buf = self.instance_slots.buffer.clone();
            self.first_instance = self.instance_slots.first;
            self.instance_capacity = instances.len();
        } else if !instances.is_empty() {
            queue.write_buffer(
                &self.instance_buf,
                self.instance_slots.byte_offset(0),
                bytemuck::cast_slice(instances),
            );
        }
        self.instance_count = instances.len();
        self.instances_solid_depth = instances.iter().all(|i| i.alpha() >= 0.999);
        self.bounds = spread_over(self.local_bounds, instances);
        self.world_box = box_over(self.local_box, instances);
        reallocated
    }
}

/// `boxes`, all within `whole`, joined into a few bands of height; empty
/// where `whole` is low.
fn by_height(whole: Aabb, boxes: impl Iterator<Item = Aabb>) -> Vec<Aabb> {
    const BANDS: usize = 8;
    const TALL_M: f32 = 48.0;
    let (low, tall) = (whole.min.y, whole.max.y - whole.min.y);
    if tall < TALL_M {
        return Vec::new();
    }
    let mut bands = [None::<Aabb>; BANDS];
    for b in boxes {
        let middle = 0.5 * (b.min.y + b.max.y);
        let band = (((middle - low) / tall * BANDS as f32) as usize).min(BANDS - 1);
        bands[band] = Some(bands[band].map_or(b, |all| all.union(b)));
    }
    bands.into_iter().flatten().collect()
}

/// The sphere covering `local` placed at each instance.
fn spread_over(local: Option<Bounds>, instances: &[InstanceRaw]) -> Option<Bounds> {
    let local = local?;
    instances
        .iter()
        .map(|i| local.transformed(i.model()))
        .reduce(Bounds::union)
}

/// The box covering `local` placed at each instance.
fn box_over(local: Option<Aabb>, instances: &[InstanceRaw]) -> Option<Aabb> {
    let local = local?;
    instances
        .iter()
        .map(|i| local.transformed(i.model()))
        .reduce(Aabb::union)
}

#[cfg(test)]
mod tests {
    use super::{by_height, vertex_may_discard_depth, Aabb};
    use glam::Vec3;

    #[test]
    fn trees_on_and_below_a_cliff_leave_the_air_between_free() {
        let tree = |x: f32, y: f32| Aabb {
            min: Vec3::new(x, y, 0.0),
            max: Vec3::new(x + 8.0, y + 20.0, 8.0),
        };
        let trees = [tree(0.0, 0.0), tree(40.0, 3.0), tree(90.0, 800.0)];
        let whole = trees.into_iter().reduce(Aabb::union).unwrap();
        let bands = by_height(whole, trees.into_iter());
        let ship = Aabb {
            min: Vec3::new(20.0, 400.0, 0.0),
            max: Vec3::new(50.0, 430.0, 30.0),
        };
        assert!(whole.meets(ship) && !bands.iter().any(|b| b.meets(ship)));
        assert!(trees
            .iter()
            .all(|t| bands.iter().any(|b| b.union(*t) == *b)));
        let wood = [tree(0.0, 0.0), tree(40.0, 3.0)];
        let low = wood[0].union(wood[1]);
        assert!(by_height(low, wood.into_iter()).is_empty());
    }

    #[test]
    fn vertex_may_discard_depth_matches_fs_depth_rules() {
        // Opaque solid profiles (default 0, stone/wood/bark 1..5, trunk 9, sea plants 11) never discard.
        for profile in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 11.0] {
            assert!(
                !vertex_may_discard_depth(1.0, profile),
                "solid profile {profile} should stay on depth_prepass_solid"
            );
        }
        // Foliage / leaf cards / far silhouettes (6, 7, 8, 10) discard in fs_depth.
        for profile in [6.0, 7.0, 8.0, 10.0] {
            assert!(
                vertex_may_discard_depth(1.0, profile),
                "vegetation profile {profile} must keep fs_depth"
            );
        }
        // Any vertex alpha < 0.999 discards in fs_depth.
        assert!(vertex_may_discard_depth(0.99, 0.0));
        assert!(vertex_may_discard_depth(0.0, 9.0));
    }
}
