//! Shared vertex and index buffers for every mesh.
//!
//! Professional engines keep their meshes in a few big buffers instead of
//! two small ones each: a draw then names a range (`first_index`,
//! `base_vertex`) instead of binding its own buffers, so neighbouring draws
//! keep the same bindings and many meshes can go out in one multi-draw.
//!
//! The arena is a list of pages, each one buffer: a mesh's indices lie right
//! behind its vertices in it. (With a buffer for each, one of the two is
//! always the first to fill, and the rest of the other is lost: a tenth of
//! a town's mesh memory.)
//! Pages never move or grow, so a mesh's range stays valid for its whole
//! life and nothing recorded has to be redone when another mesh arrives. A
//! mesh lives in one page; new pages are larger the more their group holds
//! (up to [`MAX_PAGE_BYTES`]), and a mesh too big for any page gets a page
//! of its own. A mesh's range goes back to its page when the last
//! [`GpuGeometry`] holding it is dropped.
//!
//! A page only goes back to the device when every mesh in it is gone, so
//! meshes that leave together should share pages: a page holds one *group*.
//! Single meshes are grouped by the square kilometre they stand in
//! ([`place_group`]), so a town or a stretch of land that the game removes
//! empties its own pages and they are freed, instead of leaving each page
//! held by a few meshes of somewhere else. Meshes drawn in many places
//! (instanced) share [`SHARED_GROUP`].

use super::surface_rows::RowLease;
use crate::mesh::{CardExtra, CardVertex, GpuVertex, InstanceRaw};
use std::ops::Range;
use std::sync::{Arc, Mutex};

/// A group's first page. Pages are powers of two, which the card's
/// allocator cuts without loss.
const FIRST_PAGE_BYTES: u64 = 1 << 20;
/// Pages stop growing here.
const MAX_PAGE_BYTES: u64 = 16 << 20;

const VERTEX_SIZE: u64 = std::mem::size_of::<CardVertex>() as u64;
/// A point's [`CardExtra`], in a page's extras buffer at the point's index.
const EXTRA_SIZE: u64 = std::mem::size_of::<CardExtra>() as u64;
/// Most meshes have fewer points than a 16-bit index counts: their indices
/// take two bytes each. A page holds meshes of both sizes; a multi-draw
/// binds the page with one format, so draws are grouped by
/// [`GpuGeometry::draw_page`], which tells the two apart.
const SHORT_INDEX: u64 = 2;
const WIDE_INDEX: u64 = 4;
const _: () = assert!(VERTEX_SIZE.is_multiple_of(WIDE_INDEX));

/// Whether a mesh of `vertices` points needs 32-bit indices.
pub(crate) fn needs_wide_indices(vertices: usize) -> bool {
    vertices > usize::from(u16::MAX) + 1
}

fn index_size(wide: bool) -> u64 {
    if wide {
        WIDE_INDEX
    } else {
        SHORT_INDEX
    }
}

/// Indices in the room of one vertex: pages count in vertices, so a mesh's
/// vertices and its indices both start on a whole number of their own.
fn indices_per_unit(wide: bool) -> u64 {
    VERTEX_SIZE / index_size(wide)
}

/// Units of a page a mesh takes: its vertices, then its indices (16-bit
/// ones padded to a whole four bytes, as the card copies in fours).
fn units(vertices: u64, indices: u64, wide: bool) -> u64 {
    vertices + indices.next_multiple_of(2).div_ceil(indices_per_unit(wide))
}

/// Best-fit range allocator with coalescing frees: the smallest hole that
/// holds a range gets it, so big holes stay whole.
#[derive(Debug, Default)]
pub(crate) struct RangeAlloc {
    pub capacity: u64,
    pub free: Vec<Range<u64>>,
}

impl RangeAlloc {
    pub fn new(capacity: u64) -> Self {
        Self {
            capacity,
            free: std::iter::once(0..capacity)
                .filter(|r| !r.is_empty())
                .collect(),
        }
    }

    pub fn alloc(&mut self, len: u64) -> Option<Range<u64>> {
        if len == 0 {
            return Some(0..0);
        }
        let room = |r: &Range<u64>| r.end - r.start;
        let holds = self.free.iter().enumerate().filter(|(_, r)| room(r) >= len);
        let (i, _) = holds.min_by_key(|(_, r)| room(r))?;
        let start = self.free[i].start;
        self.free[i].start += len;
        if self.free[i].start == self.free[i].end {
            self.free.remove(i);
        }
        Some(start..start + len)
    }

    pub fn release(&mut self, r: Range<u64>) {
        if r.start == r.end {
            return;
        }
        let i = self.free.partition_point(|f| f.start < r.start);
        self.free.insert(i, r);
        if i + 1 < self.free.len() && self.free[i].end == self.free[i + 1].start {
            self.free[i].end = self.free[i + 1].end;
            self.free.remove(i + 1);
        }
        if i > 0 && self.free[i - 1].end == self.free[i].start {
            self.free[i - 1].end = self.free[i].end;
            self.free.remove(i);
        }
    }

    /// Add room at the end, up to `new_capacity` units.
    pub fn grow(&mut self, new_capacity: u64) {
        let old = self.capacity;
        self.capacity = new_capacity;
        self.release(old..new_capacity);
    }

    /// Units allocated.
    pub fn used(&self) -> u64 {
        self.capacity - self.free.iter().map(|r| r.end - r.start).sum::<u64>()
    }

    /// Nothing allocated.
    pub fn is_empty(&self) -> bool {
        self.capacity == 0 || (self.free.len() == 1 && self.free[0] == (0..self.capacity))
    }
}

/// The group of meshes that are not tied to one place.
pub(crate) const SHARED_GROUP: u64 = 0;
/// The page number of a mesh with nothing in it (see `Pages::empty`).
const EMPTY_PAGE: u32 = u32::MAX;
/// The one empty page kept for whichever group needs a page next.
const SPARE_GROUP: u64 = u64::MAX;
/// Side of the squares single meshes are grouped by, in metres.
pub(crate) const PLACE_CELL_M: f32 = 1024.0;

/// The page group of a single mesh whose middle is at `center` (world
/// space): the square kilometre it stands in.
pub(crate) fn place_group(center: glam::Vec3) -> u64 {
    let cx = (center.x / PLACE_CELL_M).floor() as i32;
    let cz = (center.z / PLACE_CELL_M).floor() as i32;
    // The top bit keeps it apart from SHARED_GROUP.
    (1 << 63) | (u64::from(cx as u32 & 0x7FFF_FFFF) << 32) | u64::from(cz as u32)
}

/// Side of the squares detailed LOD levels that leave the card are
/// grouped by (see `World::set_lod_detail_unload`), in metres: such levels
/// leave a few hundred metres from the camera, so their pages must hold
/// only meshes that go together.
pub(crate) const DETAIL_CELL_M: f32 = 256.0;

/// The page group of a detailed LOD level that may leave the card, whose
/// middle is at `center` and which is drawn to `distance`: its own pages per
/// [`DETAIL_CELL_M`] square and doubling of the distance (nearer ones leave
/// first), so they empty and are freed when the camera walks away.
pub(crate) fn detail_group(center: glam::Vec3, distance: f32) -> u64 {
    let cx = (center.x / DETAIL_CELL_M).floor() as i32;
    let cz = (center.z / DETAIL_CELL_M).floor() as i32;
    let ring = (distance / 80.0).max(1.0).log2().min(3.0) as u64;
    let bits = |c: i32| u64::from(c as u32 & 0x3FFF_FFFF);
    // Bit 62 without bit 63: apart from SHARED_GROUP, SPARE_GROUP and
    // every place_group.
    (1 << 62) | (ring << 60) | (bits(cx) << 30) | bits(cz)
}

struct Page {
    buf: wgpu::Buffer,
    /// The points' [`CardExtra`] at their index: the page's own buffer if
    /// it holds meshes that need them (`extras`), else the shared zeros.
    extras_buf: wgpu::Buffer,
    extras: bool,
    /// In [`units`].
    room: RangeAlloc,
    group: u64,
}

#[derive(Default)]
struct Pages {
    pages: Vec<Option<Page>>,
    /// Mutate only via Pages::trim and MeshArenas::take_dropped_pages.
    dropped: bool,
    /// Tiny buffers for meshes with nothing in them (a LOD level whose
    /// mesh is off the card): they hold no page, so pages still empty and
    /// go when the last real mesh in them does.
    empty: Option<wgpu::Buffer>,
    /// Zeros as every page without extras reads them: at least as long as
    /// the largest such page has units (a new buffer when a longer page
    /// comes; pages keep the one they were made with).
    zeros: Option<wgpu::Buffer>,
}

/// Both arenas keep one empty page for reuse. Only a page taken out of its
/// slot has retired buffers, even if the slot is filled again this frame.
fn retire_if_spare<T>(pages: &mut [Option<T>], at: usize, empty: impl Fn(&T) -> bool) -> Option<T> {
    debug_assert!(pages[at].as_ref().is_some_and(&empty));
    if pages
        .iter()
        .enumerate()
        .any(|(i, p)| i != at && p.as_ref().is_some_and(&empty))
    {
        pages[at].take()
    } else {
        None
    }
}

impl Pages {
    /// The one spare, if kept, is available to every group.
    fn trim(&mut self, emptied: usize) {
        if retire_if_spare(&mut self.pages, emptied, |p| p.room.is_empty()).is_some() {
            self.dropped = true;
        } else if let Some(p) = self.pages[emptied].as_mut() {
            p.group = SPARE_GROUP;
        }
    }

    /// Room for `len` units in a page of `group`, or else in the spare page,
    /// which then joins the group. The fullest page that has the room gives
    /// it: emptier ones then run out of meshes and go back to the device.
    fn find(&mut self, group: u64, extras: bool, len: u64) -> Option<(usize, Range<u64>)> {
        for wanted in [group, SPARE_GROUP] {
            let fits = |p: &&Page| p.group == wanted && p.extras == extras;
            let mut pages: Vec<(u64, usize)> = self
                .pages
                .iter()
                .enumerate()
                .filter_map(|(at, p)| Some((at, p.as_ref().filter(fits)?)))
                .map(|(at, p)| (p.room.capacity - p.room.used(), at))
                .filter(|(free, _)| *free >= len)
                .collect();
            pages.sort_unstable();
            for (_, at) in pages {
                let p = self.pages[at].as_mut().expect("a page just listed");
                if let Some(range) = p.room.alloc(len) {
                    p.group = group;
                    return Some((at, range));
                }
            }
        }
        None
    }

    /// Bytes of `group`'s next new page.
    fn next_bytes(&self, group: u64, extras: bool) -> u64 {
        let of_group = self
            .pages
            .iter()
            .flatten()
            .filter(|p| p.group == group && p.extras == extras);
        page_bytes_after(of_group.map(|p| p.buf.size()).sum())
    }
}

/// Bytes of the next page of a group whose pages hold `held` bytes:
/// half as much again, so a small group never leaves a big page half empty.
fn page_bytes_after(held: u64) -> u64 {
    let half = (held / 2).clamp(FIRST_PAGE_BYTES, MAX_PAGE_BYTES);
    1 << half.ilog2()
}

/// What the geometry pages of one kind of group hold (see
/// [`GeometryArena::room`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct PageRoom {
    pub pages: usize,
    pub groups: usize,
    /// Bytes in use and in all.
    pub used: u64,
    pub held: u64,
}

/// The shared buffers meshes are drawn from.
#[derive(Clone, Default)]
pub(crate) struct MeshArenas {
    pub geometry: GeometryArena,
    pub instances: InstanceArena,
}

impl MeshArenas {
    /// Drain both arenas once after world sync. A slot can be reused before
    /// then, so comparing page counts would miss a buffer replacement.
    pub(super) fn take_dropped_pages(&self) -> (bool, Vec<u32>) {
        let geometry = std::mem::take(
            &mut self
                .geometry
                .pages
                .lock()
                .expect("geometry arena lock poisoned")
                .dropped,
        );
        let instances = std::mem::take(
            &mut self
                .instances
                .pages
                .lock()
                .expect("instance arena lock poisoned")
                .dropped,
        );
        (geometry, instances)
    }

    /// Bytes of GPU memory their pages take, used or not.
    pub fn reserved_bytes(&self) -> u64 {
        self.geometry.reserved_bytes() + self.instances.reserved_bytes()
    }
}

/// Every mesh's vertices and indices. Cheap to clone: clones share pages.
#[derive(Clone, Default)]
pub(crate) struct GeometryArena {
    pages: Arc<Mutex<Pages>>,
}

/// One mesh's place in the arena. Its range is freed when the last clone of
/// the `Arc` holding it is dropped.
pub(crate) struct GpuGeometry {
    /// The page's buffer, bound for vertices and (the same) for indices.
    pub vertex_buf: wgpu::Buffer,
    /// The page's [`CardExtra`] buffer, bound to vertex slot 2.
    pub extras_buf: wgpu::Buffer,
    pub index_buf: wgpu::Buffer,
    /// Page the ranges are in: draws in the same page share bindings.
    pub page: u32,
    pub base_vertex: i32,
    pub first_index: u32,
    pub vertex_count: u32,
    pub index_count: u32,
    /// Bind `index_buf` with this: 16-bit for meshes of up to 65,536
    /// points, else 32-bit.
    pub index_format: wgpu::IndexFormat,
    /// Keeps the surfaces its vertices name in the shared table.
    _rows: Arc<RowLease>,
    pages: Arc<Mutex<Pages>>,
}

impl GpuGeometry {
    /// Its page and index size together: draws of one draw page can go out
    /// in one multi-draw (the page bound once, with one index format).
    pub fn draw_page(&self) -> u32 {
        self.page.wrapping_mul(2) + u32::from(self.index_format == wgpu::IndexFormat::Uint32)
    }
}

impl Drop for GpuGeometry {
    fn drop(&mut self) {
        let Ok(mut pages) = self.pages.lock() else {
            return;
        };
        let page = self.page as usize;
        let Some(Some(p)) = pages.pages.get_mut(page) else {
            return;
        };
        let at = self.base_vertex as u64;
        let wide = self.index_format == wgpu::IndexFormat::Uint32;
        let len = units(self.vertex_count.into(), self.index_count.into(), wide);
        p.room.release(at..at + len);
        if p.room.is_empty() {
            pages.trim(page);
        }
    }
}

/// A mesh's points and indices byte for byte as its page takes them, made
/// where the mesh is (on a worker, for what loads while one plays): an
/// upload only copies them.
#[derive(Clone, Default)]
pub(crate) struct CardMesh {
    pub vertices: Vec<CardVertex>,
    /// Empty when no point needs any.
    extras: Vec<CardExtra>,
    /// Two or four bytes each, to a whole four in all.
    indices: Vec<u32>,
    index_count: usize,
}

impl CardMesh {
    pub fn new(vertices: &[GpuVertex], indices: Vec<u32>) -> Self {
        let extras = if vertices.iter().any(GpuVertex::needs_extra) {
            vertices.iter().map(GpuVertex::extra).collect()
        } else {
            Vec::new()
        };
        let vertices = vertices.iter().map(GpuVertex::card).collect();
        Self::of(vertices, extras, indices)
    }

    /// From its parts; no `extras` when no point needs any.
    pub fn of(vertices: Vec<CardVertex>, extras: Vec<CardExtra>, indices: Vec<u32>) -> Self {
        let index_count = indices.len();
        let indices = if needs_wide_indices(vertices.len()) {
            indices
        } else {
            // The pad of an odd count is never drawn.
            (indices.chunks(2))
                .map(|two| bytemuck::cast([two[0] as u16, two.get(1).map_or(0, |&i| i as u16)]))
                .collect()
        };
        Self {
            vertices,
            extras,
            indices,
            index_count,
        }
    }

    /// Its points, their extras and its indices one by one, as [`Self::of`]
    /// takes them.
    pub fn parts(self) -> (Vec<CardVertex>, Vec<CardExtra>, Vec<u32>) {
        let indices = if needs_wide_indices(self.vertices.len()) {
            self.indices
        } else {
            let short: &[u16] = bytemuck::cast_slice(&self.indices);
            short[..self.index_count]
                .iter()
                .map(|&i| i.into())
                .collect()
        };
        (self.vertices, self.extras, indices)
    }

    pub fn index_count(&self) -> usize {
        self.index_count
    }

    /// What its upload copies.
    pub fn bytes(&self) -> usize {
        std::mem::size_of_val(&self.vertices[..])
            + std::mem::size_of_val(&self.extras[..])
            + std::mem::size_of_val(&self.indices[..])
    }
}

impl GeometryArena {
    /// Put a mesh in the arena. Its data reaches the GPU with the queue's
    /// next submit, ahead of the commands in it.
    pub fn upload(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mesh: &CardMesh,
        rows: Arc<RowLease>,
        group: u64,
    ) -> Arc<GpuGeometry> {
        let vlen = mesh.vertices.len() as u64;
        let ilen = mesh.index_count as u64;
        let mut pages = self.pages.lock().expect("geometry arena lock poisoned");
        if vlen == 0 && ilen == 0 {
            let empty = pages.empty.get_or_insert_with(|| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("empty-mesh"),
                    size: 256,
                    usage: PAGE_USAGES,
                    mapped_at_creation: false,
                })
            });
            return Arc::new(GpuGeometry {
                vertex_buf: empty.clone(),
                extras_buf: empty.clone(),
                index_buf: empty.clone(),
                // No page: dropping it gives nothing back.
                page: EMPTY_PAGE,
                base_vertex: 0,
                first_index: 0,
                vertex_count: 0,
                index_count: 0,
                index_format: wgpu::IndexFormat::Uint16,
                _rows: rows,
                pages: self.pages.clone(),
            });
        }
        let wide = needs_wide_indices(mesh.vertices.len());
        let len = units(vlen, ilen, wide);
        let extras = !mesh.extras.is_empty();
        let (at, range) = match pages.find(group, extras, len) {
            Some(found) => found,
            None => {
                let room = page_room(pages.next_bytes(group, extras), len);
                let extras_buf = if extras {
                    extras_buffer(device, room, "mesh-page-extras")
                } else {
                    pages.zeros_for(device, room)
                };
                let page = new_page(device, room, group, extras_buf, extras);
                let at = match pages.pages.iter().position(Option::is_none) {
                    Some(free) => {
                        pages.pages[free] = Some(page);
                        free
                    }
                    None => {
                        pages.pages.push(Some(page));
                        pages.pages.len() - 1
                    }
                };
                let p = pages.pages[at].as_mut().expect("page just made");
                (at, p.room.alloc(len).expect("new page holds the mesh"))
            }
        };
        let p = pages.pages[at].as_ref().expect("allocated page is live");
        let first_index = (range.start + vlen) * indices_per_unit(wide);
        if !mesh.vertices.is_empty() {
            let at = range.start * VERTEX_SIZE;
            queue.write_buffer(&p.buf, at, bytemuck::cast_slice(&mesh.vertices));
        }
        if extras {
            let at = range.start * EXTRA_SIZE;
            queue.write_buffer(&p.extras_buf, at, bytemuck::cast_slice(&mesh.extras));
        }
        if !mesh.indices.is_empty() {
            let at = first_index * index_size(wide);
            queue.write_buffer(&p.buf, at, bytemuck::cast_slice(&mesh.indices));
        }
        Arc::new(GpuGeometry {
            vertex_buf: p.buf.clone(),
            extras_buf: p.extras_buf.clone(),
            index_buf: p.buf.clone(),
            page: u32::try_from(at).expect("page count exceeds u32"),
            base_vertex: i32::try_from(range.start).expect("vertex offset exceeds i32"),
            first_index: u32::try_from(first_index).expect("index offset exceeds u32"),
            vertex_count: u32::try_from(vlen).expect("vertex count exceeds u32"),
            index_count: u32::try_from(ilen).expect("index count exceeds u32"),
            index_format: if wide {
                wgpu::IndexFormat::Uint32
            } else {
                wgpu::IndexFormat::Uint16
            },
            _rows: rows,
            pages: self.pages.clone(),
        })
    }

    /// Pages in use.
    pub fn page_count(&self) -> usize {
        let pages = self.pages.lock().expect("geometry arena lock poisoned");
        pages.pages.iter().flatten().count()
    }

    /// The room in the pages of meshes drawn in many places, of single
    /// meshes by their square kilometre, and of close-up levels.
    pub fn room(&self) -> [PageRoom; 3] {
        let pages = self.pages.lock().expect("geometry arena lock poisoned");
        let mut rooms = [PageRoom::default(); 3];
        let mut groups = crate::fast_map::HashSet::default();
        for p in pages.pages.iter().flatten() {
            let kind = match p.group {
                SHARED_GROUP | SPARE_GROUP => 0,
                g if g >> 63 == 1 => 1,
                _ => 2,
            };
            let r = &mut rooms[kind];
            r.pages += 1;
            r.groups += usize::from(groups.insert(p.group));
            let point = VERTEX_SIZE + if p.extras { EXTRA_SIZE } else { 0 };
            r.used += p.room.used() * point;
            r.held += p.buf.size() + if p.extras { p.extras_buf.size() } else { 0 };
        }
        rooms
    }

    /// Bytes of GPU memory the pages take, used or not.
    pub fn reserved_bytes(&self) -> u64 {
        let pages = self.pages.lock().expect("geometry arena lock poisoned");
        let own = |p: &Page| p.buf.size() + if p.extras { p.extras_buf.size() } else { 0 };
        let zeros = pages.zeros.as_ref().map_or(0, wgpu::Buffer::size);
        pages.pages.iter().flatten().map(own).sum::<u64>() + zeros
    }
}

/// First instance page: room for this many instances (about 1.3 MB).
const FIRST_INSTANCE_PAGE: u64 = 16 * 1024;
/// Instance pages stop growing here (about 21 MB).
const MAX_INSTANCE_PAGE: u64 = 256 * 1024;
const INSTANCE_SIZE: u64 = std::mem::size_of::<InstanceRaw>() as u64;

struct InstancePage {
    buffer: wgpu::Buffer,
    slots: RangeAlloc,
}

#[derive(Default)]
struct InstancePages {
    pages: Vec<Option<InstancePage>>,
    /// Old compact cull targets are keyed by arena slot.
    /// Mutate only via GpuInstances::drop and MeshArenas::take_dropped_pages.
    dropped: Vec<u32>,
    next: u64,
}

/// Every mesh's instance transforms, in shared pages like
/// [`GeometryArena`]: a draw of several meshes reads them all from one
/// buffer through `first_instance`.
#[derive(Clone, Default)]
pub(crate) struct InstanceArena {
    pages: Arc<Mutex<InstancePages>>,
}

/// One mesh's instance slots. Freed on drop.
pub(crate) struct GpuInstances {
    pub buffer: wgpu::Buffer,
    pub page: u32,
    pub first: u32,
    pub capacity: u32,
    pages: Arc<Mutex<InstancePages>>,
}

impl GpuInstances {
    /// Byte offset of slot `slot` in `buffer`.
    pub fn byte_offset(&self, slot: usize) -> u64 {
        (u64::from(self.first) + slot as u64) * INSTANCE_SIZE
    }

    /// The mesh's own slots of the page.
    pub fn slice(&self) -> wgpu::BufferSlice<'_> {
        self.buffer
            .slice(self.byte_offset(0)..self.byte_offset(self.capacity as usize))
    }
}

impl Drop for GpuInstances {
    fn drop(&mut self) {
        let Ok(mut pages) = self.pages.lock() else {
            return;
        };
        let at = self.page as usize;
        let Some(Some(p)) = pages.pages.get_mut(at) else {
            return;
        };
        let first = u64::from(self.first);
        p.slots.release(first..first + u64::from(self.capacity));
        if p.slots.is_empty()
            && retire_if_spare(&mut pages.pages, at, |p| p.slots.is_empty()).is_some()
        {
            pages.dropped.push(self.page);
        }
    }
}

impl InstanceArena {
    /// Room for `capacity` instances (at least one), holding `instances`
    /// at its start; written with the queue's next submit.
    pub fn alloc(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        instances: &[InstanceRaw],
        capacity: usize,
    ) -> GpuInstances {
        let len = capacity.max(instances.len()).max(1) as u64;
        let mut pages = self.pages.lock().expect("instance arena lock poisoned");
        let found = pages
            .pages
            .iter_mut()
            .enumerate()
            .find_map(|(at, p)| Some((at, p.as_mut()?.slots.alloc(len)?)));
        let (at, r) = match found {
            Some(found) => found,
            None => {
                let room = pages.next.max(FIRST_INSTANCE_PAGE);
                pages.next = (room * 2).min(MAX_INSTANCE_PAGE);
                let room = room.max(len);
                let page = InstancePage {
                    buffer: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("mesh-instance-page"),
                        size: room * INSTANCE_SIZE,
                        usage: wgpu::BufferUsages::VERTEX
                            | wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_DST
                            | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    }),
                    slots: RangeAlloc::new(room),
                };
                let at = match pages.pages.iter().position(Option::is_none) {
                    Some(free) => {
                        pages.pages[free] = Some(page);
                        free
                    }
                    None => {
                        pages.pages.push(Some(page));
                        pages.pages.len() - 1
                    }
                };
                let r = pages.pages[at]
                    .as_mut()
                    .expect("page just made")
                    .slots
                    .alloc(len)
                    .expect("new page holds the instances");
                (at, r)
            }
        };
        let buffer = pages.pages[at]
            .as_ref()
            .expect("allocated page is live")
            .buffer
            .clone();
        // A mesh with nothing placed still owns one slot: keep it harmless.
        let identity = [InstanceRaw::from_matrix(glam::Mat4::IDENTITY)];
        let data: &[InstanceRaw] = if instances.is_empty() {
            &identity
        } else {
            instances
        };
        queue.write_buffer(&buffer, r.start * INSTANCE_SIZE, bytemuck::cast_slice(data));
        GpuInstances {
            buffer,
            page: u32::try_from(at).expect("page count exceeds u32"),
            first: u32::try_from(r.start).expect("instance offset exceeds u32"),
            capacity: u32::try_from(len).expect("instance capacity exceeds u32"),
            pages: self.pages.clone(),
        }
    }

    /// Bytes of GPU memory the pages take, used or not.
    pub fn reserved_bytes(&self) -> u64 {
        let pages = self.pages.lock().expect("instance arena lock poisoned");
        pages.pages.iter().flatten().map(|p| p.buffer.size()).sum()
    }
}

/// The size of a page's buffer holding `bytes`: the power of two it was cut
/// from (see [`page_room`]).
fn page_bytes(bytes: u64) -> u64 {
    match bytes <= MAX_PAGE_BYTES {
        true => bytes.max(1).next_power_of_two(),
        false => bytes,
    }
}

/// Units a new page of `bytes` has that must hold `len` of them.
fn page_room(bytes: u64, len: u64) -> u64 {
    let needed = len * VERTEX_SIZE;
    let bytes = match needed {
        n if n <= bytes => bytes,
        n if n <= MAX_PAGE_BYTES => n.next_power_of_two(),
        n => n,
    };
    bytes / VERTEX_SIZE
}

const PAGE_USAGES: wgpu::BufferUsages = wgpu::BufferUsages::VERTEX
    .union(wgpu::BufferUsages::INDEX)
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::COPY_SRC);

fn new_page(
    device: &wgpu::Device,
    room: u64,
    group: u64,
    extras_buf: wgpu::Buffer,
    extras: bool,
) -> Page {
    Page {
        buf: device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mesh-page"),
            size: page_bytes(room * VERTEX_SIZE),
            usage: PAGE_USAGES,
            mapped_at_creation: false,
        }),
        extras_buf,
        extras,
        room: RangeAlloc::new(room),
        group,
    }
}

/// A [`CardExtra`] for each of `room` units (the card fills a new buffer
/// with zeros).
fn extras_buffer(device: &wgpu::Device, room: u64, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (room * EXTRA_SIZE).max(4),
        usage: wgpu::BufferUsages::VERTEX
            .union(wgpu::BufferUsages::COPY_DST)
            .union(wgpu::BufferUsages::COPY_SRC),
        mapped_at_creation: false,
    })
}

impl Pages {
    /// The shared zeros, long enough for a page of `room` units.
    fn zeros_for(&mut self, device: &wgpu::Device, room: u64) -> wgpu::Buffer {
        let long_enough = |b: &wgpu::Buffer| b.size() >= room * EXTRA_SIZE;
        if !self.zeros.as_ref().is_some_and(long_enough) {
            let units = room.max(MAX_PAGE_BYTES / VERTEX_SIZE);
            self.zeros = Some(extras_buffer(device, units, "mesh-page-zeros"));
        }
        self.zeros.clone().expect("made above")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn pages_hold_their_mesh_and_waste_no_power_of_two() {
        for (bytes, v, i) in [
            (FIRST_PAGE_BYTES, 10, 30),
            (FIRST_PAGE_BYTES, 100_000, 30),
            (MAX_PAGE_BYTES, 10, 3_000_000),
            (MAX_PAGE_BYTES, 1_000_000, 10),
        ] {
            let wide = needs_wide_indices(v as usize);
            let len = units(v, i, wide);
            let room = page_room(bytes, len);
            assert!(room >= len && len * VERTEX_SIZE >= v * VERTEX_SIZE + i * index_size(wide));
            // (A mesh past the biggest page has one of its own size.)
            let size = page_bytes(room * VERTEX_SIZE);
            assert!(
                size.is_power_of_two() || len * VERTEX_SIZE > MAX_PAGE_BYTES,
                "{size}"
            );
        }
    }

    #[test]
    fn small_meshes_take_half_the_room_for_their_indices() {
        // 1,000 points and 6,000 indices: 12,000 bytes of 16-bit indices
        // fill 334 units of 36 bytes, 24,000 bytes of 32-bit ones 667.
        assert_eq!(units(1000, 6000, false), 1334);
        assert_eq!(units(1000, 6000, true), 1667);
        // An odd count is padded to a whole four bytes, inside its units.
        assert_eq!(units(10, 3, false), 11);
        assert!(!needs_wide_indices(65_536) && needs_wide_indices(65_537));
    }

    #[test]
    fn pages_grow_with_their_group_and_the_tightest_hole_is_filled() {
        let mut held = 0;
        for _ in 0..40 {
            let next = super::page_bytes_after(held);
            assert!(next.is_power_of_two() && next <= MAX_PAGE_BYTES);
            assert!(next <= super::FIRST_PAGE_BYTES.max(held / 2), "{held}");
            held += next;
        }
        assert_eq!(super::page_bytes_after(held), MAX_PAGE_BYTES);

        let mut a = RangeAlloc::new(100);
        let (big, _wall, small) = (a.alloc(40), a.alloc(10), a.alloc(20));
        let _rest = a.alloc(30);
        a.release(big.unwrap());
        a.release(small.unwrap());
        assert_eq!(a.used(), 40);
        assert_eq!(a.alloc(15), Some(50..65), "the tighter hole");
        assert_eq!(a.alloc(40), Some(0..40), "the big one stayed whole");
    }

    #[test]
    fn meshes_in_one_square_kilometre_share_a_group() {
        let g = place_group(Vec3::new(10.0, 5.0, 900.0));
        assert_eq!(g, place_group(Vec3::new(1000.0, -40.0, 30.0)));
        assert_ne!(g, place_group(Vec3::new(1030.0, 0.0, 30.0)));
        assert_ne!(g, place_group(Vec3::new(-10.0, 0.0, 30.0)));
        assert_ne!(g, place_group(Vec3::new(10.0, 0.0, -30.0)));
        for p in [Vec3::ZERO, Vec3::splat(-1e9), Vec3::splat(1e9), Vec3::NAN] {
            let g = place_group(p);
            assert!(g != SHARED_GROUP && g != SPARE_GROUP);
        }
    }

    #[test]
    fn retired_pages_leave_one_spare_and_notify_the_renderer_once() {
        let arenas = super::MeshArenas::default();
        let mut pages = [Some(RangeAlloc::new(4)), Some(RangeAlloc::new(4))];
        let live = pages[1].as_mut().unwrap().alloc(1).unwrap();
        assert!(super::retire_if_spare(&mut pages, 0, RangeAlloc::is_empty).is_none());
        assert!(pages[0].is_some());
        pages[1].as_mut().unwrap().release(live);
        assert!(super::retire_if_spare(&mut pages, 1, RangeAlloc::is_empty).is_some());
        assert!(pages[1].is_none());

        // Simulate instance-only drops and mixed drops, through shared arena handles.
        let worker = arenas.clone();
        let retire_instance = || worker.instances.pages.lock().unwrap().dropped.push(1);
        retire_instance();
        assert_eq!(arenas.take_dropped_pages(), (false, vec![1]));
        retire_instance();
        worker.geometry.pages.lock().unwrap().dropped = true;
        assert_eq!(arenas.take_dropped_pages(), (true, vec![1]));
        assert_eq!(arenas.take_dropped_pages(), (false, vec![]));
    }

    #[test]
    fn retired_page_handles_leave_even_skipped_render_passes() {
        let sync = include_str!("renderer_sync.rs");
        assert_eq!(sync.matches("self.forget_dropped_pages()").count(), 1);
        let retire = sync
            .split_once("fn forget_dropped_pages(")
            .unwrap()
            .1
            .split_once("pub(super) fn drop_shadow_bundles")
            .unwrap()
            .0;
        assert_eq!(sync.matches(".take_dropped_pages()").count(), 1);
        assert!(retire.contains("self.instance_cull.forget_pages(&instances)"));
        assert!(retire.contains("self.drop_shadow_bundles()"));
        assert_eq!(retire.matches("scene.forget_page_bindings()").count(), 2);
        assert!(retire.contains("mega.forget_page_bindings()"));
        assert!(!retire.contains(".poll("));
    }

    /// A town's meshes leave with the town: when one place's meshes are
    /// all dropped, its pages go back to the device even though meshes of
    /// another place were made between them.
    #[test]
    #[ignore = "full"]
    fn a_place_that_leaves_gives_its_pages_back() {
        if !crate::gpu_field::verify::gpu_tests_enabled() {
            return;
        }
        let instance = wgpu::Instance::default();
        let adapter =
            pollster::block_on(instance.request_adapter(&Default::default())).expect("adapter");
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).expect("device");
        let arenas = super::MeshArenas::default();
        let arena = &arenas.geometry;
        let verts = vec![crate::mesh::GpuVertex::default(); 20_000];
        let mesh = super::CardMesh::new(&verts, vec![0u32; 60_000]);
        let (town, home) = (
            place_group(Vec3::new(5000.0, 0.0, 0.0)),
            place_group(Vec3::new(0.0, 0.0, 0.0)),
        );
        let mut town_meshes = Vec::new();
        let mut home_meshes = Vec::new();
        for _ in 0..40 {
            town_meshes.push(arena.upload(&device, &queue, &mesh, Default::default(), town));
            home_meshes.push(arena.upload(&device, &queue, &mesh, Default::default(), home));
        }
        let both = arena.reserved_bytes();
        drop(town_meshes);
        assert_eq!(arenas.take_dropped_pages(), (true, vec![]));
        let after = arena.reserved_bytes();
        let home_only = {
            let alone = super::GeometryArena::default();
            let kept: Vec<_> = (0..40)
                .map(|_| alone.upload(&device, &queue, &mesh, Default::default(), home))
                .collect();
            let b = alone.reserved_bytes();
            drop(kept);
            b
        };
        // At most one spare page stays beyond what home needs on its own.
        let spare = MAX_PAGE_BYTES;
        assert!(after < both, "nothing came back ({after} of {both} bytes)");
        assert!(
            after <= home_only + spare,
            "the town left {} MiB behind",
            (after - home_only) >> 20
        );

        // Two separate pages. Reusing the retired slot before sync cannot
        // hide the old buffer from the instance cull or trigger a second drop.
        let alloc = |capacity| arenas.instances.alloc(&device, &queue, &[], capacity);
        let first = alloc(super::FIRST_INSTANCE_PAGE as usize);
        let second = alloc(super::FIRST_INSTANCE_PAGE as usize);
        let slot = second.page;
        assert_ne!(first.page, slot);
        drop(first);
        assert_eq!(arenas.take_dropped_pages(), (false, vec![]));
        drop(second);
        let reused = alloc(super::FIRST_INSTANCE_PAGE as usize + 1);
        assert_eq!(reused.page, slot);
        assert_eq!(arenas.take_dropped_pages(), (false, vec![slot]));
        assert_eq!(arenas.take_dropped_pages(), (false, vec![]));
    }

    #[test]
    fn ranges_come_back_and_join() {
        let mut a = RangeAlloc::new(100);
        let x = a.alloc(30).unwrap();
        let y = a.alloc(30).unwrap();
        let z = a.alloc(40).unwrap();
        assert_eq!((x.clone(), y.clone(), z.clone()), (0..30, 30..60, 60..100));
        assert!(a.alloc(1).is_none());
        assert_eq!(a.alloc(0), Some(0..0));
        a.release(y);
        a.release(x);
        assert_eq!(a.alloc(60), Some(0..60));
        a.release(0..60);
        a.release(z);
        assert!(a.is_empty());
        a.grow(150);
        assert_eq!(a.alloc(150), Some(0..150));
    }
}
