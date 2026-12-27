//! The distinct surfaces of all meshes on the card, each once.
//!
//! A mesh vertex used to carry its whole surface (56 of its 96 bytes), and a
//! town's millions of vertices name a few thousand different ones: over a
//! gigabyte of graphics memory at Valenport (Solvane, 2026-12-19). Now a
//! vertex carries the number of a row in one table the vertex shaders read.
//! What differs from point to point in vegetation (wind, tuft, occlusion,
//! kind) stays in the vertex ([`GpuVertex::vary`]), so a wood needs a few
//! rows too.
//!
//! [`lease`] gives rows their numbers, on whatever thread packs the mesh; a
//! row is free again when the last mesh holding a [`RowLease`] for it goes,
//! as the mesh's range in the geometry arena is. The renderer's copy
//! ([`SurfaceTable`]) catches up once a frame, before anything is drawn.
//!
//! [`GpuVertex::vary`]: crate::mesh::GpuVertex

use crate::fast_map::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

/// Rows the table on the card has room for: 4 MB, every number a vertex's 16
/// bits can name (Valenport, the largest town, used 1,626). It never grows,
/// so the bind groups and draw bundles that hold it stay good.
const CAPACITY: usize = 1 << 16;
/// Rows that go to the card together when one of them changed.
const BLOCK: usize = 256;

/// One surface as the shaders read it (`SurfaceRow` in [`wgsl`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct SurfaceRow(pub [u32; 16]);

struct Slot {
    row: SurfaceRow,
    uses: u32,
}

/// Mutate only via [`lease`] and [`RowLease`]'s drop.
#[derive(Default)]
struct Rows {
    numbers: HashMap<SurfaceRow, u32>,
    slots: Vec<Slot>,
    free: Vec<u32>,
    /// Counts the changes; each block remembers its last one.
    change: u64,
    blocks: Vec<u64>,
    full: bool,
}

fn rows() -> MutexGuard<'static, Rows> {
    static ROWS: OnceLock<Mutex<Rows>> = OnceLock::new();
    ROWS.get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

impl Rows {
    fn take(&mut self, row: SurfaceRow, capacity: usize) -> u16 {
        if let Some(&n) = self.numbers.get(&row) {
            self.slots[n as usize].uses += 1;
            return n as u16;
        }
        let slot = Slot { row, uses: 1 };
        let n = match self.free.pop() {
            Some(n) => {
                self.slots[n as usize] = slot;
                n
            }
            None if self.slots.len() < capacity => {
                self.slots.push(slot);
                self.slots.len() as u32 - 1
            }
            None => {
                // No room for another look: the first one stands in.
                if !std::mem::replace(&mut self.full, true) {
                    eprintln!("engine: over {capacity} different surfaces are in use at once");
                }
                self.slots[0].uses += 1;
                return 0;
            }
        };
        self.numbers.insert(row, n);
        self.change += 1;
        let block = n as usize / BLOCK;
        if self.blocks.len() <= block {
            self.blocks.resize(block + 1, 0);
        }
        self.blocks[block] = self.change;
        n as u16
    }

    fn give_back(&mut self, n: u16) {
        let slot = &mut self.slots[n as usize];
        slot.uses -= 1;
        if slot.uses == 0 {
            self.numbers.remove(&slot.row);
            self.free.push(n.into());
        }
    }

    /// The blocks changed after change `seen`, as (first row, rows).
    fn changed_since(&self, seen: u64) -> Vec<(usize, Vec<SurfaceRow>)> {
        (0..self.blocks.len())
            .filter(|&b| self.blocks[b] > seen)
            .map(|b| {
                let first = b * BLOCK;
                let end = (first + BLOCK).min(self.slots.len());
                let rows = self.slots[first..end].iter().map(|s| s.row).collect();
                (first, rows)
            })
            .collect()
    }
}

/// Keeps a mesh's rows in the table.
#[derive(Debug, Default)]
pub(crate) struct RowLease(Vec<u16>);

impl Drop for RowLease {
    fn drop(&mut self) {
        if self.0.is_empty() {
            return;
        }
        let mut rows = rows();
        for &n in &self.0 {
            rows.give_back(n);
        }
    }
}

/// The number of each of `wanted` (distinct rows), good for as long as the
/// lease is held.
pub(crate) fn lease(wanted: &[SurfaceRow]) -> (Vec<u16>, Arc<RowLease>) {
    let mut rows = rows();
    let numbers: Vec<u16> = wanted.iter().map(|&r| rows.take(r, CAPACITY)).collect();
    (numbers.clone(), Arc::new(RowLease(numbers)))
}

/// The table on the card.
pub(crate) struct SurfaceTable {
    pub buffer: wgpu::Buffer,
    /// The last change of the rows it has.
    seen: u64,
}

impl SurfaceTable {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("surface-rows"),
                size: (CAPACITY * std::mem::size_of::<SurfaceRow>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            seen: 0,
        }
    }

    /// Brings the rows on the card up to date. Call it after a frame's
    /// meshes are uploaded and before its draws are submitted.
    pub fn sync(&mut self, queue: &wgpu::Queue) {
        let (changed, now) = {
            let rows = rows();
            if rows.change == self.seen {
                return;
            }
            (rows.changed_since(self.seen), rows.change)
        };
        for (first, rows) in changed {
            let at = (first * std::mem::size_of::<SurfaceRow>()) as u64;
            queue.write_buffer(&self.buffer, at, bytemuck::cast_slice(&rows));
        }
        self.seen = now;
    }
}

/// The bind group layout entry of the table.
pub(crate) fn layout_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    super::gpu_kit::storage(binding, wgpu::ShaderStages::VERTEX, true)
}

/// WGSL: the table, and reading a row of it.
pub(crate) fn wgsl(group: u32, binding: u32) -> String {
    format!(
        "struct SurfaceRow {{
    surface: vec4<f32>,
    surface2: vec4<f32>,
    surface34: vec4<u32>, // half floats
    surface5: vec4<u32>, // half floats, the glow channel, 1 = takes no tint
}};
@group({group}) @binding({binding}) var<storage, read> surface_rows: array<SurfaceRow>;
fn half4(w: vec2<u32>) -> vec4<f32> {{
    return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}}
"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(k: u32) -> SurfaceRow {
        SurfaceRow([k; 16])
    }

    #[test]
    fn rows_are_shared_counted_and_reused_and_the_card_gets_what_changed() {
        let mut r = Rows::default();
        let a = r.take(row(1), 3);
        assert_eq!(r.take(row(1), 3), a);
        let b = r.take(row(2), 3);
        assert_ne!(a, b);
        let seen = r.change;
        assert!(r.changed_since(seen).is_empty());
        // Still used once: kept, and no work for the card.
        r.give_back(a);
        assert_eq!(r.take(row(1), 3), a);
        assert!(r.changed_since(seen).is_empty());
        // Gone with its last user: the next surface gets its place.
        r.give_back(b);
        assert_eq!(r.take(row(3), 3), b);
        let changed = r.changed_since(seen);
        assert_eq!(changed.len(), 1);
        assert_eq!(changed[0].1[b as usize], row(3));
        // Full: something is drawn, and nothing is lost.
        let c = r.take(row(4), 3);
        assert_eq!(r.take(row(5), 3), 0);
        assert_eq!((r.take(row(4), 3), r.slots.len()), (c, 3));
    }

    #[test]
    fn a_lease_keeps_its_rows() {
        let (one, lease_a) = lease(&[row(77_001), row(77_002)]);
        let (two, lease_b) = lease(&[row(77_002)]);
        assert_eq!(one[1], two[0]);
        drop(lease_a);
        assert_eq!(rows().numbers.get(&row(77_002)), Some(&two[0].into()));
        assert!(!rows().numbers.contains_key(&row(77_001)));
        drop(lease_b);
        assert!(!rows().numbers.contains_key(&row(77_002)));
    }
}
