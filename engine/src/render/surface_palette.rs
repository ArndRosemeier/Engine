//! The table of surface looks that mesh vertices point into.
//!
//! A mesh vertex used to carry its whole surface (roughness, noise scale,
//! orientation, profile, snow cover and overlay: 40 bytes of its 96). Most
//! meshes have a handful of distinct surfaces over thousands of vertices, so
//! a vertex now carries a 4-byte number into this table instead
//! ([`crate::mesh::GpuVertex::surface_id`]), and the lit shader looks the
//! surface up (`surface_palette` in group 0). Only `surface2` (wind weight,
//! per-tuft random, crown occlusion, seed: different on nearly every leaf
//! card) stays on the vertex.
//!
//! The table is one for the whole program and only grows: an entry, once
//! made, keeps its number, so meshes packed on worker threads
//! ([`super::gpu_mesh::PackedMesh::new`]) take their numbers there, and the
//! renderer copies the entries it has not yet sent to the card before each
//! frame ([`PaletteGpu::sync`]). Equal surfaces share one entry, across every
//! mesh, so the table holds the game's distinct surfaces (a few thousand),
//! not one per mesh.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// One surface as the shader reads it: `surface`, `surface3`, `surface4`
/// and `surface5` of [`crate::mesh::Vertex`], 16 floats (as bits, so equal
/// entries can be found).
pub(crate) type Entry = [u32; 16];

/// Bytes of one entry on the card.
const ENTRY_BYTES: u64 = 64;
/// Entries the card's table starts with (256 KiB).
const FIRST_CAPACITY: u64 = 4096;

#[derive(Default)]
struct Table {
    entries: Vec<Entry>,
    index: HashMap<Entry, u32>,
}

fn table() -> &'static Mutex<Table> {
    static TABLE: OnceLock<Mutex<Table>> = OnceLock::new();
    TABLE.get_or_init(Default::default)
}

/// The table's numbers for `entries`, made where an entry is new.
pub(crate) fn numbers(entries: &[Entry]) -> Vec<u32> {
    let mut t = table().lock().unwrap_or_else(|p| p.into_inner());
    entries
        .iter()
        .map(|e| {
            if let Some(&k) = t.index.get(e) {
                return k;
            }
            let k = t.entries.len() as u32;
            t.entries.push(*e);
            t.index.insert(*e, k);
            k
        })
        .collect()
}

/// Entry `k` (for checks).
#[cfg(test)]
pub(crate) fn entry(k: u32) -> Option<Entry> {
    let t = table().lock().unwrap_or_else(|p| p.into_inner());
    t.entries.get(k as usize).copied()
}

/// The entries from `start` on, and how many there are in all.
fn entries_from(start: usize) -> (Vec<Entry>, usize) {
    let t = table().lock().unwrap_or_else(|p| p.into_inner());
    let n = t.entries.len();
    (t.entries[start.min(n)..].to_vec(), n)
}

/// The table on the card.
pub(crate) struct PaletteGpu {
    pub buffer: wgpu::Buffer,
    /// Entries the buffer has room for.
    capacity: u64,
    /// Entries already on the card.
    sent: usize,
    /// The most entries one buffer may hold on this device.
    limit: u64,
    warned: bool,
}

impl PaletteGpu {
    pub fn new(device: &wgpu::Device) -> Self {
        let l = device.limits();
        let bytes = (l.max_storage_buffer_binding_size as u64).min(l.max_buffer_size);
        Self {
            buffer: Self::make(device, FIRST_CAPACITY),
            capacity: FIRST_CAPACITY,
            sent: 0,
            limit: (bytes / ENTRY_BYTES).max(FIRST_CAPACITY),
            warned: false,
        }
    }

    fn make(device: &wgpu::Device, entries: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("surface-palette"),
            size: entries * ENTRY_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Sends the entries made since the last call. True when the buffer was
    /// made anew (bigger): bind groups holding it must be made again.
    pub fn sync(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        let (fresh, total) = entries_from(self.sent);
        if fresh.is_empty() {
            return false;
        }
        let mut grown = false;
        if total as u64 > self.capacity && self.capacity < self.limit {
            let mut cap = self.capacity;
            while cap < total as u64 {
                cap *= 2;
            }
            self.capacity = cap.min(self.limit);
            self.buffer = Self::make(device, self.capacity);
            grown = true;
            // The new buffer starts empty: send everything.
            self.sent = 0;
            return self.sync(device, queue) || grown;
        }
        let room = (self.capacity as usize).saturating_sub(self.sent);
        if fresh.len() > room && !self.warned {
            self.warned = true;
            eprintln!(
                "[engine] the surface table is full ({} entries): later surfaces draw with others' looks",
                self.capacity
            );
        }
        let send = &fresh[..fresh.len().min(room)];
        if !send.is_empty() {
            queue.write_buffer(
                &self.buffer,
                self.sent as u64 * ENTRY_BYTES,
                bytemuck::cast_slice(send),
            );
        }
        self.sent = total;
        grown
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Guards every mesh's look: equal surfaces must share a number and a
    // number must keep naming its surface.
    #[test]
    fn equal_surfaces_share_one_number_and_keep_it() {
        let a: Entry = [7; 16];
        let mut b = a;
        b[15] = 8;
        let first = numbers(&[a, b, a]);
        assert_eq!(first[0], first[2]);
        assert_ne!(first[0], first[1]);
        assert_eq!(numbers(&[b]), vec![first[1]]);
        assert_eq!(entry(first[1]), Some(b));
    }
}
