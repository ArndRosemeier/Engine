//! What the main view's per-instance occlusion test hides, read back from
//! the instance cull's draw args: the triangles of the opaque instances the
//! frustum kept, and of those the depth pyramid then kept. Automatic
//! occlusion weighs this with the meshes it tests, so a market of instanced
//! stalls, crates and plants counts as well as a street of houses.

use super::instance_cull::DrawIndexedArgs;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

const IDLE: u8 = 0;
const MAPPING: u8 = 1;
const MAPPED: u8 = 2;
/// Read-backs on their way at once; a frame finding none free skips its own.
const RING: usize = 3;

struct Entry {
    buffer: wgpu::Buffer,
    /// Bytes of one copy (the buffer holds two: before and after the test).
    half: u64,
    /// The batches' args indices.
    slots: Vec<u32>,
    /// DrawIndexedArgs entries per slot (2 for InstanceCull opaque/translucent
    /// pairs, 1 for MegaInstances single opaque args).
    stride: usize,
    frame: u64,
    state: Arc<AtomicU8>,
}

/// Triangles of opaque instances: kept by the view test, and of those kept
/// by the depth pyramid too.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InstanceTris {
    pub tested: u64,
    pub kept: u64,
}

impl InstanceTris {
    pub fn hidden(&self) -> u64 {
        self.tested.saturating_sub(self.kept)
    }

    pub fn add(self, other: Self) -> Self {
        Self {
            tested: self.tested + other.tested,
            kept: self.kept + other.kept,
        }
    }
}

#[derive(Default)]
pub struct InstanceTally {
    ring: Vec<Entry>,
    frame: u64,
    seen_frame: u64,
    latest: InstanceTris,
    /// The entry this frame copies into, until submitted.
    pending: Option<usize>,
}

impl InstanceTally {
    /// Copy the args as the view test left them, before the depth test.
    /// `used` is the bytes of args in use, `slots` the tested batches' indices,
    /// and `stride` the `DrawIndexedArgs` entries per slot (2 for
    /// `InstanceCull`, 1 for `MegaInstances`).
    pub fn before(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        args: &wgpu::Buffer,
        used: u64,
        slots: Vec<u32>,
        stride: usize,
    ) {
        self.pending = None;
        if used == 0 || slots.is_empty() {
            return;
        }
        let slot = match self
            .ring
            .iter()
            .position(|e| e.state.load(Ordering::Acquire) == IDLE)
        {
            Some(i) => i,
            None if self.ring.len() < RING => {
                self.ring.push(Entry {
                    buffer: read_buffer(device, used),
                    half: used,
                    slots: Vec::new(),
                    stride,
                    frame: 0,
                    state: Arc::new(AtomicU8::new(IDLE)),
                });
                self.ring.len() - 1
            }
            None => return,
        };
        let entry = &mut self.ring[slot];
        if entry.half < used {
            let half = used.next_power_of_two();
            entry.buffer = read_buffer(device, half);
            entry.half = half;
        }
        self.frame += 1;
        entry.frame = self.frame;
        entry.slots = slots;
        entry.stride = stride;
        encoder.copy_buffer_to_buffer(args, 0, &entry.buffer, 0, used);
        self.pending = Some(slot);
    }

    /// Copy the args again, after the depth test.
    pub fn after(&mut self, encoder: &mut wgpu::CommandEncoder, args: &wgpu::Buffer, used: u64) {
        let Some(slot) = self.pending else {
            return;
        };
        let entry = &self.ring[slot];
        if used > entry.half {
            // The args grew between the two copies: drop this frame's.
            self.pending = None;
            return;
        }
        encoder.copy_buffer_to_buffer(args, 0, &entry.buffer, entry.half, used);
    }

    /// Start reading this frame's copies back once the encoder is submitted.
    pub fn after_submit(&mut self) {
        let Some(slot) = self.pending.take() else {
            return;
        };
        let entry = &self.ring[slot];
        entry.state.store(MAPPING, Ordering::Release);
        let state = entry.state.clone();
        entry
            .buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                result.expect("instance tally read-back map failed");
                state.store(MAPPED, Ordering::Release);
            });
    }

    /// Read whatever came back (call after polling the device); the newest
    /// answer.
    pub fn collect(&mut self) -> InstanceTris {
        for entry in &mut self.ring {
            if entry.state.load(Ordering::Acquire) != MAPPED {
                continue;
            }
            if entry.frame > self.seen_frame {
                self.seen_frame = entry.frame;
                let mapped = entry.buffer.slice(..).get_mapped_range();
                let bytes: &[u8] = &mapped;
                let half = entry.half as usize;
                let args =
                    |part: &[u8]| -> Vec<DrawIndexedArgs> { bytemuck::pod_collect_to_vec(part) };
                let before = args(&bytes[..half]);
                let after = args(&bytes[half..2 * half]);
                self.latest = tally(&entry.slots, entry.stride, &before, &after);
            }
            entry.buffer.unmap();
            entry.state.store(IDLE, Ordering::Release);
        }
        self.latest
    }

    /// Forget the last answer (occlusion is off: nothing is tested).
    pub fn clear(&mut self) {
        self.latest = InstanceTris::default();
    }
}

/// Sum the opaque draws of `slots` (each slot is `stride` args wide).
fn tally(
    slots: &[u32],
    stride: usize,
    before: &[DrawIndexedArgs],
    after: &[DrawIndexedArgs],
) -> InstanceTris {
    let tris = |args: &[DrawIndexedArgs], slot: u32| -> u64 {
        args.get(slot as usize * stride).map_or(0, |a| {
            u64::from(a.index_count / 3) * u64::from(a.instance_count)
        })
    };
    let mut out = InstanceTris::default();
    for &slot in slots {
        let (b, a) = (tris(before, slot), tris(after, slot));
        out.tested += b;
        out.kept += a.min(b);
    }
    out
}

fn read_buffer(device: &wgpu::Device, half: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("instance-tally-read-back"),
        size: half * 2,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(index_count: u32, instance_count: u32) -> DrawIndexedArgs {
        DrawIndexedArgs {
            index_count,
            instance_count,
            first_index: 0,
            base_vertex: 0,
            first_instance: 0,
        }
    }

    #[test]
    #[ignore = "full"]
    fn tally_counts_opaque_triangles_of_the_tested_batches() {
        // Pairs: slot 0 (opaque, translucent), slot 1, slot 2 (not tested).
        let before = [
            args(300, 10),
            args(30, 10),
            args(60, 4),
            args(0, 0),
            args(600, 9),
            args(0, 0),
        ];
        let after = [
            args(300, 4),
            args(30, 1),
            args(60, 4),
            args(0, 0),
            args(600, 1),
            args(0, 0),
        ];
        let t = tally(&[0, 1], 2, &before, &after);
        assert_eq!(t.tested, 100 * 10 + 20 * 4);
        assert_eq!(t.kept, 100 * 4 + 20 * 4);
        assert_eq!(t.hidden(), 600);

        // Stride 1 (MegaInstances: one DrawIndexedArgs per batch).
        let mega_before = [args(300, 10), args(60, 4)];
        let mega_after = [args(300, 3), args(60, 4)];
        let mt = tally(&[0, 1], 1, &mega_before, &mega_after);
        assert_eq!(mt.tested, 100 * 10 + 20 * 4);
        assert_eq!(mt.kept, 100 * 3 + 20 * 4);
        assert_eq!(mt.hidden(), 700);
    }
}
