//! What the main view's per-instance occlusion test hides, read back from
//! the instance cull's draw args: the triangles of the opaque instances the
//! frustum kept, and of those the depth pyramid then kept. Automatic
//! occlusion weighs this with the meshes it tests, so a market of instanced
//! stalls, crates and plants counts as well as a street of houses.

use super::instance_cull::DrawIndexedArgs;
use super::read_back::ReadBack;

/// Read-backs on their way at once; a frame finding none free skips its own.
const RING: usize = 3;

struct Entry {
    /// Holds two copies: before and after the test.
    back: ReadBack,
    /// Bytes of one copy.
    half: u64,
    /// The batches' args indices.
    slots: Vec<u32>,
    /// DrawIndexedArgs entries per slot (2 for InstanceCull opaque/translucent
    /// pairs, 1 for MegaInstances single opaque args).
    stride: usize,
    frame: u64,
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
        let slot = match self.ring.iter().position(|e| e.back.is_free()) {
            Some(i) => i,
            None if self.ring.len() < RING => {
                self.ring.push(Entry {
                    back: ReadBack::new(device, "instance-tally-read-back", used * 2),
                    half: used,
                    slots: Vec::new(),
                    stride,
                    frame: 0,
                });
                self.ring.len() - 1
            }
            None => return,
        };
        let entry = &mut self.ring[slot];
        if entry.half < used {
            let half = used.next_power_of_two();
            entry.back.grow(device, half * 2);
            entry.half = half;
        }
        self.frame += 1;
        entry.frame = self.frame;
        entry.slots = slots;
        entry.stride = stride;
        encoder.copy_buffer_to_buffer(args, 0, entry.back.buffer(), 0, used);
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
        encoder.copy_buffer_to_buffer(args, 0, entry.back.buffer(), entry.half, used);
    }

    /// Start reading this frame's copies back once the encoder is submitted.
    pub fn after_submit(&mut self) {
        let Some(slot) = self.pending.take() else {
            return;
        };
        let entry = &self.ring[slot];
        entry.back.start(entry.half * 2);
    }

    /// Read whatever came back (call after polling the device); the newest
    /// answer.
    pub fn collect(&mut self) -> InstanceTris {
        for entry in &self.ring {
            if !entry.back.has_arrived() {
                continue;
            }
            if entry.frame <= self.seen_frame {
                entry.back.drop_answer();
                continue;
            }
            self.seen_frame = entry.frame;
            self.latest = entry.back.take(entry.half * 2, |bytes| {
                let (before, after) = bytes.split_at(entry.half as usize);
                let args =
                    |part: &[u8]| -> Vec<DrawIndexedArgs> { bytemuck::pod_collect_to_vec(part) };
                tally(&entry.slots, entry.stride, &args(before), &args(after))
            });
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
