//! Doorways hidden behind things: the main view asks the GPU, with an
//! occlusion query around each doorway's stencil draw, how many samples of
//! the opening showed. A doorway that showed none for a few answers in a row
//! does not draw its far side: a dungeon mouth behind a hundred metres of
//! rock cost a whole second world each frame (13 ms of a 24 ms frame in the
//! Gnollcrag kennel on an RTX 5070).
//!
//! The answers come back through a small ring of read buffers that are
//! mapped without waiting (verify runs wait, so their frames repeat). A
//! doorway that comes into sight is drawn from the next answer on, a frame
//! or two later; one that leaves the view or was not asked about counts as
//! seen. `ENGINE_PORTAL_OCCLUSION=0` draws every far side, to compare.

use super::read_back::ReadBack;
use crate::fast_map::HashMap;
use crate::world::EntityId;

/// Doorways the main view can ask about in one frame; more are drawn.
const MAX_QUERIES: u32 = 64;
const RING: usize = 3;
/// Answers in a row with no sample shown before the far side is skipped,
/// so one odd answer never hides a doorway.
const HIDDEN_ANSWERS: u8 = 2;

struct Slot {
    back: ReadBack,
    ids: Vec<EntityId>,
    frame: u64,
}

pub(super) struct PortalSight {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    ring: Vec<Slot>,
    enabled: bool,
    /// Wait for each answer (verify runs), so a run gives the same frames.
    wait: bool,
    frame: u64,
    seen_frame: u64,
    /// The ring slot this frame's answers go to; set while the main pass
    /// has the query set attached.
    writing: Option<usize>,
    pending: Option<usize>,
    /// Doorways asked about this frame, by query index.
    asked: Vec<EntityId>,
    /// Answers in a row in which a doorway showed no sample.
    hidden: HashMap<EntityId, u8>,
}

impl PortalSight {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let bytes = u64::from(MAX_QUERIES) * wgpu::QUERY_SIZE as u64;
        let ring = (0..RING)
            .map(|_| Slot {
                back: ReadBack::new(device, "portal-sight-read", bytes),
                ids: Vec::new(),
                frame: 0,
            })
            .collect();
        Self {
            set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("portal-sight"),
                ty: wgpu::QueryType::Occlusion,
                count: MAX_QUERIES,
            }),
            resolve: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("portal-sight-resolve"),
                size: bytes,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            ring,
            enabled: env_enabled(),
            wait: crate::env::verify_run(),
            frame: 0,
            seen_frame: 0,
            writing: None,
            pending: None,
            asked: Vec::new(),
            hidden: HashMap::default(),
        }
    }

    /// Take in the finished answers (waits only in verify runs).
    pub(super) fn collect(&mut self, device: &wgpu::Device) {
        // A slot can already be mapped when something else polled the
        // device (the GPU profile waits for its own read-back each frame).
        if self.ring.iter().all(|s| s.back.is_free()) {
            return;
        }
        let poll = if self.wait {
            wgpu::PollType::Wait
        } else {
            wgpu::PollType::Poll
        };
        device
            .poll(poll)
            .expect("portal sight read-back poll failed");
        let mut ready: Vec<usize> = (0..self.ring.len())
            .filter(|&i| self.ring[i].back.has_arrived())
            .collect();
        ready.sort_by_key(|&i| self.ring[i].frame);
        for i in ready {
            let slot = &self.ring[i];
            if slot.frame <= self.seen_frame {
                slot.back.drop_answer();
                continue;
            }
            self.seen_frame = slot.frame;
            slot.back.take(answer_bytes(&slot.ids), |bytes| {
                let samples: &[u64] = bytemuck::cast_slice(bytes);
                for (id, &n) in slot.ids.iter().zip(samples) {
                    if n == 0 {
                        let h = self.hidden.entry(*id).or_insert(0);
                        *h = h.saturating_add(1);
                    } else {
                        self.hidden.remove(id);
                    }
                }
            });
        }
    }

    /// The query set for the main pass, when this frame can ask.
    pub(super) fn begin_frame(&mut self) -> Option<wgpu::QuerySet> {
        self.frame += 1;
        self.asked.clear();
        self.writing = None;
        if !self.enabled {
            return None;
        }
        self.writing = self.ring.iter().position(|s| s.back.is_free());
        self.writing.map(|_| self.set.clone())
    }

    /// Whether the main view draws what lies beyond doorway `id`. `close`:
    /// the eye is at the opening, where the answer may lag a step.
    pub(super) fn shows(&self, id: EntityId, close: bool) -> bool {
        close || self.hidden.get(&id).is_none_or(|&n| n < HIDDEN_ANSWERS)
    }

    /// A query index for doorway `id` this frame, if the pass can ask.
    pub(super) fn ask(&mut self, id: EntityId) -> Option<u32> {
        self.writing?;
        let index = u32::try_from(self.asked.len()).expect("query count fits u32");
        if index >= MAX_QUERIES {
            return None;
        }
        self.asked.push(id);
        Some(index)
    }

    /// After the main pass: copy this frame's answers out. Doorways not
    /// asked about lose their old answers (they left the view).
    pub(super) fn finish(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let Some(slot) = self.writing.take() else {
            return;
        };
        let asked = &self.asked;
        self.hidden.retain(|id, _| asked.contains(id));
        if self.asked.is_empty() {
            return;
        }
        let n = self.asked.len() as u32;
        let bytes = answer_bytes(&self.asked);
        encoder.resolve_query_set(&self.set, 0..n, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, self.ring[slot].back.buffer(), 0, bytes);
        let entry = &mut self.ring[slot];
        entry.ids.clone_from(&self.asked);
        entry.frame = self.frame;
        self.pending = Some(slot);
    }

    /// Start mapping this frame's answers. Call after the frame is submitted.
    pub(super) fn after_submit(&mut self) {
        let Some(slot) = self.pending.take() else {
            return;
        };
        let entry = &self.ring[slot];
        entry.back.start(answer_bytes(&entry.ids));
    }
}

/// One count of samples for each doorway asked about.
fn answer_bytes(asked: &[EntityId]) -> u64 {
    asked.len() as u64 * wgpu::QUERY_SIZE as u64
}

fn env_enabled() -> bool {
    crate::env::flag("ENGINE_PORTAL_OCCLUSION", true)
}
