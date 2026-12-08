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

use crate::world::EntityId;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

/// Doorways the main view can ask about in one frame; more are drawn.
const MAX_QUERIES: u32 = 64;
const RING: usize = 3;
/// Answers in a row with no sample shown before the far side is skipped,
/// so one odd answer never hides a doorway.
const HIDDEN_ANSWERS: u8 = 2;

const IDLE: u8 = 0;
const MAPPING: u8 = 1;
const MAPPED: u8 = 2;

struct Slot {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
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
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("portal-sight-read"),
                    size: bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                state: Arc::new(AtomicU8::new(IDLE)),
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
            wait: std::env::var_os("ENGINE_VERIFY").is_some(),
            frame: 0,
            seen_frame: 0,
            writing: None,
            pending: None,
            asked: Vec::new(),
            hidden: HashMap::new(),
        }
    }

    /// Take in the finished answers (waits only in verify runs).
    pub(super) fn collect(&mut self, device: &wgpu::Device) {
        // A slot can already be mapped when something else polled the
        // device (the GPU profile waits for its own read-back each frame).
        let busy = self
            .ring
            .iter()
            .any(|s| s.state.load(Ordering::Acquire) != IDLE);
        if !busy {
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
            .filter(|&i| self.ring[i].state.load(Ordering::Acquire) == MAPPED)
            .collect();
        ready.sort_by_key(|&i| self.ring[i].frame);
        for i in ready {
            let slot = &self.ring[i];
            if slot.frame > self.seen_frame {
                self.seen_frame = slot.frame;
                let bytes = slot.ids.len() as u64 * wgpu::QUERY_SIZE as u64;
                let mapped = slot.buffer.slice(..bytes).get_mapped_range();
                let samples: &[u64] = &bytemuck::cast_slice(&mapped)[..slot.ids.len()];
                for (id, &n) in slot.ids.iter().zip(samples) {
                    if n == 0 {
                        let h = self.hidden.entry(*id).or_insert(0);
                        *h = h.saturating_add(1);
                    } else {
                        self.hidden.remove(id);
                    }
                }
            }
            slot.buffer.unmap();
            slot.state.store(IDLE, Ordering::Release);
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
        self.writing = self
            .ring
            .iter()
            .position(|s| s.state.load(Ordering::Acquire) == IDLE);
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
        let bytes = u64::from(n) * wgpu::QUERY_SIZE as u64;
        encoder.resolve_query_set(&self.set, 0..n, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.ring[slot].buffer, 0, bytes);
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
        entry.state.store(MAPPING, Ordering::Release);
        let state = entry.state.clone();
        let bytes = entry.ids.len() as u64 * wgpu::QUERY_SIZE as u64;
        entry
            .buffer
            .slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |result| {
                result.expect("portal sight read-back map failed");
                state.store(MAPPED, Ordering::Release);
            });
    }
}

fn env_enabled() -> bool {
    match std::env::var("ENGINE_PORTAL_OCCLUSION") {
        Ok(v) => match v.as_str() {
            "0" => false,
            "1" => true,
            other => panic!("ENGINE_PORTAL_OCCLUSION must be 0 or 1, not {other:?}"),
        },
        Err(std::env::VarError::NotPresent) => true,
        Err(std::env::VarError::NotUnicode(_)) => {
            panic!("ENGINE_PORTAL_OCCLUSION is not valid Unicode")
        }
    }
}
