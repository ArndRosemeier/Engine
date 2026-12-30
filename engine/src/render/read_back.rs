//! Bytes that come back from the GPU: the one place that maps a buffer to
//! read it.
//!
//! [`ReadBack`] never waits: a frame copies into it, starts it after the
//! submit, and a later frame takes the answer once it has arrived. [`now`]
//! waits for the GPU, for captures, checks and tests.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

const IDLE: u8 = 0;
const MAPPING: u8 = 1;
const MAPPED: u8 = 2;

/// A buffer to copy into and read later.
pub(crate) struct ReadBack {
    buffer: wgpu::Buffer,
    label: &'static str,
    state: Arc<AtomicU8>,
}

impl ReadBack {
    pub(crate) fn new(device: &wgpu::Device, label: &'static str, bytes: u64) -> Self {
        Self {
            buffer: buffer(device, label, bytes),
            label,
            state: Arc::new(AtomicU8::new(IDLE)),
        }
    }

    /// Where the frame copies its answer. Only while [`Self::is_free`].
    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// Makes it hold at least `bytes`. Only while [`Self::is_free`].
    pub(crate) fn grow(&mut self, device: &wgpu::Device, bytes: u64) {
        if self.buffer.size() < bytes {
            self.buffer = buffer(device, self.label, bytes);
        }
    }

    /// Whether nothing is on its way back in it.
    pub(crate) fn is_free(&self) -> bool {
        self.state.load(Ordering::Acquire) == IDLE
    }

    /// Whether an answer has arrived and waits for [`Self::take`].
    pub(crate) fn has_arrived(&self) -> bool {
        self.state.load(Ordering::Acquire) == MAPPED
    }

    /// Start reading back its first `bytes`, once the copy is submitted.
    pub(crate) fn start(&self, bytes: u64) {
        self.state.store(MAPPING, Ordering::Release);
        let (state, label) = (self.state.clone(), self.label);
        self.buffer
            .slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |result| {
                if let Err(e) = result {
                    if crate::gpu_lost::why().is_some() {
                        return; // no answer comes from a lost card
                    }
                    panic!("{label}: read-back map failed: {e}");
                }
                state.store(MAPPED, Ordering::Release);
            });
    }

    /// Read the first `bytes` of an answer that has arrived and free the
    /// buffer.
    pub(crate) fn take<R>(&self, bytes: u64, read: impl FnOnce(&[u8]) -> R) -> R {
        let out = read(&self.buffer.slice(..bytes).get_mapped_range());
        self.drop_answer();
        out
    }

    /// Free the buffer without reading its answer.
    pub(crate) fn drop_answer(&self) {
        self.buffer.unmap();
        self.state.store(IDLE, Ordering::Release);
    }
}

fn buffer(device: &wgpu::Device, label: &str, bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// All of `buffer` (made with `MAP_READ`, its copy submitted): waits for the
/// GPU.
pub(crate) fn now(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<u8> {
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.expect("read-back map failed"));
    device
        .poll(wgpu::PollType::Wait)
        .expect("read-back poll failed");
    let bytes = slice.get_mapped_range().to_vec();
    buffer.unmap();
    bytes
}
