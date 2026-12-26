//! Engine patch: every live buffer and texture by label, with its size, so a
//! program can see what holds its video memory (`live_resources`).

use alloc::{string::String, vec::Vec};
use std::collections::HashMap;
use std::sync::Mutex;

struct Entry {
    texture: bool,
    label: String,
    bytes: u64,
}

static LIVE: Mutex<Option<HashMap<usize, Entry>>> = Mutex::new(None);

pub(crate) fn add(key: usize, texture: bool, label: &str, bytes: u64) {
    let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    live.get_or_insert_with(HashMap::new).insert(
        key,
        Entry {
            texture,
            label: String::from(label),
            bytes,
        },
    );
}

pub(crate) fn remove(key: usize) {
    let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = live.as_mut() {
        map.remove(&key);
    }
}

/// Live resources of one label.
#[derive(Clone, Debug)]
pub struct LiveGroup {
    /// A texture (else a buffer).
    pub texture: bool,
    pub label: String,
    pub count: usize,
    pub bytes: u64,
}

/// Every live buffer and texture (on every device), grouped by kind and
/// label, largest first.
pub fn live_resources() -> Vec<LiveGroup> {
    let live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    let mut groups: HashMap<(bool, &str), (usize, u64)> = HashMap::new();
    if let Some(map) = live.as_ref() {
        for e in map.values() {
            let g = groups.entry((e.texture, e.label.as_str())).or_default();
            g.0 += 1;
            g.1 += e.bytes;
        }
    }
    let mut out: Vec<LiveGroup> = groups
        .into_iter()
        .map(|((texture, label), (count, bytes))| LiveGroup {
            texture,
            label: String::from(label),
            count,
            bytes,
        })
        .collect();
    out.sort_by(|a, b| b.bytes.cmp(&a.bytes));
    out
}

/// Command encoders on every device: how many live now and the most that ever
/// did. The driver keeps memory for each.
pub fn command_encoders() -> (usize, usize) {
    crate::command::command_encoders()
}

/// Bytes a texture of this description takes (all levels and layers).
pub(crate) fn texture_bytes<L, V>(desc: &wgt::TextureDescriptor<L, V>) -> u64 {
    let (bw, bh) = desc.format.block_dimensions();
    let block = desc
        .format
        .block_copy_size(None)
        .or_else(|| desc.format.block_copy_size(Some(wgt::TextureAspect::DepthOnly)))
        .unwrap_or(4) as u64
        + desc
            .format
            .block_copy_size(Some(wgt::TextureAspect::StencilOnly))
            .filter(|_| desc.format.block_copy_size(None).is_none())
            .unwrap_or(0) as u64;
    let layers = desc.size.depth_or_array_layers.max(1) as u64;
    let mut sum = 0u64;
    for level in 0..desc.mip_level_count.max(1) {
        let w = (desc.size.width >> level).max(1);
        let h = (desc.size.height >> level).max(1);
        let d = if desc.dimension == wgt::TextureDimension::D3 {
            (layers >> level).max(1)
        } else {
            layers
        };
        sum += w.div_ceil(bw) as u64 * h.div_ceil(bh) as u64 * block * d;
    }
    sum * desc.sample_count.max(1) as u64
}
