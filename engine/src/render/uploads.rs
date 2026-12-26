//! First uploads during play, a few per frame.
//!
//! A camp that comes into view brings bodies, weapons and props whose maps
//! all want to go up in the frame they arrive: a map costs about half a
//! millisecond to put on the card (its smaller copies are drawn and it is
//! packed), and eighteen of them in one frame is a frame the player sees.
//! So sync has one budget for a frame's first uploads ([`UploadBudget`]),
//! and the unit it counts is small: one map, or one model's buffers. What
//! does not fit waits for the next frame, and a thing is drawn when all of
//! it is there.
//!
//! Under a loading screen and in a verify run (the same frames every time)
//! there is no limit: everything goes up at once.

use super::material::{MapCache, MapKind, SharedMap};
use crate::mesh::AlbedoMap;
use std::sync::Arc;

/// What a frame of play may spend on first uploads before the rest waits,
/// in milliseconds. One more unit may start while less than this is spent,
/// so a frame goes over by at most one map.
pub(crate) const LIMIT_MS: f32 = 3.0;

/// `ENGINE_UPLOAD_BUDGET=1`: keep the budget of play in a verify run too,
/// to test it there. Things then appear some frames later than without,
/// and the last frame is the same once everything is there.
pub(crate) fn kept_in_verify() -> bool {
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEPT.get_or_init(|| crate::env::flag("ENGINE_UPLOAD_BUDGET", false))
}

/// One frame's budget for first uploads. Whoever uploads asks
/// [`Self::admit`] (a map) or [`Self::admit_large`] (a model's buffers)
/// first and charges what it took.
#[derive(Clone, Copy, Debug)]
pub(crate) struct UploadBudget {
    spent_ms: f32,
    limited: bool,
}

impl UploadBudget {
    /// The budget of a frame; `all_at_once` for a frame without a limit.
    pub(crate) fn for_frame(all_at_once: bool) -> Self {
        Self {
            spent_ms: 0.0,
            limited: !all_at_once,
        }
    }

    /// Whether another small upload (a map) may start. The first of a frame
    /// always may, so every frame gets something done.
    pub(crate) fn admit(&self) -> bool {
        !self.limited || self.spent_ms < LIMIT_MS
    }

    /// Whether a large upload (a model's vertex buffers, a few
    /// milliseconds) may start: only in the first half of the budget, so
    /// it never comes on top of a frame's worth of maps.
    pub(crate) fn admit_large(&self) -> bool {
        !self.limited || self.spent_ms < LIMIT_MS * 0.5
    }

    pub(crate) fn charge_ms(&mut self, ms: f32) {
        self.spent_ms += ms;
    }

    pub(crate) fn charge(&mut self, since: crate::platform::time::Instant) {
        self.charge_ms(since.elapsed().as_secs_f32() * 1000.0);
    }
}

/// What a big upload may have on its way to the card at once.
const PORTION_BYTES: usize = 32 << 20;

/// Sends a big upload in portions, each on the card before the next one is
/// written. What is written waits in staging memory, and the driver never
/// gives back the most it ever set aside for that: a game's ground (26
/// texture sets, 416 MB before packing) written at once cost as much RAM for
/// as long as the game ran. The same goes for the commands: each submit that
/// waits holds an encoder, and the driver keeps memory for every one. It
/// waits for the card, so it is for uploads behind a loading screen or at
/// start.
#[derive(Debug, Default)]
pub(crate) struct Portions {
    waiting: usize,
}

impl Portions {
    /// Call before each write of `bytes`.
    pub(crate) fn before(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: usize) {
        if self.full(bytes) {
            queue.submit([]);
            // (A lost device is reported by the frame's own submit.)
            let _ = device.poll(wgpu::PollType::Wait);
        }
    }

    /// Counts `bytes`; whether what waits has to go first.
    fn full(&mut self, bytes: usize) -> bool {
        let full = self.waiting > 0 && self.waiting + bytes > PORTION_BYTES;
        self.waiting = if full { bytes } else { self.waiting + bytes };
        full
    }
}

/// Where the time of putting maps on the card went, for the trace and the
/// hitch log (`maps.write`, `maps.mips`, `maps.pack`; `maps.submits` is the
/// part of the last two spent handing the work to the GPU).
pub(crate) mod cost {
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Clone, Copy)]
    pub(crate) enum Part {
        /// Making the texture and writing its first level.
        Write,
        /// Drawing the smaller levels.
        Mips,
        /// Packing it (BC7).
        Pack,
        /// Of the mips and the packing: the submits.
        Submits,
    }

    pub(crate) const NAMES: [&str; 4] = ["maps.write", "maps.mips", "maps.pack", "maps.submits"];

    static NANOS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    pub(crate) fn add(part: Part, since: crate::platform::time::Instant) {
        let nanos = u64::try_from(since.elapsed().as_nanos()).unwrap_or(u64::MAX);
        NANOS[part as usize].fetch_add(nanos, Ordering::Relaxed);
    }

    /// The milliseconds of each part since the last call.
    pub(crate) fn take() -> [f32; 4] {
        std::array::from_fn(|part| NANOS[part].swap(0, Ordering::Relaxed) as f32 / 1.0e6)
    }
}

/// Where maps live on the card: found there, or put there.
pub(crate) trait MapStore {
    type Handle;
    /// The copy in use, if there is one.
    fn held(&mut self, map: &AlbedoMap, kind: MapKind) -> Option<Self::Handle>;
    /// Put the map there; the handle and the milliseconds it took.
    fn upload(&mut self, map: &AlbedoMap, kind: MapKind) -> (Self::Handle, f32);
}

/// The renderer's map cache as a [`MapStore`].
pub(crate) struct GpuMaps<'a> {
    pub cache: &'a mut MapCache,
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
}

impl MapStore for GpuMaps<'_> {
    type Handle = Arc<SharedMap>;

    fn held(&mut self, map: &AlbedoMap, kind: MapKind) -> Option<Arc<SharedMap>> {
        self.cache.held(map, kind)
    }

    fn upload(&mut self, map: &AlbedoMap, kind: MapKind) -> (Arc<SharedMap>, f32) {
        let t = crate::platform::time::Instant::now();
        let shared = self.cache.get(self.device, self.queue, map, kind);
        (shared, t.elapsed().as_secs_f32() * 1000.0)
    }
}

/// The maps of a model that waits for its first drawing, brought up a few
/// per frame ahead of it. It holds what it brought up, so the maps stay
/// until the model's materials take them over.
pub(crate) struct MapWarmUp<H = Arc<SharedMap>> {
    held: Vec<H>,
}

impl<H> Default for MapWarmUp<H> {
    fn default() -> Self {
        Self { held: Vec::new() }
    }
}

impl<H> MapWarmUp<H> {
    /// Go on with `maps` (the same list in the same order every call)
    /// where the last call stopped: a map in use costs nothing, another
    /// goes up while `budget` admits one. True when every map is there.
    pub(crate) fn advance<'a, S: MapStore<Handle = H>>(
        &mut self,
        maps: impl Iterator<Item = (&'a AlbedoMap, MapKind)>,
        store: &mut S,
        budget: &mut UploadBudget,
    ) -> bool {
        for (map, kind) in maps.skip(self.held.len()) {
            let handle = match store.held(map, kind) {
                Some(handle) => handle,
                None if budget.admit() => {
                    let (handle, ms) = store.upload(map, kind);
                    budget.charge_ms(ms);
                    handle
                }
                None => return false,
            };
            self.held.push(handle);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Guards the RAM a big upload costs for good.
    #[test]
    fn a_big_upload_goes_in_portions() {
        let mut portions = Portions::default();
        let level = 4 << 20;
        let sent = (0..104).filter(|_| portions.full(level)).count();
        assert_eq!(sent, 12, "416 MB, 32 at a time, the last with the frame");
        // One bigger than a portion goes by itself.
        assert!(portions.full(PORTION_BYTES * 2) && portions.full(1));
        assert!(!Portions::default().full(PORTION_BYTES * 2));
    }

    fn gpu() -> (wgpu::Device, wgpu::Queue) {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .expect("a GPU (Mesa's software one will do)");
        pollster::block_on(adapter.request_device(&Default::default())).expect("a device")
    }

    /// One stone with more or less moss on it is several materials over the
    /// same pictures: each picture is on the card once, for as long as one
    /// of the materials is.
    #[test]
    #[ignore = "full"]
    fn materials_over_the_same_maps_share_them() {
        use crate::mesh::{AlbedoMap, MaterialMaps};
        use crate::render::material;
        if !crate::gpu_field::verify::gpu_tests_enabled() {
            return;
        }
        let _one = crate::render::mipgen::TEST_DEVICE
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (device, queue) = gpu();
        let picture = |v: u8| AlbedoMap {
            width: 64,
            height: 64,
            rgba: vec![v; 64 * 64 * 4].into(),
        };
        let layout = material::material_layout(&device);
        let sampler = material::material_sampler(&device);
        let neutral = material::NeutralMaps::new(&device, &queue);
        let mut cache = MapCache::default();
        let mut stone = |moss: f32| {
            let mut maps = MaterialMaps {
                normal: Some(picture(128)),
                orm: Some(picture(90)),
                ..Default::default()
            };
            maps.growth.moss = moss;
            material::GpuMaterial::shared(
                &device,
                &queue,
                &layout,
                &sampler,
                &neutral,
                &mut cache,
                Some(&picture(200)),
                &maps,
            )
        };
        let (bare, mossy) = (stone(0.0), stone(0.8));
        assert_ne!(
            bytemuck::bytes_of(&bare.0.params),
            bytemuck::bytes_of(&mossy.0.params)
        );
        assert_eq!((cache.usage().0, cache.uploads), (3, 3));
        drop(bare);
        assert_eq!(cache.usage().0, 3, "the mossy one still shows them");
        drop(mossy);
        assert_eq!(cache.usage().0, 0);
    }

    /// What a loading screen's uploads made the driver set aside goes again
    /// (the patched wgpu-core's pool of command encoders).
    #[test]
    #[ignore = "full"]
    fn encoders_of_a_burst_of_uploads_are_let_go_of() {
        if !crate::gpu_field::verify::gpu_tests_enabled() {
            return;
        }
        let (device, queue) = gpu();
        // A burst: more encoders at once than any frame needs. (Tests beside
        // this one have a few of their own.)
        let burst: Vec<_> = (0..1500)
            .map(|_| device.create_command_encoder(&Default::default()).finish())
            .collect();
        queue.submit(burst);
        let _ = device.poll(wgpu::PollType::Wait);
        let (then, most) = wgpu_core::live_report::command_encoders();
        assert!(then >= 1500 && most >= 1500, "{then} live, {most} at most");
        for _ in 0..800 {
            for _ in 0..4 {
                let encoder = device.create_command_encoder(&Default::default());
                queue.submit(Some(encoder.finish()));
            }
            let _ = device.poll(wgpu::PollType::Wait);
        }
        let (live, _) = wgpu_core::live_report::command_encoders();
        assert!(live + 1200 < then, "{live} of {then} still live");
    }

    /// A store where a map costs one millisecond to put up.
    #[derive(Default)]
    struct Fake {
        there: crate::fast_map::HashSet<u64>,
        uploads: u32,
    }

    impl MapStore for Fake {
        type Handle = u64;
        fn held(&mut self, map: &AlbedoMap, _: MapKind) -> Option<u64> {
            let key = map.rgba.content_hash();
            self.there.contains(&key).then_some(key)
        }
        fn upload(&mut self, map: &AlbedoMap, _: MapKind) -> (u64, f32) {
            let key = map.rgba.content_hash();
            self.there.insert(key);
            self.uploads += 1;
            (key, 1.0)
        }
    }

    fn map(shade: u8) -> AlbedoMap {
        AlbedoMap {
            width: 1,
            height: 1,
            rgba: vec![shade, 0, 0, 255].into(),
        }
    }

    #[test]
    fn a_models_maps_go_up_a_few_per_frame_and_shared_ones_cost_nothing() {
        // Eighteen maps, as a body in Solvane has; six of them are the
        // same texels as others (the same garment twice).
        let maps: Vec<AlbedoMap> = (0..18u8).map(|n| map(n % 12)).collect();
        let list = || maps.iter().map(|m| (m, MapKind::Color));
        let mut store = Fake::default();
        let mut warm = MapWarmUp::default();
        let mut frames = 0;
        loop {
            let mut budget = UploadBudget::for_frame(false);
            let before = store.uploads;
            let done = warm.advance(list(), &mut store, &mut budget);
            frames += 1;
            let went_up = store.uploads - before;
            // Never more than the budget and the one map that starts
            // inside it; always at least one while any is missing.
            assert!(
                went_up as f32 <= LIMIT_MS.ceil(),
                "{went_up} maps in a frame"
            );
            assert!(done || went_up > 0, "a frame without progress");
            if done {
                break;
            }
            // A model's buffers do not come on top of a frame of maps.
            assert!(!budget.admit_large());
        }
        assert_eq!(store.uploads, 12, "each content once");
        assert_eq!(frames, 4);
        // All there: the next frame has its whole budget for the model.
        let mut budget = UploadBudget::for_frame(false);
        assert!(warm.advance(list(), &mut store, &mut budget));
        assert!(budget.admit_large());
        assert_eq!(store.uploads, 12);
    }

    #[test]
    fn a_frame_without_a_limit_brings_everything_up_at_once() {
        let maps: Vec<AlbedoMap> = (0..18u8).map(map).collect();
        let mut store = Fake::default();
        let mut warm = MapWarmUp::default();
        let mut budget = UploadBudget::for_frame(true);
        assert!(warm.advance(
            maps.iter().map(|m| (m, MapKind::Color)),
            &mut store,
            &mut budget
        ));
        assert_eq!(store.uploads, 18);
        assert!(budget.admit() && budget.admit_large());
    }
}
