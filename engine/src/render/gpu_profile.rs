//! Per-phase GPU timings from timestamp queries.
//!
//! Enabled with `ENGINE_GPU_PROFILE_EVERY=N`. While enabled every frame is
//! timed (the readback waits for the GPU, so frame pacing is not
//! representative), and the average of the last `N` frames is printed:
//!
//! `gpu_profile frames=N voxel=… shadow=… gi=… prepass=… ao=… scene=… water=… fx=… reflect=… motion=… taa=… lens=… post=… ui=… total=…`
//!
//! Where the GPU can stamp inside render passes, a second line splits the
//! scene pass: sky, land (clipmap), grass, voxel, meshes, batches (instanced
//! and LOD), terrain, skinned, custom (solid custom materials), portals
//! (the views through doorways), transparent, effects.
//!
//! `voxel` is what the sync phase encodes ahead of the frame: voxel-terrain meshing and the water
//! simulation's step (`water` is the water's draw). `gi` is the voxel rebuild and probe update, `ao`
//! the depth prepass plus the SSAO passes.
//!
//! `ENGINE_GPU_TRIALS=all` (or numbers, `0,6,15`) says what a piece of the
//! shading costs: each printed group is drawn as another [`TRIALS`] entry,
//! one after the other and round again, and a line names it. Hold the
//! camera still. Trials that leave something out change the picture.

use std::sync::atomic::Ordering::Relaxed;

/// Timestamp slots, written in this order during a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    Start = 0,
    VoxelDone = 1,
    ShadowDone = 2,
    GiDone = 3,
    /// A camera feed's picture (and reflection probes, when one is taken).
    FeedDone = 4,
    /// The depth prepass and the occlusion test (before AO).
    PrepassDone = 5,
    AoDone = 6,
    SceneDone = 7,
    WaterDone = 8,
    /// Spell volumes, effect lines and particles.
    FxDone = 9,
    /// The screen-space reflections' copy of the frame.
    ReflectDone = 10,
    /// Motion vectors of moving things (with TAA).
    MotionDone = 11,
    TaaDone = 12,
    /// Depth of field and motion blur.
    WorldDone = 13,
    PostDone = 14,
    UiDone = 15,
}

/// What `trial(n)` in the scene shaders does, by number. 0 is normal drawing.
const TRIALS: [&str; 23] = [
    "normal",
    "ground flat, no work",
    "surfaces, plain light",
    "ground without noise",
    "ground, strongest paint layer only",
    "ground without paint",
    "ground without occlusion and roughness maps",
    "ground maps without anisotropy",
    "ground without the sward's colour",
    "no sun shadows",
    "no cloud shade in the air",
    "no air",
    "no decals",
    "no lamps",
    "no reflections",
    "no bounce light",
    "ground paint without its normal and occlusion maps",
    "no light shafts",
    "meshes flat, no work",
    "meshes without wear and growth",
    "meshes without the relief march",
    "ground paint from one cell of its lattice",
    "ground paint worked out, not stored",
];

/// The trials to go through (`ENGINE_GPU_TRIALS`), empty for none.
fn trials() -> &'static [u32] {
    static LIST: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        crate::env::text("ENGINE_GPU_TRIALS").map_or_else(Vec::new, |v| {
            read_trials(&v).unwrap_or_else(|why| panic!("ENGINE_GPU_TRIALS={v}: {why}"))
        })
    })
}

fn read_trials(list: &str) -> Result<Vec<u32>, String> {
    if list.trim() == "all" {
        return Ok((0..TRIALS.len() as u32).collect());
    }
    list.split(',')
        .map(|n| match n.trim().parse::<u32>() {
            Ok(n) if (n as usize) < TRIALS.len() => Ok(n),
            _ => Err(format!(
                "give all, or numbers from 0 to {}",
                TRIALS.len() - 1
            )),
        })
        .collect()
}

/// The scene shaders' source with their trials switched on, if asked for.
pub fn with_trials(source: String) -> String {
    if trials().is_empty() {
        return source;
    }
    source.replace(TRIALS_OFF, "const TRIALS: bool = true;")
}

/// The switch as the shaders have it.
const TRIALS_OFF: &str = "const TRIALS: bool = false;";

const QUERY_COUNT: u32 = 16;
const QUERY_BYTES: u64 = QUERY_COUNT as u64 * wgpu::QUERY_SIZE as u64;
const PHASES: [&str; 15] = [
    "voxel", "shadow", "gi", "feed", "prepass", "ao", "scene", "water", "fx", "reflect", "motion",
    "taa", "lens", "post", "ui",
];

/// Stamps round the shadow views: one before the first, one after each.
const VIEW_STAMPS: u32 = 64;
const VIEW_BYTES: u64 = VIEW_STAMPS as u64 * wgpu::QUERY_SIZE as u64;

/// What each shadow view was, for the shadow line of the report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowViewKind {
    /// A sun cascade (0..=2 near, 3 far, 4 the far view's).
    Cascade(usize),
    Lamp,
    /// A lamp's face that still holds what it should: nothing was drawn.
    LampKept,
}

/// Per-frame sun shadow static cache counters reported alongside shadow GPU timings.
#[derive(Clone, Copy, Debug, Default)]
pub struct ShadowCacheFrameStats {
    pub hits: u32,
    pub skips: u32,
    pub fills: u32,
    pub plain: u32,
}

struct ViewQueries {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    /// This frame's views in stamp order (stamp 0 is before the first).
    kinds: std::sync::Mutex<Vec<ShadowViewKind>>,
    /// The views of the frame resolved last.
    resolved: std::sync::Mutex<Vec<ShadowViewKind>>,
    /// This frame's static shadow cache stats, latched at resolve.
    cache_frame: std::sync::Mutex<ShadowCacheFrameStats>,
    cache_resolved: std::sync::Mutex<ShadowCacheFrameStats>,
    /// Per cascade (0..=4) and lamps: summed ms and views drawn.
    cascade_ms: [f64; 5],
    cascade_views: [u32; 5],
    lamp_ms: f64,
    lamp_views: u32,
    lamp_kept: u32,
    cache_hits: u32,
    cache_skips: u32,
    cache_fills: u32,
    cache_plain: u32,
}

/// Stamps inside the main scene pass (needs `TIMESTAMP_QUERY_INSIDE_PASSES`),
/// each closing the part named in [`SCENE_PARTS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneMark {
    Begin = 0,
    Sky = 1,
    Land = 2,
    Grass = 3,
    Voxel = 4,
    Meshes = 5,
    Batches = 6,
    Terrain = 7,
    Skinned = 8,
    Custom = 9,
    SkyLate = 10,
    Portals = 11,
    Transparent = 12,
    End = 13,
}

const SCENE_COUNT: u32 = 14;
const SCENE_BYTES: u64 = SCENE_COUNT as u64 * wgpu::QUERY_SIZE as u64;
pub(super) const SCENE_PARTS: [&str; 13] = [
    "sky",
    "land",
    "grass",
    "voxel",
    "meshes",
    "batches",
    "terrain",
    "skinned",
    "custom",
    "sky_late",
    "portals",
    "transparent",
    "effects",
];

struct SceneQueries {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    sums_ms: [f64; 13],
    /// Bit per [`SceneMark`] stamped this frame.
    written: std::sync::atomic::AtomicU32,
    /// This frame's stamps were all written and resolved.
    resolved: std::sync::atomic::AtomicBool,
    /// Frames in the sums.
    frames: u32,
}

/// Which pass a [`SceneMark`] is set in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Timed {
    /// None that is timed: a doorway's far side, a probe's face.
    No,
    Main,
    /// A camera feed's picture.
    Feed,
}

impl SceneQueries {
    fn new(device: &wgpu::Device, label: &'static str) -> Self {
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: SCENE_BYTES,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some(label),
                ty: wgpu::QueryType::Timestamp,
                count: SCENE_COUNT,
            }),
            resolve: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            read: buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ),
            sums_ms: [0.0; 13],
            written: std::sync::atomic::AtomicU32::new(0),
            resolved: std::sync::atomic::AtomicBool::new(false),
            frames: 0,
        }
    }

    /// Takes this frame's marks; whether it set them all.
    fn all_written(&self) -> bool {
        self.written.swap(0, Relaxed) == (1 << SCENE_COUNT) - 1
    }

    fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.resolve_query_set(&self.set, 0..SCENE_COUNT, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.read, 0, SCENE_BYTES);
        self.resolved.store(true, Relaxed);
    }

    /// Adds the resolved frame, if there is one.
    fn add(&mut self, device: &wgpu::Device, period_ns: f32) {
        if !self.resolved.swap(false, Relaxed) {
            return;
        }
        let stamps = read_stamps(device, &self.read, SCENE_COUNT);
        for (part, sum) in self.sums_ms.iter_mut().enumerate() {
            let ticks = stamps[part + 1].saturating_sub(stamps[part]);
            *sum += ticks as f64 * f64::from(period_ns) / 1_000_000.0;
        }
        self.frames += 1;
    }

    /// The average of each part, and begins anew; nothing without a frame.
    fn print(&mut self, name: &str) {
        if self.frames > 0 {
            let mut line = format!("gpu_profile {name}:");
            for (part, sum) in SCENE_PARTS.iter().zip(self.sums_ms) {
                line.push_str(&format!(" {part}={:.3}ms", sum / f64::from(self.frames)));
            }
            eprintln!("{line}");
        }
        (self.sums_ms, self.frames) = ([0.0; 13], 0);
    }
}

pub struct GpuProfiler {
    query_set: wgpu::QuerySet,
    resolve_buffer: wgpu::Buffer,
    read_buffer: wgpu::Buffer,
    timestamp_period_ns: f32,
    every_frames: u32,
    sums_ms: [f64; 15],
    frames: u32,
    scene: Option<SceneQueries>,
    feed: Option<SceneQueries>,
    views: ViewQueries,
    /// Bit per [`Mark`] stamped this frame.
    written: std::sync::atomic::AtomicU32,
    /// This frame's stamps were all written and resolved: they can be read.
    resolved: std::sync::atomic::AtomicBool,
    /// Which of [`trials`] is being drawn.
    trial: usize,
}

impl GpuProfiler {
    pub fn requested_interval() -> Option<u32> {
        let interval = crate::env::number::<u32>("ENGINE_GPU_PROFILE_EVERY")?;
        if interval == 0 {
            panic!("ENGINE_GPU_PROFILE_EVERY must be greater than zero");
        }
        Some(interval)
    }

    pub fn new(
        device: &wgpu::Device,
        timestamp_period_ns: f32,
        every_frames: u32,
        inside_passes: bool,
    ) -> Self {
        let split = |label| inside_passes.then(|| SceneQueries::new(device, label));
        let (scene, feed) = (split("scene-gpu-profile"), split("feed-gpu-profile"));
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("frame-gpu-profile"),
            ty: wgpu::QueryType::Timestamp,
            count: QUERY_COUNT,
        });
        let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame-gpu-profile-resolve"),
            size: QUERY_BYTES,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame-gpu-profile-read"),
            size: QUERY_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self {
            query_set,
            resolve_buffer,
            read_buffer,
            timestamp_period_ns,
            every_frames,
            sums_ms: [0.0; 15],
            frames: 0,
            scene,
            feed,
            views: ViewQueries {
                set: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("shadow-view-gpu-profile"),
                    ty: wgpu::QueryType::Timestamp,
                    count: VIEW_STAMPS,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("shadow-view-gpu-profile-resolve"),
                    size: VIEW_BYTES,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                read: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("shadow-view-gpu-profile-read"),
                    size: VIEW_BYTES,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                kinds: Default::default(),
                resolved: Default::default(),
                cache_frame: Default::default(),
                cache_resolved: Default::default(),
                cascade_ms: [0.0; 5],
                cascade_views: [0; 5],
                lamp_ms: 0.0,
                lamp_views: 0,
                lamp_kept: 0,
                cache_hits: 0,
                cache_skips: 0,
                cache_fills: 0,
                cache_plain: 0,
            },
            written: std::sync::atomic::AtomicU32::new(0),
            resolved: std::sync::atomic::AtomicBool::new(false),
            trial: 0,
        }
    }

    /// The running trial, as debug shading flags (the bits above
    /// [`crate::world::DEBUG_SHADING_FLAGS`]).
    pub fn trial_flags(&self) -> u32 {
        trials().get(self.trial).map_or(0, |t| t << 17)
    }

    pub fn timestamp(&self, encoder: &mut wgpu::CommandEncoder, mark: Mark) {
        encoder.write_timestamp(&self.query_set, mark as u32);
        self.written.fetch_or(1 << mark as u32, Relaxed);
    }

    /// Record this frame's sun shadow static cache hits, skips, fills, and plain draws.
    pub fn shadow_cache_stats(&self, stats: ShadowCacheFrameStats) {
        *self
            .views
            .cache_frame
            .lock()
            .expect("profiler shadow cache lock") = stats;
    }

    /// This frame's shadow views, in the order their command buffers run.
    /// Past [`VIEW_STAMPS`] - 1 views the frame's views are not timed.
    pub fn shadow_views(&self, kinds: Vec<ShadowViewKind>) {
        let mut k = self.views.kinds.lock().expect("profiler view kinds lock");
        *k = if kinds.len() < VIEW_STAMPS as usize {
            kinds
        } else {
            Vec::new()
        };
    }

    /// Stamp before shadow view 0 (`at` 0) or after view `at - 1`.
    pub fn shadow_view_stamp(&self, encoder: &mut wgpu::CommandEncoder, at: usize) {
        let n = self
            .views
            .kinds
            .lock()
            .expect("profiler view kinds lock")
            .len();
        if n > 0 && at <= n {
            encoder.write_timestamp(&self.views.set, at as u32);
        }
    }

    /// Stamp inside the main scene pass or a feed's (no-op without in-pass
    /// support).
    pub fn scene_mark(&self, pass: &mut wgpu::RenderPass<'_>, of: Timed, mark: SceneMark) {
        let queries = match of {
            Timed::No => &None,
            Timed::Main => &self.scene,
            Timed::Feed => &self.feed,
        };
        if let Some(queries) = queries {
            pass.write_timestamp(&queries.set, mark as u32);
            queries.written.fetch_or(1 << mark as u32, Relaxed);
        }
    }

    /// Resolve this frame's stamps for reading, if the frame wrote them
    /// all. A frame that skipped a part (under a loading screen nothing is
    /// post-processed or shown) is not timed: resolving a stamp that was
    /// never written makes some drivers wait for it for good (the game
    /// hung at start on Windows, and the device was lost).
    pub fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        let all = self.written.swap(0, Relaxed) == (1 << QUERY_COUNT) - 1;
        let scene_all = self.scene.as_ref().is_none_or(SceneQueries::all_written);
        // Not every frame draws a feed.
        let feed = self.feed.as_ref().filter(|f| f.all_written());
        self.resolved.store(all && scene_all, Relaxed);
        if !(all && scene_all) {
            return;
        }
        encoder.resolve_query_set(&self.query_set, 0..QUERY_COUNT, &self.resolve_buffer, 0);
        encoder.copy_buffer_to_buffer(&self.resolve_buffer, 0, &self.read_buffer, 0, QUERY_BYTES);
        for queries in self.scene.iter().chain(feed) {
            queries.resolve(encoder);
        }
        let kinds =
            std::mem::take(&mut *self.views.kinds.lock().expect("profiler view kinds lock"));
        if !kinds.is_empty() {
            let stamps = kinds.len() as u32 + 1;
            encoder.resolve_query_set(&self.views.set, 0..stamps, &self.views.resolve, 0);
            encoder.copy_buffer_to_buffer(
                &self.views.resolve,
                0,
                &self.views.read,
                0,
                u64::from(stamps) * wgpu::QUERY_SIZE as u64,
            );
        }
        *self
            .views
            .resolved
            .lock()
            .expect("profiler resolved views lock") = kinds;
        let cache = std::mem::take(
            &mut *self
                .views
                .cache_frame
                .lock()
                .expect("profiler shadow cache lock"),
        );
        *self
            .views
            .cache_resolved
            .lock()
            .expect("profiler resolved shadow cache lock") = cache;
    }

    /// Read this frame's timestamps and print the running average every
    /// `every_frames` frames. Waits for the GPU.
    pub fn read_and_report(&mut self, device: &wgpu::Device) {
        if !self.resolved.swap(false, Relaxed) {
            return;
        }
        let slice = self.read_buffer.slice(..);
        let (send, receive) = std::sync::mpsc::channel();
        // seam-ok: gives up after 20 s (`wait_mapped`)
        slice.map_async(wgpu::MapMode::Read, move |result| {
            send.send(result).expect("GPU profile map receiver exists");
        });
        wait_mapped(device, &receive);

        let mapped = slice.get_mapped_range();
        let timestamps: &[u64] = bytemuck::cast_slice(&mapped);
        if timestamps.len() != QUERY_COUNT as usize {
            panic!(
                "GPU profile returned {} timestamps, expected {QUERY_COUNT}",
                timestamps.len()
            );
        }
        for (phase, sum) in self.sums_ms.iter_mut().enumerate() {
            // Some drivers report equal or (rarely) reordered stamps for empty
            // phases; count those as zero instead of failing the frame.
            let ticks = timestamps[phase + 1].saturating_sub(timestamps[phase]);
            *sum += ticks as f64 * f64::from(self.timestamp_period_ns) / 1_000_000.0;
        }
        drop(mapped);
        self.read_buffer.unmap();
        for queries in self.scene.iter_mut().chain(&mut self.feed) {
            queries.add(device, self.timestamp_period_ns);
        }

        let kinds = std::mem::take(
            &mut *self
                .views
                .resolved
                .lock()
                .expect("profiler resolved views lock"),
        );
        let cache = std::mem::take(
            &mut *self
                .views
                .cache_resolved
                .lock()
                .expect("profiler resolved shadow cache lock"),
        );
        self.views.cache_hits += cache.hits;
        self.views.cache_skips += cache.skips;
        self.views.cache_fills += cache.fills;
        self.views.cache_plain += cache.plain;
        if !kinds.is_empty() {
            let stamps = read_stamps(device, &self.views.read, VIEW_STAMPS);
            let period = f64::from(self.timestamp_period_ns) / 1_000_000.0;
            for (i, kind) in kinds.iter().enumerate() {
                let ms = stamps[i + 1].saturating_sub(stamps[i]) as f64 * period;
                match *kind {
                    ShadowViewKind::Cascade(c) => {
                        let c = c.min(4);
                        self.views.cascade_ms[c] += ms;
                        self.views.cascade_views[c] += 1;
                    }
                    // (A kept face is in the frame, but nothing is drawn.)
                    ShadowViewKind::LampKept => self.views.lamp_kept += 1,
                    ShadowViewKind::Lamp => {
                        self.views.lamp_ms += ms;
                        self.views.lamp_views += 1;
                    }
                }
            }
        }

        self.frames += 1;
        if self.frames >= self.every_frames {
            let n = f64::from(self.frames);
            if let Some(&t) = trials().get(self.trial) {
                eprintln!("gpu_profile trial {t}: {}", TRIALS[t as usize]);
                self.trial = (self.trial + 1) % trials().len();
            }
            let mut line = format!("gpu_profile frames={}", self.frames);
            let mut total = 0.0;
            for (name, sum) in PHASES.iter().zip(self.sums_ms) {
                line.push_str(&format!(" {name}={:.3}ms", sum / n));
                total += sum / n;
            }
            line.push_str(&format!(" total={total:.3}ms"));
            eprintln!("{line}");
            if let Some(scene) = self.scene.as_mut() {
                scene.print("scene");
            }
            if let Some(feed) = self.feed.as_mut() {
                feed.print("feed");
            }
            // Per frame: what the sun's cascades and the lamp faces cost,
            // and per drawn view of each cascade (they take turns).
            let v = &mut self.views;
            let sun: f64 = v.cascade_ms.iter().sum();
            let mut line = format!(
                "gpu_profile shadow: sun={:.3}ms lamps={:.3}ms lamp_faces={:.1}/frame (kept {:.1})",
                sun / n,
                v.lamp_ms / n,
                f64::from(v.lamp_views) / n,
                f64::from(v.lamp_kept) / n
            );
            for (c, name) in ["c0", "c1", "c2", "far", "view"].iter().enumerate() {
                if v.cascade_views[c] > 0 {
                    line.push_str(&format!(
                        " {name}={:.3}ms/draw({:.2}/frame)",
                        v.cascade_ms[c] / f64::from(v.cascade_views[c]),
                        f64::from(v.cascade_views[c]) / n
                    ));
                }
            }
            if v.lamp_views > 0 {
                line.push_str(&format!(
                    " lamp={:.3}ms/face",
                    v.lamp_ms / f64::from(v.lamp_views)
                ));
            }
            let cache_total = v.cache_hits + v.cache_fills + v.cache_plain;
            if cache_total > 0 {
                let hit_pct = 100.0 * f64::from(v.cache_hits) / f64::from(cache_total);
                line.push_str(&format!(
                    " cache={hit_pct:.0}%(hits={},skips={},fills={},plain={})",
                    v.cache_hits, v.cache_skips, v.cache_fills, v.cache_plain
                ));
            }
            eprintln!("{line}");
            v.cascade_ms = [0.0; 5];
            v.cascade_views = [0; 5];
            v.lamp_ms = 0.0;
            v.lamp_views = 0;
            v.lamp_kept = 0;
            v.cache_hits = 0;
            v.cache_skips = 0;
            v.cache_fills = 0;
            v.cache_plain = 0;
            self.sums_ms = [0.0; 15];
            self.frames = 0;
        }
    }
}

/// Wait until the map asked for just now is done. One wait is not always
/// enough: another thread that polls the device (a loading screen drawing
/// the window) can be in the middle of its poll when the map is asked for,
/// and then this thread's wait returns before the map's callback has run.
/// Waiting on the channel alone after that hung a game at start, for good,
/// since nothing polled again. So: poll until the callback has run.
fn wait_mapped(
    device: &wgpu::Device,
    receive: &std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
) {
    let since = crate::platform::time::Instant::now();
    loop {
        device
            .poll(wgpu::PollType::Wait)
            .expect("GPU profile device poll failed");
        match receive.try_recv() {
            Ok(mapped) => return mapped.expect("GPU profile buffer map failed"),
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                panic!("GPU profile map callback disappeared")
            }
        }
        if since.elapsed().as_secs() >= 20 {
            panic!("GPU profile: the timestamps were not readable after 20 s");
        }
        crate::platform::thread::sleep(crate::platform::time::Duration::from_micros(200));
    }
}

fn read_stamps(device: &wgpu::Device, buffer: &wgpu::Buffer, count: u32) -> Vec<u64> {
    let slice = buffer.slice(..);
    let (send, receive) = std::sync::mpsc::channel();
    // seam-ok: gives up after 20 s (`wait_mapped`)
    slice.map_async(wgpu::MapMode::Read, move |result| {
        send.send(result).expect("GPU profile map receiver exists");
    });
    wait_mapped(device, &receive);
    let stamps: Vec<u64> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
    buffer.unmap();
    assert_eq!(stamps.len(), count as usize, "GPU profile stamp count");
    stamps
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trials_are_numbered_as_the_shaders_test_them() {
        assert_eq!(read_trials("all").unwrap().len(), TRIALS.len());
        assert_eq!(read_trials("0, 6").unwrap(), [0, 6]);
        assert!(read_trials("0,99").is_err());
        let source = super::super::pipeline::SCENE_UNIFORMS_WGSL;
        assert!(source.contains(TRIALS_OFF), "the shaders lost their switch");
    }
}
