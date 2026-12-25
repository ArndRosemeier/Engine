//! A loading screen that keeps moving while the game loads.
//!
//! The game's closure runs on the main thread, and so does everything it
//! loads: a screen it paints there stands still whenever a step takes
//! longer than a frame. A loading screen shown with
//! [`World::show_loading`](crate::world::World::show_loading) is painted
//! and presented by a thread of its own instead, at the display's rate,
//! however long the main thread is busy. Meanwhile the main thread keeps
//! running the game's closure and draws the world without showing it, so
//! its pipelines are built and its data is on the GPU when it appears.
//! [`World::hide_loading`](crate::world::World::hide_loading) hands the
//! window back and fades the screen out over the world (painted on the
//! main thread for those last frames, where the world is ready and cheap).
//!
//! The screen is egui: one function paints it, on either thread. It gets a
//! [`UiFrame`] (so `ui.skin(..)` and every painter work) and a
//! [`LoadingFrame`] with the time, the progress and the fade.

use crate::color::Color;
use crate::fast_map::HashMap;
use crate::platform::time::{Duration, Instant};
use crate::ui::UiFrame;
use crate::ui_skin::UiSkin;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

/// Frames the screen's thread shows before [`LoadingStats::longest_gap_s`]
/// counts (egui builds its pipelines and fonts in them).
const WARM_FRAMES: u32 = 3;

/// What a loading screen paints from.
#[derive(Debug)]
pub struct LoadingFrame<'a> {
    /// Seconds, on the game's clock (`frame.time`): the screen moves on
    /// smoothly when the main thread takes over for the fade.
    pub time: f32,
    /// 0..1, as the game last set it ([`crate::world::World::set_loading_progress`]).
    pub progress: f32,
    /// 1 while loading, down to 0 as the screen fades out over the world.
    pub alpha: f32,
    /// The screen's skin ([`LoadingScreen::skin`]); on the screen's own
    /// thread a copy with its own memory, since textures belong to one egui.
    pub skin: &'a UiSkin,
}

type Paint = dyn Fn(&UiFrame, &LoadingFrame<'_>) + Send + Sync;

/// A loading screen: a paint function, the skin it draws with and the
/// colour under it. Show it with [`crate::world::World::show_loading`].
#[derive(Clone)]
pub struct LoadingScreen {
    paint: Arc<Paint>,
    skin: UiSkin,
    clear: Color,
    /// Images the paint function draws ([`LoadingScreen::images`]), with
    /// whether they tile.
    pub(crate) images: Vec<(String, bool)>,
}

impl std::fmt::Debug for LoadingScreen {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadingScreen")
            .field("skin", &self.skin)
            .field("clear", &self.clear)
            .field("images", &self.images.len())
            .finish_non_exhaustive()
    }
}

impl LoadingScreen {
    /// A screen painted by `paint`. It runs on the loading screen's own
    /// thread (and on the main thread while it fades), so it may only use
    /// what it owns: capture copies, not the game's state.
    pub fn new(paint: impl Fn(&UiFrame, &LoadingFrame<'_>) + Send + Sync + 'static) -> Self {
        Self {
            paint: Arc::new(paint),
            skin: UiSkin::moon_glass(),
            clear: Color::BLACK,
            images: Vec::new(),
        }
    }

    /// Skin images the paint function draws (`SkinUi::image_texture`,
    /// paths relative to the skin's folder; `tiled` for ones asked with
    /// `repeat`). The main thread reads them too while the screen is up,
    /// so they are there for the fade, which it paints: without this they
    /// would be read only when the fade starts and show a moment late.
    pub fn images<S: AsRef<str>>(mut self, paths: &[S], tiled: bool) -> Self {
        self.images
            .extend(paths.iter().map(|p| (p.as_ref().to_string(), tiled)));
        self
    }

    /// Ask for [`Self::images`] in `ui` (the main thread, every frame while
    /// the screen is up): read in the background, kept in the skin.
    pub(crate) fn warm(&self, ui: &UiFrame, time: f32) {
        if self.images.is_empty() {
            return;
        }
        let s = ui.skin(&self.skin, time);
        for (p, tiled) in &self.images {
            let _ = s.image_texture(p, 256.0, *tiled);
        }
    }

    /// Let go of images the skin keeps decoded ([`UiSkin::share_images`]).
    pub(crate) fn forget_decoded(&self) {
        self.skin.forget_decoded();
    }

    /// The skin the screen's lettering and widgets use (fonts included).
    pub fn skin(mut self, skin: &UiSkin) -> Self {
        self.skin = skin.clone();
        self
    }

    /// The colour the window is cleared to under the screen (sRGB, as
    /// `rgb(..)` makes it). Black by default.
    pub fn clear(mut self, color: Color) -> Self {
        self.clear = color;
        self
    }

    /// Paint one frame into `ui` (the main thread's fade).
    pub(crate) fn paint_main(&self, ui: &UiFrame, time: f32, progress: f32, alpha: f32) {
        (self.paint)(
            ui,
            &LoadingFrame {
                time,
                progress,
                alpha,
                skin: &self.skin,
            },
        );
    }
}

/// How the loading screen's thread has kept up: frames it showed and the
/// longest wait between two of them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LoadingStats {
    /// Frames the loading screen's thread presented since it was shown.
    pub frames: u32,
    /// The longest time between two of them, in seconds, after its first
    /// three (where egui builds its pipelines and fonts).
    pub longest_gap_s: f32,
}

/// What the game asked for this frame.
#[derive(Debug)]
pub(crate) enum LoadingRequest {
    Show(Box<LoadingScreen>),
    Hide { fade_s: f32 },
}

/// The world's side: requests, progress, and what the thread reports.
#[derive(Debug, Default)]
pub(crate) struct LoadingControl {
    pub request: Option<LoadingRequest>,
    pub shown: bool,
    pub progress: f32,
    pub stats: LoadingStats,
    // Mutate only via World::set_loading_upload_budget and finish_loading_uploads.
    pub(super) upload_budget: Option<crate::platform::time::Duration>,
    pub(super) uploads_pending: bool,
}

/// Shared between the main thread and the screen's thread.
struct Shared {
    stop: AtomicBool,
    progress: AtomicU32,
    pixels_per_point: AtomicU32,
    /// Shortest time between frames (the display's), in microseconds.
    frame_us: AtomicU32,
    frames: AtomicU32,
    longest_gap_us: AtomicU32,
}

/// The thread that paints and presents a loading screen.
pub(crate) struct LoadingThread {
    shared: Arc<Shared>,
    handle: Option<crate::platform::thread::JoinHandle<()>>,
    pub screen: LoadingScreen,
}

/// What the thread needs from the renderer.
pub(crate) struct LoadingGpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub surface: crate::render::SharedSurface,
    pub format: wgpu::TextureFormat,
}

impl LoadingThread {
    /// Starts painting `screen`; `time` is the game clock now.
    pub fn start(
        gpu: LoadingGpu,
        screen: LoadingScreen,
        time: f32,
        pixels_per_point: f32,
    ) -> std::io::Result<Self> {
        let shared = Arc::new(Shared {
            stop: AtomicBool::new(false),
            progress: AtomicU32::new(0f32.to_bits()),
            pixels_per_point: AtomicU32::new(pixels_per_point.to_bits()),
            frame_us: AtomicU32::new(1_000_000 / 60),
            frames: AtomicU32::new(0),
            longest_gap_us: AtomicU32::new(0),
        });
        let paint = Arc::clone(&screen.paint);
        // Its own memory: textures belong to the egui that made them.
        let skin = screen.skin.detached();
        let clear = screen.clear;
        let s = Arc::clone(&shared);
        if crate::platform::WEB {
            // The picture belongs to the thread that draws the frames.
            return Err(std::io::ErrorKind::Unsupported.into());
        }
        // seam-ok: draws while the main thread is busy, at the frame's priority
        let handle = crate::platform::thread::Builder::new()
            .name("engine loading screen".into())
            .spawn(move || run(gpu, s, paint, skin, clear, time))?;
        Ok(Self {
            shared,
            handle: Some(handle),
            screen,
        })
    }

    /// Passes the main thread's news on: progress, display scale, rate.
    pub fn update(&self, progress: f32, pixels_per_point: f32, refresh_hz: Option<f32>) {
        let s = &self.shared;
        s.progress.store(progress.to_bits(), Ordering::Relaxed);
        s.pixels_per_point
            .store(pixels_per_point.to_bits(), Ordering::Relaxed);
        let hz = refresh_hz
            .filter(|h| h.is_finite() && *h >= 24.0)
            .unwrap_or(60.0);
        s.frame_us
            .store((1_000_000.0 / hz) as u32, Ordering::Relaxed);
    }

    pub fn stats(&self) -> LoadingStats {
        LoadingStats {
            frames: self.shared.frames.load(Ordering::Relaxed),
            longest_gap_s: self.shared.longest_gap_us.load(Ordering::Relaxed) as f32 * 1e-6,
        }
    }

    /// Stops the thread after its current frame.
    pub fn stop(mut self) -> LoadingScreen {
        self.halt();
        self.screen.clone()
    }

    fn halt(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            if h.join().is_err() {
                eprintln!("[engine] the loading screen's thread panicked");
            }
        }
    }
}

impl Drop for LoadingThread {
    fn drop(&mut self) {
        self.halt();
    }
}

/// The thread: paint, present, repeat until told to stop.
fn run(
    gpu: LoadingGpu,
    shared: Arc<Shared>,
    paint: Arc<Paint>,
    skin: UiSkin,
    clear: Color,
    time0: f32,
) {
    let LoadingGpu {
        device,
        queue,
        surface,
        format,
    } = gpu;
    let ctx = egui::Context::default();
    // The skin's fonts from the first frame on (setting them later builds
    // the font atlas twice).
    skin.install_fonts(&ctx);
    let textures = Rc::new(RefCell::new(HashMap::default()));
    let mut renderer = crate::ui_shader::renderer(&device, format);
    let mut free_next: Vec<egui::TextureId> = Vec::new();
    let started = Instant::now();
    let mut last_shown: Option<Instant> = None;
    let max_side = device.limits().max_texture_dimension_2d as usize;
    // The surface's format decides whether egui's colours are encoded on
    // write; the clear colour is linear either way.
    let clear = wgpu::Color {
        r: clear.r as f64,
        g: clear.g as f64,
        b: clear.b as f64,
        a: 1.0,
    };
    while !shared.stop.load(Ordering::Relaxed) {
        let frame_start = Instant::now();
        let ppp = f32::from_bits(shared.pixels_per_point.load(Ordering::Relaxed)).max(0.25);
        let progress = f32::from_bits(shared.progress.load(Ordering::Relaxed));
        let time = time0 + started.elapsed().as_secs_f32();
        let guard = crate::render::lock_surface(&surface);
        let image = match guard.get_current_texture() {
            Ok(image) => image,
            Err(wgpu::SurfaceError::OutOfMemory) => {
                eprintln!("[engine] loading screen: out of GPU memory; it stops drawing");
                return;
            }
            // Resized or lost: the main thread configures the surface anew
            // when it handles the window's event. Try again shortly.
            Err(_) => {
                drop(guard);
                crate::platform::thread::sleep(Duration::from_millis(4));
                continue;
            }
        };
        let size = image.texture.size();
        let (w, h) = (size.width.max(1), size.height.max(1));
        let mut raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(w as f32 / ppp, h as f32 / ppp),
            )),
            time: Some(time as f64),
            max_texture_side: Some(max_side),
            ..Default::default()
        };
        raw.viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(ppp);
        let ui = UiFrame::new(ctx.clone(), Rc::clone(&textures));
        let output = ctx.run(raw, |_| {
            paint(
                &ui,
                &LoadingFrame {
                    time,
                    progress,
                    alpha: 1.0,
                    skin: &skin,
                },
            );
        });
        let tris = ctx.tessellate(output.shapes, output.pixels_per_point);
        for id in free_next.drain(..) {
            renderer.free_texture(&id);
        }
        for (id, delta) in &output.textures_delta.set {
            renderer.update_texture(&device, &queue, *id, delta);
        }
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [w, h],
            pixels_per_point: output.pixels_per_point,
        };
        let view = image
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("loading-screen"),
        });
        let _callbacks = renderer.update_buffers(&device, &queue, &mut encoder, &tris, &screen);
        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("loading-screen-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            renderer.render(&mut pass.forget_lifetime(), &tris, &screen);
        }
        queue.submit(std::iter::once(encoder.finish()));
        image.present();
        drop(guard);
        free_next.extend(output.textures_delta.free.iter().copied());
        let now = Instant::now();
        // The first frames build egui's pipelines and font atlas (slow on
        // some drivers) before anything moves: gaps count from then on.
        let warm = shared.frames.load(Ordering::Relaxed) >= WARM_FRAMES;
        if let (true, Some(last)) = (warm, last_shown.replace(now)) {
            let gap = (now - last).as_micros().min(u32::MAX as u128) as u32;
            shared.longest_gap_us.fetch_max(gap, Ordering::Relaxed);
        }
        shared.frames.fetch_add(1, Ordering::Relaxed);
        // Without vsync the image comes at once: keep to the display's rate.
        let frame = Duration::from_micros(shared.frame_us.load(Ordering::Relaxed) as u64);
        if let Some(rest) = frame.checked_sub(frame_start.elapsed()) {
            crate::platform::thread::sleep(rest);
        }
    }
}
