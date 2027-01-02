use crate::draw_thread::{DrawSeat, Drawer, Drawn};
use crate::error::{EngineError, EngineResult};
use crate::input::Input;
use crate::limits::EngineLimits;
use crate::platform::time::Instant;
use crate::render::GpuFrameStats;
use crate::render::Renderer;
use crate::scene::FrameLists;
use crate::ui_backend::UiBackend;
use crate::world::{Frame, HitchSpan, World};
use std::path::PathBuf;
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, WindowEvent};
use winit::event_loop::ActiveEventLoop;
#[cfg(not(target_arch = "wasm32"))]
use winit::event_loop::{ControlFlow, EventLoop};
use winit::window::{CursorGrabMode, Window, WindowId};

mod display_watch;
mod hitch_file;
#[cfg(target_arch = "wasm32")]
mod page;
mod slow_frames;

type UpdateFn = Box<dyn FnMut(&mut World, &Frame) -> EngineResult<()>>;

/// Run `$e`, adding its time to the CPU trace (when on) under `$name`.
macro_rules! timed {
    ($app:ident, $name:expr, $e:expr) => {{
        let t = Instant::now();
        $e;
        let ms = elapsed_ms(t);
        if let Some(trace) = $app.cpu_trace.as_mut() {
            trace.add($name, ms);
        }
        if $app.world.hitch_log().is_some() {
            $app.tick_spans.push(($name, ms));
        }
    }};
}

/// The main thread's CPU time so far, read only while the hitch log is on.
macro_rules! cpu_now {
    ($app:ident) => {
        $app.world
            .hitch_log()
            .and_then(|_| crate::cpu_trace::thread_cpu_ms())
    };
}

struct App {
    #[cfg(target_arch = "wasm32")]
    coming: page::Coming,
    title: String,
    /// The last frames' timings, for a crash report (see `crash_report`).
    frame_ring: crate::crash_report::FrameRing,
    /// The game's startup settings (see `crate::settings`).
    settings: crate::settings::Settings,
    window: Option<Arc<Window>>,
    /// The renderer and the UI's painter, here or drawing a frame on the
    /// drawing thread (see `crate::draw_thread`).
    seat: Option<DrawSeat>,
    /// Frames are drawn beside the game where nothing needs them in step
    /// (`Settings::render_thread`, `ENGINE_RENDER_THREAD`).
    draw_beside: bool,
    /// The frame the drawing thread has: it ends at the next meeting point.
    sent: Option<FrameRecord>,
    /// The window's picture size and the time between the last two frames
    /// reaching the display, as the renderer last said: it may be away
    /// when a frame starts.
    surface_size: winit::dpi::PhysicalSize<u32>,
    acquire_interval: Option<f32>,
    ui_backend: Option<UiBackend>,
    world: World,
    /// What a frame draws from lists, refilled every frame (see `scene`).
    frame_lists: FrameLists,
    update: UpdateFn,
    input: Input,
    start: Instant,
    last: Instant,
    /// When the last frame's work ended, to see time lost between frames
    /// (window events, the OS) in the hitch log.
    frame_done_at: Option<Instant>,
    /// How long the last frame ran after its render (its reports, the
    /// hitch log, the census) before it ended (ms).
    tail_ms: f32,
    /// Time spent resizing the swapchain since the last frame (ms).
    resize_ms: f32,
    frame_index: u32,
    /// Frames the main thread showed (not under a loading screen): what a
    /// verify run or a screenshot run counts.
    shown_frames: u32,
    first_update_done: bool,
    screenshot_path: Option<PathBuf>,
    screenshot_frame: u32,
    screenshot_wait: bool,
    fps: f32,
    fps_accum_s: f32,
    fps_frames: u32,
    pointer_locked: bool,
    /// The window is borderless fullscreen right now.
    fullscreen: bool,
    /// Ctrl, Alt, Shift and the logo key as last reported by the window.
    modifiers: winit::keyboard::ModifiersState,
    /// `ENGINE_HITCH_MS`, which wins over the world's own setting.
    hitch_ms: Option<f32>,
    slow_frames: slow_frames::SlowFrames,
    /// The machine's CPU times when last read, when that was, and the
    /// share busy between the last two readings (hitch log).
    machine_cpu: Option<(f64, f64)>,
    machine_at: Instant,
    machine_busy: Option<f32>,
    /// This frame's `tick.*` timings, kept for the hitch log.
    tick_spans: Vec<(&'static str, f32)>,
    cpu_trace: Option<crate::cpu_trace::CpuTrace>,
    clock: crate::frame_clock::FrameClock,
    frame_stats: Option<crate::frame_clock::FrameStats>,
    pacer: crate::frame_clock::FramePacer,
    refresh_hz: Option<f32>,
    /// Asks the display's refresh rate off the main thread.
    display: display_watch::DisplayWatch,
    /// ENGINE_PRESENT_MODE or a screenshot run: never pace.
    no_pacing: bool,
    fatal_error: Option<String>,
    /// The game's own error, returned from `run` when the window closes.
    game_error: Option<EngineError>,
    /// Why the engine itself had to stop (no GPU, window, GPU memory).
    exit_error: Option<EngineError>,
    /// Background screenshots being written.
    screenshot_writers: ScreenshotWriters,
    /// `ENGINE_VERIFY` run settings, and how it ended.
    verify: Option<crate::verify::Verify>,
    verify_result: Option<EngineResult<()>>,
    /// Game time on a fixed step: the steps so far.
    fixed_time: f32,
    /// The loading screen's thread, while one shows the window.
    loading: Option<crate::loading_screen::LoadingThread>,
    /// A hidden loading screen fading out over the world: the screen, the
    /// game time the fade began and how long it takes.
    loading_fade: Option<(crate::loading_screen::LoadingScreen, f32, f32)>,
    /// When the world was last drawn (unseen) under a loading screen.
    loading_drawn_at: Option<Instant>,
    /// Since when a loading screen has shown the window (real time).
    loading_up_since: Option<Instant>,
    /// How long a verify run waits for a loading screen to go away, in
    /// real seconds (`ENGINE_VERIFY_LOADING_S`, default 600).
    verify_loading_s: f32,
    /// The sound device; `None` when there is none (the game runs silent).
    _audio_out: Option<crate::audio::scene::AudioOutput>,
}

impl App {
    fn new(
        title: String,
        settings: crate::settings::Settings,
        update: UpdateFn,
    ) -> EngineResult<Self> {
        settings.validate()?;
        let now = Instant::now();
        let mut screenshot_path = crate::env::path("ENGINE_SCREENSHOT");
        let mut screenshot_frame =
            crate::env::optional_number("ENGINE_SCREENSHOT_FRAME")?.unwrap_or(3);
        let mut screenshot_wait =
            crate::env::optional_flag("ENGINE_SCREENSHOT_WAIT")?.unwrap_or(false);
        let verify = crate::verify::Verify::from_env(&title)?;
        let mut clock = crate::frame_clock::FrameClock::from_env();
        if clock.fixed.is_none() {
            clock.fixed = settings.fixed_dt;
        }
        if let Some(v) = verify.as_ref() {
            // A verify run is a screenshot run of a set length, on a fixed
            // step so two runs show the same frame.
            screenshot_path = Some(v.screenshot_path());
            screenshot_frame = v.frames;
            screenshot_wait = false;
            clock.fixed.get_or_insert(1.0 / 60.0);
            v.install_panic_hook();
        }
        // Validate the size now, so a bad ENGINE_WIDTH is an error, not a panic.
        Self::window_inner_size(&settings)?;
        // Runs that must repeat (a fixed step, verify, a screenshot) draw
        // every frame in step, whatever the game's settings say. The
        // switch can still force the thread on in such a run, to test the
        // thread itself: its pictures then no longer repeat exactly.
        let draw_beside = match crate::env::optional_flag("ENGINE_RENDER_THREAD")? {
            _ if crate::platform::WEB => false,
            Some(on) => on,
            None => settings.render_thread && clock.fixed.is_none() && screenshot_path.is_none(),
        };
        if draw_beside {
            crate::parallel::share_out_frame_pool();
        }
        Ok(Self {
            #[cfg(target_arch = "wasm32")]
            coming: Default::default(),
            title,
            window: None,
            seat: None,
            draw_beside,
            sent: None,
            surface_size: winit::dpi::PhysicalSize::new(0, 0),
            acquire_interval: None,
            ui_backend: None,
            frame_lists: FrameLists::default(),
            world: {
                let mut world = World::new().with_limits(settings.limits.clone());
                world.set_verifying(verify.is_some());
                world.apply_startup_settings(&settings)?;
                world.watch_z_fighting_from_env();
                world.watch_floating_from_env();
                world.watch_walk_through_from_env();
                world.watch_jitter_from_env();
                // A debug override: log hitches without a change to the game.
                if let Some(path) = crate::env::path("ENGINE_HITCH_LOG") {
                    world.set_hitch_log(Some(path));
                }
                world
            },
            settings,
            update,
            input: Input::new(),
            start: now,
            last: now,
            frame_done_at: None,
            tail_ms: 0.0,
            resize_ms: 0.0,
            frame_index: 0,
            shown_frames: 0,
            first_update_done: false,
            screenshot_path,
            screenshot_frame,
            screenshot_wait,
            fps: 0.0,
            fps_accum_s: 0.0,
            fps_frames: 0,
            pointer_locked: false,
            fullscreen: false,
            modifiers: winit::keyboard::ModifiersState::empty(),
            hitch_ms: hitch_threshold_ms()?,
            slow_frames: slow_frames::SlowFrames::default(),
            machine_cpu: None,
            machine_at: now,
            machine_busy: None,
            tick_spans: Vec::new(),
            cpu_trace: crate::cpu_trace::CpuTrace::from_env(),
            clock,
            frame_stats: crate::frame_clock::FrameStats::from_env(),
            pacer: crate::frame_clock::FramePacer::new(),
            refresh_hz: None,
            display: display_watch::DisplayWatch::start(),
            no_pacing: crate::env::is_set("ENGINE_PRESENT_MODE")
                || crate::env::is_set("ENGINE_SCREENSHOT")
                || verify.is_some()
                || !crate::env::flag("ENGINE_PACE", true),
            fatal_error: None,
            game_error: None,
            exit_error: None,
            screenshot_writers: ScreenshotWriters::default(),
            frame_ring: Default::default(),
            verify,
            verify_result: None,
            fixed_time: 0.0,
            loading: None,
            loading_fade: None,
            loading_drawn_at: None,
            loading_up_since: None,
            verify_loading_s: {
                let s: f32 =
                    crate::env::optional_number("ENGINE_VERIFY_LOADING_S")?.unwrap_or(600.0);
                if !(s.is_finite() && s > 0.0) {
                    return Err(EngineError::InvalidValue(format!(
                        "ENGINE_VERIFY_LOADING_S={s}: give seconds above 0"
                    )));
                }
                s
            },
            _audio_out: None,
        })
    }

    /// Match the window's pointer grab to what the game asked for.
    ///
    /// Windows only supports [`CursorGrabMode::Confined`], the other desktops
    /// prefer `Locked`; either is enough because look deltas come from raw
    /// device motion rather than the cursor position.
    fn apply_pointer_lock(&mut self, window: &Window, wanted: bool) {
        if wanted == self.pointer_locked {
            return;
        }
        if wanted {
            let grabbed = window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined));
            if let Err(e) = grabbed {
                eprintln!("[engine] could not lock the pointer to the window ({e})");
            }
        } else {
            if let Err(e) = window.set_cursor_grab(CursorGrabMode::None) {
                eprintln!("[engine] could not release the pointer ({e})");
            }
        }
        window.set_cursor_visible(!wanted);
        self.pointer_locked = wanted;
    }

    /// Match the window to `world.set_fullscreen`: borderless on the
    /// current monitor, so the game keeps its resolution handling.
    /// Verify and screenshot runs keep their fixed window size: they only
    /// remember the wish (`world.fullscreen()` still says it).
    fn apply_fullscreen(&mut self, window: &Window, wanted: bool) {
        let wanted = wanted && self.screenshot_path.is_none();
        if wanted == self.fullscreen {
            return;
        }
        window.set_fullscreen(wanted.then_some(winit::window::Fullscreen::Borderless(None)));
        self.fullscreen = wanted;
    }

    fn window_inner_size(
        settings: &crate::settings::Settings,
    ) -> EngineResult<winit::dpi::LogicalSize<u32>> {
        let w: u32 = crate::env::optional_number("ENGINE_WIDTH")?.unwrap_or(settings.width);
        let h: u32 = crate::env::optional_number("ENGINE_HEIGHT")?.unwrap_or(settings.height);
        if w < 320 || h < 180 {
            return Err(EngineError::InvalidValue(format!(
                "ENGINE_WIDTH and ENGINE_HEIGHT must be at least 320x180, got {w}x{h}"
            )));
        }
        Ok(winit::dpi::LogicalSize::new(w, h))
    }
}
impl App {
    /// The renderer is made: the window can show frames.
    fn begin_drawing(&mut self, window: Arc<Window>, renderer: Renderer) {
        let gpu = renderer.gpu_info();
        if let Some(warning) = gpu.driver_warning() {
            eprintln!("[engine] {warning}");
        }
        self.world.set_gpu_info(gpu);
        let (ui_backend, ui_painter) =
            UiBackend::new(&window, renderer.device(), renderer.surface_format());
        window.set_visible(true);
        window.request_redraw();
        self.window = Some(window);
        let mut renderer = renderer;
        // Fixed-step runs (verify, screenshots) must give the same frames
        // every time: wait for work the renderer does on other threads.
        renderer.set_wait_for_workers(self.clock.fixed.is_some() || self.screenshot_path.is_some());
        self.surface_size = renderer.size();
        let drawer = Drawer {
            renderer,
            ui: ui_painter,
        };
        self.seat = Some(DrawSeat::for_drawer(drawer, self.draw_beside));
        self.ui_backend = Some(ui_backend);
        self.start = Instant::now();
        self.last = self.start;
    }

    /// End the run because the engine cannot go on; `run` returns `error`.
    /// A verify run still writes its report, with the error as the problem.
    fn stop_with(&mut self, event_loop: &ActiveEventLoop, error: EngineError) {
        self.report_crash(&error);
        if let Some(v) = self.verify.as_ref() {
            let _ = v.finish(
                &self.world,
                self.frame_index,
                Some(&error.to_string()),
                None,
            );
        }
        self.exit_error = Some(error);
        event_loop.exit();
    }

    /// Write a crash report (World::set_crash_reports) and tell the player
    /// where it is. Verify runs have their own report.
    fn report_crash(&self, error: &EngineError) {
        // (A page says it itself and has nowhere to put a report.)
        if self.verify.is_some() || crate::platform::WEB {
            return;
        }
        let Some(dir) = self.world.crash_reports() else {
            return;
        };
        let size = self.seat.as_ref().map(|_| self.surface_size);
        let ctx = crate::crash_report::Context {
            program: &self.title,
            gpu: self.world.gpu_info().cloned(),
            camera_eye: self.world.camera().eye(),
            window: size.map_or((0, 0), |s| (s.width, s.height)),
            frame: self.frame_index,
            last_frame_ms: elapsed_ms(self.last),
            loading_screen: self.loading.is_some(),
            env_overrides: self.world.env_overrides(),
        };
        let error = error.to_string();
        let text = crate::crash_report::text(&error, &ctx, &self.frame_ring);
        let message = match crate::crash_report::write(dir, &text) {
            Ok(path) => {
                eprintln!("wrote crash report {}", path.display());
                format!(
                    "{} had to stop:\n\n{error}\n\nA report was saved to:\n{}",
                    self.title,
                    std::fs::canonicalize(&path).unwrap_or(path).display()
                )
            }
            Err(e) => {
                eprintln!("could not write a crash report in {}: {e}", dir.display());
                format!("{} had to stop:\n\n{error}", self.title)
            }
        };
        crate::crash_report::tell_player(&self.title, &message);
    }

    /// Wait for the display's next refresh slot when vsync does not.
    fn pace_frame(&mut self) {
        if self.no_pacing {
            return;
        }
        let hz = self.refresh_hz.unwrap_or(0.0);
        if let Some(until) = self.pacer.schedule(Instant::now(), hz) {
            crate::frame_clock::wait_until(until);
        }
    }

    /// One whole frame: input, the game's update, simulation, rendering.
    fn run_frame(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(why) = crate::gpu_lost::why() {
            self.stop_with(event_loop, EngineError::Gpu(why));
            return;
        }
        if let Some(why) = crate::thread_panic::first() {
            self.stop_with(event_loop, EngineError::ThreadPanic(why));
            return;
        }
        let between_ms = self.frame_done_at.map(elapsed_ms).unwrap_or(0.0);
        let pace_t = Instant::now();
        self.pace_frame();
        let pace_ms = elapsed_ms(pace_t);
        let resize_ms = std::mem::take(&mut self.resize_ms);
        let now = Instant::now();
        // (A loading screen's frames may be long, a verify run's must not
        // depend on this machine's speed.)
        let steady = crate::verify::steady_frames() && !crate::render::uploads_kept_in_verify();
        self.world
            .spare
            .begin(self.loading.is_some() || steady, pace_ms);
        let cpu_dt = (now - self.last).as_secs_f32();
        self.last = now;
        // Time frames by when the display took them: the CPU's own clock
        // bunches up when presentation makes it wait.
        let raw_dt = self
            .acquire_interval
            .filter(|d| d.is_finite() && *d > 0.0)
            .unwrap_or(cpu_dt);
        // Movement uses a steady step; the raw one only counts FPS.
        let vsynced = self.world.vsync() && !self.no_pacing;
        let dt = self.clock.tick(raw_dt, self.refresh_hz.filter(|_| vsynced));
        // On a fixed step (ENGINE_FIXED_DT, verify runs) the clock is the sum
        // of the steps too, so two runs see the same time in every frame.
        let time = if self.clock.fixed.is_some() {
            self.fixed_time += dt;
            self.fixed_time
        } else {
            (now - self.start).as_secs_f32()
        };
        if let Some(stats) = self.frame_stats.as_mut() {
            if stats.add(raw_dt) {
                // Video memory, to see a GPU running short.
                // (Waits for a frame being drawn: a debug print's cost.)
                if let Some(r) = self
                    .seat
                    .as_mut()
                    .and_then(DrawSeat::claim)
                    .map(|d| &d.renderer)
                {
                    let (meshes, textures, n_meshes, n_textures) = r.mesh_and_texture_bytes();
                    let (people, people_maps, n_people_maps) = r.character_bytes();
                    let [geometry, instances, cull, mega] = r.mesh_parts();
                    let vram = r.vram();
                    let (n_buf, buf, n_tex, tex, blocks) = r.hal_memory();
                    let encoders = wgpu_core::live_report::command_encoders();
                    eprintln!(
                        "gpu memory: meshes {} MiB ({n_meshes}; geometry {} ({}), instances {}, cull {}, mega {}), textures {} MiB ({n_textures}), characters {} MiB + maps {} MiB ({n_people_maps}){}; all: buffers {} MiB ({n_buf}), textures {} MiB ({n_tex}), {blocks} memory blocks of {} MiB, {} command encoders (most {}){}",
                        meshes >> 20,
                        geometry >> 20,
                        crate::render::room_report(&r.geometry_room()),
                        instances >> 20,
                        cull >> 20,
                        mega >> 20,
                        textures >> 20,
                        people >> 20,
                        people_maps >> 20,
                        r.device()
                            .generate_allocator_report()
                            .map(|a| format!(", {} MiB allocated", a.total_allocated_bytes >> 20))
                            .unwrap_or_default(),
                        buf >> 20,
                        tex >> 20,
                        // (Vulkan: the blocks less the buffers and
                        // textures are the room lost in them.)
                        gpu_alloc::device_memory_held() >> 20,
                        // (The driver keeps RAM for each.)
                        encoders.0,
                        encoders.1,
                        vram.map(|v| format!(
                            "; driver: {} of {} MiB budget ({}%)",
                            v.used >> 20,
                            v.budget >> 20,
                            v.used * 100 / v.budget.max(1)
                        ))
                        .unwrap_or_default()
                            + &self
                                .world
                                .vram_budget_mib()
                                .map(|cap| format!(", saving as on a {cap} MiB card"))
                                .unwrap_or_default()
                    );
                    let (parked, parked_vertices) = self.world.lod_parked();
                    eprintln!(
                        "gpu memory by name: {}; close-ups off the card: {parked} ({} k vertices)",
                        crate::render::live_by_name(20),
                        parked_vertices / 1000
                    );
                }
            }
        }

        self.fps_accum_s += raw_dt.max(0.0);
        self.fps_frames += 1;
        if self.fps_accum_s >= 0.5 {
            self.fps = self.fps_frames as f32 / self.fps_accum_s;
            self.fps_accum_s = 0.0;
            self.fps_frames = 0;
            // Which monitor is cheap to ask; its refresh rate is asked on a
            // thread (see `display_watch`), so a display that is busy
            // changing mode cannot stop the frame.
            if let Some(monitor) = self.window.as_ref().and_then(|w| w.current_monitor()) {
                self.display.ask(monitor);
            }
            self.refresh_hz = self.display.refresh_hz();
            self.pacer
                .observe(self.world.vsync(), self.fps, self.refresh_hz);
            if let Some(window) = &self.window {
                window.set_title(&format!(
                    "{} - Engine {} - {:.0} FPS",
                    self.title,
                    crate::version::version(),
                    self.fps
                ));
            }
        }

        assert!(self.seat.is_some(), "renderer must exist before redraw");
        let size = self.surface_size;
        let first = !self.first_update_done;
        self.first_update_done = true;

        let window = self
            .window
            .clone()
            .expect("window must exist before redraw");
        let ui_backend = self
            .ui_backend
            .as_mut()
            .expect("UI backend must exist before redraw");

        // A locked pointer means the game owns the mouse, so egui's
        // hover state must not swallow look and movement input. Otherwise
        // the UI takes only what it uses: the keys while a text field has
        // focus, the mouse while the pointer is over a panel. A pointer
        // resting on a label must not eat the game's keys.
        ui_backend.play_pointer(self.world.played_pointer, &mut self.input);
        let mut input = self.input.clone();
        if !self.world.bind_listen() && !self.pointer_locked {
            if ui_backend.wants_keyboard_input() {
                input.clear_keys();
            }
            if ui_backend.wants_pointer_input() {
                input.clear_pointer();
            }
        }
        if input_log() {
            eprintln!(
                "frame {:>9.3}s move {:?} ui_wants_kb={} ui_wants_pointer={}",
                time,
                input.move_xz(),
                ui_backend.wants_keyboard_input(),
                ui_backend.wants_pointer_input()
            );
        }

        let sim = if self.fatal_error.is_none() {
            self.world.advance_sim(dt)
        } else {
            Default::default()
        };
        if self.frame_index > 0 {
            // Setup is over: a file this thread reads now stops a frame.
            crate::cpu_trace::watch_main_thread_loads();
        }
        let update_cpu = cpu_now!(self);
        let process_cpu = self
            .world
            .hitch_log()
            .and_then(|_| crate::cpu_trace::process_cpu_ms());
        crate::parallel::set_pool_trace(self.world.hitch_log().is_some());
        if self.world.hitch_log().is_some() && self.machine_at.elapsed().as_secs_f32() >= 1.0 {
            // How busy the whole machine was over the last second.
            let now = crate::cpu_trace::machine_cpu();
            self.machine_busy = now
                .zip(self.machine_cpu)
                .and_then(|((b1, t1), (b0, t0))| (t1 > t0).then(|| ((b1 - b0) / (t1 - t0)) as f32));
            self.machine_cpu = now;
            self.machine_at = Instant::now();
        }
        let update = &mut self.update;
        let world = &mut self.world;
        let fps = self.fps;
        // A verify run tells the game its step's rate, not how fast this
        // machine drew: a frame rate on the screen must not change its pictures.
        let shown_fps = match self.clock.fixed {
            Some(step) if self.verify.is_some() => 1.0 / step,
            _ => fps,
        };
        // Screenshot runs hide the button unless ENGINE_WHATS_NEW asks for it.
        let whats_new_env = (first || self.screenshot_path.is_some())
            .then(|| crate::env::text("ENGINE_WHATS_NEW"))
            .flatten();
        let screenshot_run = self.screenshot_path.is_some() && whats_new_env.is_none();
        // A screenshot this frame (the run's own, or a verify shot; the
        // game may queue one too): taken while a loading screen is up, the
        // main thread shows that frame itself, the screen painted on it.
        let shot_due = (!self.screenshot_wait
            && self.screenshot_path.is_some()
            && self.shown_frames + 1 >= self.screenshot_frame)
            || self
                .verify
                .as_ref()
                .is_some_and(|v| v.shots.contains(&(self.shown_frames + 1)));
        let mut loading_shot = false;
        let update_t = Instant::now();
        let (modal_was_open, full_output) = {
            let (ui_result, full_output) = ui_backend.run_ui(&window, |ui| {
                ui.set_bind_listen(world.bind_listen());
                let frame = Frame {
                    dt,
                    time,
                    fps: shown_fps,
                    width: size.width,
                    height: size.height,
                    aspect: size.width as f32 / size.height.max(1) as f32,
                    first,
                    input: input.clone(),
                    ui: ui.clone(),
                    sim,
                };
                if let Some(message) = self.fatal_error.as_ref() {
                    egui::CentralPanel::default().show(ui.ctx(), |panel| {
                        panel.vertical_centered(|panel| {
                            panel.add_space(48.0);
                            panel.heading("Fatal application error");
                            panel.add_space(12.0);
                            panel.label(message);
                            panel.add_space(16.0);
                            panel.label("Gameplay has stopped and will not resume.");
                            panel.label("Press Escape, close the window, or choose Exit.");
                            if panel.button("Exit").clicked() {
                                world.request_exit();
                            }
                        });
                    });
                } else if !run_callback_until_fatal(
                    &mut self.fatal_error,
                    &mut self.game_error,
                    || update(world, &frame),
                ) {
                    world.set_pointer_lock(false);
                }
                if self.fatal_error.is_none() {
                    world.draw_labels(ui.ctx(), dt);
                }
                // The loading screen: start or stop its thread as the game
                // asked, and paint its fade over the world (over the
                // labels too).
                let ppp = window.scale_factor() as f32;
                run_callback_until_fatal(&mut self.fatal_error, &mut self.game_error, || {
                    apply_loading_request(
                        world,
                        &mut self.loading,
                        &mut self.loading_fade,
                        self.seat.as_mut(),
                        time,
                        ppp,
                    )
                });
                if self.fatal_error.is_some() {
                    // The error must be seen: the window is the main thread's again.
                    self.loading = None;
                    self.loading_fade = None;
                }
                if let Some(thread) = self.loading.as_ref() {
                    // The screen's images, read here too for the fade.
                    thread.screen.warm(ui, time);
                    if shot_due || world.has_screenshot_queued() {
                        thread
                            .screen
                            .paint_main(ui, time, world.loading.progress, 1.0);
                        loading_shot = true;
                    }
                }
                if let Some((screen, from, secs)) = self.loading_fade.as_ref() {
                    let k = (time - from) / secs;
                    if k < 1.0 {
                        screen.paint_main(ui, time, 1.0, 1.0 - k);
                    } else {
                        // Decoded pictures the screen shared with the game's skin
                        // are no longer needed.
                        screen.forget_decoded();
                        self.loading_fade = None;
                    }
                }
                if whats_new_env.as_deref() == Some("open") && first {
                    crate::version::set_whats_new_open(ui.ctx(), true);
                }
                if world.whats_new_button() && !screenshot_run && !world.pointer_lock() {
                    crate::version::whats_new_ui_for(ui.ctx(), world.game_changelog());
                }
                // A skinned window that Escape closed keeps the mouse and the game.
                ui.modal_was_open() || ui.escape_taken()
            });
            (ui_result, full_output)
        };
        // The UI's triangles are made while the world syncs and draws.
        let ui_draw = ui_backend.hand_over(&window, full_output);
        let update_ms = elapsed_ms(update_t);
        let update_end = Instant::now();
        self.input.end_frame();
        if let Some(thread) = self.loading.as_ref() {
            thread.update(
                self.world.loading.progress,
                window.scale_factor() as f32,
                self.refresh_hz,
            );
            self.world.set_loading_stats(thread.stats());
        }

        // Escape gives the mouse back before it closes the window: a
        // player whose cursor is pinned reaches for Escape to get it
        // out, not to quit.
        if ui_backend.take_escape_pressed() {
            if self.world.bind_listen() {
                self.world.set_bind_listen(false);
            } else if !modal_was_open {
                if self.world.pointer_lock() {
                    self.world.set_pointer_lock(false);
                } else if self.world.escape_quits() {
                    event_loop.exit();
                    return;
                }
            }
        }

        let wants_lock = self.world.pointer_lock();
        self.apply_pointer_lock(&window, wants_lock);
        let wants_fullscreen = self.world.fullscreen();
        self.apply_fullscreen(&window, wants_fullscreen);

        let anim_t = Instant::now();
        // Parts of the frame outside the four phases (the window title and
        // monitor, the pointer and fullscreen requests): in the hitch log,
        // so a stall there is seen, not lost.
        let untimed_head_ms = (update_t - now).as_secs_f32() * 1000.0;
        let untimed_mid_ms = (anim_t - update_end).as_secs_f32() * 1000.0;
        let anim_cpu = cpu_now!(self);
        self.world.step_spans.on = self.cpu_trace.is_some() || self.world.hitch_log().is_some();
        if self.fatal_error.is_none() {
            self.world.set_time(time);
            timed!(self, "tick.stream", self.world.tick_stream());
            timed!(self, "tick.interiors", self.world.tick_interiors());
            timed!(self, "tick.drifts", self.world.tick_drifts());
            timed!(self, "tick.pieces", self.world.tick_pieces());
            timed!(self, "tick.nav", self.world.tick_nav(dt));
            timed!(self, "tick.crowds", self.world.tick_crowds(dt));
            timed!(self, "tick.animations", self.world.tick_animations(dt));
            timed!(self, "tick.physics", self.world.tick_physics(dt));
            timed!(self, "tick.ragdolls", self.world.tick_ragdolls(dt));
            timed!(self, "tick.buildings", self.world.tick_buildings(dt));
            timed!(self, "tick.interpolation", self.world.tick_interpolation());
            timed!(self, "tick.hierarchy", self.world.tick_hierarchy());
            timed!(self, "tick.rain", {
                let world = &mut self.world;
                run_callback_until_fatal(&mut self.fatal_error, &mut self.game_error, || {
                    world.tick_rain()
                });
            });
            timed!(self, "tick.wetness", self.world.tick_wetness(dt));
            timed!(self, "tick.effects", self.world.tick_effects(dt));
            timed!(self, "tick.water", self.world.tick_water(dt));
            timed!(self, "tick.auto_quality", self.world.tick_auto_quality(dt));
            timed!(self, "tick.lods", self.world.tick_lods());
            timed!(self, "tick.textures", self.world.tick_textures());
            timed!(self, "tick.lightning", self.world.tick_lightning(dt));
            self.world.tick_globe_sky();
            timed!(self, "tick.sky", self.world.tick_sky());
            self.world.tick_space_sky();
            let size = window.inner_size();
            let aspect = size.width as f32 / size.height.max(1) as f32;
            timed!(self, "tick.globe", self.world.tick_globe(aspect));
            timed!(self, "tick.grading", self.world.tick_grading(dt));
            timed!(self, "tick.zfight_watch", self.world.tick_zfight_watch(dt));
            timed!(self, "tick.float_watch", self.world.tick_float_watch(dt));
            timed!(
                self,
                "tick.walk_through_watch",
                self.world.tick_walk_through_watch(dt)
            );
            timed!(self, "tick.jitter_watch", self.world.tick_jitter_watch(dt));
            timed!(self, "tick.audio", self.world.tick_audio(dt));
        }
        let anim_ms = elapsed_ms(anim_t);

        // The meeting point. A frame the drawing thread has is drawn by
        // now, or this thread waits for it here; then that frame ends.
        let mut wait_ms = 0.0;
        if let Some(sent) = self.sent.take() {
            let wait_t = Instant::now();
            let drawn = self.seat.as_mut().and_then(|seat| {
                seat.claim()?;
                seat.take_report()
            });
            wait_ms = elapsed_ms(wait_t);
            let Some(drawn) = drawn else {
                self.stop_without_drawer(event_loop);
                return;
            };
            if !self.end_frame(sent, drawn, event_loop) {
                return;
            }
        }

        let has_thread = self.seat.as_ref().is_some_and(DrawSeat::has_thread);
        let Some(drawer) = self.seat.as_mut().and_then(DrawSeat::claim) else {
            self.stop_without_drawer(event_loop);
            return;
        };
        let renderer = &mut drawer.renderer;
        self.world.spare.meet(wait_ms, renderer.acquire_wait_ms());
        renderer.cpu_spans.on = self.cpu_trace.is_some() || self.world.hitch_log().is_some();
        renderer.cpu_spans.print = self.cpu_trace.is_some();
        let sync_t = Instant::now();
        let sync_cpu = cpu_now!(self);
        let size = renderer.size();
        if let Some(v) = self.verify.as_mut() {
            v.set_window(size.width, size.height);
        }
        let aspect = size.width as f32 / size.height.max(1) as f32;
        self.world.update_room_visibility(aspect);
        self.world.step_lamp_spill(dt);
        // A screen view's doorway follows this frame's camera.
        if let Err(e) = self.world.glue_screen_view(aspect) {
            eprintln!("engine: screen view: {e}");
        }
        // The frame's camera and settings, taken once: the renderer
        // takes the world's changes and draws with these.
        let vw = self.world.view();
        // Only a separate loading presenter may cover an unfinished scene.
        let complete = if self.loading.is_some() && !loading_shot {
            renderer.sync_covered(&mut self.world, &vw)
        } else {
            renderer.sync_world(&mut self.world, &vw);
            true
        };
        self.world.finish_loading_uploads(complete);
        self.world.land_pending = renderer.land_is_behind(&self.world, &vw);
        self.world.bodies_behind.clone_from(&renderer.bodies_behind);
        // Nothing left to load but the land's own meshes: every unseen
        // frame meshes some, so none is left out.
        let only_land = self.world.land_pending
            && (self.world.stream()).is_none_or(|s| s.stats().jobs + s.stats().waiting == 0);
        let sync_ms = elapsed_ms(sync_t);
        // Frames under a loading screen don't count (verify runs,
        // screenshot runs): a run is so many frames of the game itself,
        // however long it took to load.
        let shown = self.loading.is_none() || loading_shot;
        let fixed_shot_due = shown
            && !self.screenshot_wait
            && self.screenshot_path.is_some()
            && self.shown_frames + 1 >= self.screenshot_frame;
        if let Some(v) = self.verify.as_ref() {
            if shown && v.shots.contains(&(self.shown_frames + 1)) {
                self.world
                    .queue_screenshot(v.shot_path(self.shown_frames + 1));
            }
        }
        let capture = fixed_shot_due || self.world.has_screenshot_queued();
        if capture {
            let (ui, bare) = self.world.screenshot_kinds();
            renderer.request_capture(ui || fixed_shot_due, bare);
        }
        let render_t = Instant::now();
        let render_cpu = cpu_now!(self);
        // While a loading screen shows the window, the world is drawn
        // but not shown, and the UI is not drawn at all.
        // Unseen, it is drawn only now and then: enough to build its
        // pipelines and land its data, without taking the GPU from the
        // loading screen (and the CPU from loading) every frame.
        renderer.set_presenting(self.loading.is_none() || loading_shot);
        let draw_world = complete
            && match (self.loading.is_some(), self.loading_drawn_at) {
                (true, _) if loading_shot => true,
                (false, _) => {
                    self.loading_drawn_at = None;
                    true
                }
                (true, Some(at)) if !only_land && at.elapsed() < LOADING_WORLD_EVERY => false,
                (true, _) => {
                    self.loading_drawn_at = Some(Instant::now());
                    true
                }
            };
        if draw_world {
            // The frame's lists, now that the poses are final.
            let mut lists_t = Instant::now();
            self.frame_lists.fill(&self.world, &vw);
            renderer.cpu_spans.mark("render.lists", &mut lists_t);
            renderer.sync_land_and_water(&self.world, &vw);
        }
        let spare_ms = self.world.spare.finish();
        if spare_ms >= 0.2 {
            self.world.step_spans.note("spare.used", spare_ms);
        }
        // Beside the game, unless something needs this frame's picture at
        // once (a screenshot), the window is a loading screen's, or one of
        // the renderer's self-checks wants the world the frame came from.
        let beside = has_thread
            && draw_world
            && self.loading.is_none()
            && !capture
            && !crate::render::scene_check()
            && !renderer.check_due(&self.world);
        let mut record = FrameRecord {
            started: now,
            raw_dt,
            fps,
            update_ms,
            anim_ms,
            sync_ms,
            wait_ms,
            between_ms,
            pace_ms,
            resize_ms,
            untimed_head_ms,
            untimed_mid_ms,
            cpu: [update_cpu, anim_cpu, sync_cpu, render_cpu],
            process_cpu_since: process_cpu,
            shown,
            draw_world,
            render_t,
            held: None,
        };
        if beside {
            // What this frame left on this thread and in the world, before
            // the next one adds its own.
            let mut spans = std::mem::take(&mut self.tick_spans);
            spans.extend(self.world.step_spans.take());
            record.held = Some(Held {
                spans,
                notes: self.world.take_hitch_spans(),
                loads: crate::cpu_trace::take_main_thread_loads(),
                process_cpu: process_cpu
                    .zip(crate::cpu_trace::process_cpu_ms())
                    .map(|(a, b)| (b - a) as f32),
            });
            let timed = self.world.hitch_log().is_some();
            // Filling the lists and the land's and the water's part of the
            // sync phase: this thread's work too, where the draw is not.
            record.sync_ms += elapsed_ms(render_t);
            let frame = crate::draw_thread::Frame {
                view: vw,
                lists: std::mem::take(&mut self.frame_lists),
                ui: Some(ui_draw),
            };
            self.seat
                .as_mut()
                .expect("the seat the drawer came from")
                .send((frame, timed));
            self.sent = Some(record);
            self.world.verify_next_frame();
            self.frame_done_at = Some(Instant::now());
            return;
        }
        // In step: this thread draws the frame and ends it.
        let rendered = if draw_world {
            drawer.draw(Some(&self.world), &vw, &self.frame_lists, Some(ui_draw))
        } else {
            let renderer = &drawer.renderer;
            drawer
                .ui
                .discard(renderer.device(), renderer.queue(), ui_draw);
            Ok(())
        };
        let drawn = Drawn {
            rendered,
            ms: 0.0,
            on_cpu_ms: None,
            lists: None,
        };
        self.end_frame(record, drawn, event_loop);
    }

    /// The drawing thread is gone, and the renderer with it (a panic
    /// there): stop with what it said.
    fn stop_without_drawer(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(why) = crate::gpu_lost::why() {
            self.stop_with(event_loop, EngineError::Gpu(why));
            return;
        }
        let why = crate::thread_panic::first()
            .unwrap_or_else(|| "the drawing thread stopped without a word".into());
        self.stop_with(event_loop, EngineError::ThreadPanic(why));
    }

    /// The end of a frame, once it is drawn: what drawing reports back
    /// (errors, timings, readbacks for the world), the hitch log, the
    /// frame's screenshots, and whether the run goes on (false: it stops).
    /// A frame drawn in step ends right after its draw. A frame drawn
    /// beside the game ends at the next meeting point, after the next
    /// frame's update.
    fn end_frame(&mut self, f: FrameRecord, drawn: Drawn, event_loop: &ActiveEventLoop) -> bool {
        let beside = f.held.is_some();
        if let Some(lists) = drawn.lists {
            self.frame_lists = lists;
        }
        // The frame is drawn: the world may write its next poses in place.
        self.frame_lists.release();
        let Some(renderer) = self
            .seat
            .as_mut()
            .and_then(DrawSeat::claim)
            .map(|d| &mut d.renderer)
        else {
            self.stop_without_drawer(event_loop);
            return false;
        };
        if let Some(why) = renderer.device_lost() {
            self.stop_with(event_loop, EngineError::Gpu(why));
            return false;
        }
        match drawn.rendered {
            Ok(()) => {}
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                renderer.resize(renderer.size());
            }
            Err(wgpu::SurfaceError::OutOfMemory) => {
                self.stop_with(
                    event_loop,
                    EngineError::Gpu(
                        "out of GPU memory. Lower the quality (Settings::quality, \
                         world.set_quality), the view distance or the render scale, \
                         or spawn fewer unique meshes and textures"
                            .into(),
                    ),
                );
                return false;
            }
            // Timeout is transient presentation backpressure. Skip this frame, preserve
            // world state, and request the next redraw; repeated timeouts remain visible
            // through frame/hitch telemetry rather than corrupting renderer state.
            Err(wgpu::SurfaceError::Timeout) => {
                eprintln!("surface frame timed out; retrying on next redraw");
            }
            Err(other) => {
                // Anything else: rebuild the surface and try the next frame.
                eprintln!("[engine] surface error ({other}); reconfiguring");
                renderer.resize(renderer.size());
            }
        }
        self.acquire_interval = renderer.acquire_interval();
        let render_ms = if beside {
            drawn.ms
        } else {
            elapsed_ms(f.render_t)
        };
        let render_end = Instant::now();
        let done_cpu = cpu_now!(self);
        if f.draw_world && self.loading.is_none() {
            self.world.observe_render_cost(f.raw_dt, render_ms);
        }
        // How long the main thread itself ran in each phase. Update's
        // share ends where the ticks start, and so on down the frame. The
        // last is the draw: this thread's when it drew in step, otherwise
        // the drawing thread's own.
        let on_cpu = (|| {
            let [update, anim, sync, render] = f.cpu;
            let at = [update?, anim?, sync?, render?];
            let draw = match beside {
                true => drawn.on_cpu_ms?,
                false => (done_cpu? - at[3]) as f32,
            };
            Some([
                (at[1] - at[0]) as f32,
                (at[2] - at[1]) as f32,
                (at[3] - at[2]) as f32,
                draw,
            ])
        })();
        let (held_spans, held_notes, process_cpu) = match f.held {
            Some(held) => (
                Some(held.spans),
                Some((held.notes, held.loads)),
                held.process_cpu,
            ),
            None => (
                None,
                None,
                f.process_cpu_since
                    .zip(crate::cpu_trace::process_cpu_ms().filter(|_| done_cpu.is_some()))
                    .map(|(a, b)| (b - a) as f32),
            ),
        };
        let pool = crate::parallel::take_pool_trace();
        let mut engine_spans = held_spans.unwrap_or_else(|| {
            let mut spans = std::mem::take(&mut self.tick_spans);
            spans.extend(self.world.step_spans.take());
            spans
        });
        engine_spans.extend(renderer.cpu_spans.take());
        if let Some(trace) = self.cpu_trace.as_mut() {
            trace.add("game update", f.update_ms);
            if beside {
                trace.add("wait for the draw", f.wait_ms);
            }
            for &(name, ms) in engine_spans.iter().filter(|(n, _)| !n.starts_with("tick.")) {
                trace.add(name, ms);
            }
        }
        let gpu = renderer.take_gpu_stats();
        if let Some(trace) = self.cpu_trace.as_mut() {
            for (name, value) in gpu.changes.rows() {
                trace.add_count(name, value);
            }
            for (name, value) in gpu.rebuilds.rows() {
                trace.add_count(name, value);
            }
        }
        if let Some(v) = self.verify.as_mut() {
            v.rebuilds.add(&gpu.rebuilds);
            v.drawn_beside += u32::from(beside);
        }
        // The resource census, about twice a second (see crate::census).
        if self.frame_index.is_multiple_of(CENSUS_EVERY_FRAMES) {
            let census = renderer.gpu_census(u64::from(self.frame_index));
            self.world.set_gpu_census(census);
        }
        self.world.set_eye_adaptation_stops(renderer.eye_stops());
        self.world
            .set_materials_compiled(renderer.compiled_materials());
        self.world
            .set_occlusion_stats(crate::world::OcclusionStats {
                rebuilds: gpu.rebuilds,
                tested: gpu.occlusion_tested,
                hidden: gpu.occlusion_hidden,
                doorways: gpu.portal_views,
                doorways_hidden: gpu.portal_views_hidden,
                doorways_over_budget: gpu.portal_views_over_budget,
                doorway_particle_views: gpu.portal_particle_views,
            });
        let (mut notes, loads) = held_notes.unwrap_or_else(|| {
            (
                self.world.take_hitch_spans(),
                crate::cpu_trace::take_main_thread_loads(),
            )
        });
        if let Some(trace) = self.cpu_trace.as_mut() {
            for note in &notes {
                trace.add_game(&note.name, note.ms);
            }
            trace.end_frame(f.raw_dt * 1000.0);
        }
        notes.extend(loads.into_iter().map(|(name, ms)| HitchSpan {
            name,
            ms,
            detail: String::new(),
        }));
        self.frame_ring.push(crate::crash_report::FrameTimes {
            frame: self.frame_index,
            dt: f.raw_dt * 1000.0,
            update: f.update_ms,
            anim: f.anim_ms,
            sync: f.sync_ms,
            render: render_ms,
            between: f.between_ms,
        });
        let mut phases = HitchPhases {
            warning: None,
            update_ms: f.update_ms,
            anim_ms: f.anim_ms,
            sync_ms: f.sync_ms,
            render_ms,
            wait_ms: beside.then_some(f.wait_ms),
            between_ms: f.between_ms,
            pace_ms: f.pace_ms,
            resize_ms: f.resize_ms,
            untimed: [
                f.untimed_head_ms,
                f.untimed_mid_ms,
                std::mem::take(&mut self.tail_ms),
            ],
            on_cpu,
            process_cpu,
            machine_busy: self.machine_busy,
            pool,
            steps: engine_spans,
        };
        if self.frame_index < 5 && crate::render::pipeline_cache::log_enabled() {
            // The first frames are where a lazily built shader would stall.
            eprintln!(
                "[engine] frame {}: {:.1} ms of work (sync {:.1}, render {:.1})",
                self.frame_index,
                phases.work_ms(),
                phases.sync_ms,
                phases.render_ms
            );
        }
        // Under a loading screen the main thread is there to load (the
        // screen has its own thread): its long frames are not hitches,
        // but one of a second or more is logged, to see what loading
        // holds up (a capital drawn in one frame took 17 s on a laptop).
        let log = self.world.hitch_log();
        let limit = (log.is_some() && self.loading.is_none())
            .then_some(self.hitch_ms.unwrap_or(self.world.hitch_ms));
        phases.warning = self.slow_frames.observe(limit, &phases, &gpu);
        if limit.is_some_and(|ms| phases.is_slow(ms)) || phases.is_slow(LOADING_LOGGED_MS) {
            if let Some(path) = log {
                emit_hitch(
                    path,
                    self.frame_index,
                    f.fps,
                    f.raw_dt * 1000.0,
                    phases,
                    &notes,
                    &gpu,
                );
            }
        }
        self.frame_index += 1;
        if f.shown {
            self.shown_frames += 1;
        }
        self.tail_ms = elapsed_ms(render_end);
        if beside {
            // Its screenshots, the loading screen's pace and a verify
            // run's end are a frame in step's: a frame drawn beside the
            // game has none of them.
            if self.world.take_exit_requested() {
                event_loop.exit();
                return false;
            }
            return true;
        }
        // Nothing waits for the display while a loading screen shows
        // the window: a frame with little to load must not spin. On a
        // fixed step (verify runs) each frame takes its step in real
        // time too, so the game's clock keeps pace with work that other
        // threads do (loading) and its timeouts mean what they say.
        if self.loading.is_some() {
            let least = match self.clock.fixed {
                Some(step) => Some(crate::platform::time::Duration::from_secs_f32(step)),
                None if !self.no_pacing => Some(LOADING_MIN_FRAME),
                None => None,
            };
            if let Some(rest) = least.and_then(|l| l.checked_sub(f.started.elapsed())) {
                crate::platform::thread::sleep(rest);
            }
        }
        // A verify run whose loading screen never goes away fails,
        // instead of waiting for ever (or passing on an empty world).
        let up_since = match self.loading.is_some() {
            true => *self.loading_up_since.get_or_insert_with(Instant::now),
            false => {
                if self.loading_up_since.take().is_some() {
                    if let Some(v) = self.verify.as_mut() {
                        v.loading_ended();
                    }
                }
                Instant::now()
            }
        };
        if let Some(v) = self.verify.as_ref() {
            let limit = self.verify_loading_s;
            if up_since.elapsed().as_secs_f32() > limit {
                let error = format!(
                    "the loading screen was still up after {limit:.0} s \
                     (ENGINE_VERIFY_LOADING_S): the game never finished loading"
                );
                eprintln!("verify: {error}");
                self.verify_result =
                    Some(v.finish(&self.world, self.shown_frames, Some(&error), None));
                event_loop.exit();
                return false;
            }
        }
        self.frame_done_at = Some(Instant::now());
        self.world.verify_next_frame();
        self.screenshot_writers.collect_into(&mut self.world);
        let queued = self.world.take_screenshot_queue();
        for shot in queued {
            let path = shot.path().to_path_buf();
            let written = match renderer.read_capture(shot.with_ui()) {
                Ok(pixels) if shot.background => {
                    self.screenshot_writers.start(path, pixels);
                    continue;
                }
                Ok(pixels) => pixels.save(&path),
                Err(error) => Err(error),
            };
            if let Err(error) = written {
                self.exit_error = Some(error);
                event_loop.exit();
                return false;
            }
            eprintln!("wrote screenshot {}", path.display());
        }
        if let (Some(v), Some(error)) = (self.verify.as_ref(), self.fatal_error.as_deref()) {
            // The game failed: no need to run the remaining frames.
            self.verify_result = Some(v.finish(&self.world, self.shown_frames, Some(error), None));
            event_loop.exit();
            return false;
        }
        if self.world.take_exit_requested() {
            if let Some(v) = self.verify.as_ref() {
                self.verify_result = Some(v.finish(&self.world, self.shown_frames, None, None));
            }
            event_loop.exit();
            return false;
        }
        if !self.screenshot_wait {
            if let Some(path) = self.screenshot_path.clone() {
                if f.shown && self.shown_frames >= self.screenshot_frame {
                    if let Err(error) = renderer.capture_png(&path) {
                        self.exit_error = Some(error);
                        event_loop.exit();
                        return false;
                    }
                    eprintln!("wrote screenshot {}", path.display());
                    if let Some(v) = self.verify.as_ref() {
                        self.verify_result =
                            Some(v.finish(&self.world, self.shown_frames, None, Some(&path)));
                    }
                    event_loop.exit();
                    return false;
                }
            }
        }
        true
    }
}

/// One frame's numbers from its update to its sync, kept until the frame
/// is drawn and ends ([`App::end_frame`]): at once when it is drawn in
/// step, at the next meeting point when the drawing thread has it.
struct FrameRecord {
    /// When the frame started.
    started: Instant,
    raw_dt: f32,
    fps: f32,
    update_ms: f32,
    anim_ms: f32,
    sync_ms: f32,
    /// How long this thread waited at the meeting point for the frame
    /// before this one to be drawn.
    wait_ms: f32,
    between_ms: f32,
    pace_ms: f32,
    resize_ms: f32,
    untimed_head_ms: f32,
    untimed_mid_ms: f32,
    /// This thread's CPU clock at the start of update, of the ticks, of
    /// sync and of the draw.
    cpu: [Option<f64>; 4],
    /// The process's CPU clock at the start of update.
    process_cpu_since: Option<f64>,
    /// The frame counts for a run of so many frames (no loading screen).
    shown: bool,
    draw_world: bool,
    render_t: Instant,
    /// Of a frame drawn beside the game: what it left behind on this
    /// thread, taken when it was sent.
    held: Option<Held>,
}

/// What a frame left on the game's thread and in the world by the time it
/// was handed to the drawing thread.
struct Held {
    /// The ticks' and the world's own steps, with their times.
    spans: Vec<(&'static str, f32)>,
    /// The game's notes, and the files this thread read.
    notes: Vec<HitchSpan>,
    loads: Vec<(String, f32)>,
    /// CPU time of all the game's threads from update to the hand-over.
    process_cpu: Option<f32>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(format!(
                "{} - Engine {}",
                self.title,
                crate::version::version()
            ))
            .with_inner_size(
                Self::window_inner_size(&self.settings).expect("validated window size"),
            )
            // Hidden while the renderer compiles its pipelines: this callback
            // holds the event loop, and a shown window that cannot answer
            // stands still and cannot be dragged. Shown once it can.
            .with_visible(false);
        #[cfg(target_arch = "wasm32")]
        let attrs = page::on_canvas(attrs);
        // Settings::fullscreen: open borderless at once, so the player never
        // sees the small window first. Leaving it restores the inner size.
        let fullscreen = self.settings.fullscreen && self.screenshot_path.is_none();
        let attrs = attrs
            .with_fullscreen(fullscreen.then_some(winit::window::Fullscreen::Borderless(None)));
        self.fullscreen = fullscreen;
        let window = match event_loop.create_window(attrs) {
            Ok(window) => Arc::new(window),
            Err(e) => {
                let error = EngineError::Window(format!(
                    "could not open a window ({e}); on Linux check that a display (or Xvfb) is running"
                ));
                self.stop_with(event_loop, error);
                return;
            }
        };
        // Sound starts while the pipelines build: the device opens and the
        // engine's own sounds are synthesised on worker threads.
        // (A page without threads has none to mix on.)
        if self.screenshot_path.is_none() && self.settings.audio && crate::platform::THREADS {
            crate::audio::bank::warm();
            self._audio_out = crate::audio::scene::AudioOutput::start(self.world.audio());
        }
        // Without TAA, edges need MSAA unless the game chose otherwise.
        let msaa = self.settings.msaa.or((!self.settings.taa).then_some(4));
        #[cfg(target_arch = "wasm32")]
        self.coming.ask(window, msaa);
        #[cfg(not(target_arch = "wasm32"))]
        match pollster::block_on(Renderer::new(window.clone(), msaa)) {
            Ok(renderer) => self.begin_drawing(window, renderer),
            Err(error) => self.stop_with(event_loop, error),
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if let WindowEvent::ModifiersChanged(m) = &event {
            self.modifiers = m.state();
        }
        // Ctrl+Enter (or Alt+Enter) flips full screen. The key goes to
        // neither egui nor the game, so a menu's "Enter confirms" or a
        // chat line's "Enter sends" does not fire with it.
        if let WindowEvent::KeyboardInput { event: key, .. } = &event {
            if self.world.fullscreen_shortcut()
                && is_fullscreen_shortcut(key.physical_key, self.modifiers)
            {
                if key.state == ElementState::Pressed && !key.repeat {
                    let on = !self.world.fullscreen();
                    self.world.set_fullscreen(on);
                    if let Some(window) = self.window.clone() {
                        self.apply_fullscreen(&window, on);
                    }
                }
                return;
            }
        }
        if let (Some(window), Some(ui)) = (self.window.as_ref(), self.ui_backend.as_mut()) {
            let _consumed = ui.on_window_event(window, &event);
        }

        match event {
            WindowEvent::CloseRequested => {
                // A fatal error stops the game callback. The error window
                // must still close even if the game opted into saving.
                if self.fatal_error.is_none() && self.world.defer_close_request() {
                    if let Some(window) = &self.window {
                        window.request_redraw();
                    }
                } else {
                    event_loop.exit();
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        logical_key: winit::keyboard::Key::Named(winit::keyboard::NamedKey::Escape),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => {
                // Quit is decided after egui runs (Escape closes modals first).
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;
                if input_log() {
                    eprintln!(
                        "input {:>9.3}s key {:?} {} repeat={}",
                        self.start.elapsed().as_secs_f64(),
                        event.physical_key,
                        if pressed { "down" } else { "up" },
                        event.repeat
                    );
                }
                if !event.repeat {
                    self.input.set_key(event.physical_key, pressed);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.input
                    .set_cursor(Some((position.x as f32, position.y as f32)));
            }
            WindowEvent::CursorLeft { .. } => self.input.set_cursor(None),
            WindowEvent::MouseInput { state, button, .. } => {
                self.input
                    .set_mouse_button(button, state == ElementState::Pressed);
            }
            // Whatever the game wanted, a window that is not in front has no
            // business holding the desktop's pointer.
            WindowEvent::Focused(false) => {
                self.world.set_pointer_lock(false);
                if let Some(window) = self.window.clone() {
                    self.apply_pointer_lock(&window, false);
                }
            }
            WindowEvent::Resized(size) => {
                // A window system may report the size the window already has
                // (X does, a frame or two after the window opens). Rebuilding
                // every screen target for that would restart what the picture
                // gathers over frames, at a moment that changes from run to run.
                // (A frame being drawn is finished first: the meeting point.)
                let renderer = self
                    .seat
                    .as_mut()
                    .and_then(DrawSeat::claim)
                    .map(|d| &mut d.renderer);
                if let Some(r) = renderer.filter(|r| r.size() != size) {
                    let t = Instant::now();
                    r.resize(size);
                    self.surface_size = r.size();
                    self.resize_ms += elapsed_ms(t);
                }
            }
            // Frames run from `about_to_wait`: on Windows a burst of input
            // (a held key's auto-repeat) starves redraw requests, and the
            // view would only move at the key-repeat rate.
            #[cfg(target_arch = "wasm32")]
            WindowEvent::RedrawRequested => self.refresh(event_loop),
            #[cfg(not(target_arch = "wasm32"))]
            WindowEvent::RedrawRequested if !self.first_update_done => {
                self.run_frame(event_loop);
            }
            _ => {}
        }
    }

    /// Raw pointer motion, which keeps working once the cursor is pinned.
    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            self.input.add_mouse_delta(dx as f32, dy as f32);
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.say_end();
    }

    #[cfg(target_arch = "wasm32")]
    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        self.between_frames(event_loop);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() && self.seat.is_some() && !event_loop.exiting() {
            self.run_frame(event_loop);
        }
    }
}

/// `ENGINE_INPUT_LOG=1`: print every key event and each frame's movement
/// input, to debug input that arrives wrongly.
fn input_log() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::flag("ENGINE_INPUT_LOG", false))
}

/// Frames between two counts of what the renderer holds.
const CENSUS_EVERY_FRAMES: u32 = 30;

fn hitch_threshold_ms() -> EngineResult<Option<f32>> {
    match crate::env::optional_number::<f32>("ENGINE_HITCH_MS")? {
        Some(ms) if !ms.is_finite() || ms <= 0.0 => Err(EngineError::InvalidValue(format!(
            "ENGINE_HITCH_MS must be > 0, got {ms}"
        ))),
        ms => Ok(ms),
    }
}

fn elapsed_ms(start: Instant) -> f32 {
    start.elapsed().as_secs_f32() * 1000.0
}

/// Per-phase frame timings the hitch log reports.
#[derive(Default)]
struct HitchPhases {
    warning: Option<String>,
    update_ms: f32,
    anim_ms: f32,
    sync_ms: f32,
    /// The draw. Of a frame drawn beside the game it ran on the drawing
    /// thread while this one went on, and is no part of the frame's work
    /// here: what this thread waited for the frame before is, `wait_ms`.
    render_ms: f32,
    /// Set for a frame drawn beside the game: how long this thread stood
    /// at the meeting point until the frame before was drawn.
    wait_ms: Option<f32>,
    /// Time between the end of the last frame and the start of this one
    /// (window events, swapchain resizes, the OS), the frame pacer's wait
    /// within it not counted, and that wait and the resizes on their own.
    between_ms: f32,
    pace_ms: f32,
    resize_ms: f32,
    /// Main-thread time outside the phases and outside the time between
    /// frames: before update, between update and the ticks, and after the
    /// last frame's render (its reports and hitch log line) (ms).
    untimed: [f32; 3],
    /// The main thread's own CPU time from the start of update, of the
    /// ticks, of sync and of render to the start of the next (the last: to
    /// the end of render), where the system has a clock for it.
    on_cpu: Option<[f32; 4]>,
    /// CPU time of all the game's threads over the frame's work.
    process_cpu: Option<f32>,
    /// The share of the machine's processors busy over the last second
    /// (every program), 0 to 1.
    machine_busy: Option<f32>,
    /// What the frame's threads cost the main thread.
    pool: crate::parallel::PoolTrace,
    /// Engine's own steps (ticks, sync and render stages) and their times.
    steps: Vec<(&'static str, f32)>,
}

impl HitchPhases {
    fn frame_ms(&self) -> f32 {
        self.work_ms() + self.between_ms + self.untimed.iter().sum::<f32>()
    }

    fn is_slow(&self, threshold: f32) -> bool {
        self.frame_ms() >= threshold
    }

    fn work_ms(&self) -> f32 {
        self.update_ms + self.anim_ms + self.sync_ms + self.wait_ms.unwrap_or(self.render_ms)
    }
}

/// Game parts shorter than this stay out of a hitch entry.
const HITCH_NOTE_MIN_MS: f32 = 0.5;

fn emit_hitch(
    path: &std::path::Path,
    frame_index: u32,
    fps: f32,
    wall_ms: f32,
    phases: HitchPhases,
    notes: &[HitchSpan],
    gpu: &GpuFrameStats,
) {
    let work_ms = phases.work_ms();
    let mut text = format!(
        "HITCH work={work_ms:.1}ms wall={wall_ms:.1}ms frame={frame_index} fps={fps:.0}  phases update={:.1} anim={:.1} sync={:.1} render={:.1}\n",
        phases.update_ms, phases.anim_ms, phases.sync_ms, phases.render_ms
    );
    if let Some(wait) = phases.wait_ms {
        text.push_str(&format!(
            "  drawn beside the game: render ran on the drawing thread; before sync the game's thread waited {wait:.1}ms for the frame before to be drawn\n"
        ));
    }
    if let Some(message) = &phases.warning {
        text.push_str(message);
        text.push('\n');
    }
    if phases.between_ms >= 1.0 || phases.resize_ms >= 1.0 {
        text.push_str(&format!(
            "  between frames {:.1}ms (resizing the window {:.1}ms; the pacer then waited {:.1}ms)\n",
            phases.between_ms, phases.resize_ms, phases.pace_ms
        ));
    }
    if phases.untimed.iter().any(|ms| *ms >= 1.0) {
        let [head, mid, tail] = phases.untimed;
        text.push_str(&format!(
            "  outside the phases {:.1}ms: before update {head:.1}ms, between update and the ticks {mid:.1}ms, after the last frame's render {tail:.1}ms\n",
            head + mid + tail
        ));
    }
    if let Some([update, anim, sync, render]) = phases.on_cpu {
        // Far below the phase's time: the main thread waited there (for
        // other threads, a lock, the GPU driver, or a core to run on).
        text.push_str(&format!(
            "  main thread on CPU: from update {update:.1}ms, from the ticks {anim:.1}ms, from sync {sync:.1}ms, {} {render:.1}ms\n",
            match phases.wait_ms {
                Some(_) => "the drawing thread in render",
                None => "from render",
            }
        ));
    }
    if let Some(all) = phases.process_cpu {
        // Near the processor count: the game itself kept every core busy.
        let mut line = format!(
            "  all the game's threads on CPUs: {all:.1}ms ({:.1} cores busy)",
            all / work_ms.max(0.001)
        );
        if let Some(busy) = phases.machine_busy {
            line.push_str(&format!(
                "; the machine, every program, over the last second: {:.0}% busy",
                busy * 100.0
            ));
        }
        text.push_str(&line);
        text.push('\n');
    }
    if phases.pool.waited_ms >= 1.0 {
        // The slowest part far longer than its CPU time: that thread waited too.
        let mut line = format!(
            "  frame threads: the main thread waited {:.1}ms for parts in progress; the slowest part took {:.1}ms",
            phases.pool.waited_ms, phases.pool.slowest_ms
        );
        if let Some(cpu) = phases.pool.slowest_on_cpu_ms {
            line.push_str(&format!(", {cpu:.1}ms of it on a CPU"));
        }
        text.push_str(&line);
        text.push('\n');
    }
    let mut notes = notes.to_vec();
    notes.sort_by(|a, b| b.ms.total_cmp(&a.ms));
    // A game may name every part of its update (the CPU trace lists them
    // all); a hitch entry keeps the ones worth reading.
    for note in notes
        .iter()
        .filter(|n| n.ms >= HITCH_NOTE_MIN_MS || !n.detail.is_empty())
    {
        if note.detail.is_empty() {
            text.push_str(&format!("  {:<12} {:>5.1}ms\n", note.name, note.ms));
        } else {
            text.push_str(&format!(
                "  {:<12} {:>5.1}ms  {}\n",
                note.name, note.ms, note.detail
            ));
        }
    }
    text.push_str(&engine_spans_line(&phases.steps));
    text.push_str(&format!(
        "  {:<12} {:>5.1}ms  {}\n",
        "gpu_sync",
        phases.sync_ms,
        gpu.sync_line()
    ));
    text.push_str(&format!(
        "  {:<12} {:>5.1}ms  {}\n",
        "gpu_draw",
        phases.render_ms,
        gpu.draw_line()
    ));
    // What the frame changed in the drawn scene (see `scene_changes`).
    text.push_str(&format!(
        "  {:<12}          {}\n",
        "changes",
        gpu.changes.line()
    ));
    // The tables made anew in this frame (see `rebuilds`).
    text.push_str(&format!(
        "  {:<12}          {}\n",
        "rebuilds",
        gpu.rebuilds.line()
    ));
    hitch_file::append(path, text);
}

/// The engine's own slow steps of a hitch frame (ticks, sync and render
/// stages over a millisecond), slowest first, in one line.
fn engine_spans_line(spans: &[(&'static str, f32)]) -> String {
    let mut merged: Vec<(&'static str, f32)> = Vec::new();
    for &(name, ms) in spans {
        match merged.iter_mut().find(|(n, _)| *n == name) {
            Some(m) => m.1 += ms,
            None => merged.push((name, ms)),
        }
    }
    merged.retain(|(_, ms)| *ms >= 1.0);
    if merged.is_empty() {
        return String::new();
    }
    merged.sort_by(|a, b| b.1.total_cmp(&a.1));
    let parts: Vec<String> = merged
        .iter()
        .map(|(name, ms)| format!("{name} {ms:.1}"))
        .collect();
    format!("  {:<12} {}\n", "engine", parts.join(", "))
}

/// Run the engine: opens a window and calls `update` every frame.
pub fn run(
    title: impl Into<String>,
    update: impl FnMut(&mut World, &Frame) -> EngineResult<()> + 'static,
) -> EngineResult<()> {
    run_with(title, EngineLimits::default(), update)
}

/// Run with custom resource limits.
pub fn run_with(
    title: impl Into<String>,
    limits: EngineLimits,
    update: impl FnMut(&mut World, &Frame) -> EngineResult<()> + 'static,
) -> EngineResult<()> {
    run_with_settings(
        title,
        crate::settings::Settings::default().limits(limits),
        update,
    )
}

/// Run with startup settings (window size, quality, MSAA, audio, ...).
pub fn run_with_settings(
    title: impl Into<String>,
    settings: crate::settings::Settings,
    update: impl FnMut(&mut World, &Frame) -> EngineResult<()> + 'static,
) -> EngineResult<()> {
    let title = title.into();
    #[cfg(target_arch = "wasm32")]
    return page::start(move || App::new(title, settings, Box::new(update)));
    #[cfg(not(target_arch = "wasm32"))]
    run_window(title, settings, Box::new(update))
}

#[cfg(not(target_arch = "wasm32"))]
fn run_window(
    title: String,
    settings: crate::settings::Settings,
    update: UpdateFn,
) -> EngineResult<()> {
    // The frame comes first on this machine (see `frame_thread`).
    crate::parallel::frame_thread();
    // A worker's panic stops the run (see `thread_panic`).
    crate::thread_panic::watch();
    // A held console window (a click into it, Ctrl+S) must not stop the
    // game at its next printed line (see `console_relay`).
    // `ENGINE_CONSOLE_RELAY=0` writes to the console directly, as before.
    let _console = crate::env::flag("ENGINE_CONSOLE_RELAY", true)
        .then(crate::console_relay::ConsoleRelay::start)
        .flatten();
    let mut app = App::new(title, settings, update)?;
    let event_loop = EventLoop::new().map_err(EngineError::EventLoopCreation)?;
    event_loop.set_control_flow(ControlFlow::Poll);
    event_loop
        .run_app(&mut app)
        .map_err(EngineError::EventLoopRun)?;
    // Pictures still being written are not cut off by the end of the run.
    app.screenshot_writers.finish();
    if let Some(error) = app.exit_error.take() {
        return Err(error);
    }
    if let Some(result) = app.verify_result.take() {
        return result;
    }
    // The game returned an error: the program ends with it (exit code 1).
    app.game_error.take().map_or(Ok(()), Err)
}

/// Screenshots written on background threads
/// ([`crate::screenshot::Screenshot::in_background`]).
#[derive(Default)]
struct ScreenshotWriters {
    running: Vec<crate::platform::thread::JoinHandle<EngineResult<std::path::PathBuf>>>,
}

impl ScreenshotWriters {
    fn start(&mut self, path: std::path::PathBuf, pixels: crate::screenshot::Pixels) {
        let work = move || pixels.save(&path).map(|()| path);
        match crate::parallel::spawn_background("screenshot", work) {
            Ok(handle) => self.running.push(handle),
            Err(error) => panic!("failed to start the screenshot writer thread: {error}"),
        }
    }

    /// Hand the finished ones to the game.
    fn collect_into(&mut self, world: &mut World) {
        let (done, running) = std::mem::take(&mut self.running)
            .into_iter()
            .partition::<Vec<_>, _>(|h| h.is_finished());
        self.running = running;
        for handle in done {
            let written = handle.join().unwrap_or_else(|_| {
                Err(EngineError::InvalidValue(
                    "the screenshot writer panicked".into(),
                ))
            });
            if let Ok(path) = &written {
                eprintln!("wrote screenshot {}", path.display());
            }
            world.screenshots_written.push(written);
        }
    }

    /// Wait for every picture still being written; report failures.
    #[cfg(not(target_arch = "wasm32"))]
    fn finish(&mut self) {
        for handle in self.running.drain(..) {
            match handle.join() {
                Ok(Ok(path)) => eprintln!("wrote screenshot {}", path.display()),
                Ok(Err(error)) => eprintln!("error: {error}"),
                Err(_) => eprintln!("error: the screenshot writer panicked"),
            }
        }
    }
}

/// Runs the game's callback until it first returns an error. The error is
/// printed to stderr at once (the window shows it too, until it is closed)
/// and kept so `run` can return it.
/// A frame under a loading screen this long (ms) is written to the hitch
/// log all the same.
const LOADING_LOGGED_MS: f32 = 1000.0;
/// The shortest main-thread frame while a loading screen shows the window.
const LOADING_MIN_FRAME: crate::platform::time::Duration =
    crate::platform::time::Duration::from_millis(4);

/// How often the unseen world is drawn while a loading screen shows the window.
const LOADING_WORLD_EVERY: crate::platform::time::Duration =
    crate::platform::time::Duration::from_millis(250);

/// Starts or stops the loading screen's thread as the game asked this frame.
fn apply_loading_request(
    world: &mut World,
    loading: &mut Option<crate::loading_screen::LoadingThread>,
    fade: &mut Option<(crate::loading_screen::LoadingScreen, f32, f32)>,
    seat: Option<&mut DrawSeat>,
    time: f32,
    pixels_per_point: f32,
) -> EngineResult<()> {
    use crate::loading_screen::{LoadingGpu, LoadingRequest, LoadingThread};
    match world.take_loading_request() {
        None => {}
        Some(LoadingRequest::Show(screen)) => {
            *fade = None;
            // A new screen replaces the old one (its thread stops first:
            // one thread at a time presents).
            *loading = None;
            // The frame being drawn is shown first (the meeting point):
            // one thread at a time presents to the window.
            let renderer: &Renderer = seat
                .and_then(DrawSeat::claim)
                .map(|d| &d.renderer)
                .ok_or_else(|| {
                    EngineError::Gpu("show_loading before the window has a renderer".into())
                })?;
            let gpu = LoadingGpu {
                device: renderer.device().clone(),
                queue: renderer.queue().clone(),
                surface: renderer.shared_surface(),
                format: renderer.surface_format(),
            };
            let thread =
                LoadingThread::start(gpu, *screen, time, pixels_per_point).map_err(|e| {
                    EngineError::InvalidValue(format!(
                        "could not start the loading screen's thread: {e}"
                    ))
                })?;
            *loading = Some(thread);
        }
        Some(LoadingRequest::Hide { fade_s }) => {
            if let Some(thread) = loading.take() {
                let screen = thread.stop();
                if fade_s > 0.0 {
                    *fade = Some((screen, time, fade_s));
                }
            }
        }
    }
    Ok(())
}

fn run_callback_until_fatal(
    fatal_error: &mut Option<String>,
    game_error: &mut Option<EngineError>,
    callback: impl FnOnce() -> EngineResult<()>,
) -> bool {
    if fatal_error.is_some() {
        return false;
    }
    match callback() {
        Ok(()) => true,
        Err(error) => {
            let message = format_error_chain(&error);
            eprintln!(
                "error: {message}\nThe game stopped. Close the window (or press Escape) to exit."
            );
            *fatal_error = Some(message);
            *game_error = Some(error);
            false
        }
    }
}

fn format_error_chain(error: &EngineError) -> String {
    let mut message = error.to_string();
    let mut source = std::error::Error::source(error);
    while let Some(error) = source {
        message.push_str("\nCaused by: ");
        message.push_str(&error.to_string());
        source = error.source();
    }
    message
}

/// Enter (either one) with Ctrl or Alt held: the full screen shortcut.
fn is_fullscreen_shortcut(
    key: winit::keyboard::PhysicalKey,
    modifiers: winit::keyboard::ModifiersState,
) -> bool {
    use winit::keyboard::{KeyCode, PhysicalKey};
    matches!(
        key,
        PhysicalKey::Code(KeyCode::Enter | KeyCode::NumpadEnter)
    ) && (modifiers.control_key() || modifiers.alt_key())
}

#[cfg(test)]
mod tests {
    use super::{engine_spans_line, run_callback_until_fatal};

    #[test]
    fn hitch_log_lists_slow_engine_steps_slowest_first() {
        let line = engine_spans_line(&[
            ("tick.lods", 0.4),
            ("sync.meshes", 3.0),
            ("render.world", 9.5),
            ("sync.meshes", 2.5),
        ]);
        assert_eq!(line, "  engine       render.world 9.5, sync.meshes 5.5\n");
        assert_eq!(engine_spans_line(&[("tick.sky", 0.2)]), "");
    }

    #[test]
    #[ignore = "full"]
    fn fullscreen_shortcut_is_ctrl_or_alt_enter_only() {
        use super::is_fullscreen_shortcut;
        use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
        let enter = PhysicalKey::Code(KeyCode::Enter);
        assert!(is_fullscreen_shortcut(enter, ModifiersState::CONTROL));
        assert!(is_fullscreen_shortcut(enter, ModifiersState::ALT));
        assert!(is_fullscreen_shortcut(
            PhysicalKey::Code(KeyCode::NumpadEnter),
            ModifiersState::CONTROL
        ));
        assert!(!is_fullscreen_shortcut(enter, ModifiersState::empty()));
        assert!(!is_fullscreen_shortcut(enter, ModifiersState::SHIFT));
        assert!(!is_fullscreen_shortcut(
            PhysicalKey::Code(KeyCode::KeyF),
            ModifiersState::CONTROL
        ));
    }

    use crate::error::{EngineError, EngineResult};

    #[test]
    fn callback_error_is_persistent_and_callback_never_runs_again() {
        let mut fatal_error = None;
        let mut game_error = None;
        let mut calls = 0_u32;

        assert!(!run_callback_until_fatal(
            &mut fatal_error,
            &mut game_error,
            || {
                calls += 1;
                Err(EngineError::application(std::io::Error::other(
                    "session failed",
                )))
            }
        ));
        assert!(!run_callback_until_fatal(
            &mut fatal_error,
            &mut game_error,
            || {
                calls += 1;
                EngineResult::Ok(())
            }
        ));

        assert_eq!(calls, 1);
        assert_eq!(
            fatal_error.as_deref(),
            Some("application callback failed: session failed\nCaused by: session failed")
        );
        // The first error is kept for `run` to return.
        assert!(matches!(game_error, Some(EngineError::Application { .. })));
    }
}
