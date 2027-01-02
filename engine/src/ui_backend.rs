//! egui-winit + egui-wgpu glue for the engine app loop.

use crate::fast_map::HashMap;
use crate::input::Input;
use crate::played_pointer::PlayedPointer;
use crate::ui::UiFrame;
use egui::{Context, FullOutput, TextureHandle, ViewportId};
use egui_wgpu::{Renderer as EguiRenderer, ScreenDescriptor};
use egui_winit::State as EguiWinitState;
use std::cell::RefCell;
use std::rc::Rc;
use winit::event::WindowEvent;
use winit::window::Window;

/// Surface size in pixels, so egui can scale its tessellated output to the
/// swapchain.
pub struct UiViewport {
    pub width: u32,
    pub height: u32,
}

/// Everything a [`UiBackend::paint`] draws into.
pub struct UiPaintTarget<'a> {
    pub view: &'a wgpu::TextureView,
    pub viewport: UiViewport,
    pub encoder: &'a mut wgpu::CommandEncoder,
}

pub struct UiBackend {
    ctx: Context,
    state: EguiWinitState,
    textures: Rc<RefCell<HashMap<String, TextureHandle>>>,
    escape_pressed: bool,
    /// The pointer a program played last frame, and its events for the next [`Self::run_ui`].
    played: Option<PlayedPointer>,
    played_events: Option<Vec<egui::Event>>,
    /// Turns the frame's shapes into triangles while the world is synced
    /// and drawn (see [`Tessellator`]).
    tessellator: Option<Tessellator>,
}

/// One frame of UI on its way to the screen: what [`UiBackend::hand_over`]
/// makes of egui's output and [`UiPainter`] draws. Plain values, so the
/// frame can be painted on another thread than the one that ran the UI.
pub struct UiDraw {
    triangles: Triangles,
    textures: egui::TexturesDelta,
    pixels_per_point: f32,
}

/// A frame's triangles, made already or still being made.
enum Triangles {
    Made(Vec<egui::ClippedPrimitive>),
    Coming(std::sync::mpsc::Receiver<Vec<egui::ClippedPrimitive>>),
}

impl Triangles {
    fn take(self) -> Vec<egui::ClippedPrimitive> {
        match self {
            Self::Made(triangles) => triangles,
            Self::Coming(from) => from.recv().expect("the UI tessellation thread stopped"),
        }
    }
}

/// The UI's side on the GPU: egui's textures and the pass that draws its
/// triangles. It belongs to whoever draws the frame (see
/// `crate::draw_thread`), apart from the [`UiBackend`], which stays with
/// the window and the game's update.
pub struct UiPainter {
    renderer: EguiRenderer,
    /// Textures egui let go of in the last painted frame. They are freed at
    /// the next paint: freeing destroys the GPU texture at once, and the
    /// frame that still drew it was not submitted yet ("Texture ... has been
    /// destroyed" in `Queue::submit`).
    free_next: Vec<egui::TextureId>,
}

/// One frame's shapes, and where its triangles go.
type TessellateJob = (
    Vec<egui::epaint::ClippedShape>,
    f32,
    std::sync::mpsc::Sender<Vec<egui::ClippedPrimitive>>,
);

/// egui's tessellation (shapes to triangles, a few milliseconds for a full
/// game HUD) on a thread of its own at the frame's priority. The frame
/// hands the shapes over as soon as the game's update has made them, and
/// the triangles are taken when the UI is painted, after syncing and
/// drawing the world: the work overlaps instead of adding to the frame.
/// A next frame's UI waits until the last frame's triangles are made
/// ([`Tessellator::wait`]): egui's fonts may change with a new frame, and
/// the shapes were laid out with the old ones.
struct Tessellator {
    shapes: std::sync::mpsc::Sender<TessellateJob>,
    /// True from a frame's hand-over until its triangles are made.
    busy: std::sync::Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
}

impl Tessellator {
    fn start(ctx: Context) -> std::io::Result<Self> {
        let (shapes, todo) = std::sync::mpsc::channel::<TessellateJob>();
        let busy = std::sync::Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let idle = busy.clone();
        // seam-ok: frame work, at the frame's priority
        crate::platform::thread::Builder::new()
            .name("ui tessellate".into())
            .spawn(move || {
                // Frame work: the frame waits for it, so it runs at the
                // frame's priority, not as background work.
                crate::parallel::frame_thread();
                for (shapes, pixels_per_point, done) in todo {
                    let triangles = ctx.tessellate(shapes, pixels_per_point);
                    *idle.0.lock().unwrap_or_else(|e| e.into_inner()) = false;
                    idle.1.notify_all();
                    // A frame that ended early no longer waits for these.
                    let _ = done.send(triangles);
                }
            })?;
        Ok(Self { shapes, busy })
    }

    /// Hand a frame's shapes over; its triangles arrive at the result.
    fn begin(
        &self,
        shapes: Vec<egui::epaint::ClippedShape>,
        pixels_per_point: f32,
    ) -> std::sync::mpsc::Receiver<Vec<egui::ClippedPrimitive>> {
        let (done, coming) = std::sync::mpsc::channel();
        *self.busy.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.shapes
            .send((shapes, pixels_per_point, done))
            .expect("the UI tessellation thread stopped");
        coming
    }

    /// Wait until the shapes handed over last are triangles. No wait at
    /// all in a frame drawn in step, whose triangles were painted already;
    /// a frame drawn beside the game may still be at it.
    fn wait(&self) {
        let mut busy = self.busy.0.lock().unwrap_or_else(|e| e.into_inner());
        while *busy {
            busy = self.busy.1.wait(busy).unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl UiBackend {
    /// The UI's two halves: the one that takes input and runs the game's
    /// UI code, and the one that paints.
    pub fn new(
        window: &Window,
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
    ) -> (Self, UiPainter) {
        let ctx = Context::default();
        // One pass a frame: the game's UI code runs once per frame (it has
        // effects), so a second, discarded pass would draw nothing.
        ctx.options_mut(|o| o.max_passes = std::num::NonZeroUsize::MIN);
        let state = EguiWinitState::new(
            ctx.clone(),
            ViewportId::ROOT,
            window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let renderer = crate::ui_shader::renderer(device, surface_format);
        let tessellator = Tessellator::start(ctx.clone())
            .map_err(|e| {
                eprintln!("[engine] the UI is tessellated on the main thread: {e}");
            })
            .ok();
        let backend = Self {
            ctx,
            state,
            textures: Rc::new(RefCell::new(HashMap::default())),
            escape_pressed: false,
            played: None,
            played_events: None,
            tessellator,
        };
        let painter = UiPainter {
            renderer,
            free_next: Vec::new(),
        };
        (backend, painter)
    }

    /// Take a frame's output off egui: its shapes start turning into
    /// triangles on the tessellator's thread, and what it asks of the
    /// window (cursor, clipboard) is done. Call it right after
    /// [`Self::run_ui`]; [`UiPainter::paint`] or [`UiPainter::discard`]
    /// takes the result.
    pub fn hand_over(&mut self, window: &Window, full_output: FullOutput) -> UiDraw {
        let FullOutput {
            platform_output,
            textures_delta,
            shapes,
            pixels_per_point,
            ..
        } = full_output;
        self.state.handle_platform_output(window, platform_output);
        let triangles = match &self.tessellator {
            Some(tess) => Triangles::Coming(tess.begin(shapes, pixels_per_point)),
            None => Triangles::Made(self.ctx.tessellate(shapes, pixels_per_point)),
        };
        UiDraw {
            triangles,
            textures: textures_delta,
            pixels_per_point,
        }
    }

    pub fn on_window_event(&mut self, window: &Window, event: &WindowEvent) -> bool {
        if let WindowEvent::KeyboardInput {
            event:
                winit::event::KeyEvent {
                    logical_key: winit::keyboard::Key::Named(winit::keyboard::NamedKey::Escape),
                    state: winit::event::ElementState::Pressed,
                    repeat: false,
                    ..
                },
            ..
        } = event
        {
            self.escape_pressed = true;
        }
        // Tab and the arrow keys move egui's keyboard focus from widget to
        // widget. In a game they are game keys (Tab picks a target, arrows
        // steer): they reach the UI only while a widget already has the
        // keyboard (typing in a field). Otherwise one Tab would hand the
        // keyboard to a button, and the game would get no keys at all.
        if let WindowEvent::KeyboardInput { event: key, .. } = event {
            if focus_key(&key.physical_key) && self.ctx.memory(|m| m.focused()).is_none() {
                return false;
            }
        }
        self.state.on_window_event(window, event).consumed
    }

    /// A pointer the program moves takes the mouse's place, in `input` and in the UI.
    pub fn play_pointer(&mut self, now: Option<PlayedPointer>, input: &mut Input) {
        let scale = self.ctx.pixels_per_point();
        self.played_events = crate::played_pointer::play(&mut self.played, now, input, scale);
    }

    pub fn take_escape_pressed(&mut self) -> bool {
        let v = self.escape_pressed;
        self.escape_pressed = false;
        v
    }

    /// egui's own widgets, or the skinned UI (windows, HUD, buttons), have
    /// the pointer: the game gets no click or wheel this frame.
    pub fn wants_pointer_input(&self) -> bool {
        self.ctx.wants_pointer_input() || crate::ui_skin::pointer_over_ui(&self.ctx)
    }

    pub fn wants_keyboard_input(&self) -> bool {
        self.ctx.wants_keyboard_input()
    }

    /// Run egui for one frame while the caller builds UI via [`UiFrame`].
    pub fn run_ui<R>(
        &mut self,
        window: &Window,
        build: impl FnOnce(&UiFrame) -> R,
    ) -> (R, FullOutput) {
        if let Some(tess) = &self.tessellator {
            tess.wait();
        }
        let mut raw_input = self.state.take_egui_input(window);
        if let Some(played) = self.played_events.take() {
            crate::played_pointer::put(&mut raw_input.events, played);
        }
        let textures = Rc::clone(&self.textures);
        let ctx = self.ctx.clone();
        let mut build = Some(build);
        let mut out = None;
        let full_output = self.ctx.run(raw_input, |_| {
            let ui = UiFrame::new(ctx.clone(), Rc::clone(&textures));
            if let Some(build) = build.take() {
                out = Some(build(&ui));
            }
        });
        // Play this frame's clicks against what it drew, so the next frame
        // knows at once whether the pointer is on the UI.
        crate::ui_skin::finish_input(&self.ctx);
        (out.expect("egui run always invokes closure"), full_output)
    }
}

impl UiPainter {
    /// A frame whose UI is not drawn (a loading screen shows the window):
    /// egui's texture changes still land, so later frames find them.
    pub fn discard(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, ui: UiDraw) {
        for id in self.free_next.drain(..) {
            self.renderer.free_texture(&id);
        }
        for (id, image_delta) in &ui.textures.set {
            self.renderer
                .update_texture(device, queue, *id, image_delta);
        }
        self.free_next.extend(ui.textures.free.iter().copied());
    }

    /// Draw the tessellated UI over `view`.
    ///
    /// Everything a paint needs in one place: target, GPU handles, viewport,
    /// and the frame's UI.
    pub fn paint(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: UiPaintTarget<'_>,
        ui: UiDraw,
    ) {
        let UiPaintTarget {
            view,
            viewport,
            encoder,
        } = target;
        let UiDraw {
            triangles,
            textures,
            pixels_per_point,
        } = ui;
        let tris = triangles.take();

        // The frame that last drew these has been submitted by now.
        for id in self.free_next.drain(..) {
            self.renderer.free_texture(&id);
        }

        for (id, image_delta) in &textures.set {
            self.renderer
                .update_texture(device, queue, *id, image_delta);
        }

        let screen = ScreenDescriptor {
            size_in_pixels: [viewport.width.max(1), viewport.height.max(1)],
            pixels_per_point,
        };

        let _callbacks = self
            .renderer
            .update_buffers(device, queue, encoder, &tris, &screen);

        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            self.renderer
                .render(&mut rpass.forget_lifetime(), &tris, &screen);
        }

        // Freed at the next paint, after this frame is submitted.
        self.free_next.extend(textures.free.iter().copied());
    }
}

/// Keys egui uses to move keyboard focus between widgets.
fn focus_key(key: &winit::keyboard::PhysicalKey) -> bool {
    use winit::keyboard::{KeyCode, PhysicalKey};
    matches!(
        key,
        PhysicalKey::Code(
            KeyCode::Tab
                | KeyCode::ArrowUp
                | KeyCode::ArrowDown
                | KeyCode::ArrowLeft
                | KeyCode::ArrowRight
        )
    )
}

#[cfg(test)]
mod focus_tests {
    use winit::keyboard::{KeyCode, PhysicalKey};

    #[test]
    fn tab_and_arrows_are_focus_keys_and_letters_are_not() {
        for k in [KeyCode::Tab, KeyCode::ArrowUp, KeyCode::ArrowLeft] {
            assert!(super::focus_key(&PhysicalKey::Code(k)));
        }
        for k in [KeyCode::Digit2, KeyCode::KeyQ, KeyCode::Enter] {
            assert!(!super::focus_key(&PhysicalKey::Code(k)));
        }
    }

    /// Why the keys are held back: with no widget focused, one Tab in egui
    /// focuses a button, and egui then wants the keyboard.
    #[test]
    fn one_tab_hands_egui_the_keyboard() {
        let ctx = egui::Context::default();
        let pass = |events: Vec<egui::Event>| {
            let input = egui::RawInput {
                events,
                ..Default::default()
            };
            let _ = ctx.run(input, |ctx| {
                egui::Area::new(egui::Id::new("a")).show(ctx, |ui| {
                    let _ = ui.button("What's new");
                });
            });
        };
        pass(vec![]);
        pass(vec![egui::Event::Key {
            key: egui::Key::Tab,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Default::default(),
        }]);
        pass(vec![]);
        assert!(ctx.wants_keyboard_input());
    }
}
