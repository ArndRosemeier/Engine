//! egui-winit + egui-wgpu glue for the engine app loop.

use crate::ui::UiFrame;
use egui::{Context, FullOutput, TextureHandle, ViewportId};
use egui_wgpu::{Renderer as EguiRenderer, ScreenDescriptor};
use egui_winit::State as EguiWinitState;
use std::cell::RefCell;
use std::collections::HashMap;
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
    renderer: EguiRenderer,
    textures: Rc<RefCell<HashMap<String, TextureHandle>>>,
    escape_pressed: bool,
    /// Textures egui let go of in the last painted frame. They are freed at
    /// the next paint: freeing destroys the GPU texture at once, and the
    /// frame that still drew it was not submitted yet ("Texture ... has been
    /// destroyed" in `Queue::submit`).
    free_next: Vec<egui::TextureId>,
    /// Turns the frame's shapes into triangles while the world is synced
    /// and drawn (see [`Tessellator`]).
    tessellator: Option<Tessellator>,
    /// A frame's shapes are with the tessellator: its triangles come next.
    tessellating: bool,
}

/// egui's tessellation (shapes to triangles, a few milliseconds for a full
/// game HUD) on a thread of its own at the frame's priority. The frame
/// hands the shapes over as soon as the game's update has made them, and
/// takes the triangles when it paints the UI, after syncing and drawing the
/// world: the work overlaps instead of adding to the main thread's frame.
/// Nothing on the main thread uses egui's context between the two (the
/// tessellation holds it).
struct Tessellator {
    shapes: std::sync::mpsc::Sender<(Vec<egui::epaint::ClippedShape>, f32)>,
    triangles: std::sync::mpsc::Receiver<Vec<egui::ClippedPrimitive>>,
}

impl Tessellator {
    fn start(ctx: Context) -> std::io::Result<Self> {
        let (shapes, todo) = std::sync::mpsc::channel::<(Vec<egui::epaint::ClippedShape>, f32)>();
        let (done, triangles) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("ui tessellate".into())
            .spawn(move || {
                // Frame work: the frame waits for it, so it runs at the
                // frame's priority, not as background work.
                crate::parallel::frame_thread_priority();
                for (shapes, pixels_per_point) in todo {
                    if done.send(ctx.tessellate(shapes, pixels_per_point)).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self { shapes, triangles })
    }
}

impl UiBackend {
    pub fn new(
        window: &Window,
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
    ) -> Self {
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
        let renderer = EguiRenderer::new(device, surface_format, None, 1, false);
        let tessellator = Tessellator::start(ctx.clone())
            .map_err(|e| {
                eprintln!("[engine] the UI is tessellated on the main thread: {e}");
            })
            .ok();
        Self {
            ctx,
            state,
            renderer,
            textures: Rc::new(RefCell::new(HashMap::new())),
            escape_pressed: false,
            free_next: Vec::new(),
            tessellator,
            tessellating: false,
        }
    }

    /// Start turning this frame's shapes into triangles on the tessellator's
    /// thread. Call it right after [`Self::run_ui`]; [`Self::paint`] or
    /// [`Self::discard`] takes the result. Until then nothing may use the
    /// egui context.
    pub fn begin_tessellation(&mut self, full_output: &mut FullOutput) {
        if self.tessellating {
            // A frame that ended early never took its triangles.
            let mut stale = FullOutput::default();
            let _ = self.triangles(&mut stale);
        }
        let Some(tess) = &self.tessellator else {
            return;
        };
        let shapes = std::mem::take(&mut full_output.shapes);
        tess.shapes
            .send((shapes, full_output.pixels_per_point))
            .expect("the UI tessellation thread stopped");
        self.tessellating = true;
    }

    /// This frame's triangles: from the tessellator when it has the shapes,
    /// otherwise made here.
    fn triangles(&mut self, full_output: &mut FullOutput) -> Vec<egui::ClippedPrimitive> {
        if std::mem::take(&mut self.tessellating) {
            let tess = self
                .tessellator
                .as_ref()
                .expect("tessellating needs the thread");
            return tess
                .triangles
                .recv()
                .expect("the UI tessellation thread stopped");
        }
        let shapes = std::mem::take(&mut full_output.shapes);
        self.ctx.tessellate(shapes, full_output.pixels_per_point)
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
        let raw_input = self.state.take_egui_input(window);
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

    /// A frame whose UI is not drawn (a loading screen shows the window):
    /// egui's texture changes still land, so later frames find them.
    pub fn discard(
        &mut self,
        window: &Window,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut full_output: FullOutput,
    ) {
        // The tessellator's triangles are not drawn, but taken, so the next
        // frame gets its own.
        if self.tessellating {
            let _ = self.triangles(&mut full_output);
        }
        self.state
            .handle_platform_output(window, full_output.platform_output);
        for id in self.free_next.drain(..) {
            self.renderer.free_texture(&id);
        }
        for (id, image_delta) in &full_output.textures_delta.set {
            self.renderer
                .update_texture(device, queue, *id, image_delta);
        }
        self.free_next
            .extend(full_output.textures_delta.free.iter().copied());
    }

    /// Draw the tessellated UI over `view`.
    ///
    /// Everything a paint needs in one place: target, GPU handles, viewport,
    /// and egui's frame output.
    pub fn paint(
        &mut self,
        window: &Window,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: UiPaintTarget<'_>,
        mut full_output: FullOutput,
    ) {
        let UiPaintTarget {
            view,
            viewport,
            encoder,
        } = target;
        let pixels_per_point = full_output.pixels_per_point;
        let tris = self.triangles(&mut full_output);
        self.state
            .handle_platform_output(window, full_output.platform_output);

        // The frame that last drew these has been submitted by now.
        for id in self.free_next.drain(..) {
            self.renderer.free_texture(&id);
        }

        for (id, image_delta) in &full_output.textures_delta.set {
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
        self.free_next
            .extend(full_output.textures_delta.free.iter().copied());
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
