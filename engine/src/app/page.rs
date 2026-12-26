//! The app in a browser page. Three things differ from a window: nothing
//! may wait (the graphics card is asked for and answers later), a frame
//! runs once per refresh of the screen, and background work gets its time
//! between frames.

use super::App;
use crate::draw_thread::DrawSeat;
use crate::platform::{thread, time::Duration, web};
use crate::render::Renderer;
use crate::{EngineError, EngineResult};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::platform::web::{EventLoopExtWebSys, WindowAttributesExtWebSys};
use winit::window::{Window, WindowAttributes};

/// Time a frame gives to background work.
const BACKGROUND: Duration = Duration::from_millis(6);
/// Frames given to the graphics card and not finished yet. More would only
/// make the picture lag behind the player's hand.
const AHEAD: u32 = 2;

/// Time the renderer's own waiting work gets before the first frame.
const AT_START: Duration = Duration::from_secs(2);

type Made = Rc<RefCell<Option<(Arc<Window>, EngineResult<Renderer>)>>>;

/// The renderer, until it is there.
#[derive(Default)]
pub(super) struct Coming(Made);

impl Coming {
    pub(super) fn ask(&self, window: Arc<Window>, msaa: Option<u32>) {
        let made = self.0.clone();
        web::status("Preparing the graphics card ...");
        wasm_bindgen_futures::spawn_local(async move {
            let renderer = Renderer::new(window.clone(), msaa).await;
            if let Ok(renderer) = &renderer {
                // What it left for later (the water's pipelines): now, or
                // the first frames would wait for them.
                thread::run_waiting(AT_START);
                // The browser compiles beside the page, but an upload before
                // it is done would hold the page until then.
                renderer.pipelines_made().await;
            }
            let wake = window.clone();
            *made.borrow_mut() = Some((window, renderer));
            wake.request_redraw();
        });
    }
}

/// The page's canvas: its `<canvas id="engine">`, or a new one.
pub(super) fn on_canvas(attributes: WindowAttributes) -> WindowAttributes {
    match web::canvas() {
        Some(canvas) => attributes.with_canvas(Some(canvas)),
        None => attributes.with_append(true),
    }
}

/// Starts the program and returns: a page's program runs from its events.
pub(super) fn start(make: impl FnOnce() -> EngineResult<App>) -> EngineResult<()> {
    web::watch_panics();
    web::started();
    crate::parallel::ready();
    web::status("Loading ...");
    let run = make().and_then(|app| {
        let events = EventLoop::new().map_err(EngineError::EventLoopCreation)?;
        events.set_control_flow(ControlFlow::Wait);
        events.spawn_app(app);
        Ok(())
    });
    if let Err(e) = run {
        web::stopped(&e.to_string());
    }
    Ok(())
}

impl App {
    /// The renderer is there: draw from now on.
    pub(super) fn take_renderer(&mut self, event_loop: &ActiveEventLoop) {
        let made = self.coming.0.borrow_mut().take();
        match made {
            Some((window, Ok(mut renderer))) => {
                // The page was laid out meanwhile.
                let size = window.inner_size();
                if size != renderer.size() && size.width > 0 && size.height > 0 {
                    renderer.resize(size);
                }
                self.begin_drawing(window, renderer);
                web::running();
            }
            Some((_, Err(error))) => self.stop_with(event_loop, error),
            None => {}
        }
    }

    /// Between frames.
    pub(super) fn between_frames(&mut self, event_loop: &ActiveEventLoop) {
        self.take_renderer(event_loop);
        thread::run_waiting(BACKGROUND);
        if let (Some(window), true) = (&self.window, self.seat.is_some()) {
            window.request_redraw();
        }
    }

    /// The screen is about to refresh.
    pub(super) fn refresh(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() || event_loop.exiting() {
            return;
        }
        let ahead = |app: &mut Self| {
            let drawer = app.seat.as_mut().and_then(DrawSeat::claim)?;
            Some(drawer.renderer.frames_ahead())
        };
        if ahead(self).is_some_and(|n| n < AHEAD) {
            self.run_frame(event_loop);
            if let Some(drawer) = self.seat.as_mut().and_then(DrawSeat::claim) {
                drawer.renderer.count_frame();
            }
        }
    }

    /// The program ended: say why on the page.
    pub(super) fn say_end(&mut self) {
        match self.exit_error.take().or_else(|| self.game_error.take()) {
            Some(e) => web::stopped(&e.to_string()),
            None => web::status("The program has ended."),
        }
    }
}
