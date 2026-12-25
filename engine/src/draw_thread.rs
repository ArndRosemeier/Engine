//! Who draws a frame: the frame's own thread, or a thread beside it.
//!
//! Everything that draws (the renderer and the UI's painter) is one value,
//! the [`Drawer`], and a [`Seat`] holds it. A frame is drawn in one of two
//! ways:
//!
//! - **In step** ([`Drawer::draw`] on the frame's thread): the game waits
//!   for its picture. Verify and screenshot runs, frames under a loading
//!   screen and frames with a self-check are drawn so, and every frame
//!   while the thread is switched off.
//! - **Beside the game** ([`Seat::send`]): the drawer goes to the drawing
//!   thread with the frame as plain values (its [`View`], its
//!   [`FrameLists`], the UI's triangles) and no reference to the world. The
//!   game computes its next frame meanwhile. The two **meet** once a frame:
//!   [`Seat::claim`] waits until the drawer is back, the game's thread
//!   takes the world's changes into it (the sync phase) and sends it off
//!   again.
//!
//! So one thread at a time has the renderer, by construction: whoever asks
//! the seat for it while a frame is being drawn waits for that frame. There
//! is no lock to forget and nothing shared between the two threads but
//! what the frame carries.

use crate::render::Renderer;
use crate::scene::{FrameLists, Scene};
use crate::ui_backend::{UiDraw, UiPaintTarget, UiPainter, UiViewport};
use crate::view::View;
use crate::world::World;
use std::sync::mpsc::{Receiver, Sender};

/// Everything that draws: the renderer and the UI's painter.
pub(crate) struct Drawer {
    pub renderer: Renderer,
    pub ui: UiPainter,
}

/// One frame to draw beside the game: values only.
pub(crate) struct Frame {
    pub view: View,
    pub lists: FrameLists,
    pub ui: Option<UiDraw>,
}

// What crosses to the drawing thread, checked where it is defined: a field
// that cannot cross (an `Rc`, a raw pointer) fails to compile here.
const _: fn() = || {
    fn crosses_threads<T: Send>() {}
    crosses_threads::<Drawer>();
    crosses_threads::<Frame>();
    crosses_threads::<Drawn>();
};

/// How a frame's draw went.
pub(crate) struct Drawn {
    pub rendered: Result<(), wgpu::SurfaceError>,
    /// From the start of the draw to its end (ms).
    pub ms: f32,
    /// The drawing thread's own CPU time over the draw (ms), where the
    /// system has a clock for it and `timed` asked for it.
    pub on_cpu_ms: Option<f32>,
    /// The frame's lists, back for the next frame to fill (their buffers
    /// are kept). None for a frame drawn in step: its lists never left.
    pub lists: Option<FrameLists>,
}

impl Drawer {
    /// Draw one frame and show it. `world` is given for a frame drawn in
    /// step only, where the renderer's self-checks may compare with it.
    pub(crate) fn draw(
        &mut self,
        world: Option<&World>,
        view: &View,
        lists: &FrameLists,
        ui: Option<UiDraw>,
    ) -> Result<(), wgpu::SurfaceError> {
        let Self {
            renderer,
            ui: painter,
        } = self;
        let size = renderer.size();
        let sc = match world {
            Some(world) => Scene::new(world, view, lists),
            None => Scene::detached(view, lists),
        };
        let mut ui = ui;
        let rendered = renderer.render_with(sc, |device, queue, encoder, target| {
            if let Some(ui) = ui.take() {
                painter.paint(
                    device,
                    queue,
                    UiPaintTarget {
                        view: target,
                        viewport: UiViewport {
                            width: size.width,
                            height: size.height,
                        },
                        encoder,
                    },
                    ui,
                );
            }
        });
        // A frame that ended before its UI was painted (no picture to draw
        // on): egui's texture changes still land.
        if let Some(ui) = ui.take() {
            painter.discard(renderer.device(), renderer.queue(), ui);
        }
        rendered
    }
}

/// The seat of the [`Drawer`]: frames go to the drawing thread with a flag
/// for timing the thread's own CPU clock.
pub(crate) type DrawSeat = Seat<Drawer, (Frame, bool), Drawn>;

impl DrawSeat {
    /// A seat for `drawer`. With `beside` the drawing thread is started; a
    /// system that refuses the thread leaves every frame drawn in step.
    pub(crate) fn for_drawer(drawer: Drawer, beside: bool) -> Self {
        if !beside {
            return Self::alone(drawer);
        }
        let begin = || {
            // Frame work, like the main thread's own.
            crate::parallel::frame_thread();
            crate::parallel::on_draw_thread();
        };
        Self::with_thread("engine draw", drawer, begin, draw_beside)
    }
}

/// One frame on the drawing thread.
fn draw_beside(drawer: &mut Drawer, (frame, timed): (Frame, bool)) -> Drawn {
    let Frame { view, lists, ui } = frame;
    let since = crate::platform::time::Instant::now();
    let cpu = timed.then(crate::cpu_trace::thread_cpu_ms).flatten();
    let rendered = drawer.draw(None, &view, &lists, ui);
    let on_cpu_ms = cpu
        .zip(crate::cpu_trace::thread_cpu_ms())
        .map(|(a, b)| (b - a) as f32);
    Drawn {
        rendered,
        ms: since.elapsed().as_secs_f32() * 1000.0,
        on_cpu_ms,
        lists: Some(lists),
    }
}

/// Where a thing is that two threads take turns with: here, or at work on
/// its thread. `T` is the thing (the [`Drawer`]), `J` a job for it (a
/// frame) and `R` what a job reports back.
///
/// Nothing is shared: the thing itself travels, in a box, with each job
/// and comes back with the job's report. So the borrow checker holds for
/// two threads what it holds for one: whoever has `&mut Seat` has the
/// thing, or waits for it.
pub(crate) struct Seat<T, J, R> {
    here: Option<Box<T>>,
    thread: Option<Thread<T, J, R>>,
    /// The report of the job last done on the thread, until it is taken.
    report: Option<R>,
}

struct Thread<T, J, R> {
    jobs: Sender<(Box<T>, J)>,
    done: Receiver<(Box<T>, R)>,
    handle: Option<crate::platform::thread::JoinHandle<()>>,
}

impl<T: Send + 'static, J: Send + 'static, R: Send + 'static> Seat<T, J, R> {
    /// A seat without a thread: the thing is always here.
    pub(crate) fn alone(thing: T) -> Self {
        Self {
            here: Some(Box::new(thing)),
            thread: None,
            report: None,
        }
    }

    /// A seat with a thread named `name` that runs `begin` once and then
    /// `work` for each job sent. A system that refuses the thread gives a
    /// seat without one.
    pub(crate) fn with_thread(
        name: &str,
        thing: T,
        begin: impl FnOnce() + Send + 'static,
        work: fn(&mut T, J) -> R,
    ) -> Self {
        let (jobs, todo) = std::sync::mpsc::channel::<(Box<T>, J)>();
        let (finished, done) = std::sync::mpsc::channel();
        // seam-ok: the drawing thread itself, at the frame's priority
        let spawned = crate::platform::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                begin();
                for (mut thing, job) in todo {
                    let report = work(&mut thing, job);
                    if finished.send((thing, report)).is_err() {
                        break;
                    }
                }
            });
        let thread = match spawned {
            Ok(handle) => Some(Thread {
                jobs,
                done,
                handle: Some(handle),
            }),
            Err(e) => {
                eprintln!("[engine] no thread '{name}', its work is done in step: {e}");
                None
            }
        };
        Self {
            here: Some(Box::new(thing)),
            thread,
            report: None,
        }
    }

    /// True when jobs can be sent to the thread.
    pub(crate) fn has_thread(&self) -> bool {
        self.thread.is_some()
    }

    /// The thing, once the job it is at (if any) is done: the meeting
    /// point. None when its thread died with it (a panic there:
    /// `crate::thread_panic` has the message).
    pub(crate) fn claim(&mut self) -> Option<&mut T> {
        if self.here.is_none() {
            let (thing, report) = self.thread.as_ref()?.done.recv().ok()?;
            self.here = Some(thing);
            self.report = Some(report);
        }
        self.here.as_deref_mut()
    }

    /// The report of the job last sent, once: call after [`Self::claim`].
    pub(crate) fn take_report(&mut self) -> Option<R> {
        self.report.take()
    }

    /// Have the thread do `job`. The thing must be here ([`Self::claim`]
    /// was called since the last send) and the seat must have its thread.
    pub(crate) fn send(&mut self, job: J) {
        let thread = self.thread.as_ref().expect("a seat with a thread");
        let thing = self
            .here
            .take()
            .expect("the thing is here when a job is sent");
        // A thread that died takes the thing with it; `claim` says so.
        let _ = thread.jobs.send((thing, job));
    }
}

impl<T, J, R> Drop for Seat<T, J, R> {
    fn drop(&mut self) {
        let Some(Thread { jobs, done, handle }) = self.thread.take() else {
            return;
        };
        // The last job is finished, and the thing ends on this thread
        // (the renderer: after its last frame is shown).
        if self.here.is_none() {
            if let Ok((thing, _)) = done.recv() {
                self.here = Some(thing);
            }
        }
        drop(jobs);
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn double(n: &mut Vec<u32>, by: u32) -> usize {
        // Long enough that asking for the thing meanwhile has to wait.
        crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(2));
        n.push(by * 2);
        n.len()
    }

    #[test]
    fn asking_for_the_thing_waits_for_the_job_and_gets_its_report() {
        let mut seat = Seat::with_thread("engine-test-seat", vec![1], || {}, double);
        assert!(seat.has_thread());
        assert!(seat.take_report().is_none(), "no job was sent yet");
        seat.send(4);
        // The meeting point: the job is done by the time the thing is back.
        assert_eq!(seat.claim().map(|v| v.clone()), Some(vec![1, 8]));
        assert_eq!(seat.take_report(), Some(2));
        assert!(seat.take_report().is_none(), "a report is taken once");
        seat.send(5);
        drop(seat); // Waits for the job, then ends the thread.
    }

    #[test]
    fn a_seat_alone_always_has_the_thing() {
        let mut seat: Seat<Vec<u32>, u32, usize> = Seat::alone(vec![3]);
        assert!(!seat.has_thread());
        assert_eq!(seat.claim().map(|v| v.len()), Some(1));
    }

    #[test]
    #[ignore = "full"]
    fn a_job_that_panics_is_said_not_waited_for() {
        fn fail(_: &mut u32, _: ()) {
            panic!("the job failed");
        }
        let mut seat = Seat::with_thread("engine-test-seat-panic", 0u32, || {}, fail);
        seat.send(());
        // The thing died with the thread: the caller hears it at once
        // and stops the run, instead of waiting for ever.
        assert!(seat.claim().is_none());
    }
}
