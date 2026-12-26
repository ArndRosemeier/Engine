//! Sound on a page with threads. The browser takes samples on a thread of
//! its own, a hundred and some at a time (`tools/web_sound.js`). It reads
//! them from a ring in the memory all threads share, and a thread of the
//! program keeps that filled.
//!
//! A browser lets a page make sound only after the player touched it. Until
//! then the thread mixes on in step with the clock and throws it away, so
//! nothing piles up to be heard at once. While the page is hidden (no frame
//! is drawn then) it rests.

use super::thread::{sleep, Builder, JoinHandle};
use super::time::{Duration, Instant};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use wasm_bindgen::prelude::*;

/// Stereo frames a second. The browser fits them to the device.
pub(crate) const RATE: u32 = 48_000;
/// Frames in the ring. A power of two: `read` and `write` count on past it.
const RING: usize = 4096;
/// Frames kept ready (43 ms): more would be heard late, fewer would run out
/// while every core builds the world.
const AHEAD: u32 = 2048;
/// Frames mixed at a time.
const BLOCK: usize = 256;
/// The thread's rest between two looks.
const REST: Duration = Duration::from_millis(4);

/// `state`, as the page sets it.
const SILENT: u32 = 0;
const PLAYING: u32 = 1;
/// Set by the program: the page lets go of the ring.
const OVER: u32 = 3;

/// What `tools/web_sound.js` reads, in this order.
#[repr(C)]
struct Ring {
    state: AtomicU32,
    /// Frames taken by the browser, and frames put in.
    read: AtomicU32,
    write: AtomicU32,
    /// Frames the browser wanted and did not find.
    missed: AtomicU32,
    /// `f32` bits, left and right in turn.
    samples: [AtomicU32; RING * 2],
}

#[wasm_bindgen]
extern "C" {
    /// `engineSound.open` of `tools/web_threads.js`.
    #[wasm_bindgen(js_namespace = engineSound, js_name = open, catch)]
    fn open(memory: JsValue, ring: usize, frames: u32, rate: u32) -> Result<(), JsValue>;
}

/// The page's speakers. Dropping it stops the sound.
#[derive(Debug)]
pub(crate) struct Speaker {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Speaker {
    /// Plays what `fill` puts in (interleaved stereo, all of it).
    pub(crate) fn play(fill: impl FnMut(&mut [f32]) + Send + 'static) -> std::io::Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        let thread = Builder::new()
            .name("engine-audio".into())
            .spawn(move || keep_filled(&stopped, fill))?;
        Ok(Self {
            stop,
            thread: Some(thread),
        })
    }
}

impl Drop for Speaker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn keep_filled(stop: &AtomicBool, mut fill: impl FnMut(&mut [f32])) {
    // Never freed: the browser may read it a moment longer.
    let ring: &'static Ring = Box::leak(Box::new(Ring {
        state: AtomicU32::new(SILENT),
        read: AtomicU32::new(0),
        write: AtomicU32::new(0),
        missed: AtomicU32::new(0),
        samples: [const { AtomicU32::new(0) }; RING * 2],
    }));
    let at = std::ptr::from_ref(ring) as usize;
    if let Err(e) = open(wasm_bindgen::memory(), at, RING as u32, RATE) {
        eprintln!("[engine] no audio output ({e:?}); the game runs silent");
        return;
    }
    let mut block = [0.0f32; BLOCK * 2];
    let mut unheard = Instant::now();
    while !stop.load(Ordering::Relaxed) {
        match ring.state.load(Ordering::Acquire) {
            PLAYING => {
                let mut write = ring.write.load(Ordering::Relaxed);
                while write.wrapping_sub(ring.read.load(Ordering::Acquire)) < AHEAD {
                    fill(&mut block);
                    let from = write as usize % RING * 2;
                    for (to, s) in ring.samples[from..].iter().zip(&block) {
                        to.store(s.to_bits(), Ordering::Relaxed);
                    }
                    write = write.wrapping_add(BLOCK as u32);
                    ring.write.store(write, Ordering::Release);
                }
                unheard = Instant::now();
            }
            SILENT => {
                let step = Duration::from_secs_f64(BLOCK as f64 / f64::from(RATE));
                // (After a long stop: from now on, not all of it.)
                if unheard.elapsed() > Duration::from_millis(500) {
                    unheard = Instant::now();
                }
                while unheard.elapsed() >= step {
                    fill(&mut block);
                    unheard += step;
                }
            }
            _ => unheard = Instant::now(),
        }
        sleep(REST);
    }
    ring.state.store(OVER, Ordering::Release);
}
