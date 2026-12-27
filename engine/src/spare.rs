//! The time a frame has left over for work that can wait.
//!
//! People walking into view, new pictures, the houses of a town ahead: each
//! had a limit of its own, so a frame in which several came together ran
//! late, and one that was late already took on more. Now all of it asks one
//! place, [`SpareTime`]: how many milliseconds may I use? The answer is what
//! the frames before stood idle for anyway (this thread waiting for the
//! drawing or for the graphics card), less what others took in this frame,
//! and nothing once the frame runs later than usual. Whoever gets nothing
//! asks again next frame, and after [`PATIENCE`] frames gets one piece of
//! work done all the same, so nothing waits for ever.
//!
//! A game asks through [`World::spare_ms`] and says what it used with
//! [`World::spend_spare`], or has both done by [`World::when_spare`].

use crate::platform::time::Instant;
use crate::world::World;

/// What a frame gives to work that can wait even when no thread stands idle.
const LEAST_MS: f32 = 1.0;

/// The most a frame gives, however long it stood idle: what is handed over
/// has to be drawn as well.
const MOST_MS: f32 = 4.0;

/// How many frames in a row a piece of work is put off before one of it goes
/// ahead in a frame that has no time.
const PATIENCE: u8 = 3;

/// Room for one piece of work, whatever it takes.
const ONE_PIECE_MS: f32 = 0.01;

/// How long this thread stands idle in a frame, as it usually is. It follows
/// a frame without idle time quickly and an idle one slowly, so one of those
/// gives nothing away.
#[derive(Clone, Copy, Debug, Default)]
struct Idle(f32);

impl Idle {
    fn see(&mut self, ms: f32) {
        let share = if ms < self.0 { 0.3 } else { 0.05 };
        self.0 += (ms - self.0) * share;
    }
}

/// See the module's own words. Change it only through its methods.
#[derive(Debug)]
pub(crate) struct SpareTime {
    /// Without a limit: under a loading screen and in a verify run.
    unlimited: bool,
    frame_began: Instant,
    /// This thread's own work in a frame as it usually is, without what was
    /// done in its spare time. `None` until there was one.
    work_ms: Option<f32>,
    /// How long it stands at the meeting point with the drawing thread, and
    /// how long the drawing waits for the graphics card.
    for_drawing: Idle,
    for_card: Idle,
    /// Before the meeting point time is free up to the first of the two,
    /// after it (the drawing thread waits for this one there) to the second.
    met: bool,
    paced_ms: f32,
    waited_ms: f32,
    spent_ms: f32,
    /// Who was put off, and for how many frames.
    put_off: Vec<(&'static str, u8)>,
}

impl Default for SpareTime {
    fn default() -> Self {
        Self {
            // Until the first frame: whatever is set up before it goes ahead.
            unlimited: true,
            frame_began: Instant::now(),
            work_ms: None,
            for_drawing: Idle::default(),
            for_card: Idle::default(),
            met: false,
            paced_ms: 0.0,
            waited_ms: 0.0,
            spent_ms: 0.0,
            put_off: Vec::new(),
        }
    }
}

impl SpareTime {
    /// A frame begins; `paced_ms` is what this thread just waited for its turn.
    pub(crate) fn begin(&mut self, unlimited: bool, paced_ms: f32) {
        self.unlimited = unlimited;
        self.frame_began = Instant::now();
        self.met = false;
        self.paced_ms = paced_ms;
        self.waited_ms = 0.0;
        self.spent_ms = 0.0;
    }

    /// The meeting point: this thread stood there for `waited_ms`, and the
    /// frame that was drawn waited `card_ms` for the graphics card.
    pub(crate) fn meet(&mut self, waited_ms: f32, card_ms: f32) {
        self.met = true;
        self.waited_ms = waited_ms;
        if !self.unlimited {
            // (What the spare time took was idle time too.)
            let idle = waited_ms.max(card_ms) + self.paced_ms + self.spent_ms;
            self.for_drawing.see(idle);
            self.for_card.see(card_ms + self.paced_ms);
        }
    }

    /// The frame's work on this thread is done. Gives what went into work
    /// that could have waited.
    pub(crate) fn finish(&mut self) -> f32 {
        if !self.unlimited {
            let ms = self.worked_ms() - self.spent_ms;
            let usual = self.work_ms.get_or_insert(ms);
            *usual += (ms - *usual) * 0.1;
        }
        self.spent_ms
    }

    /// How long this thread worked in the frame so far.
    fn worked_ms(&self) -> f32 {
        self.frame_began.elapsed().as_secs_f32() * 1000.0 - self.waited_ms
    }

    /// The milliseconds `work` may use now; 0 means not in this frame.
    pub(crate) fn ask(&mut self, work: &'static str) -> f32 {
        if self.unlimited {
            return f32::INFINITY;
        }
        let worked_ms = self.worked_ms();
        self.ask_at(work, worked_ms)
    }

    fn ask_at(&mut self, work: &'static str, worked_ms: f32) -> f32 {
        let idle = if self.met {
            self.for_card.0.min(self.for_drawing.0)
        } else {
            self.for_drawing.0
        };
        let given = idle.clamp(LEAST_MS, MOST_MS);
        let usual_ms = self.work_ms.unwrap_or(f32::INFINITY);
        let late_ms = (worked_ms - self.spent_ms - usual_ms).max(0.0);
        let left = given - self.spent_ms - late_ms;
        let k = self.put_off.iter().position(|(who, _)| *who == work);
        let k = k.unwrap_or_else(|| {
            self.put_off.push((work, 0));
            self.put_off.len() - 1
        });
        let frames = &mut self.put_off[k].1;
        if left > 0.0 || *frames >= PATIENCE {
            *frames = 0;
            left.max(ONE_PIECE_MS)
        } else {
            *frames += 1;
            0.0
        }
    }

    pub(crate) fn spend(&mut self, ms: f32) {
        self.spent_ms += ms.max(0.0);
    }
}

impl World {
    /// How many milliseconds of this frame `work` may use, for work that can
    /// wait (bringing in the next house, waking the next person). 0 means not
    /// in this frame: ask again in the next one. Do at least one piece when it
    /// is more than 0, stop once the time is up and say what it took with
    /// [`Self::spend_spare`]. All who ask share one budget, `work` is the name
    /// one waits under. Under a loading screen and in verify runs there is no
    /// limit (`f32::INFINITY`).
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # fn demo(world: &mut World, waiting: &mut Vec<Mesh>) -> EngineResult<()> {
    /// // One piece, whatever it takes, in a frame with time for it:
    /// if let Some(next) = waiting.pop() {
    ///     match world.when_spare("crates", |world| world.spawn(next.clone())) {
    ///         Some(spawned) => drop(spawned?),
    ///         None => waiting.push(next), // again next frame
    ///     }
    /// }
    /// # Ok(()) }
    /// ```
    pub fn spare_ms(&mut self, work: &'static str) -> f32 {
        self.spare.ask(work)
    }

    /// Says that work which asked [`Self::spare_ms`] began at `since` and is
    /// done now, so the others get what is left.
    pub fn spend_spare(&mut self, since: Instant) {
        self.spare.spend(since.elapsed().as_secs_f32() * 1000.0);
    }

    /// Does one piece of work that can wait if this frame has the time for
    /// it, else gives `None` (see [`Self::spare_ms`]).
    pub fn when_spare<R>(
        &mut self,
        work: &'static str,
        piece: impl FnOnce(&mut World) -> R,
    ) -> Option<R> {
        if self.spare_ms(work) <= 0.0 {
            return None;
        }
        let began = Instant::now();
        let done = piece(self);
        self.spend_spare(began);
        Some(done)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame of 8 ms of work on this thread that stands idle for so long.
    fn usual(idle_ms: f32, card_ms: f32) -> SpareTime {
        let mut s = SpareTime {
            work_ms: Some(8.0),
            for_drawing: Idle(idle_ms),
            for_card: Idle(card_ms),
            ..SpareTime::default()
        };
        s.begin(false, 0.0);
        s
    }

    #[test]
    fn work_that_can_wait_gets_what_a_frame_has_left_over() {
        let mut s = usual(3.0, 0.0);
        assert_eq!(s.ask_at("houses", 2.0), 3.0);
        // One budget for all who ask.
        s.spend(2.0);
        assert_eq!(s.ask_at("people", 4.0), 1.0);
        s.spend(1.5);
        assert_eq!(s.ask_at("maps", 5.5), 0.0);
        // The drawing waits for this thread after the meeting point: only
        // what the card is late by is free there, and a little always.
        let mut s = usual(3.0, 0.0);
        s.met = true;
        assert_eq!(s.ask_at("maps", 6.0), LEAST_MS);
        // However long everyone waits for the card, a frame takes only so much.
        assert_eq!(usual(20.0, 20.0).ask_at("maps", 6.0), MOST_MS);
    }

    #[test]
    fn a_late_frame_puts_it_off_but_never_for_ever() {
        let mut s = usual(3.0, 0.0);
        for _ in 0..PATIENCE {
            s.begin(false, 0.0);
            assert_eq!(s.ask_at("houses", 13.0), 0.0);
        }
        s.begin(false, 0.0);
        assert_eq!(s.ask_at("houses", 13.0), ONE_PIECE_MS);
        // Each waits for itself.
        assert_eq!(s.ask_at("people", 13.0), 0.0);
        s.begin(false, 0.0);
        assert_eq!(s.ask_at("houses", 13.0), 0.0);
        // Behind a loading screen nothing waits.
        s.begin(true, 0.0);
        assert_eq!(s.ask("houses"), f32::INFINITY);
    }

    #[test]
    fn one_idle_frame_gives_nothing_away() {
        let mut idle = Idle(0.5);
        idle.see(20.0);
        assert!(idle.0 < 2.0);
        idle.0 = 5.0;
        for _ in 0..6 {
            idle.see(0.0);
        }
        assert!(idle.0 < 1.0, "it follows a frame without idle time at once");
    }
}
