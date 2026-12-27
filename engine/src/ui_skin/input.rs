//! One input router for every skinned widget, window and HUD part.
//!
//! The skinned UI is drawn in one painter layer, in call order: what is
//! drawn later lies on top. Input follows the same order here, so the
//! picture and the input always agree:
//!
//! - Every clickable spot ([`SkinUi::hit`]) and every window floor
//!   ([`SkinUi::block`]) is recorded with its widget id, in drawing order,
//!   together with whether each pointer position of this frame lies on it.
//! - At the next frame the router plays that frame's pointer events, in
//!   the order they came, against that frame's spots. A press belongs to
//!   the topmost spot under it; a release over the same spot is its click,
//!   however many frames lay between (a stall drops nothing, and there is
//!   no time limit). The wheel goes to the topmost wheel taker under the
//!   pointer, unless a window floor lies over it.
//! - A second click on the same spot within [`DOUBLE_CLICK_S`] seconds,
//!   close to the first, is also its double click (a third starts afresh).
//! - Escape goes to the topmost window that can be closed (a modal one
//!   first), and only to it. [`UiFrame::escape_for_game`] says whether it
//!   was left for the game.
//!
//! Spots are known by their own ids, never by a number handed out per
//! frame, so a HUD part that comes or goes cannot move another widget's
//! input (that was the cause of clicks that sometimes did nothing).

use crate::fast_map::HashSet;
use egui::{Context, Event, Id, PointerButton, Pos2, Vec2};
use std::sync::{Arc, Mutex};

/// How far (screen points) a press may move before it is a drag, not a click.
const DRAG_START: f32 = 6.0;
/// Most seconds between the two clicks of a double click.
pub const DOUBLE_CLICK_S: f64 = 0.4;
/// How far (screen points) the second click of a double click may land from the first.
const DOUBLE_CLICK_DIST: f32 = 8.0;
/// Most pointer positions kept per frame (moves between are dropped).
const MAX_POINTS: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// A widget: takes clicks, hover and drags.
    Widget,
    /// A widget that also takes the wheel (a list, a map). It lies under
    /// the widgets of its window, whatever the drawing order (`target`).
    Wheel,
    /// A window's floor: takes the pointer and the wheel so nothing under
    /// it sees them, and reports nothing.
    Floor,
}

/// How a window shares the screen (see the `window` module).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WindowKind {
    /// Has the screen to itself: one at a time.
    Page,
    /// The same, over whatever is open, until it is answered.
    Modal,
    /// Lives beside the HUD and others.
    Panel,
}

/// A window of one frame.
#[derive(Clone, Copy, Debug)]
struct Shown {
    id: Id,
    kind: WindowKind,
    escape: bool,
}

#[derive(Clone, Debug)]
struct Spot {
    id: Id,
    kind: Kind,
    /// One flag per pointer position of its frame.
    on: u32,
}

#[derive(Clone, Copy, Debug)]
enum Ev {
    Press(usize),
    Release(usize),
    Press2(usize),
    Release2(usize),
    Move(usize),
    Gone,
}

/// The results of one frame, read by the widgets of the next.
#[derive(Clone, Debug, Default)]
struct Out {
    hovered: Option<Id>,
    clicked: HashSet<Id>,
    double_clicked: HashSet<Id>,
    secondary: Option<Id>,
    released: Option<Id>,
    drag_started: Option<Id>,
    wheel: Option<(Id, Vec2)>,
    over: bool,
    /// The button was let go (anywhere).
    let_go: bool,
}

#[derive(Debug, Default)]
pub(crate) struct Router {
    /// The egui pass the spots below belong to.
    pass: Option<u64>,
    spots: Vec<Spot>,
    points: Vec<Pos2>,
    events: Vec<Ev>,
    wheel: Vec2,
    /// Windows of this frame, in drawing order.
    windows: Vec<Shown>,
    /// The windows of the frame before, to route this frame's Escape.
    last_windows: Vec<Shown>,
    /// Pages of the frame before that a newer page takes the place of.
    replaced: Vec<Id>,
    escape_to: Option<Id>,
    escape_pressed: bool,
    /// The spots of this pass were already played (at the end of the pass).
    resolved: bool,
    out: Out,
    /// The spot holding the pressed button, and where it was pressed.
    owner: Option<Id>,
    /// The spot the right button was pressed on.
    owner2: Option<Id>,
    press_at: Option<Pos2>,
    /// The last click that may start a double click: spot, time, place.
    last_click: Option<(Id, f64, Pos2)>,
    /// The egui time of this pass (its events happened then).
    time: f64,
    down: bool,
    dragging: bool,
    /// Ids met twice in one frame: their input is unreliable.
    twice: HashSet<Id>,
    seen: HashSet<Id>,
    warned: HashSet<Id>,
}

/// The router of `ctx` (one per egui context).
pub(crate) fn router(ctx: &Context) -> Arc<Mutex<Router>> {
    ctx.data_mut(|d| {
        d.get_temp_mut_or_insert_with(Id::new("engine_ui_router"), || {
            Arc::new(Mutex::new(Router::default()))
        })
        .clone()
    })
}

/// Runs `f` on the router, brought up to this pass first.
pub(crate) fn with<R>(ctx: &Context, f: impl FnOnce(&mut Router) -> R) -> R {
    let r = router(ctx);
    let mut r = r.lock().unwrap_or_else(|e| e.into_inner());
    r.begin(ctx);
    f(&mut r)
}

impl Router {
    /// Starts this pass: resolves the last one, then reads this one's input.
    fn begin(&mut self, ctx: &Context) {
        let pass = ctx.cumulative_pass_nr();
        if self.pass == Some(pass) {
            return;
        }
        let follows = self.pass.is_some_and(|p| p + 1 == pass);
        if !self.resolved {
            self.resolve();
        }
        self.resolved = false;
        if !follows {
            // Frames without skinned UI lay between: old results are stale.
            self.out = Out::default();
        }
        self.pass = Some(pass);
        let before = std::mem::replace(&mut self.last_windows, std::mem::take(&mut self.windows));
        self.replaced.clear();
        if follows {
            // The newest page stays, the ones it opened over close.
            let pages = || {
                self.last_windows
                    .iter()
                    .filter(|w| w.kind == WindowKind::Page)
            };
            let new = pages().rfind(|w| !before.iter().any(|b| b.id == w.id));
            if let Some(new) = new {
                self.replaced = pages().map(|w| w.id).filter(|id| *id != new.id).collect();
            }
        }
        self.spots.clear();
        self.points.clear();
        self.events.clear();
        self.seen.clear();
        self.wheel = Vec2::ZERO;
        let (events, hover, wheel, escape, time) = ctx.input(|i| {
            (
                i.events.clone(),
                i.pointer.hover_pos(),
                i.raw_scroll_delta,
                i.key_pressed(egui::Key::Escape),
                i.time,
            )
        });
        self.time = time;
        // Escape in a text field only leaves the field.
        let typing = ctx.memory(|m| m.focused().is_some());
        for e in events {
            match e {
                Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    ..
                } => {
                    let k = self.point(pos, true);
                    self.events.push(if pressed {
                        Ev::Press(k)
                    } else {
                        Ev::Release(k)
                    });
                }
                Event::PointerButton {
                    pos,
                    button: PointerButton::Secondary,
                    pressed,
                    ..
                } => {
                    let k = self.point(pos, true);
                    self.events.push(if pressed {
                        Ev::Press2(k)
                    } else {
                        Ev::Release2(k)
                    });
                }
                Event::PointerMoved(pos) => {
                    let k = self.point(pos, false);
                    self.events.push(Ev::Move(k));
                }
                Event::PointerGone => self.events.push(Ev::Gone),
                _ => {}
            }
        }
        if let Some(p) = hover {
            let k = self.point(p, true);
            self.events.push(Ev::Move(k));
        }
        self.wheel = wheel;
        // Escape: the topmost closable window of the frame before.
        self.escape_pressed = escape && !typing;
        self.escape_to = if self.escape_pressed {
            let takers = || self.last_windows.iter().rev().filter(|w| w.escape);
            takers()
                .find(|w| w.kind == WindowKind::Modal)
                .or_else(|| takers().next())
                .map(|w| w.id)
        } else {
            None
        };
    }

    /// Index of a pointer position this frame; moves beyond the cap reuse
    /// the last slot (only the last move matters for hover).
    fn point(&mut self, p: Pos2, keep: bool) -> usize {
        if self.points.len() < MAX_POINTS - 1 || (keep && self.points.len() < MAX_POINTS) {
            self.points.push(p);
            self.points.len() - 1
        } else {
            let k = self.points.len() - 1;
            self.points[k] = p;
            k
        }
    }

    /// The pointer positions to test a new spot against.
    pub(crate) fn points(&self) -> &[Pos2] {
        &self.points
    }

    /// Records a spot of this frame. `on` has bit k set when point k lies on it.
    pub(crate) fn add(&mut self, id: Id, kind: Kind, on: u32) {
        if kind != Kind::Floor && !self.seen.insert(id) && self.warned.insert(id) {
            self.twice.insert(id);
            eprintln!("ui: widget id {id:?} used twice in one frame; give each widget its own id");
        }
        self.spots.push(Spot { id, kind, on });
    }

    /// Records a window of this frame (in drawing order).
    pub(crate) fn add_window(&mut self, id: Id, kind: WindowKind, escape: bool) {
        self.windows.push(Shown { id, kind, escape });
    }

    /// Another page opened over this one: it closes.
    pub(crate) fn replaced(&self, id: Id) -> bool {
        self.replaced.contains(&id)
    }

    /// Forgets the spots so far: a window that takes the screen covers them.
    pub(crate) fn clear_spots(&mut self) {
        self.spots.clear();
    }

    /// A page or a modal window is up, in this frame or the one before.
    pub(crate) fn page_open(&self) -> bool {
        let up = |w: &Shown| w.kind != WindowKind::Panel;
        self.windows.iter().any(up) || self.last_windows.iter().any(up)
    }

    /// How many windows the last frame showed.
    pub(crate) fn windows_open(&self) -> usize {
        self.last_windows.len()
    }

    /// Whether Escape this frame is this window's.
    pub(crate) fn escape_is(&self, id: Id) -> bool {
        self.escape_to == Some(id)
    }

    /// Escape was pressed this frame and a window took it.
    pub(crate) fn escape_taken(&self) -> bool {
        self.escape_to.is_some()
    }

    /// Escape was pressed this frame and no window took it.
    pub(crate) fn escape_for_game(&self) -> bool {
        self.escape_pressed && self.escape_to.is_none()
    }

    fn top(&self, k: usize) -> Option<&Spot> {
        self.spots.iter().rev().find(|s| s.on & (1 << k) != 0)
    }

    /// The spot a press, release or hover at point `k` lands on: the
    /// topmost, except that a wheel area lies under the widgets of its
    /// window wherever it was drawn. A list or page that asks for the wheel
    /// after its buttons (the cheat menu's Library did, over the whole
    /// window) must not swallow their clicks. A floor ends the search, so
    /// what lies under a window is never reached; with no widget there, the
    /// wheel area takes the press itself (a map dragged to pan).
    fn target(&self, k: usize) -> Option<&Spot> {
        let mut wheel = None;
        for s in self.spots.iter().rev().filter(|s| s.on & (1 << k) != 0) {
            match s.kind {
                Kind::Widget => return Some(s),
                Kind::Wheel => {
                    wheel.get_or_insert(s);
                }
                Kind::Floor => return wheel.or(Some(s)),
            }
        }
        wheel
    }

    /// Plays this pass's events now (the engine calls it when the frame's
    /// UI is built), so the game's next frame already knows whether the
    /// pointer is on the UI.
    pub(crate) fn finish(&mut self) {
        if !self.resolved {
            self.resolve();
            self.resolved = true;
        }
    }

    /// Plays the last frame's events against its spots.
    fn resolve(&mut self) {
        let mut out = Out::default();
        let events = std::mem::take(&mut self.events);
        let last = self.points.len().checked_sub(1);
        for ev in &events {
            match *ev {
                Ev::Press(k) => {
                    self.down = true;
                    self.dragging = false;
                    self.press_at = Some(self.points[k]);
                    self.owner = self
                        .target(k)
                        .filter(|s| s.kind != Kind::Floor)
                        .map(|s| s.id);
                }
                Ev::Move(k) => {
                    if let (true, Some(o), Some(at), false) =
                        (self.down, self.owner, self.press_at, self.dragging)
                    {
                        if (self.points[k] - at).length() > DRAG_START {
                            self.dragging = true;
                            out.drag_started = Some(o);
                        }
                    }
                }
                Ev::Release(k) => {
                    let top = self
                        .target(k)
                        .filter(|s| s.kind != Kind::Floor)
                        .map(|s| s.id);
                    if let Some(o) = self.owner {
                        if !self.dragging && top == Some(o) {
                            out.clicked.insert(o);
                            let at = self.points[k];
                            let double = self.last_click.is_some_and(|(id, t, p)| {
                                id == o
                                    && self.time - t <= DOUBLE_CLICK_S
                                    && (at - p).length() <= DOUBLE_CLICK_DIST
                            });
                            if double {
                                out.double_clicked.insert(o);
                                self.last_click = None;
                            } else {
                                self.last_click = Some((o, self.time, at));
                            }
                        }
                    }
                    out.released = top;
                    out.let_go = true;
                    self.down = false;
                    self.dragging = false;
                    self.owner = None;
                    self.press_at = None;
                }
                Ev::Press2(k) => {
                    self.owner2 = self
                        .target(k)
                        .filter(|s| s.kind != Kind::Floor)
                        .map(|s| s.id);
                }
                Ev::Release2(k) => {
                    let top = self
                        .target(k)
                        .filter(|s| s.kind != Kind::Floor)
                        .map(|s| s.id);
                    if self.owner2.is_some() && top == self.owner2 {
                        out.secondary = top;
                    }
                    self.owner2 = None;
                }
                Ev::Gone => {}
            }
        }
        if let Some(k) = last {
            out.over = self.top(k).is_some();
            out.hovered = self
                .target(k)
                .filter(|s| s.kind != Kind::Floor)
                .map(|s| s.id);
            if self.wheel != Vec2::ZERO {
                // Down from the top: widgets do not stop the wheel, a floor does.
                for s in self.spots.iter().rev().filter(|s| s.on & (1 << k) != 0) {
                    match s.kind {
                        Kind::Wheel => {
                            out.wheel = Some((s.id, self.wheel));
                            break;
                        }
                        Kind::Floor => break,
                        Kind::Widget => {}
                    }
                }
            }
        } else {
            out.over = false;
        }
        // A press on nothing that is still held keeps its owner empty.
        self.out = out;
    }

    /// Topmost under the pointer (also while something else is dragged:
    /// a drop target lights up).
    pub(crate) fn hovered(&self, id: Id) -> bool {
        self.out.hovered == Some(id)
    }
    pub(crate) fn secondary_clicked(&self, id: Id) -> bool {
        self.out.secondary == Some(id)
    }
    /// The button was let go in the frame just played.
    pub(crate) fn let_go(&self) -> bool {
        self.out.let_go
    }
    pub(crate) fn clicked(&self, id: Id) -> bool {
        self.out.clicked.contains(&id)
    }
    pub(crate) fn double_clicked(&self, id: Id) -> bool {
        self.out.double_clicked.contains(&id)
    }
    pub(crate) fn pressed(&self, id: Id) -> bool {
        self.down && self.owner == Some(id)
    }
    pub(crate) fn drag_started(&self, id: Id) -> bool {
        self.out.drag_started == Some(id)
    }
    pub(crate) fn released(&self, id: Id) -> bool {
        self.out.released == Some(id)
    }
    pub(crate) fn wheel(&self, id: Id) -> Vec2 {
        match self.out.wheel {
            Some((w, d)) if w == id => d,
            _ => Vec2::ZERO,
        }
    }
    /// The pointer lay on skinned UI at the end of the last frame.
    pub(crate) fn over(&self) -> bool {
        self.out.over || self.owner.is_some()
    }
    /// Whether the last frame had a modal window.
    pub(crate) fn modal(&self) -> bool {
        self.last_windows
            .iter()
            .any(|w| w.kind == WindowKind::Modal)
    }
}

/// Ends the pass of `ctx` (call it after `Context::run`): plays its input
/// (see [`Router::finish`]).
pub(crate) fn finish(ctx: &Context) {
    let r = router(ctx);
    r.lock().unwrap_or_else(|e| e.into_inner()).finish();
}

/// The pointer is over skinned UI (or holds something pressed on it):
/// the game should not take this click or wheel.
pub fn pointer_over_ui(ctx: &Context) -> bool {
    let r = router(ctx);
    let r = r.lock().unwrap_or_else(|e| e.into_inner());
    r.over()
}

#[cfg(test)]
mod tests {
    use crate::ui::UiFrame;
    use crate::ui_skin::{ButtonKind, Hit, SkinUi, UiSkin, Window};
    use egui::{pos2, vec2, Context, Event, Key, PointerButton, Pos2, RawInput, Rect};

    type Draw<'a> = dyn FnMut(&SkinUi, &mut Vec<(&'static str, Hit)>) + 'a;

    struct Rig {
        frame: UiFrame,
        skin: UiSkin,
    }

    impl Rig {
        fn new() -> Rig {
            Rig {
                frame: UiFrame::new(Context::default(), Default::default()),
                skin: UiSkin::moon_glass(),
            }
        }
        /// One frame: `draw` makes the UI in drawing order.
        fn pass(&self, events: Vec<Event>, draw: &mut Draw) -> Vec<(&'static str, Hit)> {
            self.pass_at(None, events, draw)
        }
        /// One frame at egui time `time` (seconds; `None` runs on 1/60 s).
        fn pass_at(
            &self,
            time: Option<f64>,
            events: Vec<Event>,
            draw: &mut Draw,
        ) -> Vec<(&'static str, Hit)> {
            let raw = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0))),
                events,
                time,
                ..Default::default()
            };
            let mut out = vec![];
            let _ = self.frame.ctx().clone().run(raw, |_| {
                draw(&self.frame.skin(&self.skin, 0.0), &mut out);
            });
            out
        }
        fn clicked(&self, events: Vec<Event>, draw: &mut Draw) -> Vec<&'static str> {
            self.pass(events, draw)
                .into_iter()
                .filter(|h| h.1.clicked)
                .map(|h| h.0)
                .collect()
        }
    }

    fn button(p: Pos2, pressed: bool) -> Event {
        Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        }
    }

    fn key(k: Key) -> Event {
        Event::Key {
            key: k,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Default::default(),
        }
    }

    const PANEL: Rect = Rect::from_min_max(pos2(200.0, 100.0), pos2(600.0, 400.0));
    const B: Rect = Rect::from_min_max(pos2(250.0, 150.0), pos2(350.0, 180.0));

    /// A cheat-menu-like window over a HUD whose parts come and go.
    fn menu(hud: usize, out: &mut Vec<(&'static str, Hit)>, ui: &SkinUi) {
        for i in 0..hud {
            let r = Rect::from_min_size(pos2(10.0 + 30.0 * i as f32, 560.0), vec2(20.0, 20.0));
            ui.hit_rect(("hud", i), r);
        }
        if hud % 2 == 1 {
            // A big HUD part under the window (the target astrolabe).
            ui.hit_rect(
                "astrolabe",
                Rect::from_min_size(Pos2::ZERO, vec2(800.0, 500.0)),
            );
        }
        ui.window(Window::titled("menu", PANEL, "Cheats"));
        out.push(("b", ui.button("b", B, "B", ButtonKind::Normal, true)));
    }

    // Arnd: cheat menu buttons sometimes did nothing, some or all, then
    // worked again. Hit areas were egui layers numbered per frame, so a HUD
    // part that came or went moved every later button's layer. Every click
    // must land, whatever the HUD does, however the press and release fall
    // on frames (same frame, next frame, after a stall).
    // Over budget: four click rounds of six egui passes each (one per press/release timing), ~15 ms in debug.
    #[test]
    fn every_click_lands_while_the_hud_changes_under_a_window() {
        clicks_land(4);
    }

    #[test]
    #[ignore = "full"]
    fn every_click_lands_while_the_hud_changes_many_rounds() {
        clicks_land(300);
    }

    fn clicks_land(rounds: usize) {
        let rig = Rig::new();
        let at = B.center();
        let mut seed = 7u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as usize
        };
        for round in 0..rounds {
            // Frames between press and release (3: both in one frame).
            let gap = if rounds <= 4 { round % 4 } else { rnd() % 4 };
            let mut clicks = vec![];
            let mut f = |ev: Vec<Event>, hud: usize| {
                let mut d = |ui: &SkinUi, o: &mut Vec<(&'static str, Hit)>| menu(hud, o, ui);
                clicks.extend(rig.clicked(ev, &mut d));
            };
            f(vec![Event::PointerMoved(at)], rnd() % 5);
            if gap == 3 {
                f(vec![button(at, true), button(at, false)], rnd() % 5);
            } else {
                f(vec![button(at, true)], rnd() % 5);
                for _ in 0..gap {
                    f(vec![], rnd() % 5);
                }
                f(vec![button(at + vec2(2.0, 1.0), false)], rnd() % 5);
            }
            f(vec![], rnd() % 5);
            f(vec![], rnd() % 5);
            assert_eq!(clicks, vec!["b"], "round {round} (gap {gap})");
        }
    }

    // The trade window's close button also opened the map under it.
    #[test]
    fn a_click_goes_only_to_what_is_drawn_on_top() {
        let rig = Rig::new();
        let r = Rect::from_min_size(pos2(100.0, 100.0), vec2(80.0, 40.0));
        let at = r.center();
        for (under_first, top) in [(true, "new"), (false, "old")] {
            let mut d = |ui: &SkinUi, o: &mut Vec<(&'static str, Hit)>| {
                if under_first {
                    o.push(("old", ui.hit_rect("old", r)));
                    ui.block("window", r.expand(10.0));
                    o.push(("new", ui.hit_rect("new", r)));
                } else {
                    o.push(("new", ui.hit_rect("new", r)));
                    o.push(("old", ui.hit_rect("old", r)));
                }
            };
            let mut got = vec![];
            for ev in [
                vec![Event::PointerMoved(at)],
                vec![button(at, true)],
                vec![button(at, false)],
                vec![],
                vec![],
            ] {
                got.extend(rig.clicked(ev, &mut d));
            }
            assert_eq!(got, vec![top]);
        }
    }

    #[test]
    fn press_and_release_must_be_on_the_same_widget() {
        let rig = Rig::new();
        let a = Rect::from_min_size(pos2(10.0, 10.0), vec2(50.0, 30.0));
        let b = Rect::from_min_size(pos2(100.0, 10.0), vec2(50.0, 30.0));
        let mut d = |ui: &SkinUi, o: &mut Vec<(&'static str, Hit)>| {
            o.push(("a", ui.hit_rect("a", a)));
            o.push(("b", ui.hit_rect("b", b)));
        };
        let mut got = vec![];
        for ev in [
            vec![button(a.center(), true)],
            vec![Event::PointerMoved(b.center()), button(b.center(), false)],
            vec![button(pos2(400.0, 400.0), true)],
            vec![button(a.center(), false)],
            vec![],
        ] {
            got.extend(rig.clicked(ev, &mut d));
        }
        assert!(got.is_empty(), "{got:?}");
    }

    // Over budget: several egui passes with a titled window (text layout), ~12 ms in debug.
    #[test]
    fn a_modal_window_blocks_everything_under_it_and_takes_escape_first() {
        let rig = Rig::new();
        let hud = Rect::from_min_size(pos2(10.0, 500.0), vec2(60.0, 40.0));
        let q = Rect::from_min_size(pos2(300.0, 250.0), vec2(200.0, 100.0));
        let ok = Rect::from_min_size(pos2(320.0, 300.0), vec2(60.0, 30.0));
        let mut closed: Vec<&'static str> = vec![];
        let escape_for_game = std::cell::RefCell::new(vec![]);
        let run = |ev: Vec<Event>, modal_open: bool, closed: &mut Vec<&'static str>| {
            let mut d = |ui: &SkinUi, o: &mut Vec<(&'static str, Hit)>| {
                escape_for_game
                    .borrow_mut()
                    .push(rig.frame.escape_for_game());
                o.push(("hud", ui.hit_rect("hud", hud)));
                if ui.window(Window::titled("menu", PANEL, "Menu")).closed {
                    o.push(("menu-closed", Hit::default()));
                }
                if modal_open {
                    let w = ui.window(Window::titled("ask", q, "Sure?").modal());
                    if w.closed {
                        o.push(("ask-closed", Hit::default()));
                    }
                    o.push(("ok", ui.button("ok", ok, "OK", ButtonKind::Primary, true)));
                }
            };
            let hits = rig.pass(ev, &mut d);
            closed.extend(hits.iter().filter(|h| h.0.ends_with("closed")).map(|h| h.0));
            hits.into_iter()
                .filter(|h| h.1.clicked)
                .map(|h| h.0)
                .collect::<Vec<_>>()
        };
        // The HUD is under the modal's dimmed floor: no click.
        let mut got = vec![];
        for ev in [
            vec![button(hud.center(), true)],
            vec![button(hud.center(), false)],
            vec![],
        ] {
            got.extend(run(ev, true, &mut closed));
        }
        assert!(got.is_empty(), "{got:?}");
        // Escape closes the modal question only, then the menu, then is the game's.
        run(vec![key(Key::Escape)], true, &mut closed);
        assert_eq!(closed, vec!["ask-closed"]);
        run(vec![], false, &mut closed);
        run(vec![key(Key::Escape)], false, &mut closed);
        assert_eq!(closed, vec!["ask-closed", "menu-closed"]);
        assert!(!escape_for_game.borrow().iter().any(|e| *e));
    }

    #[test]
    fn escape_with_no_window_is_the_games() {
        let rig = Rig::new();
        let d = |ui: &SkinUi, o: &mut Vec<(&'static str, Hit)>| {
            o.push(("hud", ui.hit_rect("hud", B)));
        };
        let mut seen = (false, true);
        let mut d = |ui: &SkinUi, o: &mut Vec<(&'static str, Hit)>| {
            d(ui, o);
            seen = (rig.frame.escape_for_game(), rig.frame.escape_taken());
        };
        rig.pass(vec![], &mut d);
        rig.pass(vec![key(Key::Escape)], &mut d);
        assert_eq!(seen, (true, false));
    }

    // Over budget: several egui passes with a titled window (text layout), ~12 ms in debug.
    #[test]
    fn the_wheel_goes_to_the_list_under_the_pointer_unless_a_window_covers_it() {
        let rig = Rig::new();
        let list = Rect::from_min_size(pos2(0.0, 0.0), vec2(300.0, 300.0));
        let row = Rect::from_min_size(pos2(10.0, 10.0), vec2(280.0, 30.0));
        let turned = |covered: bool| {
            let mut d = |ui: &SkinUi, o: &mut Vec<(&'static str, Hit)>| {
                o.push(("list", ui.wheel_rect("list", list)));
                o.push(("row", ui.hit_rect("row", row)));
                if covered {
                    ui.window(Window::glass("over", list.shrink(5.0), [6.0; 4]));
                }
            };
            let at = row.center();
            rig.pass(vec![Event::PointerMoved(at)], &mut d);
            rig.pass(
                vec![Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: vec2(0.0, -40.0),
                    modifiers: Default::default(),
                }],
                &mut d,
            );
            let h = rig.pass(vec![], &mut d);
            h[0].1.wheel.y
        };
        assert!(turned(false) != 0.0);
        assert_eq!(turned(true), 0.0);
    }

    // Arnd: after the cheat menu's Library page all its buttons were dead.
    // The page asked for the wheel over the whole window after the tabs and
    // its other buttons were drawn, and the wheel area took their clicks.
    // A wheel area lies under the widgets of its window, wherever it is
    // drawn; with nothing on it, it still takes the press (a map's pan).
    // Over budget: several egui passes with a titled window (text layout), ~12 ms in debug.
    #[test]
    fn a_wheel_area_drawn_after_buttons_never_takes_their_clicks() {
        let rig = Rig::new();
        let mut d = |ui: &SkinUi, o: &mut Vec<(&'static str, Hit)>| {
            ui.hit_rect("hud", Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0)));
            ui.window(Window::titled("menu", PANEL, "Cheats"));
            o.push(("b", ui.button("b", B, "B", ButtonKind::Normal, true)));
            o.push(("page", ui.wheel_rect("page", PANEL)));
        };
        let click = |at: Pos2, d: &mut Draw| {
            rig.pass(vec![Event::PointerMoved(at), button(at, true)], d);
            rig.pass(vec![button(at, false)], d);
            rig.clicked(vec![], d)
        };
        assert_eq!(click(B.center(), &mut d), vec!["b"]);
        // Off the button, on the page: the page, never the HUD under the window.
        assert_eq!(click(pos2(500.0, 350.0), &mut d), vec!["page"]);
        rig.pass(vec![Event::PointerMoved(B.center())], &mut d);
        rig.pass(
            vec![Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: vec2(0.0, -40.0),
                modifiers: Default::default(),
            }],
            &mut d,
        );
        let h = rig.pass(vec![], &mut d);
        assert!(
            h[1].1.wheel.y != 0.0,
            "the wheel over the button still turns the page"
        );
    }

    // The party chat line opens on Enter with the keyboard in it, through
    // the skin's own field (it had its own egui editor for want of this).
    // Over budget: several egui passes with a titled window and a text field (text layout), ~12 ms in debug.
    #[test]
    fn a_field_takes_the_keyboard_when_asked_and_escape_leaves_it() {
        let rig = Rig::new();
        let mut text = String::new();
        let mut step = |focus: bool, events: Vec<Event>| {
            let mut f = false;
            rig.pass(
                events,
                &mut |ui: &SkinUi, _: &mut Vec<(&'static str, Hit)>| {
                    if focus {
                        ui.focus_field("chat");
                    }
                    let r = Rect::from_min_size(pos2(10.0, 10.0), vec2(300.0, 40.0));
                    f = ui.text_field("chat", r, &mut text, "", 40).focused;
                },
            );
            f
        };
        // Asked in the very frame the field first appears (Enter opened it).
        assert!(step(true, vec![]));
        assert!(!step(false, vec![key(Key::Escape)]));
        assert!(!step(false, vec![]));
        assert!(step(true, vec![]));
        assert!(step(false, vec![Event::Text("hi".into())]));
        assert!(!step(false, vec![key(Key::Escape)]));
        assert_eq!(text, "hi");
    }

    // Over budget: several egui passes with a titled window (text layout), ~12 ms in debug.
    #[test]
    fn the_pointer_on_a_window_is_kept_from_the_game() {
        let rig = Rig::new();
        let mut d = |ui: &SkinUi, o: &mut Vec<(&'static str, Hit)>| menu(0, o, ui);
        rig.pass(vec![Event::PointerMoved(pos2(220.0, 380.0))], &mut d);
        super::finish(rig.frame.ctx());
        assert!(rig.frame.pointer_over_ui());
        rig.pass(vec![Event::PointerMoved(pos2(700.0, 450.0))], &mut d);
        super::finish(rig.frame.ctx());
        assert!(!rig.frame.pointer_over_ui());
    }

    #[test]
    fn two_quick_clicks_on_one_spot_are_a_double_click() {
        let rig = Rig::new();
        let a = Rect::from_min_size(pos2(10.0, 10.0), vec2(50.0, 50.0));
        let b = Rect::from_min_size(pos2(200.0, 10.0), vec2(50.0, 50.0));
        let mut d = |ui: &SkinUi, o: &mut Vec<(&'static str, Hit)>| {
            o.push(("a", ui.hit_rect("a", a)));
            o.push(("b", ui.hit_rect("b", b)));
        };
        // Clicks after these pauses (s) on these rects; the double clicks seen.
        let mut t = 100.0;
        let mut doubles = |clicks: &[(f64, Rect)]| {
            let mut got = vec![];
            for &(at, r) in clicks {
                t += at;
                let ev = vec![button(r.center(), true), button(r.center(), false)];
                rig.pass_at(Some(t), ev, &mut d);
                let h = rig.pass_at(Some(t + 0.01), vec![], &mut d);
                got.extend(h.iter().filter(|h| h.1.double_clicked).map(|h| h.0));
                assert!(h.iter().any(|h| h.1.clicked), "every click still counts");
            }
            t += 10.0;
            got
        };
        assert_eq!(doubles(&[(0.0, a), (0.2, a)]), vec!["a"]);
        assert!(doubles(&[(0.0, a), (0.8, a)]).is_empty(), "too slow");
        assert!(doubles(&[(0.0, a), (0.2, b)]).is_empty(), "another spot");
        // A third quick click starts afresh: one double click, not two.
        assert_eq!(doubles(&[(0.0, a), (0.15, a), (0.15, a)]), vec!["a"]);
    }

    #[test]
    fn a_drag_ends_on_the_drop_target_on_top_and_right_clicks_count() {
        let rig = Rig::new();
        let a = Rect::from_min_size(pos2(10.0, 10.0), vec2(50.0, 50.0));
        let b = Rect::from_min_size(pos2(200.0, 10.0), vec2(50.0, 50.0));
        let mut d = |ui: &SkinUi, o: &mut Vec<(&'static str, Hit)>| {
            o.push(("a", ui.hit_rect("a", a)));
            o.push(("b", ui.hit_rect("b", b)));
        };
        let mut all = vec![];
        for ev in [
            vec![button(a.center(), true)],
            vec![Event::PointerMoved(a.center() + vec2(30.0, 0.0))],
            vec![Event::PointerMoved(b.center()), button(b.center(), false)],
            vec![Event::PointerButton {
                pos: b.center(),
                button: PointerButton::Secondary,
                pressed: true,
                modifiers: Default::default(),
            }],
            vec![Event::PointerButton {
                pos: b.center(),
                button: PointerButton::Secondary,
                pressed: false,
                modifiers: Default::default(),
            }],
            vec![],
        ] {
            all.extend(rig.pass(ev, &mut d));
        }
        let names = |f: fn(&Hit) -> bool| {
            all.iter()
                .filter(|h| f(&h.1))
                .map(|h| h.0)
                .collect::<Vec<_>>()
        };
        assert_eq!(names(|h| h.drag_started), vec!["a"]);
        assert_eq!(names(|h| h.released), vec!["b"]);
        assert!(names(|h| h.clicked).is_empty());
        assert_eq!(names(|h| h.secondary_clicked), vec!["b"]);
    }

    /// What a frame of `draw` leaves on screen, as the texts in it.
    fn texts(rig: &Rig, draw: &mut dyn FnMut(&SkinUi)) -> String {
        let raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0))),
            ..Default::default()
        };
        let ctx = rig.frame.ctx().clone();
        let out = ctx.run(raw, |_| draw(&rig.frame.skin(&rig.skin, 0.0)));
        let mut all = vec![];
        for s in &out.shapes {
            if let egui::Shape::Text(t) = &s.shape {
                all.push(t.galley.text().to_string());
            }
        }
        all.join(" ")
    }

    // Arnd: "The power preview often collides with other UI elements."
    // A window that takes the screen leaves nothing of what was drawn before
    // it, seen or clickable; a panel leaves everything, and a question over a
    // page leaves the page.
    // Over budget: several egui passes with text layout, ~12 ms in debug.
    #[test]
    fn nothing_shows_or_clicks_under_a_window_that_takes_the_screen() {
        let rig = Rig::new();
        let at = pos2(60.0, 500.0);
        let hud = Rect::from_center_size(at, vec2(80.0, 40.0));
        let small = Rect::from_min_size(pos2(300.0, 200.0), vec2(200.0, 100.0));
        let page = || Window::titled("page", PANEL, "PAGE");
        for (windows, seen, hud_clicks) in [
            (vec![], "HUD", true),
            (vec![Window::glass("loot", small, [6.0; 4])], "HUD", true),
            (vec![page()], "PAGE", false),
            (
                vec![Window::titled("menu", small, "MENU").modal()],
                "MENU",
                false,
            ),
            (
                vec![page(), Window::titled("menu", small, "MENU").modal()],
                "MENU",
                false,
            ),
            (
                vec![
                    page(),
                    Window::titled("ask", small, "ASK").modal().over_page(),
                ],
                "PAGE ASK",
                false,
            ),
        ] {
            let show = |ui: &SkinUi| {
                ui.label(at, egui::Align2::CENTER_CENTER, "HUD", "body");
                let h = ui.hit_rect("hud", hud);
                for w in &windows {
                    ui.window(w.clone().no_close_button());
                }
                h
            };
            let mut words: Vec<String> = vec![];
            for w in texts(&rig, &mut |ui| _ = show(ui)).split(' ') {
                if !words.iter().any(|x| x == w) {
                    words.push(w.into()); // a title is drawn with its shadow
                }
            }
            assert_eq!(words.join(" ").to_uppercase(), seen);
            let mut d = |ui: &SkinUi, o: &mut Vec<(&'static str, Hit)>| o.push(("hud", show(ui)));
            let mut clicks = rig.clicked(vec![button(at, true), button(at, false)], &mut d);
            clicks.extend(rig.clicked(vec![], &mut d));
            assert_eq!(!clicks.is_empty(), hud_clicks, "{seen}");
        }
    }

    // Two windows open at once (a key pressed while the journal was up) lay
    // over each other. The newest stays, whichever is drawn first.
    // Over budget: several egui passes with titled windows (text layout), ~12 ms in debug.
    #[test]
    fn a_page_that_opens_closes_the_page_before_it() {
        for newest in [0, 1] {
            let rig = Rig::new();
            let mut open = [newest == 1, newest == 0];
            let mut bag = true;
            let mut frame = |open: &mut [bool; 2]| {
                rig.pass(vec![], &mut |ui, _| {
                    bag &= !ui.window(Window::glass("bag", B, [6.0; 4])).closed;
                    for (i, id) in ["inventory", "journal"].into_iter().enumerate() {
                        if open[i] {
                            open[i] = !ui.window(Window::titled(id, PANEL, id)).closed;
                        }
                    }
                });
            };
            frame(&mut open);
            frame(&mut open);
            assert_eq!(open, [newest == 1, newest == 0], "alone it stays");
            open[newest] = true;
            for _ in 0..3 {
                frame(&mut open);
            }
            assert_eq!(open, [newest == 0, newest == 1]);
            assert!(bag, "a panel is no page");
        }
    }

    #[test]
    fn a_widget_id_used_twice_in_a_frame_is_reported() {
        let rig = Rig::new();
        let mut d = |ui: &SkinUi, o: &mut Vec<(&'static str, Hit)>| {
            o.push(("a", ui.hit_rect("same", B)));
            o.push(("b", ui.hit_rect("same", PANEL)));
        };
        rig.pass(vec![], &mut d);
        let twice = super::with(rig.frame.ctx(), |r| r.twice.len());
        assert_eq!(twice, 1);
    }
}
