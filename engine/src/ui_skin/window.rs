//! [`SkinUi::window`]: the one way to put a window, a book or a modal
//! question on screen. It does what every window needs, the same way
//! everywhere:
//!
//! - it takes the screen: what was drawn before it (the HUD, names over
//!   things, another window) is neither seen nor clicked while it is up, so
//!   a window never collides with anything;
//! - one page at a time: when a page opens, the one that was open is told
//!   `closed`;
//! - a floor under it, so the world gets none of its clicks, hover or wheel;
//! - for a modal one, a dimmed floor over the whole screen as well;
//! - its frame (a titled glass panel, plain glass or an open book) and title;
//! - the round close button at its top right corner;
//! - Escape: it goes to the topmost window only, a modal one first, and
//!   [`crate::ui::UiFrame::escape_for_game`] tells the game when no window
//!   took it.
//!
//! ```ignore
//! if self.open {
//!     let w = ui.window(Window::titled("cheats", rect, "Cheats (Ctrl+Shift+F12)"));
//!     // draw the content in w.rect ...
//!     if w.closed { self.open = false; }
//! }
//! ```
//!
//! Two kinds live beside others instead of taking the screen:
//!
//! - a **panel** ([`Window::glass`], or [`Window::beside`] on any look): a
//!   small thing one uses while playing (loot, a bag). The HUD stays, and the
//!   game finds it a free place;
//! - a **question about the page under it** ([`Window::over_page`] on a modal
//!   window, "Change it?"): that page stays, dimmed.
//!
//! Draw the HUD first, then panels, then pages, and the one in front last:
//! drawing order is input order, and a page clears only what came before it.
//! A hint that is drawn later asks [`SkinUi::page_open`] first.

use super::input::WindowKind;
use super::pages::Book;
use super::paint::Xf;
use super::ui::{Hit, SkinUi};
use super::widgets::Glyph;
use egui::layers::ShapeIdx;
use egui::{vec2, Id, Rect};
use std::hash::Hash;

/// How a window looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WindowLook<'a> {
    /// A glass panel with a centred title (the menu panel).
    Titled(&'a str),
    /// A plain glass panel with these corner radii.
    Glass([f32; 4]),
    /// An open book; `spread` shows both pages.
    Book { spread: bool },
    /// Nothing drawn: the caller draws its own frame (the floor and
    /// Escape still work).
    Bare,
}

/// A window to show this frame (see the module docs).
#[derive(Clone, Debug)]
pub struct Window<'a> {
    pub id: Id,
    /// Where it lies, in design units.
    pub rect: Rect,
    pub look: WindowLook<'a>,
    /// The round close button at the top right.
    pub close_button: bool,
    /// Escape closes it (when it is the topmost such window).
    pub escape: bool,
    /// A modal question: dims and blocks everything under it.
    pub modal: bool,
    /// Lives beside the HUD and other windows (see the module docs).
    pub beside: bool,
    /// Leaves what lies under it on screen (see the module docs).
    pub over_page: bool,
    /// How dark the world (or the page under it) gets, 0 to 1.
    pub dim: f32,
    /// How far the floor reaches beyond `rect` (frame glow, book edges).
    pub margin: f32,
    /// A clear pane inside `rect` (design units) where the scene shows
    /// through: a screen view (`World::set_screen_view`). The modal dim and
    /// the window's glass leave it open; a brass rim goes round it.
    pub pane: Option<Rect>,
}

impl<'a> Window<'a> {
    pub fn new(id: impl Hash, rect: Rect, look: WindowLook<'a>) -> Self {
        let margin = match look {
            WindowLook::Book { .. } => 16.0,
            _ => 0.0,
        };
        Window {
            id: Id::new(("skin-window", Id::new(id))),
            rect,
            look,
            close_button: true,
            escape: true,
            modal: false,
            beside: matches!(look, WindowLook::Glass(_)),
            over_page: false,
            dim: 0.0,
            margin,
            pane: None,
        }
    }
    /// A titled glass panel.
    pub fn titled(id: impl Hash, rect: Rect, title: &'a str) -> Self {
        Self::new(id, rect, WindowLook::Titled(title))
    }
    /// An open book (`spread`: both pages).
    pub fn book(id: impl Hash, rect: Rect, spread: bool) -> Self {
        Self::new(id, rect, WindowLook::Book { spread })
    }
    /// A plain glass panel beside the HUD ([`Window::beside`]).
    pub fn glass(id: impl Hash, rect: Rect, radii: [f32; 4]) -> Self {
        Self::new(id, rect, WindowLook::Glass(radii))
    }
    /// No frame: the caller draws it.
    pub fn bare(id: impl Hash, rect: Rect) -> Self {
        Self::new(id, rect, WindowLook::Bare)
    }
    /// Leave `pane` (design units, inside the window) clear: see [`Window::pane`].
    pub fn pane(mut self, pane: Rect) -> Self {
        self.pane = Some(pane);
        self
    }
    /// Blocks and dims the whole screen until it is answered.
    pub fn modal(mut self) -> Self {
        self.modal = true;
        self.beside = false;
        self.dim = self.dim.max(MODAL_DIM);
        self
    }
    /// A small panel used while playing: the HUD and other windows stay.
    pub fn beside(mut self) -> Self {
        self.beside = true;
        self
    }
    /// A question about the page under it, which stays on screen, dimmed.
    pub fn over_page(mut self) -> Self {
        self.over_page = true;
        self
    }
    /// How dark it gets behind the window. Say it here: a `ui.dim` before the
    /// window is cleared with everything else.
    pub fn dim(mut self, dim: f32) -> Self {
        self.dim = dim;
        self
    }
    pub fn no_close_button(mut self) -> Self {
        self.close_button = false;
        self
    }
    /// Escape leaves it open (a window the game closes another way).
    pub fn no_escape(mut self) -> Self {
        self.escape = false;
        self
    }
    pub fn margin(mut self, m: f32) -> Self {
        self.margin = m;
        self
    }
}

/// How dark a modal window makes what lies behind it.
const MODAL_DIM: f32 = 0.55;

/// What a window did this frame.
#[derive(Clone, Debug)]
pub struct WindowOut {
    /// Its rectangle (design units).
    pub rect: Rect,
    /// The pages, for a book.
    pub book: Option<Book>,
    /// Closed this frame: the close button, Escape, or another page opened.
    pub closed: bool,
    /// Escape was this window's this frame (also in `closed`): a window
    /// that uses Escape for something else first (a key being bound) can
    /// tell it from the close button.
    pub escaped: bool,
    /// The close button alone.
    pub close: Hit,
}

impl SkinUi<'_> {
    /// Shows a window (see the `window` module). Call it before its content.
    pub fn window(&self, w: Window<'_>) -> WindowOut {
        let kind = match (w.modal, w.beside) {
            (true, _) => WindowKind::Modal,
            (_, true) => WindowKind::Panel,
            _ => WindowKind::Page,
        };
        if kind != WindowKind::Panel && !w.over_page {
            self.clear_screen();
        }
        if w.dim > 0.0 {
            match w.pane {
                Some(pane) => self.dim_around(pane, w.dim),
                None => self.dim(w.dim),
            }
        }
        if w.modal {
            let all = Rect::from_min_size(egui::Pos2::ZERO, self.size()).expand(8.0);
            self.floor(w.id.with("modal"), all);
        }
        self.floor(w.id, w.rect.expand(w.margin));
        let mut book = None;
        match w.look {
            WindowLook::Titled(t) => self.titled_panel_in(w.rect, t, w.pane),
            WindowLook::Glass(r) => {
                self.panel_in_with(Xf::IDENTITY, w.rect, r, "glass", "brass", 1.0, w.pane)
            }
            WindowLook::Book { spread } => book = Some(self.book(w.id, w.rect, spread)),
            WindowLook::Bare => {}
        }
        let close = if w.close_button {
            self.round_button(
                w.id.with("close"),
                w.rect.right_top() + vec2(-6.0, 6.0),
                18.0,
                Glyph::Close,
                "",
            )
        } else {
            Hit::default()
        };
        let (escaped, replaced) = super::input::with(&self.ctx, |r| {
            r.add_window(w.id, kind, w.escape);
            (w.escape && r.escape_is(w.id), r.replaced(w.id))
        });
        WindowOut {
            rect: w.rect,
            book,
            closed: close.clicked || escaped || replaced,
            escaped,
            close,
        }
    }

    /// A page or a modal window is on screen (this frame so far, or the one
    /// before): a hint or a HUD part drawn after the windows stays away.
    pub fn page_open(&self) -> bool {
        super::input::with(&self.ctx, |r| r.page_open())
    }

    /// Takes back everything the UI drew this frame, and its clicks.
    fn clear_screen(&self) {
        let hud = crate::hud::hud_layer();
        self.ctx.graphics_mut(|g| {
            for layer in [self.painter.layer_id(), self.top.layer_id(), hud] {
                let list = g.entry(layer);
                for i in 0..list.next_idx().0 {
                    list.reset_shape(ShapeIdx(i));
                }
            }
        });
        super::input::with(&self.ctx, |r| r.clear_spots());
    }

    /// A window floor under `rect` (design units) with its own id.
    fn floor(&self, id: Id, rect: Rect) {
        let screen = self.screen_rect(rect);
        self.spot(id.with("floor"), super::input::Kind::Floor, |p| {
            screen.contains(p)
        });
    }
}
