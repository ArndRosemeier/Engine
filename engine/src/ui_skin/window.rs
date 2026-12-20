//! [`SkinUi::window`]: the one way to put a window, a book or a modal
//! question on screen. It does what every window needs, the same way
//! everywhere:
//!
//! - a floor under it, so nothing drawn before it (the HUD, another
//!   window, the world) gets its clicks, hover or wheel;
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
//! Draw windows after the HUD, and the one in front last: drawing order is
//! input order.

use super::pages::Book;
use super::paint::Xf;
use super::ui::{Hit, SkinUi};
use super::widgets::Glyph;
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
    /// A plain glass panel.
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
    pub fn modal(mut self) -> Self {
        self.modal = true;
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

/// What a window did this frame.
#[derive(Clone, Debug)]
pub struct WindowOut {
    /// Its rectangle (design units).
    pub rect: Rect,
    /// The pages, for a book.
    pub book: Option<Book>,
    /// Closed this frame: the close button or Escape.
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
        if w.modal {
            match w.pane {
                Some(pane) => self.dim_around(pane, 0.55),
                None => self.dim(0.55),
            }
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
        let escaped = super::input::with(&self.ctx, |r| {
            r.add_window(w.id, w.modal, w.escape);
            w.escape && r.escape_is(w.id)
        });
        WindowOut {
            rect: w.rect,
            book,
            closed: close.clicked || escaped,
            escaped,
            close,
        }
    }

    /// A window floor under `rect` (design units) with its own id.
    fn floor(&self, id: Id, rect: Rect) {
        let screen = self.screen_rect(rect);
        self.spot(id.with("floor"), super::input::Kind::Floor, |p| {
            screen.contains(p)
        });
    }
}
