//! The menu bar: a slim engraved rail with small glass buttons hanging
//! from it, one per game window (inventory, map, journal, settings...),
//! each with its key under it and a tooltip naming the window and its key.
//! Players who never learn the keys click; the key under each button and
//! in the tooltip teaches them.

use super::paint::{self, Xf};
use super::ui::SkinUi;
use super::widgets::{Glyph, Tooltip};
use egui::{pos2, vec2, Align2, Id, Pos2, Rect, Vec2};
use std::hash::Hash;

/// One button of the menu bar.
#[derive(Clone, Copy, Debug)]
pub struct MenuIcon<'a> {
    /// What the button shows: an image (`Glyph::Image`, relative to the
    /// skin's folder), a letter or a built-in glyph.
    pub glyph: Glyph<'a>,
    /// The window's name, shown in the tooltip ("Map").
    pub name: &'a str,
    /// The key that opens it ("M"), shown under the button and in the
    /// tooltip. Empty: none.
    pub key: &'a str,
    /// The window is open now: the button glows and sits lit.
    pub open: bool,
}

/// What the pointer did on a menu bar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MenuBarHit {
    /// The button clicked this frame.
    pub clicked: Option<usize>,
    /// The button under the pointer.
    pub hovered: Option<usize>,
}

/// A menu bar's measure: where its buttons go.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MenuBarLayout {
    /// Centre of the first button.
    pub first: Pos2,
    /// Distance between button centres.
    pub step: f32,
    /// Button radius.
    pub radius: f32,
}

impl MenuBarLayout {
    /// `n` buttons of `radius` in a row from `left` to `right` (design
    /// units, their centres at height `y`): spaced `radius * 2.7` apart,
    /// closer (down to touching) when the room is short, and centred in
    /// the room when it is long.
    pub fn fit(n: usize, left: f32, right: f32, y: f32, radius: f32) -> MenuBarLayout {
        let room = (right - left).max(0.0);
        let want = radius * 2.7;
        let step = if n > 1 {
            (room - 2.0 * radius).max(0.0) / (n - 1) as f32
        } else {
            want
        }
        .clamp(radius * 2.0, want);
        let width = step * n.saturating_sub(1) as f32;
        let x0 = left + (room - width) * 0.5;
        MenuBarLayout {
            first: pos2(x0, y),
            step,
            radius,
        }
    }

    /// Centre of button `i`.
    pub fn at(&self, i: usize) -> Pos2 {
        self.first + vec2(self.step * i as f32, 0.0)
    }
}

impl SkinUi<'_> {
    /// A menu bar: the rail and its buttons, laid out by `layout`.
    /// Hovering a button shows "Name (Key)"; the key is also printed
    /// under it. Returns what the pointer did.
    pub fn menu_bar(
        &self,
        id: impl Hash,
        layout: &MenuBarLayout,
        icons: &[MenuIcon],
    ) -> MenuBarHit {
        let id = Id::new(("skin-menubar", Id::new(id)));
        let mut out = MenuBarHit::default();
        if icons.is_empty() {
            return out;
        }
        let r = layout.radius.max(8.0);
        let m = self.skin.motion.clone();
        let px = self.px(Xf::IDENTITY);
        // The rail: a thin engraved brass bar above the buttons, a finial
        // at each end.
        let first = layout.at(0);
        let last = layout.at(icons.len() - 1);
        let ry = first.y - r - 3.0;
        let (x0, x1) = (first.x - r * 1.3, last.x + r * 1.3);
        let bar = Rect::from_min_max(pos2(x0, ry - 2.0), pos2(x1, ry + 2.0));
        self.fill(
            Xf::IDENTITY,
            &paint::round_rect(bar.expand(1.0), paint::corners([2.0; 4]), px),
            "iron",
            bar,
            0.8,
            0.0,
        );
        self.fill(
            Xf::IDENTITY,
            &paint::round_rect(bar, paint::corners([2.0; 4]), px),
            "brass",
            bar,
            1.0,
            0.0,
        );
        self.line(
            Xf::IDENTITY,
            &[pos2(x0 + 4.0, ry), pos2(x1 - 4.0, ry)],
            0.8,
            self.skin.rgba("brass_dk"),
            0.9,
        );
        for x in [x0, x1] {
            let c = pos2(x, ry);
            self.fill(
                Xf::IDENTITY,
                &paint::disc(c, 4.5, px),
                "brass",
                Rect::from_center_size(c, Vec2::splat(9.0)),
                1.0,
                0.0,
            );
            self.fill_color(
                Xf::IDENTITY,
                &paint::disc(c, 1.8, px),
                self.skin.rgba("brass_dk"),
                1.0,
            );
        }

        for (i, icon) in icons.iter().enumerate() {
            let c = layout.at(i);
            let bid = id.with(i);
            let xf = Xf::translate(c.x, c.y);
            let hit = self.hit_circle(bid, xf, Pos2::ZERO, r);
            let hov = self.spring(bid.with("hover"), hit.hovered, m.hover);
            let lit = self.spring(bid.with("open"), icon.open, m.hover);
            let press = self.spring(bid.with("press"), hit.pressed, 0.12);
            // The little hanger from the rail.
            self.line(
                Xf::IDENTITY,
                &[pos2(c.x, ry + 2.0), pos2(c.x, c.y - r)],
                1.4,
                self.skin.rgba("brass"),
                0.9,
            );
            self.glow(
                xf,
                pos2(0.0, 2.0),
                r * 0.8,
                r + 8.0,
                [0.0, 0.0, 0.0, 1.0],
                0.35,
            );
            let glow = (0.35 * hov + 0.55 * lit).clamp(0.0, 1.0);
            if glow > 0.01 {
                self.glow(
                    xf,
                    Pos2::ZERO,
                    r,
                    r + 10.0,
                    self.skin.rgba("warm"),
                    glow * 0.6,
                );
            }
            let inner = xf.then(Xf::scale(1.0 - 0.06 * press.clamp(0.0, 1.0)));
            let bx = Rect::from_center_size(Pos2::ZERO, Vec2::splat(r * 2.0));
            self.fill(inner, &paint::disc(Pos2::ZERO, r, px), "iron", bx, 1.0, 0.0);
            self.glyph_at(inner, icon.glyph, r * 0.86, 0.82 + 0.18 * hov.max(lit));
            self.ring_mat(inner, Pos2::ZERO, r - 0.5, 2.2, "brass", 1.0);
            if lit > 0.01 {
                self.ring_line(
                    inner,
                    Pos2::ZERO,
                    r + 2.5,
                    1.2,
                    self.skin.rgba("brass_hi"),
                    lit.clamp(0.0, 1.0),
                );
            }
            if !icon.key.is_empty() {
                self.text(
                    xf,
                    pos2(0.0, r + 3.0),
                    Align2::CENTER_TOP,
                    icon.key,
                    "key",
                    0.75 + 0.25 * hov.max(lit).clamp(0.0, 1.0),
                );
            }
            if hit.hovered {
                out.hovered = Some(i);
            }
            if hit.clicked {
                out.clicked = Some(i);
            }
        }
        if let Some(i) = out.hovered {
            let icon = &icons[i];
            let title = if icon.key.is_empty() {
                icon.name.to_string()
            } else {
                format!("{} ({})", icon.name, icon.key)
            };
            let c = layout.at(i);
            self.tooltip(
                id.with(("tip", i)),
                c + vec2(-r, r + 24.0),
                &Tooltip {
                    title: &title,
                    title_color: None,
                    lines: &[],
                    width: (self.text_width(&title, "tip_title") + 34.0).max(90.0),
                },
            );
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn menu_bar_buttons_fit_their_room() {
        // Plenty of room: the usual spacing, centred.
        let l = MenuBarLayout::fit(4, 0.0, 400.0, 30.0, 16.0);
        assert!((l.step - 16.0 * 2.7).abs() < 1e-4);
        assert!((l.at(0).x + l.at(3).x - 400.0).abs() < 1e-3);
        // Short room: closer, but the outer buttons stay inside.
        let l = MenuBarLayout::fit(8, 100.0, 380.0, 30.0, 16.0);
        assert!(l.step < 16.0 * 2.7);
        assert!(l.at(0).x - 16.0 >= 100.0 - 1e-3 && l.at(7).x + 16.0 <= 380.0 + 1e-3);
        // No room at all: they touch rather than overlap.
        let l = MenuBarLayout::fit(8, 0.0, 10.0, 30.0, 16.0);
        assert!((l.step - 32.0).abs() < 1e-4);
    }
}
