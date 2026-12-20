//! Menu widgets for front-end screens (a main menu, character select and
//! creation, a pause menu, options): buttons, sliders, a row of choices,
//! colour swatches, a text field, medallions and cards. They use the same
//! skin as the HUD (materials, text styles, motion), so a game's menus and
//! HUD look like one thing. Positions and sizes are in design units.

use super::paint::{self, Xf};
use super::ui::{rgbaf, Hit, SkinUi};
use super::widgets::{rr_outline, Glyph};
use egui::{pos2, vec2, Align2, Color32, Id, Pos2, Rect, Vec2};
use std::hash::Hash;

/// How loud a button is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ButtonKind {
    /// Brass edge on dark glass.
    #[default]
    Normal,
    /// The one main action of a screen (Begin, Enter world): warm and lit.
    Primary,
    /// Deleting or leaving: a red edge.
    Danger,
}

/// What a text field did this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FieldHit {
    pub changed: bool,
    /// Enter was pressed in it.
    pub submitted: bool,
    pub focused: bool,
}

impl SkinUi<'_> {
    fn rect_hit(&self, id: Id, rect: Rect) -> (Hit, ()) {
        self.hit(id, Xf::IDENTITY, rect, |p| rect.contains(p))
    }

    /// A button: a pane with a label. `enabled == false` greys it and
    /// never reports a click.
    pub fn button(
        &self,
        id: impl Hash,
        rect: Rect,
        label: &str,
        kind: ButtonKind,
        enabled: bool,
    ) -> Hit {
        let id = Id::new(("skin-menu-button", Id::new(id)));
        let m = self.skin.motion.clone();
        let mut hit = self.rect_hit(id, rect).0;
        if !enabled {
            hit = Hit::default();
        }
        let hov = self.spring(id.with("hover"), hit.hovered, m.hover);
        let press = self
            .spring(id.with("press"), hit.pressed, 0.12)
            .clamp(0.0, 1.0);
        let r = (rect.height() * 0.22).min(10.0);
        let radii = [r; 4];
        let a = if enabled { 1.0 } else { 0.45 };
        let rect_d = rect.translate(vec2(0.0, press * 1.5));
        let (fill, edge, style) = match kind {
            ButtonKind::Primary => ("button_primary", "brass_hi", "button_primary"),
            ButtonKind::Danger => ("glass_dark", "bad", "button"),
            ButtonKind::Normal => ("glass_dark", "brass", "button"),
        };
        if hov > 0.01 && enabled {
            let glow = if kind == ButtonKind::Danger {
                "bad"
            } else {
                "warm"
            };
            for i in 1..=4 {
                let e = i as f32 * 3.0;
                let g = paint::round_rect(
                    rect_d.expand(e),
                    paint::corners(radii.map(|x| x + e)),
                    self.px(Xf::IDENTITY),
                );
                self.fill_color(Xf::IDENTITY, &g, self.skin.rgba(glow), 0.05 * hov);
            }
        }
        self.panel_in(Xf::IDENTITY, rect_d, radii, fill, edge, a);
        // A brass rule inside the edge, brighter on hover.
        let inner = rr_outline(rect_d.shrink(3.5), radii.map(|x| (x - 3.5).max(0.0)));
        self.line(
            Xf::IDENTITY,
            &inner,
            1.0,
            self.skin.rgba(edge),
            (0.25 + 0.45 * hov) * a,
        );
        self.text(
            Xf::IDENTITY,
            rect_d.center(),
            Align2::CENTER_CENTER,
            label,
            style,
            a,
        );
        hit
    }

    /// A labelled slider on a brass track: the label left above, `value_text`
    /// (what the value means: "1.72 m", "Heavy") right above, the track
    /// below. Drag or click to set `value` inside `range`; returns whether it
    /// changed. The knob glides, so a value set by code (Random) moves visibly.
    pub fn slider(
        &self,
        id: impl Hash,
        rect: Rect,
        label: &str,
        value_text: &str,
        value: &mut f32,
        range: std::ops::RangeInclusive<f32>,
    ) -> bool {
        let id = Id::new(("skin-menu-slider", Id::new(id)));
        let (lo, hi) = (*range.start(), *range.end());
        let span = (hi - lo).max(1e-6);
        let top = rect.min.y;
        self.text(
            Xf::IDENTITY,
            pos2(rect.min.x, top),
            Align2::LEFT_TOP,
            label,
            "caption",
            1.0,
        );
        self.text(
            Xf::IDENTITY,
            pos2(rect.max.x, top),
            Align2::RIGHT_TOP,
            value_text,
            "value",
            1.0,
        );
        let ty = rect.max.y - 9.0;
        let track = Rect::from_min_max(pos2(rect.min.x, ty - 2.5), pos2(rect.max.x, ty + 2.5));
        let hit_rect = Rect::from_min_max(
            pos2(rect.min.x - 8.0, ty - 12.0),
            pos2(rect.max.x + 8.0, ty + 12.0),
        );
        let (hit, ()) = self.rect_hit(id, hit_rect);
        let mut changed = false;
        if hit.pressed {
            if let Some(p) = self.ctx.input(|i| i.pointer.latest_pos()) {
                let local = self.stage.invert(p);
                let k = ((local.x - track.min.x) / track.width().max(1.0)).clamp(0.0, 1.0);
                let v = lo + k * span;
                if (v - *value).abs() > 1e-6 {
                    *value = v;
                    changed = true;
                }
            }
        }
        let k = ((*value - lo) / span).clamp(0.0, 1.0);
        let shown = self.glide(id.with("knob"), k, 0.18);
        let px = self.px(Xf::IDENTITY);
        self.fill(
            Xf::IDENTITY,
            &paint::round_rect(track, paint::corners([2.5; 4]), px),
            "track",
            track,
            1.0,
            0.0,
        );
        let filled = Rect::from_min_max(
            track.min,
            pos2(track.min.x + track.width() * shown, track.max.y),
        );
        if filled.width() > 0.5 {
            self.fill(
                Xf::IDENTITY,
                &paint::round_rect(filled, paint::corners([2.5; 4]), px),
                "brass",
                filled,
                0.85,
                0.0,
            );
        }
        let hov = self.spring(id.with("hover"), hit.hovered || hit.pressed, 0.2);
        let c = pos2(track.min.x + track.width() * shown, ty);
        if hov > 0.01 {
            self.glow(
                Xf::IDENTITY,
                c,
                6.0,
                18.0,
                self.skin.rgba("warm"),
                0.35 * hov,
            );
        }
        self.fill(
            Xf::IDENTITY,
            &paint::disc(c, 8.0, px),
            "iron",
            Rect::from_center_size(c, Vec2::splat(16.0)),
            1.0,
            0.0,
        );
        self.ring_mat(Xf::IDENTITY, c, 7.0, 2.5, "brass", 1.0);
        self.fill_color(
            Xf::IDENTITY,
            &paint::disc(c, 2.5, px),
            self.skin.rgba("moon"),
            0.6 + 0.4 * hov,
        );
        changed
    }

    /// A row of choices in one brass bar (Woman | Man, Low | High). Returns
    /// whether the choice changed.
    pub fn choice(
        &self,
        id: impl Hash,
        rect: Rect,
        options: &[&str],
        selected: &mut usize,
    ) -> bool {
        let id = Id::new(("skin-menu-choice", Id::new(id)));
        let n = options.len().max(1);
        let w = rect.width() / n as f32;
        let r = (rect.height() * 0.5).min(14.0);
        self.panel_in(Xf::IDENTITY, rect, [r; 4], "glass_dark", "brass", 1.0);
        let pick = self.glide(id.with("pick"), *selected as f32, 0.2);
        let lit = Rect::from_min_size(
            pos2(rect.min.x + pick * w, rect.min.y),
            vec2(w, rect.height()),
        )
        .shrink(3.0);
        let px = self.px(Xf::IDENTITY);
        self.fill(
            Xf::IDENTITY,
            &paint::round_rect(lit, paint::corners([(r - 3.0).max(2.0); 4]), px),
            "button_primary",
            lit,
            0.9,
            0.0,
        );
        let mut changed = false;
        for (i, o) in options.iter().enumerate() {
            let cell = Rect::from_min_size(
                pos2(rect.min.x + i as f32 * w, rect.min.y),
                vec2(w, rect.height()),
            );
            let hit = self.rect_hit(id.with(i), cell).0;
            if hit.clicked && *selected != i {
                *selected = i;
                changed = true;
            }
            let style = if i == *selected {
                "button_primary_small"
            } else {
                "button"
            };
            let a = if hit.hovered || i == *selected {
                1.0
            } else {
                0.75
            };
            self.text(
                Xf::IDENTITY,
                cell.center(),
                Align2::CENTER_CENTER,
                o,
                style,
                a,
            );
        }
        changed
    }

    /// A round colour swatch in a brass ring; the selected one gets a lit ring.
    pub fn swatch(
        &self,
        id: impl Hash,
        at: Pos2,
        radius: f32,
        color: Color32,
        selected: bool,
    ) -> Hit {
        let id = Id::new(("skin-menu-swatch", Id::new(id)));
        let hit = self.hit_circle(id, Xf::IDENTITY, at, radius + 3.0);
        let hov = self.spring(id.with("hover"), hit.hovered, 0.2);
        let on = self.spring(id.with("on"), selected, 0.25);
        let px = self.px(Xf::IDENTITY);
        if on > 0.01 {
            self.glow(
                Xf::IDENTITY,
                at,
                radius,
                radius + 12.0,
                self.skin.rgba("warm"),
                0.45 * on,
            );
        }
        self.fill_color(
            Xf::IDENTITY,
            &paint::disc(at, radius, px),
            rgbaf(color),
            1.0,
        );
        // A little shine on the top left, so it reads as enamel.
        self.glow(
            Xf::IDENTITY,
            at + vec2(-radius * 0.3, -radius * 0.35),
            0.0,
            radius * 0.55,
            [1.0; 4],
            0.18,
        );
        self.ring_mat(
            Xf::IDENTITY,
            at,
            radius + 1.0,
            2.0 + 1.0 * (hov + on).min(1.0),
            "brass",
            1.0,
        );
        if on > 0.01 {
            self.ring_line(
                Xf::IDENTITY,
                at,
                radius + 5.5,
                1.5,
                self.skin.rgba("brass_hi"),
                on,
            );
        }
        hit
    }

    /// Puts the keyboard into the [`SkinUi::text_field`] of this `id` (a chat
    /// line opened by Enter). Call it before the field, in the frame it opens.
    pub fn focus_field(&self, id: impl Hash) {
        // Kept for the field, which takes it after its editor is made: a
        // request made before would be dropped by egui in the first frame
        // of the field's layer (a sizing pass, where nothing takes focus).
        let want = Self::field_id(id).with("want-focus");
        self.ctx.data_mut(|d| d.insert_temp(want, true));
    }

    fn field_id(id: impl Hash) -> Id {
        Id::new(("skin-menu-field", Id::new(id)))
    }

    /// A one-line text field on dark glass. `max_chars` caps the length;
    /// `hint` shows while it is empty. Escape or Enter leaves it.
    pub fn text_field(
        &self,
        id: impl Hash,
        rect: Rect,
        text: &mut String,
        hint: &str,
        max_chars: usize,
    ) -> FieldHit {
        let id = Self::field_id(id);
        let r = (rect.height() * 0.25).min(10.0);
        let focused_before = self.ctx.memory(|m| m.has_focus(id.with("edit")));
        let f = self.spring(id.with("focus"), focused_before, 0.2);
        if f > 0.01 {
            for i in 1..=3 {
                let e = i as f32 * 3.0;
                let g = paint::round_rect(
                    rect.expand(e),
                    paint::corners([r + e; 4]),
                    self.px(Xf::IDENTITY),
                );
                self.fill_color(Xf::IDENTITY, &g, self.skin.rgba("glass"), 0.04 * f);
            }
        }
        self.panel_in(
            Xf::IDENTITY,
            rect,
            [r; 4],
            "glass_dark",
            if focused_before { "brass_hi" } else { "brass" },
            1.0,
        );
        let st = self.skin.text_style("field");
        let pad = 14.0;
        let inner = Rect::from_min_max(
            pos2(rect.min.x + pad, rect.min.y),
            pos2(rect.max.x - pad, rect.max.y),
        );
        if text.is_empty() && !hint.is_empty() {
            self.text(
                Xf::IDENTITY,
                pos2(inner.min.x, inner.center().y),
                Align2::LEFT_CENTER,
                hint,
                "field_hint",
                1.0,
            );
        }
        let sx = self.to_screen(Xf::IDENTITY);
        let font = self.font(&st, Xf::IDENTITY);
        let line = font.size * 1.3;
        let screen_min = sx.apply(pos2(inner.min.x, inner.center().y)) - vec2(0.0, line * 0.5);
        let size = vec2(inner.width() * sx.s, line);
        let colour = paint::to_color32(st.color, 1.0);
        // Above the skin's own layer (the pane is drawn there), as the dragged item is.
        let out = egui::Area::new(id.with("area"))
            .order(egui::Order::Tooltip)
            .fixed_pos(screen_min)
            .constrain(false)
            .fade_in(false)
            .show(&self.ctx, |ui| {
                ui.set_min_size(size);
                let edit = egui::TextEdit::singleline(text)
                    .id(id.with("edit"))
                    .frame(false)
                    .font(font)
                    .text_color(colour)
                    .char_limit(max_chars)
                    .desired_width(size.x)
                    .margin(egui::Margin::ZERO);
                ui.add_sized(size, edit)
            })
            .inner;
        if self
            .ctx
            .data_mut(|d| d.remove_temp::<bool>(id.with("want-focus")))
            == Some(true)
        {
            out.request_focus();
        }
        self.ctx.move_to_top(out.layer_id);
        FieldHit {
            changed: out.changed(),
            submitted: out.lost_focus() && self.ctx.input(|i| i.key_pressed(egui::Key::Enter)),
            focused: out.has_focus(),
        }
    }

    /// A round medallion that is picked or not (a people's crest, a class
    /// sigil): a glyph in brass, a label under it. Picked ones glow and their
    /// ring turns; `enabled == false` dims it and never reports a click.
    #[allow(clippy::too_many_arguments)]
    pub fn medallion(
        &self,
        id: impl Hash,
        at: Pos2,
        radius: f32,
        glyph: Glyph,
        label: &str,
        picked: bool,
        enabled: bool,
    ) -> Hit {
        let id = Id::new(("skin-menu-medallion", Id::new(id)));
        let m = self.skin.motion.clone();
        let mut hit = self.hit_circle(id, Xf::IDENTITY, at, radius);
        if !enabled {
            hit = Hit::default();
        }
        let hov = self.spring(id.with("hover"), hit.hovered, m.hover);
        let on = self.spring(id.with("on"), picked, 0.3);
        let a = if enabled { 1.0 } else { 0.38 };
        let px = self.px(Xf::IDENTITY);
        let xf = Xf::translate(at.x, at.y);
        if on > 0.01 {
            self.glow(
                xf,
                Pos2::ZERO,
                radius * 0.7,
                radius + 18.0,
                self.skin.rgba("warm"),
                0.5 * on,
            );
        }
        self.fill(
            xf,
            &paint::disc(Pos2::ZERO, radius, px),
            "iron",
            Rect::from_center_size(Pos2::ZERO, Vec2::splat(radius * 2.0)),
            a,
            0.0,
        );
        let turn = if self.reduced() {
            0.0
        } else {
            self.spin(m.ring_spin) * on
        };
        self.ticks(
            xf.then(Xf::rotate_deg(turn + hov * m.hover_turn_deg)),
            Pos2::ZERO,
            radius - 2.0,
            24,
            3.0,
            1.0,
            self.skin.rgba("brass_hi"),
            (0.35 + 0.5 * on) * a,
        );
        self.ring_mat(xf, Pos2::ZERO, radius, 2.0 + on, "brass", a);
        self.glyph_at(xf, glyph, radius * 0.72, a);
        if !label.is_empty() {
            let style = if picked { "medal_on" } else { "medal" };
            self.text(
                xf,
                pos2(0.0, radius + 5.0),
                Align2::CENTER_TOP,
                label,
                style,
                a,
            );
        }
        hit
    }

    /// A glass card to click (a saved character in a list); the selected
    /// one is lit. Draw its contents over it.
    pub fn card(&self, id: impl Hash, rect: Rect, selected: bool) -> Hit {
        let id = Id::new(("skin-menu-card", Id::new(id)));
        let hit = self.rect_hit(id, rect).0;
        let hov = self.spring(id.with("hover"), hit.hovered, 0.25);
        let on = self.spring(id.with("on"), selected, 0.3);
        let r = 12.0;
        if on > 0.01 {
            for i in 1..=5 {
                let e = i as f32 * 3.0;
                let g = paint::round_rect(
                    rect.expand(e),
                    paint::corners([r + e; 4]),
                    self.px(Xf::IDENTITY),
                );
                self.fill_color(Xf::IDENTITY, &g, self.skin.rgba("warm"), 0.05 * on);
            }
        }
        self.panel_in(
            Xf::IDENTITY,
            rect,
            [r; 4],
            "glass",
            if selected { "brass_hi" } else { "brass" },
            0.85 + 0.15 * hov.max(on),
        );
        let inner = rr_outline(rect.shrink(4.0), [r - 4.0; 4]);
        self.line(
            Xf::IDENTITY,
            &inner,
            1.0,
            self.skin.rgba("brass"),
            0.2 + 0.5 * on,
        );
        hit
    }

    /// A titled pane: glass, a brass edge, the title on a rule at the top.
    pub fn titled_panel(&self, rect: Rect, title: &str) {
        self.titled_panel_in(rect, title, None);
    }

    /// [`Self::titled_panel`] with a clear `pane` (see `Window::pane`).
    pub(crate) fn titled_panel_in(&self, rect: Rect, title: &str, pane: Option<Rect>) {
        self.panel_in_with(
            Xf::IDENTITY,
            rect,
            [12.0; 4],
            "glass_dark",
            "brass",
            0.96,
            pane,
        );
        if !title.is_empty() {
            let t = self.text(
                Xf::IDENTITY,
                pos2(rect.center().x, rect.min.y + 14.0),
                Align2::CENTER_TOP,
                title,
                "heading",
                1.0,
            );
            let y = t.max.y + 8.0;
            let w = (rect.width() * 0.36).min(150.0);
            let c = rect.center().x;
            let col = self.skin.rgba("brass");
            self.line(
                Xf::IDENTITY,
                &[pos2(c - w, y), pos2(c - 8.0, y)],
                1.0,
                col,
                0.8,
            );
            self.line(
                Xf::IDENTITY,
                &[pos2(c + 8.0, y), pos2(c + w, y)],
                1.0,
                col,
                0.8,
            );
            let px = self.px(Xf::IDENTITY);
            let d = Rect::from_center_size(pos2(c, y), Vec2::splat(8.0));
            let g = paint::round_rect(d, paint::corners([1.0; 4]), px).transformed(
                Xf::translate(c, y)
                    .then(Xf::rotate_deg(45.0))
                    .then(Xf::translate(-c, -y)),
            );
            self.fill_color(Xf::IDENTITY, &g, self.skin.rgba("brass_hi"), 0.9);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::ui_skin::UiSkin;

    /// Every text style and material the menu widgets name is in the built-in skin.
    #[test]
    #[ignore = "full"]
    fn menu_styles_are_in_the_skin() {
        let skin = UiSkin::moon_glass();
        for s in [
            "button",
            "button_primary",
            "button_primary_small",
            "caption",
            "value",
            "field",
            "field_hint",
            "medal",
            "medal_on",
            "heading",
        ] {
            assert!(skin.text.contains_key(s), "text style {s}");
        }
        for m in [
            "glass_dark",
            "button_primary",
            "track",
            "brass",
            "iron",
            "glass",
        ] {
            assert!(!skin.material(m).is_empty(), "material {m}");
        }
    }
}
