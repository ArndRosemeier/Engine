//! Panels and pages: the dimmed backdrop, the orrery of equipment rings
//! with hexagonal slots, bag cells with drag and drop, and the ink book
//! (journal, quests, map) whose words and strokes write themselves.

use super::paint::{self, polar, Xf};
use super::state::Drag;
use super::ui::{back_out, ease_out, rgbaf, SkinUi};
use egui::{pos2, vec2, Align2, Color32, Id, Pos2, Rect, Vec2};
use std::hash::Hash;

/// What the pointer did to an item slot or cell.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ItemHit {
    pub hovered: bool,
    pub clicked: bool,
    /// Clicked twice quickly (buy, sell, equip).
    pub double_clicked: bool,
    /// Right-clicked (use, buy, sell).
    pub secondary_clicked: bool,
    /// An item was dragged here and let go: the key of the slot it came from.
    pub dropped_from: Option<u64>,
}

/// What an item slot shows.
#[derive(Clone, Copy, Debug, Default)]
pub struct SlotView<'a> {
    pub image: Option<&'a str>,
    /// Shown when empty ("Neck", "Ring").
    pub label: &'a str,
    /// Stack size (shown when over 1).
    pub count: u32,
    /// Edge colour for the item's rarity; `None` for the skin's.
    pub rarity: Option<Color32>,
    /// Whether the item being dragged may go here (lights it up).
    pub accepts: bool,
}

/// The orrery around the character: two brass rings that swing into
/// place when it opens. Place slots with [`Orrery::on_ring`].
#[derive(Clone, Copy, Debug)]
pub struct Orrery {
    pub center: Pos2,
    pub inner: f32,
    pub outer: f32,
    /// How far each ring is still turned (degrees), for slots riding them.
    pub inner_turn: f32,
    pub outer_turn: f32,
}

impl Orrery {
    /// A point on the inner (`outer == false`) or outer ring at `deg`
    /// (0 up, clockwise), turning with the ring as it swings in.
    pub fn on_ring(&self, outer: bool, deg: f32) -> Pos2 {
        let (r, t) = if outer {
            (self.outer, self.outer_turn)
        } else {
            (self.inner, self.inner_turn)
        };
        polar(self.center, r, deg + t)
    }
}

/// What [`SkinUi::ink_words`] drew: its height, when its ink is done
/// (the `start` for text after it), and the keyword under the pointer and
/// the one clicked this frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InkWords {
    pub height: f32,
    pub end: f32,
    pub hovered: Option<String>,
    pub clicked: Option<String>,
}

/// An open book: where its pages are and how long it has been open.
#[derive(Clone, Copy, Debug)]
pub struct Book {
    pub rect: Rect,
    pub left: Rect,
    pub right: Rect,
    /// Seconds since it opened (ink writes itself from 0).
    pub age: f32,
}

const ROMAN: [&str; 12] = [
    "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII",
];

impl SkinUi<'_> {
    /// Text in one of the skin's text styles; returns its box.
    pub fn label(&self, at: Pos2, align: Align2, text: &str, style: &str) -> Rect {
        self.text(Xf::IDENTITY, at, align, text, style, 1.0)
    }

    /// Like [`Self::label`] in a colour of your own. The colour's alpha
    /// fades the whole label, its outline and shadow too, so a label can
    /// fade in and out (a place name on arrival) without a dark ghost.
    pub fn label_colored(
        &self,
        at: Pos2,
        align: Align2,
        text: &str,
        style: &str,
        color: Color32,
    ) -> Rect {
        let st = self.skin.text_style(style);
        let [r, g, b, a] = color.to_srgba_unmultiplied();
        let opaque = Color32::from_rgb(r, g, b);
        self.text_with(
            Xf::IDENTITY,
            at,
            align,
            text,
            &st,
            Some(rgbaf(opaque)),
            a as f32 / 255.0,
        )
    }

    /// Like [`Self::label`], faded: `alpha` 0..1 fades the text, its
    /// outline and its shadow together.
    pub fn label_faded(
        &self,
        at: Pos2,
        align: Align2,
        text: &str,
        style: &str,
        alpha: f32,
    ) -> Rect {
        self.text(Xf::IDENTITY, at, align, text, style, alpha.clamp(0.0, 1.0))
    }

    /// Wrapped text; returns the height used.
    pub fn paragraph(&self, top_left: Pos2, width: f32, text: &str, style: &str) -> f32 {
        let st = self.skin.text_style(style);
        self.wrapped(Xf::IDENTITY, top_left, width, text, &st, |_| 1.0, 1.35)
    }

    /// Like [`Self::paragraph`] in a colour of your own (a rare item's name
    /// over two lines); returns the height used. The colour's alpha fades
    /// the whole text.
    pub fn paragraph_colored(
        &self,
        top_left: Pos2,
        width: f32,
        text: &str,
        style: &str,
        color: Color32,
    ) -> f32 {
        let mut st = self.skin.text_style(style);
        let [r, g, b, a] = color.to_srgba_unmultiplied();
        st.color = rgbaf(Color32::from_rgb(r, g, b));
        let alpha = a as f32 / 255.0;
        self.wrapped(Xf::IDENTITY, top_left, width, text, &st, |_| alpha, 1.35)
    }

    /// The height [`Self::paragraph`] or [`Self::paragraph_colored`] would
    /// use, without drawing: to size a row or a panel before drawing it.
    pub fn paragraph_height(&self, width: f32, text: &str, style: &str) -> f32 {
        let st = self.skin.text_style(style);
        self.wrapped_height(width, text, &st, 1.35)
    }

    /// A picture cover-fit to `rect` (a splash screen, a backdrop).
    pub fn picture(&self, rect: Rect, image: &str, alpha: f32) {
        let xf = Xf::IDENTITY;
        let g = paint::round_rect(rect, paint::corners([0.0; 4]), self.px(xf));
        self.image_in(xf, &g, rect, image, Color32::WHITE, alpha);
    }

    /// Darken the edges of the canvas, so the HUD reads on a bright scene.
    pub fn vignette(&self, strength: f32) {
        let r = Rect::from_min_size(Pos2::ZERO, self.size).expand(2.0);
        let g = paint::round_rect(r, paint::corners([0.0; 4]), self.px(Xf::IDENTITY));
        let k = strength.clamp(0.0, 1.0);
        self.fill_grad(
            Xf::IDENTITY,
            &g,
            paint::Grad::Radial([0.5, 0.4, 0.72]),
            vec![(0.55, [0.0; 4]), (1.0, [0.0, 0.0, 0.0, 0.5 * k])],
            r,
            1.0,
        );
    }

    /// Darken everything drawn so far (under an open panel).
    pub fn dim(&self, alpha: f32) {
        let r = Rect::from_min_size(Pos2::ZERO, self.size).expand(4.0);
        let g = paint::round_rect(r, paint::corners([0.0; 4]), self.px(Xf::IDENTITY));
        self.fill(Xf::IDENTITY, &g, "dim", r, alpha, 0.0);
    }

    /// [`Self::dim`], leaving `pane` clear (a screen view in a modal window).
    pub fn dim_around(&self, pane: Rect, alpha: f32) {
        let r = Rect::from_min_size(Pos2::ZERO, self.size).expand(4.0);
        for (part, _) in super::widgets::around(r, pane, [0.0; 4]) {
            let g = paint::round_rect(part, paint::corners([0.0; 4]), self.px(Xf::IDENTITY));
            self.fill(Xf::IDENTITY, &g, "dim", r, alpha, 0.0);
        }
    }

    /// The equipment orrery: a glass band between two brass rings, roman
    /// numerals on the outer one. `id` remembers when it opened.
    pub fn orrery(&self, id: impl Hash, center: Pos2, inner: f32, outer: f32) -> Orrery {
        let id = Id::new(("skin-orrery", Id::new(id)));
        let age = self.shown_for(id);
        let k = self.progress(age, self.skin.motion.panel_open);
        let e = back_out(k);
        let (ta, tb) = (-80.0 * (1.0 - e), 60.0 * (1.0 - e));
        let xf = Xf::translate(center.x, center.y);
        let px = self.px(xf);
        let c = Pos2::ZERO;
        let mid = (inner + outer) * 0.5;
        let bb = Rect::from_center_size(c, Vec2::splat(outer * 2.0));
        self.fill(
            xf,
            &paint::band(c, mid - 45.0, mid + 45.0, 0.0, 360.0, px),
            "orrery_band",
            bb,
            1.0,
            0.5,
        );
        // Outer ring, its dotted track and numerals.
        let xb = xf.then(Xf::rotate_deg(tb));
        self.glow(xb, c, outer - 4.0, outer + 10.0, [0.0, 0.0, 0.0, 1.0], 0.25);
        self.ring_mat(xb, c, outer, 3.0, "brass", 1.0);
        self.dashes(xb, c, outer + 12.0, 2.0, 9.0, self.skin.rgba("brass_lo"));
        for (i, n) in ROMAN.iter().enumerate() {
            let a = 90.0 + i as f32 * 30.0;
            self.text(
                xb,
                polar(c, outer + 26.0, a),
                Align2::CENTER_CENTER,
                n,
                "numeral",
                1.0,
            );
        }
        // Inner ring.
        let xa = xf.then(Xf::rotate_deg(ta));
        self.ring_mat(xa, c, inner, 3.0, "brass", 1.0);
        self.dashes(xa, c, inner - 10.0, 1.0, 6.0, self.skin.rgba("brass_lo"));
        Orrery {
            center,
            inner,
            outer,
            inner_turn: ta,
            outer_turn: tb,
        }
    }

    fn dashes(&self, xf: Xf, c: Pos2, r: f32, on: f32, off: f32, color: [f32; 4]) {
        let n = ((std::f32::consts::TAU * r) / (on + off)) as usize;
        for i in 0..n {
            let a0 = 360.0 * i as f32 / n as f32;
            let a1 = a0 + (on / r).to_degrees();
            self.line(xf, &[polar(c, r, a0), polar(c, r, a1)], 1.0, color, 1.0);
        }
    }

    /// An image in an oval frame (the character in the orrery).
    pub fn image_oval(&self, rect: Rect, image: &str) {
        let xf = Xf::IDENTITY;
        let px = self.px(xf);
        let cr = [
            vec2(rect.width() * 0.5, rect.height() * 0.34),
            vec2(rect.width() * 0.5, rect.height() * 0.34),
            vec2(rect.width() * 0.46, rect.height() * 0.3),
            vec2(rect.width() * 0.46, rect.height() * 0.3),
        ];
        let g = paint::round_rect(rect, cr, px);
        self.fill_color(xf, &g, self.skin.rgba("iron_lo"), 1.0);
        // The figure fills the frame a little larger, like the mock (150%).
        let bb = Rect::from_center_size(
            rect.center() + vec2(0.0, rect.height() * 0.02),
            vec2(rect.width() * 1.5, rect.width() * 1.5 * 1.25),
        );
        self.image_in(xf, &g, bb, image, Color32::WHITE, 1.0);
        let shade = paint::round_rect(rect, cr, px);
        self.fill_grad(
            xf,
            &shade,
            paint::Grad::Radial([0.5, 0.45, 0.62]),
            vec![(0.7, [0.0; 4]), (1.0, [0.0, 0.0, 0.0, 0.75])],
            rect,
            1.0,
        );
    }

    /// The pointer key of the item being dragged, if any: decide which
    /// slots accept it before drawing them.
    pub fn dragging(&self) -> Option<u64> {
        self.state().drag.as_ref().map(|d| d.key)
    }

    fn item_hit(
        &self,
        id: Id,
        key: u64,
        xf: Xf,
        rect: Rect,
        inside: impl Fn(Pos2) -> bool,
        image: Option<&str>,
    ) -> (ItemHit, f32) {
        let (hit, _) = self.hit(id, xf, rect, inside);
        let mut out = ItemHit {
            hovered: hit.hovered,
            clicked: hit.clicked,
            double_clicked: hit.double_clicked,
            secondary_clicked: hit.secondary_clicked,
            dropped_from: None,
        };
        if hit.drag_started {
            if let Some(img) = image {
                self.state().drag = Some(Drag {
                    key,
                    image: Some(img.to_string()),
                });
            }
        }
        // Drops: the pointer let go over this slot (on top there) while dragging.
        let over = hit.hovered;
        let dragging = self.state().drag.clone();
        if let Some(d) = &dragging {
            if hit.released && d.key != key {
                out.dropped_from = Some(d.key);
                self.state().drop_done = true;
            }
        }
        let lift = if dragging.as_ref().map(|d| d.key) == Some(key) {
            0.45
        } else {
            1.0
        };
        (
            out,
            if over && dragging.is_some() {
                2.0
            } else {
                lift
            },
        )
    }

    /// A hexagonal equipment slot centred at `at`, `size` wide. `key`
    /// names the slot in drag and drop.
    pub fn hex_slot(&self, id: impl Hash, key: u64, at: Pos2, size: Vec2, v: &SlotView) -> ItemHit {
        let id = Id::new(("skin-hex", Id::new(id)));
        let base = Xf::translate(at.x, at.y);
        let rect = Rect::from_center_size(Pos2::ZERO, size);
        let hx = |p: Pos2| {
            let t = (p.y / (size.y * 0.5)).abs();
            t <= 1.0 && p.x.abs() <= size.x * 0.5 * (1.0 - 0.5 * t)
        };
        let (hit, state) = self.item_hit(id, key, base, rect, hx, v.image);
        let hov = self.spring(id.with("hover"), hit.hovered, 0.2);
        let xf = base.then(Xf::scale(1.0 + 0.08 * hov));
        let px = self.px(xf);
        let drop_here = state > 1.5 && v.accepts;
        self.glow(
            xf,
            pos2(0.0, 4.0),
            size.y * 0.35,
            size.y * 0.75,
            [0.0, 0.0, 0.0, 1.0],
            0.5,
        );
        let outer = paint::hexagon(rect, px);
        if drop_here {
            self.fill_grad(
                xf,
                &outer,
                paint::Grad::Linear(45.0),
                vec![
                    (0.0, [0.79, 0.95, 0.75, 1.0]),
                    (1.0, [0.31, 0.6, 0.29, 1.0]),
                ],
                rect,
                1.0,
            );
        } else {
            self.fill(xf, &outer, "slot_frame", rect, 1.0, 0.0);
        }
        let inner_r = rect.shrink(3.5);
        let inner = paint::hexagon(inner_r, px);
        self.fill(
            xf,
            &inner,
            "slot_glass",
            inner_r,
            1.0,
            (at.x * 0.031).fract(),
        );
        if let Some(img) = v.image {
            self.image_in(
                xf,
                &inner,
                inner_r,
                img,
                Color32::WHITE,
                if state < 0.5 { 0.45 } else { 1.0 },
            );
            self.fill_grad(
                xf,
                &inner,
                paint::Grad::Linear(25.0),
                vec![(0.0, [1.0, 1.0, 1.0, 0.18]), (0.4, [1.0, 1.0, 1.0, 0.0])],
                inner_r,
                1.0,
            );
        } else if !v.label.is_empty() {
            self.text(
                xf,
                Pos2::ZERO,
                Align2::CENTER_CENTER,
                v.label,
                "slot_label",
                1.0,
            );
        }
        if let Some(rc) = v.rarity {
            let mut o: Vec<Pos2> = (0..6)
                .map(|i| {
                    let (w, h) = (inner_r.width() * 0.5, inner_r.height() * 0.5);
                    [
                        pos2(-w * 0.5, -h),
                        pos2(w * 0.5, -h),
                        pos2(w, 0.0),
                        pos2(w * 0.5, h),
                        pos2(-w * 0.5, h),
                        pos2(-w, 0.0),
                    ][i]
                })
                .collect();
            o.push(o[0]);
            self.line(xf, &o, 1.2, rgbaf(rc), 0.8);
        }
        hit
    }

    /// A square bag cell in `rect` with an item image, its stack count and
    /// a rarity edge. Items can be dragged out and dropped in.
    pub fn item_cell(&self, id: impl Hash, key: u64, rect: Rect, v: &SlotView) -> ItemHit {
        let id = Id::new(("skin-cell", Id::new(id)));
        let base = Xf::translate(rect.center().x, rect.center().y);
        let local = Rect::from_center_size(Pos2::ZERO, rect.size());
        let (hit, state) = self.item_hit(id, key, base, local, |p| local.contains(p), v.image);
        let hov = self.spring(id.with("hover"), hit.hovered, 0.2);
        let xf = base;
        let px = self.px(xf);
        let g = paint::round_rect(local, paint::corners([10.0; 4]), px);
        self.fill(
            xf,
            &g,
            "cell",
            local,
            1.0,
            (rect.min.x * 0.013 + rect.min.y * 0.021).fract(),
        );
        // An inner shadow round the edge.
        self.fill_grad(
            xf,
            &g,
            paint::Grad::Radial([0.5, 0.5, 0.72]),
            vec![(0.75, [0.0; 4]), (1.0, [0.0, 0.0, 0.0, 0.55])],
            local,
            1.0,
        );
        if let Some(img) = v.image {
            let ir = local.shrink(1.0);
            let gi = paint::round_rect(ir, paint::corners([9.0; 4]), px);
            self.image_in(
                xf,
                &gi,
                ir,
                img,
                Color32::WHITE,
                if state < 0.5 { 0.4 } else { 1.0 },
            );
            self.fill(xf, &gi, "cell", ir, 0.35, 0.3);
        }
        let drop_here = state > 1.5 && v.accepts;
        let edge = if drop_here {
            self.skin.rgba("drop")
        } else if hov > 0.5 {
            self.skin.rgba("brass_hi")
        } else if let Some(c) = v.rarity {
            rgbaf(c)
        } else {
            self.skin.rgba("brass_lo")
        };
        let o = super::widgets::rr_outline(local, [10.0; 4]);
        self.line(xf, &o, if drop_here { 2.0 } else { 1.0 }, edge, 1.0);
        if v.count > 1 {
            self.text(
                xf,
                local.right_bottom() - vec2(5.0, 2.0),
                Align2::RIGHT_BOTTOM,
                &v.count.to_string(),
                "count",
                1.0,
            );
        }
        hit
    }

    /// An open book of vellum in a leather cover. Two pages unless
    /// `spread` is false (a map). `id` remembers when it opened.
    pub fn book(&self, id: impl Hash, rect: Rect, spread: bool) -> Book {
        let id = Id::new(("skin-book", Id::new(id)));
        let age = self.shown_for(id);
        let xf = Xf::IDENTITY;
        let px = self.px(xf);
        for i in 1..=6 {
            let e = 13.0 + i as f32 * 5.0;
            let g = paint::round_rect(
                rect.expand(e).translate(vec2(0.0, e * 0.9)),
                paint::corners([6.0 + e; 4]),
                px,
            );
            self.fill_color(xf, &g, [0.0, 0.0, 0.0, 1.0], 0.08);
        }
        self.fill(
            xf,
            &paint::round_rect(rect.expand(13.0), paint::corners([12.0; 4]), px),
            "brass_flat",
            rect.expand(13.0),
            1.0,
            0.0,
        );
        self.fill(
            xf,
            &paint::round_rect(rect.expand(10.0), paint::corners([10.0; 4]), px),
            "leather",
            rect.expand(10.0),
            1.0,
            0.0,
        );
        let page = paint::round_rect(rect, paint::corners([6.0; 4]), px);
        self.fill(xf, &page, "vellum", rect, 1.0, 0.0);
        // Darker at the edges, like old vellum.
        self.fill_grad(
            xf,
            &page,
            paint::Grad::Radial([0.5, 0.5, 0.75]),
            vec![
                (0.55, [0.24, 0.14, 0.04, 0.0]),
                (1.0, [0.24, 0.14, 0.04, 0.35]),
            ],
            rect,
            1.0,
        );
        let (left, right) = if spread {
            let mid = rect.center().x;
            let spine =
                Rect::from_min_max(pos2(mid - 30.0, rect.min.y), pos2(mid + 30.0, rect.max.y));
            let sg = paint::round_rect(spine, paint::corners([0.0; 4]), px);
            self.fill(xf, &sg, "spine", spine, 1.0, 0.0);
            (
                Rect::from_min_max(rect.min, pos2(mid, rect.max.y)),
                Rect::from_min_max(pos2(mid, rect.min.y), rect.max),
            )
        } else {
            (rect, rect)
        };
        Book {
            rect,
            left,
            right,
            age,
        }
    }

    /// Alpha of a word or stroke that starts to appear `start` seconds
    /// after the book opened.
    pub(crate) fn ink_alpha(&self, age: f32, start: f32) -> f32 {
        self.progress(age - start, self.skin.motion.ink_fade)
    }

    /// Ink text that writes itself word by word from `start` seconds after
    /// the book opened. Returns (height used, when its last word appears).
    pub fn ink_text(
        &self,
        book: &Book,
        top_left: Pos2,
        width: f32,
        text: &str,
        style: &str,
        start: f32,
    ) -> (f32, f32) {
        let st = self.skin.text_style(style);
        let w = self.skin.motion.ink_word;
        let h = self.wrapped(
            Xf::IDENTITY,
            top_left,
            width,
            text,
            &st,
            |i| self.ink_alpha(book.age, start + i as f32 * w),
            1.45,
        );
        let words = text.split(' ').count() as f32;
        (h, start + words * w)
    }

    /// Ink text in which `[keywords]` stand out in the palette colour `key`
    /// and can be clicked: a person's words in a dialogue, where asking
    /// about a keyword is how the talk goes on. The brackets are not drawn.
    /// Writes itself in like [`Self::ink_text`]; `id` keeps the keywords'
    /// hit areas apart from other text.
    #[allow(clippy::too_many_arguments)]
    pub fn ink_words(
        &self,
        id: impl Hash,
        book: &Book,
        top_left: Pos2,
        width: f32,
        text: &str,
        style: &str,
        key: &str,
        start: f32,
    ) -> InkWords {
        let st = self.skin.text_style(style);
        let w = self.skin.motion.ink_word;
        let key_col = self.skin.rgba(key);
        // Split into plain runs and keywords, then into words for the ink.
        let mut parts: Vec<(String, bool)> = vec![];
        let mut rest = text;
        while let Some(open) = rest.find('[') {
            let Some(close) = rest[open..].find(']') else {
                break;
            };
            if open > 0 {
                parts.push((rest[..open].to_string(), false));
            }
            parts.push((rest[open + 1..open + close].to_string(), true));
            rest = &rest[open + close + 1..];
        }
        if !rest.is_empty() {
            parts.push((rest.to_string(), false));
        }
        let mut sections: Vec<(String, paint::Rgbaf, f32)> = vec![];
        let mut keys: Vec<(usize, String)> = vec![];
        let mut word = 0usize;
        for (part, is_key) in &parts {
            if *is_key {
                let a = self.ink_alpha(book.age, start + word as f32 * w);
                keys.push((sections.len(), part.clone()));
                sections.push((part.clone(), key_col, a));
                word += part.split(' ').count();
                continue;
            }
            // Each word its own section, so it inks in on its own.
            let mut first = true;
            for piece in part.split(' ') {
                let t = if first {
                    piece.to_string()
                } else {
                    format!(" {piece}")
                };
                first = false;
                if t.is_empty() {
                    continue;
                }
                let a = self.ink_alpha(book.age, start + word as f32 * w);
                sections.push((t, st.color, a));
                if !piece.is_empty() {
                    word += 1;
                }
            }
        }
        let (height, boxes) = self.wrapped_sections(top_left, width, &sections, &st, 1.45);
        let base = Id::new(("skin-ink-words", Id::new(id)));
        let mut out = InkWords {
            height,
            end: start + word as f32 * w,
            hovered: None,
            clicked: None,
        };
        for (n, (sec, keyword)) in keys.iter().enumerate() {
            if sections[*sec].2 < 0.5 {
                continue; // not written yet
            }
            let mut hov = false;
            for (k, b) in boxes[*sec].iter().enumerate() {
                let hit = self
                    .hit(base.with((n, k)), Xf::IDENTITY, b.expand(2.0), |_| true)
                    .0;
                hov |= hit.hovered;
                if hit.clicked {
                    out.clicked = Some(keyword.clone());
                }
            }
            let glow = self.spring(base.with(("hover", n)), hov, self.skin.motion.hover);
            if glow > 0.01 {
                for b in &boxes[*sec] {
                    let y = b.bottom() - 1.0;
                    self.line(
                        Xf::IDENTITY,
                        &[pos2(b.left(), y), pos2(b.right(), y)],
                        1.6,
                        key_col,
                        0.9 * glow,
                    );
                }
            }
            if hov {
                out.hovered = Some(keyword.clone());
            }
        }
        out
    }

    /// A line of ink text (a heading, a place on a map), rotated by `deg`.
    #[allow(clippy::too_many_arguments)]
    pub fn ink_label(
        &self,
        book: &Book,
        at: Pos2,
        align: Align2,
        text: &str,
        style: &str,
        start: f32,
        deg: f32,
    ) -> Rect {
        let a = self.ink_alpha(book.age, start);
        let xf = Xf::translate(at.x, at.y).then(Xf::rotate_deg(deg));
        self.text(xf, Pos2::ZERO, align, text, style, a)
    }

    /// An ink sketch that is drawn in from left to right.
    pub fn ink_image(&self, book: &Book, rect: Rect, image: &str, start: f32, dur: f32) {
        let k = ease_out(self.progress(book.age - start, dur));
        if k <= 0.0 {
            return;
        }
        let xf = Xf::IDENTITY;
        let px = self.px(xf);
        let shown = Rect::from_min_size(rect.min, vec2(rect.width() * k, rect.height()));
        let g = paint::round_rect(shown, paint::corners([4.0; 4]), px);
        // Ink sits in the paper: a little see-through, warm.
        self.image_in(xf, &g, rect, image, Color32::from_rgb(250, 238, 215), 0.92);
    }

    /// An ink stroke through `points` (smoothed into a curve) that draws
    /// itself from `start` over `dur` seconds. `dash` (on, off) for paths.
    #[allow(clippy::too_many_arguments)]
    pub fn ink_stroke(
        &self,
        book: &Book,
        points: &[Pos2],
        width: f32,
        color: &str,
        dash: Option<(f32, f32)>,
        start: f32,
        dur: f32,
    ) {
        let k = ease_out(self.progress(book.age - start, dur));
        if k <= 0.0 || points.len() < 2 {
            return;
        }
        let curve = smooth(points, 8);
        let mut lens = vec![0.0];
        for w in curve.windows(2) {
            lens.push(lens.last().copied().unwrap_or(0.0) + (w[1] - w[0]).length());
        }
        let total = *lens.last().unwrap_or(&0.0);
        let upto = total * k;
        let mut part = vec![];
        for (i, p) in curve.iter().enumerate() {
            if lens[i] <= upto {
                part.push(*p);
            } else {
                let a = curve[i - 1];
                let t = (upto - lens[i - 1]) / (lens[i] - lens[i - 1]).max(1e-4);
                part.push(a + (*p - a) * t);
                break;
            }
        }
        let col = self.skin.rgba(color);
        match dash {
            None => self.line(Xf::IDENTITY, &part, width, col, 0.92),
            Some((on, off)) => {
                let mut acc = 0.0;
                for w in part.windows(2) {
                    let l = (w[1] - w[0]).length();
                    let mut s = 0.0;
                    while s < l {
                        let phase = (acc + s) % (on + off);
                        if phase < on {
                            let e = (s + (on - phase)).min(l);
                            let a = w[0] + (w[1] - w[0]) * (s / l);
                            let b = w[0] + (w[1] - w[0]) * (e / l);
                            self.line(Xf::IDENTITY, &[a, b], width, col, 0.92);
                            s = e;
                        } else {
                            s += on + off - phase;
                        }
                    }
                    acc += l;
                }
            }
        }
    }

    /// A dashed ink rule (between journal entries).
    pub fn ink_rule(&self, book: &Book, from: Pos2, to: Pos2, start: f32) {
        let a = self.ink_alpha(book.age, start);
        if a <= 0.0 {
            return;
        }
        let col = self.skin.rgba("ink_line");
        let l = (to - from).length();
        let n = (l / 7.0) as usize;
        for i in 0..n {
            let s = from + (to - from) * (i as f32 * 7.0 / l);
            let e = from + (to - from) * ((i as f32 * 7.0 + 4.0) / l).min(1.0);
            self.line(Xf::IDENTITY, &[s, e], 1.0, col, a);
        }
    }

    /// A small ink mark on a map: a flame (bind point) or an arrow (you).
    pub fn ink_mark(&self, book: &Book, at: Pos2, mark: InkMark, start: f32) {
        let a = self.ink_alpha(book.age, start);
        if a <= 0.0 {
            return;
        }
        let xf = Xf::IDENTITY;
        match mark {
            InkMark::Flame => self.flame(xf, at, 1.0, a),
            InkMark::Arrow(deg) => {
                let x = Xf::translate(at.x, at.y).then(Xf::rotate_deg(deg));
                self.polygon(
                    x,
                    &[pos2(0.0, -14.0), pos2(8.0, 8.0), pos2(0.0, 3.0)],
                    self.skin.rgba("ink_red"),
                    a,
                );
                self.polygon(
                    x,
                    &[pos2(0.0, -14.0), pos2(0.0, 3.0), pos2(-8.0, 8.0)],
                    self.skin.rgba("ink_red"),
                    a,
                );
            }
        }
    }
}

/// Marks for [`SkinUi::ink_mark`].
#[derive(Clone, Copy, Debug)]
pub enum InkMark {
    Flame,
    /// An arrow pointing `deg` (0 up).
    Arrow(f32),
}

/// A Catmull-Rom curve through the points, `steps` per span.
fn smooth(points: &[Pos2], steps: usize) -> Vec<Pos2> {
    if points.len() < 3 {
        return points.to_vec();
    }
    let mut out = vec![points[0]];
    let n = points.len();
    for i in 0..n - 1 {
        let p0 = points[i.saturating_sub(1)];
        let p1 = points[i];
        let p2 = points[i + 1];
        let p3 = points[(i + 2).min(n - 1)];
        for s in 1..=steps {
            let t = s as f32 / steps as f32;
            let t2 = t * t;
            let t3 = t2 * t;
            let v = (p1.to_vec2() * 2.0
                + (p2 - p0) * t
                + (p0.to_vec2() * 2.0 - p1.to_vec2() * 5.0 + p2.to_vec2() * 4.0 - p3.to_vec2())
                    * t2
                + (p1.to_vec2() * 3.0 - p0.to_vec2() - p2.to_vec2() * 3.0 + p3.to_vec2()) * t3)
                * 0.5;
            out.push(v.to_pos2());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "full"]
    fn a_measured_paragraph_is_as_tall_as_the_drawn_one_and_wraps() {
        use crate::ui::UiFrame;
        use crate::ui_skin::UiSkin;
        use egui::{vec2, Color32, Context, Pos2, RawInput, Rect};
        let frame = UiFrame::new(Context::default(), Default::default());
        let skin = UiSkin::moon_glass();
        let raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0))),
            ..Default::default()
        };
        let text = "Ley-Woven Frontier Iron Breastplate of the Raven";
        let mut heights = vec![];
        let _ = frame.ctx().clone().run(raw, |_| {
            let ui = frame.skin(&skin, 0.0);
            let one = ui.paragraph_height(2000.0, text, "body");
            let narrow = ui.paragraph_height(150.0, text, "body");
            let drawn = ui.paragraph_colored(Pos2::ZERO, 150.0, text, "body", Color32::GOLD);
            heights = vec![one, narrow, drawn];
        });
        let [one, narrow, drawn] = heights[..] else {
            panic!("no frame ran")
        };
        assert!(narrow > one * 1.8, "{narrow} wraps a {one} line");
        assert!(
            (narrow - drawn).abs() < 0.01,
            "measured {narrow}, drawn {drawn}"
        );
    }

    #[test]
    #[ignore = "full"]
    fn smooth_curve_passes_through_points() {
        let pts = [
            egui::pos2(0.0, 0.0),
            egui::pos2(10.0, 5.0),
            egui::pos2(20.0, 0.0),
        ];
        let c = super::smooth(&pts, 4);
        assert_eq!(c.len(), 9);
        assert!((c[4] - pts[1]).length() < 1e-4);
        assert!((c[8] - pts[2]).length() < 1e-4);
    }
}
