//! Maps on the skin: a game's own textures (map tiles, a minimap) drawn in
//! design units in the skin's drawing order, a round brass dial to frame a
//! minimap, and pins (you, friends, foes, quests) on top.

use super::paint::{self, polar, Xf};
use super::ui::SkinUi;
use egui::epaint::{Mesh, Vertex};
use egui::{pos2, vec2, Align2, Color32, Pos2, Rect, Shape, TextureId, Vec2};
use std::hash::Hash;

/// A pin for [`SkinUi::map_pin`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MapPin {
    /// The player: an ink-red arrow pointing `deg` (0 up, clockwise), with
    /// a soft glow and a pale cone of view.
    You(f32),
    /// Someone of the party: a brass bead.
    Friend,
    /// A hostile creature: a small red diamond.
    Foe,
    /// Where a quest wants you: a gold bead with a mark.
    Quest,
    /// A spot (a bind point, a marked place): a small ink ring.
    Spot,
    /// Something beyond a minimap's rim: a brass arrowhead pointing `deg`
    /// (0 up, clockwise). Put it on the dial's ring at the bearing of the
    /// thing (`polar`-style: `center + radius * (sin, -cos)`), after the
    /// dial, so it sits on the brass.
    Pointer(f32),
}

impl SkinUi<'_> {
    /// A game's texture over `rect` (design units) showing the `uv` part of
    /// it (0..1), cut to `clip` (design units) when given, faded by
    /// `alpha`. Drawn in order with the skin's own shapes: map tiles on a
    /// book's page, under the ink labels drawn after them.
    pub fn texture(&self, rect: Rect, tex: TextureId, uv: Rect, clip: Option<Rect>, alpha: f32) {
        if alpha <= 0.002 {
            return;
        }
        let sx = self.to_screen(Xf::IDENTITY);
        let a = sx.apply(rect.min);
        let b = sx.apply(rect.max);
        let mut m = Mesh::with_texture(tex);
        m.add_rect_with_uv(
            Rect::from_two_pos(a, b),
            uv,
            Color32::WHITE.gamma_multiply(alpha),
        );
        let painter = match clip {
            Some(c) => self
                .painter
                .with_clip_rect(Rect::from_two_pos(sx.apply(c.min), sx.apply(c.max))),
            None => self.painter.clone(),
        };
        painter.add(Shape::mesh(m));
    }

    /// A round window onto a game's texture: the disc of `radius` at
    /// `center` shows the texture around `uv_center` (0..1), `uv_radius`
    /// of it from the middle to the rim (per axis, for a texture that is
    /// not square), turned `turn_deg` clockwise. Its rim fades over a
    /// pixel, so it needs no mask: a minimap or a spyglass.
    #[allow(clippy::too_many_arguments)]
    pub fn texture_disc(
        &self,
        center: Pos2,
        radius: f32,
        tex: TextureId,
        uv_center: Pos2,
        uv_radius: Vec2,
        turn_deg: f32,
        alpha: f32,
    ) {
        if alpha <= 0.002 {
            return;
        }
        let xf = Xf::translate(center.x, center.y);
        let g = paint::disc(Pos2::ZERO, radius, self.px(xf));
        let sx = self.to_screen(xf);
        let (s, c) = turn_deg.to_radians().sin_cos();
        let mut m = Mesh::with_texture(tex);
        for (p, &cov) in g.pts.iter().zip(&g.cov) {
            // The texture turns the other way round, so the view turns `turn_deg`.
            let (x, y) = (p.x / radius, p.y / radius);
            let (u, v) = (x * c + y * s, -x * s + y * c);
            m.vertices.push(Vertex {
                pos: sx.apply(*p),
                uv: pos2(uv_center.x + u * uv_radius.x, uv_center.y + v * uv_radius.y),
                color: Color32::WHITE.gamma_multiply(alpha * cov),
            });
        }
        m.indices.extend_from_slice(&g.idx);
        self.add(Some(Shape::mesh(m)));
    }

    /// A brass dial round a round window of `radius` at `center`: a rim,
    /// a ring of ticks and the four winds (N at `north_deg`, clockwise from
    /// up), a dark bezel and a glint of glass over the window. Draw the
    /// window first ([`Self::texture_disc`]), then the dial.
    pub fn dial(&self, id: impl Hash, center: Pos2, radius: f32, north_deg: f32) {
        let _ = egui::Id::new(("skin-dial", egui::Id::new(id)));
        let xf = Xf::translate(center.x, center.y);
        let c = Pos2::ZERO;
        let r = radius;
        let black = [0.0, 0.0, 0.0, 1.0];
        // A shadow on the world under it, a bezel and the glass's glint.
        self.glow(xf, c + vec2(0.0, 4.0), r + 6.0, r + 26.0, black, 0.45);
        self.ring_line(xf, c, r + 1.0, 3.0, black, 0.55);
        let px = self.px(xf);
        let sheen = paint::band(c, r * 0.55, r - 1.0, -60.0, 60.0, px);
        self.fill_color(xf, &sheen, [1.0, 1.0, 1.0, 1.0], 0.07);
        let rim_in = paint::band(c, r - 6.0, r, 0.0, 360.0, px);
        self.fill_color(xf, &rim_in, black, 0.28);
        // The ring of ticks between two brass rims.
        let band = paint::band(c, r + 2.0, r + 15.0, 0.0, 360.0, px);
        let bb = Rect::from_center_size(c, Vec2::splat(2.0 * (r + 16.0)));
        self.fill(xf, &band, "orrery_band", bb, 1.0, 0.3);
        self.ring_mat(xf, c, r + 2.5, 3.0, "brass", 1.0);
        self.ring_mat(xf, c, r + 16.0, 4.0, "brass", 1.0);
        let turned = xf.then(Xf::rotate_deg(north_deg));
        self.ticks(
            turned,
            c,
            r + 13.5,
            72,
            3.0,
            1.0,
            self.skin.rgba("brass_lo"),
            0.9,
        );
        // The four winds on little brass studs over the outer rim.
        for (i, l) in ["N", "E", "S", "W"].iter().enumerate() {
            let a = north_deg + i as f32 * 90.0;
            let at = polar(c, r + 16.0, a);
            let big = i == 0;
            let sr = if big { 11.0 } else { 9.0 };
            self.glow(xf, at + vec2(0.0, 2.0), sr * 0.6, sr + 5.0, black, 0.4);
            let disc = paint::disc(at, sr, px);
            let db = Rect::from_center_size(at, Vec2::splat(2.0 * sr));
            self.fill(xf, &disc, "brass", db, 1.0, 0.0);
            self.ring_line(xf, at, sr - 1.5, 1.0, self.skin.rgba("brass_lo"), 0.8);
            let style = if big { "compass_north" } else { "compass" };
            self.text(
                xf,
                at + vec2(0.0, 0.5),
                Align2::CENTER_CENTER,
                l,
                style,
                1.0,
            );
        }
    }

    /// A compass for a map page: [`Self::dial`] round a vellum window with
    /// an inked eight-point star, north at `north_deg`.
    pub fn compass_rose(&self, id: impl Hash, center: Pos2, radius: f32, north_deg: f32) {
        let xf = Xf::translate(center.x, center.y);
        let c = Pos2::ZERO;
        let px = self.px(xf);
        let disc = paint::disc(c, radius, px);
        self.fill_color(xf, &disc, [0.93, 0.87, 0.72, 1.0], 1.0);
        let ink = self.skin.rgba("ink");
        let red = self.skin.rgba("ink_red");
        let x = xf.then(Xf::rotate_deg(north_deg));
        // The four lesser points between the winds, then the four winds:
        // each point a lit and a shaded half, north in red.
        for (k, (len, w)) in [
            (radius * 0.55, radius * 0.13),
            (radius * 0.9, radius * 0.18),
        ]
        .iter()
        .enumerate()
        {
            for i in 0..4 {
                let a = i as f32 * 90.0 + if k == 0 { 45.0 } else { 0.0 };
                let tip = polar(c, *len, a);
                let l = polar(c, *w, a - 90.0);
                let r = polar(c, *w, a + 90.0);
                let col = if k == 1 && i == 0 { red } else { ink };
                let dark = [col[0] * 0.55, col[1] * 0.55, col[2] * 0.55, col[3]];
                self.polygon(x, &[c, l, tip], col, 0.9);
                self.polygon(x, &[c, tip, r], dark, 0.9);
            }
        }
        self.ring_line(x, c, radius * 0.62, 1.0, ink, 0.6);
        self.ring_line(x, c, radius * 0.12, 1.5, self.skin.rgba("brass_lo"), 1.0);
        self.dial(id, center, radius, north_deg);
    }

    /// The darker rim old vellum has, over a page's own drawing (a map's
    /// tiles drawn on a [`Self::book`] page cover the book's).
    pub fn page_edges(&self, rect: Rect, strength: f32) {
        let xf = Xf::IDENTITY;
        let page = paint::round_rect(rect, paint::corners([6.0; 4]), self.px(xf));
        self.fill_grad(
            xf,
            &page,
            paint::Grad::Radial([0.5, 0.5, 0.75]),
            vec![
                (0.55, [0.24, 0.14, 0.04, 0.0]),
                (1.0, [0.24, 0.14, 0.04, 0.35 * strength]),
            ],
            rect,
            1.0,
        );
    }

    /// A pin at `at` (design units) on a map or minimap.
    pub fn map_pin(&self, at: Pos2, pin: MapPin, alpha: f32) {
        let xf = Xf::translate(at.x, at.y);
        let c = Pos2::ZERO;
        let black = [0.0, 0.0, 0.0, 1.0];
        let px = self.px(xf);
        match pin {
            MapPin::You(deg) => {
                let x = xf.then(Xf::rotate_deg(deg));
                // A pale cone of view ahead, a glow, then the arrow.
                let cone = paint::band(c, 4.0, 46.0, -32.0, 32.0, self.px(x));
                self.fill_color(x, &cone, [1.0, 0.95, 0.8, 1.0], 0.16 * alpha);
                self.glow(xf, c, 4.0, 20.0, self.skin.rgba("warm"), 0.55 * alpha);
                let red = self.skin.rgba("ink_red");
                let shadow = Xf::translate(at.x + 1.0, at.y + 2.0).then(Xf::rotate_deg(deg));
                self.polygon(
                    shadow,
                    &[
                        pos2(0.0, -13.0),
                        pos2(8.0, 9.0),
                        pos2(0.0, 4.0),
                        pos2(-8.0, 9.0),
                    ],
                    black,
                    0.45 * alpha,
                );
                self.polygon(
                    x,
                    &[pos2(0.0, -13.0), pos2(8.0, 9.0), pos2(0.0, 4.0)],
                    red,
                    alpha,
                );
                let dark = [red[0] * 0.6, red[1] * 0.6, red[2] * 0.6, red[3]];
                self.polygon(
                    x,
                    &[pos2(0.0, -13.0), pos2(0.0, 4.0), pos2(-8.0, 9.0)],
                    dark,
                    alpha,
                );
                self.line(
                    x,
                    &[
                        pos2(0.0, -13.0),
                        pos2(8.0, 9.0),
                        pos2(0.0, 4.0),
                        pos2(-8.0, 9.0),
                        pos2(0.0, -13.0),
                    ],
                    1.0,
                    self.skin.rgba("brass_hi"),
                    0.8 * alpha,
                );
            }
            MapPin::Friend => {
                self.glow(xf, c + vec2(0.0, 1.5), 3.0, 9.0, black, 0.5 * alpha);
                let d = paint::disc(c, 5.5, px);
                self.fill(
                    xf,
                    &d,
                    "brass",
                    Rect::from_center_size(c, Vec2::splat(11.0)),
                    alpha,
                    0.0,
                );
                self.ring_line(xf, c, 5.0, 1.0, self.skin.rgba("outline"), 0.7 * alpha);
            }
            MapPin::Foe => {
                let red = [0.78, 0.16, 0.1, 1.0];
                let pts = [
                    pos2(0.0, -6.0),
                    pos2(5.0, 0.0),
                    pos2(0.0, 6.0),
                    pos2(-5.0, 0.0),
                ];
                self.glow(xf, c, 2.0, 9.0, red, 0.35 * alpha);
                self.polygon(xf, &pts, red, alpha);
                let mut ring = pts.to_vec();
                ring.push(pts[0]);
                self.line(xf, &ring, 1.0, black, 0.6 * alpha);
            }
            MapPin::Quest => {
                self.glow(xf, c, 4.0, 16.0, self.skin.rgba("warm"), 0.6 * alpha);
                let d = paint::disc(c, 8.0, px);
                self.fill(
                    xf,
                    &d,
                    "brass",
                    Rect::from_center_size(c, Vec2::splat(16.0)),
                    alpha,
                    0.0,
                );
                self.text(xf, c, Align2::CENTER_CENTER, "!", "key", alpha);
            }
            MapPin::Spot => {
                self.ring_line(xf, c, 5.0, 1.6, self.skin.rgba("ink"), alpha);
                self.ring_line(xf, c, 1.5, 3.0, self.skin.rgba("ink"), alpha);
            }
            MapPin::Pointer(deg) => {
                let x = xf.then(Xf::rotate_deg(deg));
                let shadow = Xf::translate(at.x + 1.0, at.y + 1.5).then(Xf::rotate_deg(deg));
                let head = [
                    pos2(0.0, -8.0),
                    pos2(7.0, 5.0),
                    pos2(0.0, 2.0),
                    pos2(-7.0, 5.0),
                ];
                self.glow(xf, c, 2.0, 12.0, self.skin.rgba("warm"), 0.45 * alpha);
                self.polygon(shadow, &head, black, 0.45 * alpha);
                let brass = self.skin.rgba("brass_hi");
                self.polygon(x, &[head[0], head[1], head[2]], brass, alpha);
                let dark = [brass[0] * 0.62, brass[1] * 0.62, brass[2] * 0.62, brass[3]];
                self.polygon(x, &[head[0], head[2], head[3]], dark, alpha);
                let mut ring = head.to_vec();
                ring.push(head[0]);
                self.line(x, &ring, 1.0, self.skin.rgba("outline"), 0.8 * alpha);
            }
        }
    }
}
