//! [`SkinUi`]: one frame of skinned drawing. It maps a design canvas
//! (for example 900 units high) to the screen, keeps the clock for idle
//! loops and events, and offers the drawing pieces the widgets are built
//! from: material fills, strokes, text, images and hit areas.

use super::paint::{self, Geom, Paint, Rgbaf, Xf};
use super::skin::{TextStyle, UiSkin};
use super::state::{Anim, SkinState};
use egui::epaint::{PathShape, PathStroke, TextShape};
use egui::text::{LayoutJob, TextFormat};
use egui::{
    pos2, vec2, Align2, Color32, Context, FontFamily, FontId, Id, LayerId, Order, Painter, Pos2,
    Rect, Sense, Shape, TextureOptions, Vec2,
};
use std::f32::consts::TAU;
use std::hash::Hash;

/// What the pointer did to a widget this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Hit {
    pub hovered: bool,
    pub clicked: bool,
    /// The pointer is held down on it.
    pub pressed: bool,
    pub drag_started: bool,
}

/// One frame of skinned UI. Make it with `frame.ui.skin(&skin, frame.time)`.
pub struct SkinUi<'a> {
    /// Only the one the game made finishes the frame (drag and drop).
    pub(crate) root: bool,
    pub(crate) skin: &'a UiSkin,
    pub(crate) ctx: Context,
    pub(crate) painter: Painter,
    pub(crate) top: Painter,
    /// Design units to screen points.
    pub(crate) stage: Xf,
    pub(crate) size: Vec2,
    pub(crate) t: f32,
    pub(crate) ppp: f32,
    pub(crate) fonts_ok: bool,
}

impl UiSkin {
    /// Gives `ctx` the skin's fonts (from its next frame on).
    pub(crate) fn set_fonts_on(&self, ctx: &Context) {
        let mut defs = egui::FontDefinitions::default();
        let fallback = defs
            .families
            .get(&FontFamily::Proportional)
            .cloned()
            .unwrap_or_default();
        for (family, bytes) in &self.fonts {
            let key = format!("skin:{}:{family}", self.name);
            defs.font_data.insert(
                key.clone(),
                std::sync::Arc::new(egui::FontData::from_owned(bytes.as_ref().clone())),
            );
            let mut list = vec![key];
            list.extend(fallback.iter().cloned());
            defs.families
                .insert(FontFamily::Name(family.as_str().into()), list);
        }
        ctx.set_fonts(defs);
    }

    /// Sets the skin's fonts on `ctx` now, before its first frame (a
    /// context of its own, such as a loading screen's).
    pub(crate) fn install_fonts(&self, ctx: &Context) {
        let mut st = self.state();
        if !st.fonts_set && !self.fonts.is_empty() {
            self.set_fonts_on(ctx);
            st.fonts_set = true;
        }
    }
}

impl crate::ui::UiFrame {
    /// Draw with a skin this frame. `time` is the game clock in seconds
    /// (`frame.time`): idle loops and event animations run on it, so a
    /// verify run gives the same pictures every time. Coordinates are
    /// screen points until [`SkinUi::design_height`] sets a design canvas.
    pub fn skin<'a>(&self, skin: &'a UiSkin, time: f32) -> SkinUi<'a> {
        let ctx = self.ctx().clone();
        {
            let mut st = skin.state();
            if time != st.now {
                st.prev = st.now;
                st.now = time;
                st.drop_done = false;
            }
            if !st.fonts_set && !skin.fonts.is_empty() {
                skin.set_fonts_on(&ctx);
                st.fonts_set = true;
            }
        }
        let fonts_ok = ctx.fonts(|f| {
            f.families()
                .iter()
                .any(|fam| matches!(fam, FontFamily::Name(_)))
        });
        let screen = ctx.screen_rect();
        SkinUi {
            root: true,
            skin,
            painter: ctx.layer_painter(LayerId::new(Order::Foreground, Id::new("engine_skin"))),
            top: ctx.layer_painter(LayerId::new(Order::Tooltip, Id::new("engine_skin_top"))),
            ppp: ctx.pixels_per_point(),
            stage: Xf::translate(screen.min.x, screen.min.y),
            size: screen.size(),
            t: time,
            fonts_ok,
            ctx,
        }
    }
}

impl Drop for SkinUi<'_> {
    fn drop(&mut self) {
        if !self.root {
            return;
        }
        // The dragged item follows the pointer above everything.
        let (released, pos) = self
            .ctx
            .input(|i| (i.pointer.any_released(), i.pointer.hover_pos()));
        let drag = self.state().drag.clone();
        if let (Some(d), Some(p)) = (drag, pos) {
            if let Some(img) = &d.image {
                let local = self.stage.invert(p);
                let r = 30.0;
                let saved = std::mem::replace(&mut self.painter, self.top.clone());
                self.disc_image(Xf::IDENTITY, local, r, img, 0.9);
                self.ring_line(Xf::IDENTITY, local, r, 2.0, self.skin.rgba("brass_hi"), 0.9);
                self.painter = saved;
            }
        }
        if released {
            let mut st = self.state();
            if st.drop_done || st.drag.is_some() {
                st.drag = None;
            }
        }
    }
}

impl<'a> SkinUi<'a> {
    /// Use a design canvas `height` units high (for example 900): widgets
    /// are placed and sized in those units and scale with the window. The
    /// width follows the window's shape: read it with [`Self::size`].
    pub fn design_height(mut self, height: f32) -> Self {
        let screen = self.ctx.screen_rect();
        let s = screen.height() / height.max(1.0);
        self.stage = Xf::translate(screen.min.x, screen.min.y).then(Xf::scale(s));
        self.size = vec2(screen.width() / s, height);
        self
    }

    /// Fit a fixed `w` x `h` canvas into the window, centred (letterboxed),
    /// like a picture: what a mock drawn at that size looks like.
    pub fn design_fit(mut self, w: f32, h: f32) -> Self {
        let screen = self.ctx.screen_rect();
        let s = (screen.width() / w.max(1.0)).min(screen.height() / h.max(1.0));
        let off = (screen.size() - vec2(w, h) * s) * 0.5;
        self.stage = Xf::translate(screen.min.x + off.x, screen.min.y + off.y).then(Xf::scale(s));
        self.size = vec2(w, h);
        self
    }

    /// Size of the canvas in design units.
    pub fn size(&self) -> Vec2 {
        self.size
    }

    /// A point on the canvas measured from an edge or corner: `offset`
    /// goes inwards (x from the left or right edge, y from the top or bottom).
    pub fn at(&self, anchor: crate::hud::Anchor, offset: Vec2) -> Pos2 {
        use crate::hud::Anchor::*;
        let (w, h) = (self.size.x, self.size.y);
        let (ax, sx) = match anchor {
            TopLeft | Left | BottomLeft => (0.0, 1.0),
            Top | Center | Bottom => (w * 0.5, 1.0),
            TopRight | Right | BottomRight => (w, -1.0),
        };
        let (ay, sy) = match anchor {
            TopLeft | Top | TopRight => (0.0, 1.0),
            Left | Center | Right => (h * 0.5, 1.0),
            BottomLeft | Bottom | BottomRight => (h, -1.0),
        };
        pos2(ax + offset.x * sx, ay + offset.y * sy)
    }

    /// The skin being drawn with.
    pub fn skin(&self) -> &UiSkin {
        self.skin
    }

    /// The game time this frame was made with.
    pub fn time(&self) -> f32 {
        self.t
    }

    /// Where the pointer is, in design units.
    pub fn pointer(&self) -> Option<Pos2> {
        self.ctx
            .input(|i| i.pointer.hover_pos())
            .map(|p| self.stage.invert(p))
    }

    // ---- clocks ------------------------------------------------------

    pub(crate) fn reduced(&self) -> bool {
        self.skin.reduced_motion
    }

    /// The clock for idle loops: stands still with reduced motion.
    pub(crate) fn loop_t(&self) -> f32 {
        if self.reduced() {
            0.0
        } else {
            self.t
        }
    }

    /// Angle (degrees) of something turning once per `period` seconds.
    pub(crate) fn spin(&self, period: f32) -> f32 {
        if period <= 0.0 {
            0.0
        } else {
            (self.loop_t() / period).fract() * 360.0
        }
    }

    /// -1..1, a sine with this period and phase.
    pub(crate) fn wave(&self, period: f32, phase: f32) -> f32 {
        if period <= 0.0 || self.reduced() {
            0.0
        } else {
            (self.loop_t() / period * TAU + phase).sin()
        }
    }

    pub(crate) fn state(&self) -> std::sync::MutexGuard<'_, SkinState> {
        self.skin.state()
    }

    pub(crate) fn anim(&self, id: Id) -> Anim {
        let mut st = self.state();
        let prev = st.prev;
        let now = st.now;
        let a = st.anims.entry(id).or_default();
        if a.seen < prev - 1e-6 || a.seen == f32::NEG_INFINITY {
            a.since = now;
        }
        a.seen = now;
        *a
    }

    pub(crate) fn set_anim(&self, id: Id, f: impl FnOnce(&mut Anim)) {
        let mut st = self.state();
        if let Some(a) = st.anims.get_mut(&id) {
            f(a);
        }
    }

    /// Seconds since this id started being drawn (frame after frame).
    pub fn shown_for(&self, id: impl Hash) -> f32 {
        let a = self.anim(Id::new(id));
        self.t - a.since
    }

    /// 0..1 progress of an event animation that started `age` seconds ago
    /// and lasts `dur` (1 at once with reduced motion).
    pub(crate) fn progress(&self, age: f32, dur: f32) -> f32 {
        if self.reduced() || dur <= 0.0 {
            if age >= 0.0 {
                1.0
            } else {
                0.0
            }
        } else {
            (age / dur).clamp(0.0, 1.0)
        }
    }

    /// Eases toward `on` (1) or off (0) over `dur`, overshooting a little on
    /// the way in, like a spring.
    pub(crate) fn spring(&self, id: Id, on: bool, dur: f32) -> f32 {
        let a = self.anim(id);
        if a.flag != on {
            let now = self.t;
            // Start from where the last move had got to.
            let from = a.value;
            self.set_anim(id, |a| {
                a.flag = on;
                a.flag_at = now;
                a.event_at = from; // reused: value when it changed
            });
        }
        let a = self.anim(id);
        let k = self.progress(self.t - a.flag_at, dur);
        let from = if a.flag_at == f32::NEG_INFINITY {
            0.0
        } else {
            a.event_at
        };
        let to = if on { 1.0 } else { 0.0 };
        let v = from + (to - from) * if on { back_out(k) } else { ease_out(k) };
        self.set_anim(id, |a| a.value = v);
        v
    }

    /// A value that glides to each new `target` over `dur` seconds with a
    /// little overshoot (a swinging arm, a turning ring).
    pub(crate) fn glide(&self, id: Id, target: f32, dur: f32) -> f32 {
        let a = self.anim(id);
        if a.to.is_nan() {
            self.set_anim(id, |a| {
                a.from = target;
                a.to = target;
            });
            return target;
        }
        let k = self.progress(self.t - a.move_at, dur);
        let cur = a.from + (a.to - a.from) * back_out(k);
        if (target - a.to).abs() > 1e-4 {
            let now = self.t;
            self.set_anim(id, |a| {
                a.from = cur;
                a.to = target;
                a.move_at = now;
            });
            return cur;
        }
        cur
    }

    /// True on the frame `flag` goes from on to off (a cooldown ending):
    /// and the time since that last happened.
    pub(crate) fn fell(&self, id: Id, flag: bool) -> f32 {
        let a = self.anim(id);
        if a.flag && !flag {
            let now = self.t;
            self.set_anim(id, |a| a.event_at = now);
        }
        self.set_anim(id, |a| a.flag = flag);
        self.t - self.anim(id).event_at
    }

    // ---- painting ----------------------------------------------------

    /// Local units per physical pixel for a widget transform.
    pub(crate) fn px(&self, xf: Xf) -> f32 {
        1.0 / (self.ppp * self.stage.s * xf.s).max(1e-4)
    }

    pub(crate) fn to_screen(&self, xf: Xf) -> Xf {
        self.stage.then(xf)
    }

    pub(crate) fn add(&self, shape: Option<Shape>) {
        if let Some(s) = shape {
            self.painter.add(s);
        }
    }

    /// Texture for a material layer, made at the size it is seen.
    fn layer_texture(&self, name: &str, tile: f32, xf: Xf) -> Option<(egui::TextureId, f32, f32)> {
        if super::textures::BUILT_IN.contains(&name) {
            let want = tile * self.stage.s * xf.s * self.ppp;
            let bucket = ((want / 64.0).ceil() * 64.0).clamp(64.0, 1024.0) as u32;
            let key = (name.to_string(), bucket);
            let mut st = self.state();
            if let Some(t) = st.textures.get(&key) {
                return Some((t.id(), tile, 1.0));
            }
            let rgba = super::textures::make(name, bucket)?;
            let image = egui::ColorImage::from_rgba_premultiplied(
                [bucket as usize, bucket as usize],
                &rgba,
            );
            let tex = self.ctx.load_texture(
                format!("skin-tex:{name}:{bucket}"),
                image,
                TextureOptions::LINEAR_REPEAT,
            );
            let id = tex.id();
            st.textures.insert(key, tex);
            return Some((id, tile, 1.0));
        }
        // An image file: stretched over the shape (tile 0) or repeated.
        let px = if tile > 0.0 {
            tile * self.stage.s * xf.s * self.ppp
        } else {
            2048.0
        };
        // (Repeating needs repeating textures: a set of its own.)
        let (id, aspect) = self.image_level_as(name, px, tile > 0.0)?;
        Some((id, tile.max(0.0), aspect))
    }

    /// Fill geometry (local units) with a named material of the skin.
    /// `bbox` is the box its gradients span; `seed` shifts tiled textures.
    pub(crate) fn fill(
        &self,
        xf: Xf,
        geom: &Geom,
        material: &str,
        bbox: Rect,
        alpha: f32,
        seed: f32,
    ) {
        if alpha <= 0.002 {
            return;
        }
        let sx = self.to_screen(xf);
        for layer in self.skin.material(material) {
            let mut p = layer.paint.clone();
            if let Some(tex) = &layer.texture {
                match self.layer_texture(tex, layer.tile, xf) {
                    Some(t) => p.texture = Some(t),
                    None => {
                        self.warn(format!("UI skin texture {tex:?} could not be loaded"));
                        continue;
                    }
                }
            }
            let mut a = alpha;
            if layer.pulse > 0.0 {
                let w = 0.5 + 0.5 * self.wave(layer.pulse, seed);
                a *= layer.pulse_min
                    + (1.0 - layer.pulse_min) * if self.reduced() { 0.5 } else { w };
            }
            // Textures stay put on the canvas (like SVG patterns in user
            // space), shifted per widget by `seed`.
            let uv0 = vec2(seed * 97.0, seed * 61.0) + xf.t / xf.s.max(1e-4);
            self.add(paint::mesh(geom, &p, bbox, sx, uv0, a));
        }
    }

    /// Fill with one colour.
    pub(crate) fn fill_color(&self, xf: Xf, geom: &Geom, c: Rgbaf, alpha: f32) {
        let p = Paint::flat(c);
        self.add(paint::mesh(
            geom,
            &p,
            Rect::from_min_size(Pos2::ZERO, Vec2::splat(1.0)),
            self.to_screen(xf),
            Vec2::ZERO,
            alpha,
        ));
    }

    /// Fill with a gradient between colours.
    pub(crate) fn fill_grad(
        &self,
        xf: Xf,
        geom: &Geom,
        grad: paint::Grad,
        stops: Vec<(f32, Rgbaf)>,
        bbox: Rect,
        alpha: f32,
    ) {
        let p = Paint {
            grad,
            stops,
            texture: None,
            opacity: 1.0,
        };
        self.add(paint::mesh(
            geom,
            &p,
            bbox,
            self.to_screen(xf),
            Vec2::ZERO,
            alpha,
        ));
    }

    /// A thin ring line of `width` at radius `r`.
    pub(crate) fn ring_line(&self, xf: Xf, c: Pos2, r: f32, width: f32, color: Rgbaf, alpha: f32) {
        let px = self.px(xf);
        let g = paint::band(c, r - width * 0.5, r + width * 0.5, 0.0, 360.0, px);
        self.fill_color(xf, &g, color, alpha);
    }

    /// A ring in a material (brass rims).
    pub(crate) fn ring_mat(&self, xf: Xf, c: Pos2, r: f32, width: f32, material: &str, alpha: f32) {
        let px = self.px(xf);
        let g = paint::band(c, r - width * 0.5, r + width * 0.5, 0.0, 360.0, px);
        let bb = Rect::from_center_size(c, Vec2::splat(2.0 * (r + width)));
        self.fill(xf, &g, material, bb, alpha, 0.0);
    }

    /// A polyline stroke (anti-aliased by egui).
    pub(crate) fn line(&self, xf: Xf, pts: &[Pos2], width: f32, color: Rgbaf, alpha: f32) {
        if pts.len() < 2 || alpha <= 0.002 {
            return;
        }
        let sx = self.to_screen(xf);
        let pts: Vec<Pos2> = pts.iter().map(|p| sx.apply(*p)).collect();
        let w = (width * sx.s).max(0.0);
        // Under a pixel wide: draw a pixel, fainter.
        let min = 1.0 / self.ppp;
        let (w, a) = if w < min {
            (min, alpha * w / min)
        } else {
            (w, alpha)
        };
        self.painter.add(Shape::Path(PathShape {
            points: pts,
            closed: false,
            fill: Color32::TRANSPARENT,
            stroke: PathStroke::new(w, paint::to_color32(color, a)),
        }));
    }

    /// Ticks around a circle: `n` of them pointing in from radius `r`,
    /// every fourth twice as long.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ticks(
        &self,
        xf: Xf,
        c: Pos2,
        r: f32,
        n: u32,
        len: f32,
        width: f32,
        color: Rgbaf,
        alpha: f32,
    ) {
        let sx = self.to_screen(xf);
        let w = (width * sx.s).max(1.0 / self.ppp);
        let a = alpha * (width * sx.s * self.ppp).min(1.0);
        let col = paint::to_color32(color, a);
        for i in 0..n {
            let deg = 360.0 * i as f32 / n as f32;
            let l = if i % 4 == 0 { len * 2.0 } else { len };
            let p0 = sx.apply(paint::polar(c, r, deg));
            let p1 = sx.apply(paint::polar(c, r - l, deg));
            self.painter
                .line_segment([p0, p1], egui::Stroke::new(w, col));
        }
    }

    /// A soft glow disc fading out from `r0` to `r1`.
    pub(crate) fn glow(&self, xf: Xf, c: Pos2, r0: f32, r1: f32, color: Rgbaf, alpha: f32) {
        let g = paint::glow(c, r0, r1, self.px(xf));
        self.fill_color(xf, &g, color, alpha);
    }

    // ---- images ------------------------------------------------------

    /// The texture of image `path` (relative to the skin's folder) for
    /// drawing meshes of your own (`egui::Mesh::with_texture`), and the
    /// image's aspect (width / height). `px` is how many screen pixels
    /// across it will show: the copy nearest that size is chosen. `repeat`
    /// gives a texture that tiles (UVs past 0..1 wrap). `None` until the
    /// file is read: the first ask starts reading it on a background
    /// thread (verify and screenshot runs read it at once), so ask every
    /// frame and draw it when it comes.
    pub fn image_texture(
        &self,
        path: &str,
        px: f32,
        repeat: bool,
    ) -> Option<(egui::TextureId, f32)> {
        self.image_level_as(path, px, repeat)
    }

    fn image_level(&self, path: &str, px: f32) -> Option<(egui::TextureId, f32)> {
        self.image_level_as(path, px, false)
    }

    /// The copy of image `path` to draw `px` pixels across and the image's
    /// aspect, once it is read; `repeat` for textures that tile.
    fn image_level_as(&self, path: &str, px: f32, repeat: bool) -> Option<(egui::TextureId, f32)> {
        use super::state::ImageSlot;
        let (repeated, options);
        let key = if repeat {
            repeated = format!("rep:{path}");
            options = TextureOptions::LINEAR_REPEAT;
            repeated.as_str()
        } else {
            options = TextureOptions::LINEAR;
            path
        };
        let mut st = self.state();
        // First asked for: a background thread reads the file (opening and
        // decoding it here stopped a frame for tens of milliseconds), and
        // the image shows a frame or two later. Verify and screenshot runs
        // read it at once, so their frames stay the same every time.
        let shared = |read: &super::state::ImageRead| {
            if let Some(d) = &self.skin.decoded {
                let mut d = d.lock().unwrap_or_else(|e| e.into_inner());
                d.entry(path.to_string()).or_insert_with(|| read.clone());
            }
        };
        let decoded = || {
            let d = self.skin.decoded.as_ref()?;
            let d = d.lock().unwrap_or_else(|e| e.into_inner());
            d.get(path).cloned()
        };
        let read = match st.images.get(key) {
            None => {
                let full = self.skin.dir.join(path);
                if let Some(read) = decoded() {
                    Some(Ok(read))
                } else if crate::verify::steady_frames()
                    || std::env::var_os("ENGINE_SCREENSHOT").is_some()
                {
                    Some(super::state::read_image(&full))
                } else {
                    let slot = ImageSlot::Reading(super::state::read_image_beside(full));
                    st.images.insert(key.to_string(), slot);
                    None
                }
            }
            Some(ImageSlot::Reading(rx)) => match rx.try_recv() {
                Ok(read) => Some(read),
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    Some(Err("the thread reading it stopped".to_string()))
                }
            },
            Some(ImageSlot::Ready(_) | ImageSlot::Missing) => None,
        };
        match read {
            Some(Ok(read)) => {
                shared(&read);
                let m = super::state::image_textures(&self.ctx, read, key, options);
                st.images.insert(key.to_string(), ImageSlot::Ready(m));
            }
            Some(Err(e)) => {
                if st.warned.insert(e.clone()) {
                    eprintln!("[engine] UI image {path}: {e}");
                }
                st.images.insert(key.to_string(), ImageSlot::Missing);
            }
            None => {}
        }
        match st.images.get(key)? {
            ImageSlot::Ready(m) => Some((m.level_for(px).id(), m.aspect)),
            ImageSlot::Reading(_) | ImageSlot::Missing => None,
        }
    }

    /// Load these images now (at setup), so a missing file is an error at
    /// once rather than an empty circle later. Paths are relative to the
    /// skin's folder (the working directory for the built-in skin).
    pub fn preload(&self, paths: &[&str]) -> crate::error::EngineResult<()> {
        for p in paths {
            let full = self.skin.dir.join(p);
            let m = super::state::load_image(&self.ctx, &full, p).map_err(|e| {
                crate::error::EngineError::InvalidValue(format!("UI image {p}: {e}"))
            })?;
            self.state()
                .images
                .insert(p.to_string(), super::state::ImageSlot::Ready(m));
        }
        Ok(())
    }

    pub(crate) fn warn(&self, msg: String) {
        let mut st = self.state();
        if st.warned.insert(msg.clone()) {
            eprintln!("[engine] {msg}");
        }
    }

    /// An image inside any geometry, cover-fit to `bbox`.
    pub(crate) fn image_in(
        &self,
        xf: Xf,
        geom: &Geom,
        bbox: Rect,
        path: &str,
        tint: Color32,
        alpha: f32,
    ) {
        let sx = self.to_screen(xf);
        let px = bbox.width().max(bbox.height()) * sx.s * self.ppp;
        if let Some((tex, aspect)) = self.image_level(path, px) {
            self.add(paint::image_mesh(geom, tex, aspect, bbox, sx, tint, alpha));
        }
    }

    pub(crate) fn disc_image(&self, xf: Xf, c: Pos2, r: f32, path: &str, alpha: f32) {
        let g = paint::disc(c, r, self.px(xf));
        let bb = Rect::from_center_size(c, Vec2::splat(2.0 * r));
        self.image_in(xf, &g, bb, path, Color32::WHITE, alpha);
    }

    // ---- text --------------------------------------------------------

    fn family(&self, name: &str) -> FontFamily {
        if self.fonts_ok && self.skin.fonts.iter().any(|(f, _)| f == name) {
            FontFamily::Name(name.into())
        } else {
            FontFamily::Proportional
        }
    }

    pub(crate) fn font(&self, style: &TextStyle, xf: Xf) -> FontId {
        FontId::new(style.size * self.stage.s * xf.s, self.family(&style.family))
    }

    /// One line of text at `at` (local units), aligned by `align`, in a
    /// named text style. Returns its box in local units.
    pub(crate) fn text(
        &self,
        xf: Xf,
        at: Pos2,
        align: Align2,
        text: &str,
        style: &str,
        alpha: f32,
    ) -> Rect {
        let st = self.skin.text_style(style);
        self.text_with(xf, at, align, text, &st, None, alpha)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn text_with(
        &self,
        xf: Xf,
        at: Pos2,
        align: Align2,
        text: &str,
        st: &TextStyle,
        color: Option<Rgbaf>,
        alpha: f32,
    ) -> Rect {
        let sx = self.to_screen(xf);
        let galley =
            self.painter
                .layout_no_wrap(text.to_owned(), self.font(st, xf), Color32::WHITE);
        let size = galley.size() / sx.s.max(1e-4);
        let top_left = at
            - vec2(
                align.x().to_factor() * size.x,
                align.y().to_factor() * size.y,
            );
        let rect = Rect::from_min_size(top_left, size);
        if alpha <= 0.002 {
            return rect;
        }
        self.galley_at(sx, top_left, galley, st, color, alpha);
        rect
    }

    fn galley_at(
        &self,
        sx: Xf,
        top_left: Pos2,
        galley: std::sync::Arc<egui::Galley>,
        st: &TextStyle,
        color: Option<Rgbaf>,
        alpha: f32,
    ) {
        let pos = sx.apply(top_left);
        let angle = sx.angle();
        let rot = |v: Vec2| vec2(v.x * sx.cos - v.y * sx.sin, v.x * sx.sin + v.y * sx.cos);
        let shape = |p: Pos2, c: Color32| {
            let mut t = TextShape::new(p, galley.clone(), c);
            t.override_text_color = Some(c);
            t.angle = angle;
            Shape::Text(t)
        };
        if let Some(sh) = st.shadow {
            let o = rot(vec2(0.0, st.size * 0.1 * sx.s));
            self.painter
                .add(shape(pos + o, paint::to_color32(sh, alpha)));
        }
        if let Some(ol) = st.outline {
            let r = st.outline_width * sx.s;
            let c = paint::to_color32(ol, alpha);
            for k in 0..12 {
                let a = TAU * k as f32 / 12.0;
                self.painter
                    .add(shape(pos + vec2(a.cos() * r, a.sin() * r), c));
            }
        }
        let fill = color.unwrap_or(st.color);
        self.painter.add(shape(pos, paint::to_color32(fill, alpha)));
    }

    /// Wrapped text in a box; each word can have its own alpha (ink that
    /// writes itself). Returns the height used (local units).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn wrapped(
        &self,
        xf: Xf,
        top_left: Pos2,
        width: f32,
        text: &str,
        st: &TextStyle,
        word_alpha: impl Fn(usize) -> f32,
        line_height: f32,
    ) -> f32 {
        let sx = self.to_screen(xf);
        let font = self.font(st, xf);
        let mut job = LayoutJob::default();
        job.wrap.max_width = width * sx.s;
        for (i, word) in text.split(' ').enumerate() {
            let a = word_alpha(i).clamp(0.0, 1.0);
            let fmt = TextFormat {
                font_id: font.clone(),
                color: paint::to_color32(st.color, a),
                line_height: Some(line_height * st.size * sx.s),
                ..Default::default()
            };
            let w = if i == 0 {
                word.to_string()
            } else {
                format!(" {word}")
            };
            job.append(&w, 0.0, fmt);
        }
        let galley = self.painter.layout_job(job);
        let h = galley.size().y / sx.s.max(1e-4);
        let pos = sx.apply(top_left);
        let mut t = TextShape::new(pos, galley, Color32::WHITE);
        t.angle = sx.angle();
        self.painter.add(Shape::Text(t));
        h
    }

    /// Wrapped text in sections of their own colour (`(text, color)`, joined
    /// as given); returns the height used and, per section, the boxes its
    /// glyphs cover in design units (one per row it spans).
    pub(crate) fn wrapped_sections(
        &self,
        top_left: Pos2,
        width: f32,
        sections: &[(String, Rgbaf, f32)],
        st: &TextStyle,
        line_height: f32,
    ) -> (f32, Vec<Vec<Rect>>) {
        let sx = self.to_screen(Xf::IDENTITY);
        let font = self.font(st, Xf::IDENTITY);
        let mut job = LayoutJob::default();
        job.wrap.max_width = width * sx.s;
        let mut owner: Vec<usize> = vec![];
        let mut chars: Vec<char> = vec![];
        for (i, (text, color, alpha)) in sections.iter().enumerate() {
            let fmt = TextFormat {
                font_id: font.clone(),
                color: paint::to_color32(*color, alpha.clamp(0.0, 1.0)),
                line_height: Some(line_height * st.size * sx.s),
                ..Default::default()
            };
            job.append(text, 0.0, fmt);
            for c in text.chars() {
                owner.push(i);
                chars.push(c);
            }
        }
        let galley = self.painter.layout_job(job);
        let h = galley.size().y / sx.s.max(1e-4);
        let pos = sx.apply(top_left);
        let mut boxes: Vec<Vec<Rect>> = vec![vec![]; sections.len()];
        // Glyphs come in text order (a wrap may drop the space it breaks at).
        let mut at = 0;
        for row in &galley.rows {
            let mut row_box: Option<(usize, Rect)> = None;
            for g in &row.row.glyphs {
                while at < chars.len() && chars[at] != g.chr {
                    at += 1;
                }
                if at >= chars.len() {
                    break;
                }
                let sec = owner[at];
                at += 1;
                let r = g
                    .logical_rect()
                    .translate(row.pos.to_vec2() + pos.to_vec2());
                let r = Rect::from_min_max(sx.invert(r.min), sx.invert(r.max));
                row_box = match row_box {
                    Some((s, b)) if s == sec => Some((s, b.union(r))),
                    Some((s, b)) => {
                        boxes[s].push(b);
                        Some((sec, r))
                    }
                    None => Some((sec, r)),
                };
            }
            if let Some((s, b)) = row_box {
                boxes[s].push(b);
            }
        }
        let mut t = TextShape::new(pos, galley, Color32::WHITE);
        t.angle = sx.angle();
        self.painter.add(Shape::Text(t));
        (h, boxes)
    }

    /// Width of a line of text in a text style, in design units.
    pub fn text_width(&self, text: &str, style: &str) -> f32 {
        let st = self.skin.text_style(style);
        let g = self.painter.layout_no_wrap(
            text.to_owned(),
            self.font(&st, Xf::IDENTITY),
            Color32::WHITE,
        );
        g.size().x / self.stage.s.max(1e-4)
    }

    // ---- pointer -----------------------------------------------------

    /// An invisible hit area over `rect` (local units, mapped by `xf`);
    /// `inside` decides the real shape (a circle, a hexagon).
    pub(crate) fn hit(
        &self,
        id: Id,
        xf: Xf,
        rect: Rect,
        inside: impl Fn(Pos2) -> bool,
    ) -> (Hit, egui::Response) {
        let sx = self.to_screen(xf);
        let corners = [
            rect.left_top(),
            rect.right_top(),
            rect.right_bottom(),
            rect.left_bottom(),
        ]
        .map(|p| sx.apply(p));
        let screen = Rect::from_points(&corners);
        // The area is this pass's next stacking slot, not the widget's own
        // id: egui stacks layers in the order they were first made (moving
        // them all to the top keeps that order), so an old button would
        // stay above a window drawn over it later. Slot n is always made
        // after slot n-1, so the hit stacking follows the drawing order:
        // whatever is drawn last takes the click, and nothing under it
        // sees it. The widget keeps its own id for the click itself.
        let slot = hit_slot(&self.ctx);
        let resp = egui::Area::new(Id::new(("engine_skin_hit", slot)))
            .order(Order::Foreground)
            .fixed_pos(screen.min)
            .constrain(false)
            .fade_in(false)
            .interactable(true)
            .show(&self.ctx, |ui| {
                ui.set_min_size(screen.size());
                ui.interact(screen, id, Sense::click_and_drag())
            })
            .inner;
        self.ctx.move_to_top(resp.layer_id);
        let ptr = self.ctx.input(|i| i.pointer.hover_pos());
        let ins = ptr.map(|p| inside(sx.invert(p))).unwrap_or(false);
        let hit = Hit {
            hovered: resp.hovered() && ins,
            clicked: resp.clicked() && ins,
            pressed: resp.is_pointer_button_down_on() && ins,
            drag_started: resp.drag_started() && ins,
        };
        (hit, resp)
    }

    /// A circle hit area.
    pub(crate) fn hit_circle(&self, id: Id, xf: Xf, c: Pos2, r: f32) -> Hit {
        let rect = Rect::from_center_size(c, Vec2::splat(2.0 * r));
        self.hit(id, xf, rect, |p| (p - c).length() <= r).0
    }

    /// A clickable rectangle (design units) that stacks like every skin
    /// widget: drawn later means on top. Use it, not the raw pointer
    /// (`ctx.input(|i| i.pointer.primary_clicked())`), for a click on a
    /// part of your own drawing, so a window over it takes the click.
    pub fn hit_rect(&self, id: impl Hash, rect: Rect) -> Hit {
        let id = Id::new(("skin-hit-rect", Id::new(id)));
        self.hit(id, Xf::IDENTITY, rect, |_| true).0
    }

    /// A clickable disc (design units); see [`SkinUi::hit_rect`].
    pub fn hit_disc(&self, id: impl Hash, center: Pos2, radius: f32) -> Hit {
        let id = Id::new(("skin-hit-disc", Id::new(id)));
        self.hit_circle(id, Xf::IDENTITY, center, radius)
    }

    /// Blocks the pointer over `rect` (design units): put it under a panel
    /// so clicks on the panel do not reach the HUD or the game.
    pub fn block(&self, id: impl Hash, rect: Rect) {
        self.hit(
            Id::new(("skin-block", Id::new(id))),
            Xf::IDENTITY,
            rect,
            |_| true,
        );
    }
}

pub(crate) fn ease_out(k: f32) -> f32 {
    1.0 - (1.0 - k).powi(3)
}

/// Ease out with a little overshoot (CSS cubic-bezier(.3,1.6,.5,1)-ish).
pub(crate) fn back_out(k: f32) -> f32 {
    let c1 = 1.70158 * 1.2;
    let c3 = c1 + 1.0;
    let x = k - 1.0;
    1.0 + c3 * x * x * x + c1 * x * x
}

/// sRGB `Color32` into the skin's colour form.
pub(crate) fn rgbaf(c: Color32) -> Rgbaf {
    let [r, g, b, a] = c.to_srgba_unmultiplied();
    [
        r as f32 / 255.0,
        g as f32 / 255.0,
        b as f32 / 255.0,
        a as f32 / 255.0,
    ]
}

/// The next hit area's stacking slot in this egui pass, shared by every
/// [`SkinUi`] on the context (a game may draw with several skins).
fn hit_slot(ctx: &Context) -> usize {
    let pass = ctx.cumulative_pass_nr();
    ctx.data_mut(|d| {
        let s: &mut (u64, usize) = d.get_temp_mut_or_default(Id::new("engine_skin_hit_slot"));
        if s.0 != pass {
            *s = (pass, 0);
        }
        s.1 += 1;
        s.1 - 1
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::UiFrame;
    use egui::{Event, PointerButton, RawInput};

    /// One egui pass: `draw` makes the hit areas, in drawing order.
    fn pass(
        frame: &UiFrame,
        skin: &UiSkin,
        events: Vec<Event>,
        draw: &mut dyn FnMut(&SkinUi) -> Vec<(&'static str, Hit)>,
    ) -> Vec<(&'static str, Hit)> {
        let raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(400.0, 300.0))),
            events,
            ..Default::default()
        };
        let mut out = vec![];
        let _ = frame.ctx().clone().run(raw, |_| {
            out = draw(&frame.skin(skin, 0.0));
        });
        out
    }

    fn press(p: Pos2, pressed: bool) -> Event {
        Event::PointerButton {
            pos: p,
            button: PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        }
    }

    // The trade window's close button opened the map: a click must go to
    // what is drawn on top and to nothing under it, whatever was made first.
    #[test]
    fn a_click_goes_only_to_the_widget_drawn_on_top() {
        let frame = UiFrame::new(Context::default(), Default::default());
        let skin = UiSkin::moon_glass();
        let r = Rect::from_min_size(pos2(100.0, 100.0), vec2(80.0, 40.0));
        let at = r.center();
        // The old button exists first (the minimap, a HUD socket) ...
        let mut old_only = |ui: &SkinUi| vec![("old", ui.hit_rect("old", r))];
        pass(&frame, &skin, vec![], &mut old_only);
        pass(&frame, &skin, vec![], &mut old_only);
        // ... then a window opens and is drawn under it: the old one wins.
        let mut both = |ui: &SkinUi| {
            let new = ui.hit_rect("new", r);
            vec![("new", new), ("old", ui.hit_rect("old", r))]
        };
        // ... and the other way round: a window drawn over it wins.
        let mut over = |ui: &SkinUi| {
            let old = ui.hit_rect("old", r);
            ui.block("window", r.expand(10.0));
            vec![("old", old), ("new", ui.hit_rect("new", r))]
        };
        for (draw, top) in [
            (
                &mut both as &mut dyn FnMut(&SkinUi) -> Vec<(&'static str, Hit)>,
                "old",
            ),
            (&mut over, "new"),
        ] {
            pass(&frame, &skin, vec![Event::PointerMoved(at)], draw);
            pass(&frame, &skin, vec![], draw);
            pass(&frame, &skin, vec![press(at, true)], draw);
            let hits = pass(&frame, &skin, vec![press(at, false)], draw);
            for (name, hit) in hits {
                assert_eq!(hit.clicked, name == top, "{name} clicked: {}", hit.clicked);
            }
            pass(&frame, &skin, vec![], draw);
        }
    }
}
