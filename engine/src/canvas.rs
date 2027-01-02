//! A picture painted in code: fine lines, arcs, bars and lettering with
//! smooth edges. For screens in the world whose numbers change while one
//! looks: paint it, hand [`Canvas::texels`] to
//! [`World::update_texture_rgba`](crate::world::World::update_texture_rgba).
//!
//! Measures are in units of the picture's height: 100 is the whole of it,
//! whatever its size in pixels, `x` runs from 0 to [`Canvas::width`] and `y`
//! downwards. So one drawing suits a small and a large picture.
use crate::error::{EngineError, EngineResult};
use crate::lettering::typeface::{font, run, scale_for_cap, stamp, width};
use crate::lettering::SignFont;
use crate::srgb::from_linear;
use crate::Color;
use glam::Vec2;
use std::sync::OnceLock;

/// Which end of a text stands at its place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextEnd {
    Left,
    Middle,
    Right,
}

/// See the [module](self). Colours are mixed as light is.
pub struct Canvas {
    px: [usize; 2],
    /// Pixels in one unit.
    unit: f32,
    rgb: Vec<[f32; 3]>,
    /// One letter's coverage, kept between letters.
    ink: Vec<f32>,
    font: SignFont,
}

impl Canvas {
    /// A black picture of so many pixels.
    pub fn new(width_px: u32, height_px: u32) -> EngineResult<Self> {
        if !(8..=4096).contains(&width_px) || !(8..=4096).contains(&height_px) {
            return Err(EngineError::InvalidValue(format!(
                "a canvas of {width_px} x {height_px} pixels: each side takes 8 to 4096"
            )));
        }
        let px = [width_px as usize, height_px as usize];
        Ok(Self {
            px,
            unit: height_px as f32 / 100.0,
            rgb: vec![[0.0; 3]; px[0] * px[1]],
            ink: Vec::new(),
            font: SignFont::Modern,
        })
    }

    /// The face of the lettering from here on.
    pub fn set_font(&mut self, font: SignFont) {
        self.font = font;
    }

    /// How wide the picture is where its height is 100.
    pub fn width(&self) -> f32 {
        self.px[0] as f32 / self.unit
    }

    /// Its size in pixels.
    pub fn size_px(&self) -> [u32; 2] {
        self.px.map(|n| n as u32)
    }

    /// One colour all over.
    pub fn clear(&mut self, color: Color) {
        self.rgb.fill([color.r, color.g, color.b]);
    }

    /// The pixels, opaque, as textures take them.
    pub fn texels(&self) -> Vec<u8> {
        // The curve is dear and there are many pixels: looked up.
        const FINE: usize = 8191;
        static CURVE: OnceLock<Vec<u8>> = OnceLock::new();
        let curve = CURVE.get_or_init(|| {
            let of = |i| (from_linear(i as f32 / FINE as f32) * 255.0).round() as u8;
            (0..=FINE).map(of).collect()
        });
        let byte = |v: f32| curve[(v.clamp(0.0, 1.0) * FINE as f32 + 0.5) as usize];
        self.rgb
            .iter()
            .flat_map(|c| [byte(c[0]), byte(c[1]), byte(c[2]), 255])
            .collect()
    }

    fn lay(&mut self, i: usize, color: Color, cover: f32) {
        let a = cover * color.a;
        let to = [color.r, color.g, color.b];
        for (c, t) in self.rgb[i].iter_mut().zip(to) {
            *c += (t - *c) * a;
        }
    }

    /// Paint where `far` (units outside the shape, below 0 inside) says so,
    /// within a box that holds the shape.
    fn shape(&mut self, lo: Vec2, hi: Vec2, color: Color, far: impl Fn(Vec2) -> f32) {
        let u = self.unit;
        let first = |v: f32| ((v * u).floor() - 1.0).max(0.0) as usize;
        let last = |v: f32, n: usize| (((v * u).ceil() + 1.0).max(0.0) as usize).min(n);
        for y in first(lo.y)..last(hi.y, self.px[1]) {
            for x in first(lo.x)..last(hi.x, self.px[0]) {
                let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) / u;
                let cover = (0.5 - far(p) * u).clamp(0.0, 1.0);
                if cover > 0.0 {
                    self.lay(y * self.px[0] + x, color, cover);
                }
            }
        }
    }

    /// Paint a box as thickly as `cover` says at each place, 0 to 1: a
    /// gradient, a soft glow, light that runs out.
    pub fn shade(
        &mut self,
        lo: impl Into<Vec2>,
        hi: impl Into<Vec2>,
        color: Color,
        cover: impl Fn(Vec2) -> f32,
    ) {
        let u = self.unit;
        let [lo, hi] = [lo.into(), hi.into()].map(|p| {
            (p * u)
                .round()
                .clamp(Vec2::ZERO, Vec2::new(self.px[0] as f32, self.px[1] as f32))
        });
        for y in lo.y as usize..hi.y as usize {
            for x in lo.x as usize..hi.x as usize {
                let a = cover(Vec2::new(x as f32 + 0.5, y as f32 + 0.5) / u).clamp(0.0, 1.0);
                if a > 0.0 {
                    self.lay(y * self.px[0] + x, color, a);
                }
            }
        }
    }

    /// A filled box.
    pub fn fill(&mut self, lo: impl Into<Vec2>, hi: impl Into<Vec2>, color: Color) {
        let (lo, hi) = (lo.into(), hi.into());
        self.shape(lo, hi, color, |p| (lo - p).max(p - hi).max_element());
    }

    /// A straight line with round ends.
    pub fn line(&mut self, a: impl Into<Vec2>, b: impl Into<Vec2>, wide: f32, color: Color) {
        let (a, b) = (a.into(), b.into());
        let (way, half) = (b - a, Vec2::splat(wide * 0.5));
        let long = way.length_squared().max(1.0e-9);
        self.shape(a.min(b) - half, a.max(b) + half, color, |p| {
            let t = ((p - a).dot(way) / long).clamp(0.0, 1.0);
            p.distance(a + way * t) - half.x
        });
    }

    /// A line through many points.
    pub fn path(&mut self, points: &[Vec2], wide: f32, color: Color) {
        for w in points.windows(2) {
            self.line(w[0], w[1], wide, color);
        }
    }

    /// A filled circle.
    pub fn disc(&mut self, middle: impl Into<Vec2>, radius: f32, color: Color) {
        let (c, r) = (middle.into(), Vec2::splat(radius));
        self.shape(c - r, c + r, color, |p| p.distance(c) - radius);
    }

    /// A part of a circle's line, in degrees from the top, clockwise.
    pub fn arc(
        &mut self,
        middle: impl Into<Vec2>,
        radius: f32,
        (from, to): (f32, f32),
        wide: f32,
        color: Color,
    ) {
        let c = middle.into();
        let reach = Vec2::splat(radius + wide * 0.5);
        let round = to - from >= 360.0;
        self.shape(c - reach, c + reach, color, |p| {
            let q = p - c;
            let band = (q.length() - radius).abs() - wide * 0.5;
            if round {
                return band;
            }
            let past = (q.x.atan2(-q.y).to_degrees() - from).rem_euclid(360.0);
            // Beyond its ends: how far the nearer one is.
            let over = (past - (to - from)).min(360.0 - past);
            band.max(over.to_radians() * radius)
        });
    }

    /// How wide a text is whose capitals are so high.
    pub fn text_width(&self, text: &str, high: f32) -> f32 {
        let f = font(self.font);
        width(f, text, scale_for_cap(f, high * self.unit)) / self.unit
    }

    /// A line of text whose capitals are `high`, its foot at `at`. Returns
    /// its width.
    pub fn text(
        &mut self,
        at: impl Into<Vec2>,
        end: TextEnd,
        high: f32,
        text: &str,
        color: Color,
    ) -> f32 {
        let (f, at) = (font(self.font), at.into() * self.unit);
        let scale = scale_for_cap(f, high * self.unit);
        let wide = width(f, text, scale);
        let x0 = match end {
            TextEnd::Left => at.x,
            TextEnd::Middle => at.x - wide * 0.5,
            TextEnd::Right => at.x - wide,
        };
        // Only the rows and columns the text can touch are looked at.
        let high_px = scale.y.ceil() as usize + 2;
        let top = (at.y - scale.y).floor().max(0.0) as usize;
        let rows = (high_px + high_px / 2).min(self.px[1].saturating_sub(top));
        let (w, mut ink) = (self.px[0], std::mem::take(&mut self.ink));
        ink.clear();
        ink.resize(w * rows, 0.0);
        run(f, text, scale, |id, x| {
            let place = ab_glyph::point(x0 + x, at.y - top as f32);
            stamp(
                f,
                id.with_scale_and_position(scale, place),
                &mut ink,
                w,
                rows,
            );
        });
        for (i, cover) in ink.iter().enumerate().filter(|(_, c)| **c > 0.0) {
            self.lay(top * w + i, color, *cover);
        }
        self.ink = ink;
        wide / self.unit
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::rgb;

    fn light(c: &Canvas, x: f32, y: f32) -> u8 {
        let px = ((y * c.unit) as usize * c.px[0] + (x * c.unit) as usize) * 4;
        c.texels()[px]
    }

    #[test]
    fn shapes_lie_where_they_are_asked_for_and_nowhere_else() {
        let mut c = Canvas::new(200, 100).unwrap();
        assert_eq!(c.width(), 200.0);
        let white = rgb(255, 255, 255);
        c.fill((10.0, 10.0), (20.0, 20.0), white);
        assert_eq!((light(&c, 15.0, 15.0), light(&c, 25.0, 15.0)), (255, 0));
        // A quarter from the top to the right.
        c.arc((100.0, 50.0), 30.0, (0.0, 90.0), 4.0, white);
        assert!(light(&c, 121.2, 28.8) > 200 && light(&c, 78.8, 28.8) == 0);
        assert!(light(&c, 121.2, 71.2) == 0 && light(&c, 100.0, 50.0) == 0);
        // A gradient fills its box and no more.
        c.shade((150.0, 10.0), (190.0, 20.0), white, |p| {
            (p.x - 150.0) / 40.0
        });
        assert!(light(&c, 186.0, 15.0) > light(&c, 160.0, 15.0) && light(&c, 160.0, 15.0) > 60);
        assert_eq!((light(&c, 145.0, 15.0), light(&c, 186.0, 25.0)), (0, 0));
        // Past the edge nothing breaks.
        c.line((-50.0, 90.0), (400.0, 90.0), 2.0, white);
        assert_eq!(light(&c, 199.0, 90.0), 255);
    }

    #[test]
    #[ignore = "full"] // it is the first to read the font
    fn a_text_ends_where_it_says() {
        let mut c = Canvas::new(300, 100).unwrap();
        let wide = c.text(
            (290.0, 60.0),
            TextEnd::Right,
            20.0,
            "1234 km",
            rgb(255, 255, 255),
        );
        assert!((wide - c.text_width("1234 km", 20.0)).abs() < 0.01 && wide > 40.0);
        let lit = |x0: f32, x1: f32| {
            (x0 as usize..x1 as usize).any(|x| (0..100).any(|y| light(&c, x as f32, y as f32) > 90))
        };
        assert!(lit(290.0 - wide, 290.0) && !lit(0.0, 288.0 - wide) && !lit(292.0, 300.0));
    }

    #[test]
    fn a_canvas_of_no_size_is_refused() {
        assert!(Canvas::new(0, 100).is_err() && Canvas::new(100, 9000).is_err());
    }
}
