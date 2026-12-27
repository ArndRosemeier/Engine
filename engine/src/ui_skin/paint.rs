//! Geometry for the skinned UI: anti-aliased discs, rings, arcs and
//! "spans" (rounded rectangles, hexagons, moon phases), each filled with the
//! layers of a material (gradients and tiled textures, see `skin.rs`).
//!
//! Everything is built in a widget's own units and then mapped through an
//! [`Xf`] (scale, rotate, move) to screen points. Edges are feathered over
//! one physical pixel, so shapes look as smooth as in a browser.

use egui::epaint::{Mesh, Vertex, WHITE_UV};
use egui::{pos2, vec2, Color32, Pos2, Rect, Shape, TextureId, Vec2};

/// Scale, rotation and translation, applied in that order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Xf {
    pub t: Vec2,
    pub s: f32,
    pub cos: f32,
    pub sin: f32,
}

impl Default for Xf {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Xf {
    pub const IDENTITY: Xf = Xf {
        t: Vec2::ZERO,
        s: 1.0,
        cos: 1.0,
        sin: 0.0,
    };

    pub fn translate(x: f32, y: f32) -> Xf {
        Xf {
            t: vec2(x, y),
            ..Xf::IDENTITY
        }
    }

    /// Clockwise on screen (y points down).
    pub fn rotate_deg(deg: f32) -> Xf {
        let (sin, cos) = deg.to_radians().sin_cos();
        Xf {
            cos,
            sin,
            ..Xf::IDENTITY
        }
    }

    pub fn scale(s: f32) -> Xf {
        Xf { s, ..Xf::IDENTITY }
    }

    pub fn apply(&self, p: Pos2) -> Pos2 {
        let (x, y) = (p.x * self.s, p.y * self.s);
        pos2(
            x * self.cos - y * self.sin + self.t.x,
            x * self.sin + y * self.cos + self.t.y,
        )
    }

    /// The inverse mapping (screen point back to local units).
    pub fn invert(&self, p: Pos2) -> Pos2 {
        let (x, y) = (p.x - self.t.x, p.y - self.t.y);
        let s = if self.s.abs() > 1e-6 { self.s } else { 1e-6 };
        pos2(
            (x * self.cos + y * self.sin) / s,
            (-x * self.sin + y * self.cos) / s,
        )
    }

    /// `self` after `inner`: points go through `inner` first.
    pub fn then(&self, inner: Xf) -> Xf {
        let t = self.apply(inner.t.to_pos2()).to_vec2();
        Xf {
            t,
            s: self.s * inner.s,
            cos: self.cos * inner.cos - self.sin * inner.sin,
            sin: self.sin * inner.cos + self.cos * inner.sin,
        }
    }

    /// Clockwise rotation in radians.
    pub fn angle(&self) -> f32 {
        self.sin.atan2(self.cos)
    }
}

/// A point on a circle; angles in degrees, 0 is up, clockwise.
pub fn polar(c: Pos2, r: f32, deg: f32) -> Pos2 {
    let (s, co) = deg.to_radians().sin_cos();
    pos2(c.x + r * s, c.y - r * co)
}

/// Triangles in local units with a coverage (0..1) per point, used as an
/// alpha factor: the feathered edges fade to 0.
#[derive(Default, Clone, Debug)]
pub struct Geom {
    pub pts: Vec<Pos2>,
    pub cov: Vec<f32>,
    pub idx: Vec<u32>,
    /// How many points one row of the grid has, and which of them are there
    /// for a gradient alone: one colour all over looks the same without.
    row: usize,
    shades: std::ops::Range<usize>,
}

impl Geom {
    /// Empty, with room for a grid of `rows` by `cols` points.
    fn for_grid(rows: usize, cols: usize) -> Geom {
        let quads = rows.saturating_sub(1) * cols.saturating_sub(1);
        Geom {
            pts: Vec::with_capacity(rows * cols),
            cov: Vec::with_capacity(rows * cols),
            idx: Vec::with_capacity(quads * 6),
            row: cols,
            shades: 0..0,
        }
    }

    /// The same shape without the points only a gradient needs.
    fn plain(&self) -> Geom {
        let keep: Vec<usize> = (0..self.row).filter(|i| !self.shades.contains(i)).collect();
        let rows = self.pts.len() / self.row.max(1);
        let mut g = Geom::for_grid(rows, keep.len());
        for r in 0..rows {
            for i in &keep {
                g.pts.push(self.pts[r * self.row + i]);
                g.cov.push(self.cov[r * self.row + i]);
            }
        }
        g.grid(rows, keep.len(), 0);
        g
    }

    fn grid(&mut self, rows: usize, cols: usize, base: u32) {
        for r in 0..rows.saturating_sub(1) {
            for c in 0..cols.saturating_sub(1) {
                let a = base + (r * cols + c) as u32;
                let b = a + 1;
                let d = a + cols as u32;
                let e = d + 1;
                self.idx.extend_from_slice(&[a, b, e, a, e, d]);
            }
        }
    }

    /// Rings of (radius, coverage) between two angles. `fa` feathers the
    /// cut ends (degrees); pass 0 for a full circle.
    pub fn polar(c: Pos2, rings: &[(f32, f32)], a0: f32, a1: f32, fa: f32, px: f32) -> Geom {
        let span = (a1 - a0).abs();
        let rmax = rings.iter().map(|r| r.0).fold(0.0_f32, f32::max);
        // As long as a segment may be before it leaves the curve by a
        // twentieth of a pixel. No longer than 12 pixels, for the gradients.
        let r_px = rmax / px.max(1e-4);
        let seg_px = (8.0 * r_px * 0.05).sqrt().clamp(2.5, 12.0);
        let segs = ((r_px * span.to_radians() / seg_px) as usize).clamp(6, 720);
        let full = span >= 359.99 || fa <= 0.0;
        let mut cols: Vec<(f32, f32)> = Vec::with_capacity(segs + 3);
        if full {
            for i in 0..=segs {
                cols.push((a0 + (a1 - a0) * i as f32 / segs as f32, 1.0));
            }
        } else {
            let dir = (a1 - a0).signum();
            let h = (fa * 0.5).min(span * 0.5);
            let b0 = a0 + dir * h;
            let b1 = a1 - dir * h;
            cols.push((a0 - dir * h, 0.0));
            for i in 0..=segs {
                cols.push((b0 + (b1 - b0) * i as f32 / segs as f32, 1.0));
            }
            cols.push((a1 + dir * h, 0.0));
            // Very short arcs: thinner than the feather, fade them.
            let k = (span / fa.max(1e-4)).min(1.0);
            for c in cols.iter_mut() {
                c.1 *= k;
            }
        }
        let mut g = Geom::for_grid(cols.len(), rings.len());
        for &(a, ca) in &cols {
            let (sin, cos) = a.to_radians().sin_cos();
            for &(r, cr) in rings {
                let r = r.max(0.0);
                g.pts.push(pos2(c.x + r * sin, c.y - r * cos));
                g.cov.push(ca * cr);
            }
        }
        g.grid(cols.len(), rings.len(), 0);
        // grid() walks rows of `rings.len()` points: that is what we built.
        g
    }

    fn shaded_by(mut self, shades: std::ops::Range<usize>) -> Geom {
        self.shades = shades;
        self
    }

    /// x-ranges per y (left, right) between `y0` and `y1`: rounded
    /// rectangles, hexagons, moon phases. Both sides are feathered along
    /// their slope; the top and bottom rows fade too.
    pub fn spans(
        y0: f32,
        y1: f32,
        span: impl Fn(f32) -> (f32, f32),
        rows: usize,
        inner_cols: usize,
        px: f32,
    ) -> Geom {
        if y1 <= y0 {
            return Geom::default();
        }
        let f = px;
        let h = y1 - y0;
        let rows = rows.max(2);
        let mut ys: Vec<(f32, f32)> = Vec::with_capacity(rows + 4);
        let vk = (h / f).min(1.0);
        ys.push((y0 - f * 0.5, 0.0));
        if h > f {
            ys.push((y0 + f * 0.5, 1.0));
            for i in 1..rows {
                let y = y0 + f * 0.5 + (h - f) * i as f32 / rows as f32;
                ys.push((y, 1.0));
            }
            ys.push((y1 - f * 0.5, 1.0));
        } else {
            ys.push(((y0 + y1) * 0.5, vk));
        }
        ys.push((y1 + f * 0.5, 0.0));
        let cols = inner_cols.max(1) + 3; // fade, edge, inner.., edge, fade
        let mut g = Geom::for_grid(ys.len(), cols);
        let eps = (h * 0.01).max(1e-3);
        for &(y, cy) in &ys {
            let yc = y.clamp(y0, y1);
            let (xl, xr) = span(yc);
            let (xl, xr) = if xr < xl { (xl, xl) } else { (xl, xr) };
            let (al, ar) = span((yc - eps).max(y0));
            let (bl, br) = span((yc + eps).min(y1));
            let sl = ((bl - al) / (2.0 * eps)).abs().min(6.0);
            let sr = ((br - ar) / (2.0 * eps)).abs().min(6.0);
            let hl = f * (1.0 + sl * sl).sqrt() * 0.5;
            let hr = f * (1.0 + sr * sr).sqrt() * 0.5;
            let w = xr - xl;
            let (il, ir, k) = if w > hl + hr {
                (xl + hl, xr - hr, 1.0)
            } else {
                let m = (xl + xr) * 0.5;
                (m, m, (w / (hl + hr)).clamp(0.0, 1.0))
            };
            g.pts.push(pos2(xl - hl, y));
            g.cov.push(0.0);
            let n = cols - 2;
            for i in 0..n {
                let x = il + (ir - il) * i as f32 / (n - 1).max(1) as f32;
                g.pts.push(pos2(x, y));
                g.cov.push(cy * k);
            }
            g.pts.push(pos2(xr + hr, y));
            g.cov.push(0.0);
        }
        g.grid(ys.len(), cols, 0);
        g.shades = 2..cols - 2;
        g
    }

    pub fn transformed(mut self, xf: Xf) -> Geom {
        for p in &mut self.pts {
            *p = xf.apply(*p);
        }
        self
    }
}

/// A disc of radius `r`.
pub fn disc(c: Pos2, r: f32, px: f32) -> Geom {
    if r <= px * 0.5 {
        let k = (r / (px * 0.5)).clamp(0.0, 1.0);
        return Geom::polar(c, &[(0.0, k), (px, 0.0)], 0.0, 360.0, 0.0, px);
    }
    Geom::polar(
        c,
        &[
            (0.0, 1.0),
            (r * 0.35, 1.0),
            (r * 0.7, 1.0),
            (r - px * 0.5, 1.0),
            (r + px * 0.5, 0.0),
        ],
        0.0,
        360.0,
        0.0,
        px,
    )
    .shaded_by(1..3)
}

/// A ring (or an arc of it when `a0..a1` is less than a full turn) between
/// two radii.
pub fn band(c: Pos2, r0: f32, r1: f32, a0: f32, a1: f32, px: f32) -> Geom {
    let (r0, r1) = (r0.min(r1), r0.max(r1));
    let w = r1 - r0;
    let rm = (r0 + r1) * 0.5;
    let rings: Vec<(f32, f32)> = if w >= px {
        vec![
            (r0 - px * 0.5, 0.0),
            (r0 + px * 0.5, 1.0),
            (rm, 1.0),
            (r1 - px * 0.5, 1.0),
            (r1 + px * 0.5, 0.0),
        ]
    } else {
        vec![(rm - px, 0.0), (rm, w / px), (rm + px, 0.0)]
    };
    let fa = if (a1 - a0).abs() >= 359.99 {
        0.0
    } else {
        (px / rm.max(px)).to_degrees()
    };
    let shades = if w >= px { 2..3 } else { 0..0 };
    Geom::polar(c, &rings, a0, a1, fa, px).shaded_by(shades)
}

/// A soft glow: full `alpha_in` at `r0`, fading to nothing at `r1`.
pub fn glow(c: Pos2, r0: f32, r1: f32, px: f32) -> Geom {
    // Soft all over: its circles need no more points than a ramp shows.
    let px = (px * 6.0).min((r1 - r0) * 0.25).max(px);
    let mut rings = vec![];
    if r0 > 0.0 {
        rings.push((0.0, 1.0));
    }
    for i in 0..=8 {
        let t = i as f32 / 8.0;
        let fall = 1.0 - t;
        rings.push((r0 + (r1 - r0) * t, crate::ease::s_curve(fall)));
    }
    Geom::polar(c, &rings, 0.0, 360.0, 0.0, px)
}

/// Corner radii (x, y) of a rounded rectangle: top-left, top-right,
/// bottom-right, bottom-left.
pub type Corners = [Vec2; 4];

pub fn corners(r: [f32; 4]) -> Corners {
    [
        Vec2::splat(r[0]),
        Vec2::splat(r[1]),
        Vec2::splat(r[2]),
        Vec2::splat(r[3]),
    ]
}

fn corner_inset(r: Vec2, dy: f32) -> f32 {
    if r.x <= 0.0 || r.y <= 0.0 || dy <= 0.0 {
        return 0.0;
    }
    let k = (dy / r.y).min(1.0);
    r.x - r.x * (1.0 - k * k).max(0.0).sqrt()
}

pub fn round_rect(rect: Rect, c: Corners, px: f32) -> Geom {
    let (top, bot) = (rect.min.y, rect.max.y);
    let (l, r) = (rect.min.x, rect.max.x);
    let half = rect.size() * 0.5;
    let c = c.map(|v| vec2(v.x.min(half.x), v.y.min(half.y)));
    let rows = ((rect.height() / px / 3.0) as usize).clamp(6, 160);
    Geom::spans(
        top,
        bot,
        |y| {
            let il =
                corner_inset(c[0], top + c[0].y - y).max(corner_inset(c[3], y - (bot - c[3].y)));
            let ir =
                corner_inset(c[1], top + c[1].y - y).max(corner_inset(c[2], y - (bot - c[2].y)));
            (l + il, r - ir)
        },
        rows,
        6,
        px,
    )
}

/// A hexagon with flat top and bottom and points left and right, in `rect`.
pub fn hexagon(rect: Rect, px: f32) -> Geom {
    let c = rect.center();
    let (hw, hh) = (rect.width() * 0.5, rect.height() * 0.5);
    Geom::spans(
        rect.min.y,
        rect.max.y,
        |y| {
            let t = ((y - c.y) / hh).abs().min(1.0);
            let w = hw - hw * 0.5 * t;
            (c.x - w, c.x + w)
        },
        24,
        4,
        px,
    )
}

/// The part of a disc that a moon phase `p` (0 none, 1 full) covers,
/// filling from the side `deg` points to (0 = from the left, like the
/// mock: the frost creeps in from the left limb).
pub fn phase(c: Pos2, r: f32, p: f32, deg: f32, px: f32) -> Option<Geom> {
    let p = p.clamp(0.0, 1.0);
    if p <= 0.002 {
        return None;
    }
    if p >= 0.998 {
        return Some(disc(c, r, px));
    }
    let k = 2.0 * p - 1.0;
    let g = Geom::spans(
        -r,
        r,
        |y| {
            let w = (r * r - y * y).max(0.0).sqrt();
            (-w, k * w)
        },
        48,
        4,
        px,
    );
    Some(g.transformed(Xf::translate(c.x, c.y).then(Xf::rotate_deg(deg))))
}

/// Gradient stop colours, sRGB with straight alpha, 0..1.
pub type Rgbaf = [f32; 4];

/// How a layer's colour varies over the shape's box.
#[derive(Clone, Debug, PartialEq)]
pub enum Grad {
    /// One colour.
    Flat,
    /// Along an angle in degrees: 0 runs left to right, 90 top to bottom.
    Linear(f32),
    /// From a centre (box fractions) out to a radius (fraction of the box).
    Radial([f32; 3]),
}

/// One painted layer: a gradient, optionally multiplied by a texture.
#[derive(Clone, Debug)]
pub struct Paint {
    pub grad: Grad,
    pub stops: Vec<(f32, Rgbaf)>,
    /// A texture (white with alpha) multiplied in, with its tile size in
    /// local units (`0` covers the box, keeping the image's aspect), and
    /// the image's width over height.
    pub texture: Option<(TextureId, f32, f32)>,
    pub opacity: f32,
}

impl Paint {
    pub fn flat(c: Rgbaf) -> Paint {
        Paint {
            grad: Grad::Flat,
            stops: vec![(0.0, c)],
            texture: None,
            opacity: 1.0,
        }
    }

    /// The colour at a place in the box (0..1 each way).
    #[cfg(test)]
    fn color_at(&self, u: Vec2) -> Rgbaf {
        self.shade()(u)
    }

    /// Like [`Self::color_at`] for many places: what depends on the paint
    /// alone is worked out once.
    fn shade(&self) -> impl Fn(Vec2) -> Rgbaf + '_ {
        let (s, c) = match self.grad {
            Grad::Linear(a) => a.to_radians().sin_cos(),
            _ => (0.0, 1.0),
        };
        let reach = 0.5 * (c.abs() + s.abs());
        move |u| {
            let t = match self.grad {
                Grad::Flat => 0.0,
                Grad::Linear(_) => {
                    let d = (u.x - 0.5) * c + (u.y - 0.5) * s;
                    0.5 + d / reach.max(1e-4) * 0.5
                }
                Grad::Radial([cx, cy, r]) => ((u - vec2(cx, cy)).length() / r.max(1e-4)).min(1.0),
            };
            sample(&self.stops, t)
        }
    }
}

pub fn sample(stops: &[(f32, Rgbaf)], t: f32) -> Rgbaf {
    match stops {
        [] => [0.0; 4],
        [only] => only.1,
        _ => {
            if t <= stops[0].0 {
                return stops[0].1;
            }
            for w in stops.windows(2) {
                let (a, b) = (w[0], w[1]);
                if t <= b.0 {
                    let k = ((t - a.0) / (b.0 - a.0).max(1e-6)).clamp(0.0, 1.0);
                    return std::array::from_fn(|i| a.1[i] + (b.1[i] - a.1[i]) * k);
                }
            }
            stops[stops.len() - 1].1
        }
    }
}

pub fn to_color32(c: Rgbaf, alpha: f32) -> Color32 {
    let a = (c[3] * alpha).clamp(0.0, 1.0);
    Color32::from_rgba_unmultiplied(
        (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        (a * 255.0 + 0.5) as u8,
    )
}

/// Turn local geometry into a mesh for one paint layer. `bbox` is the box
/// the gradient spans (local units), `xf` maps to screen points, `uv0` moves
/// a tiled texture so neighbours do not show the same pattern.
pub fn mesh(
    geom: &Geom,
    paint: &Paint,
    bbox: Rect,
    xf: Xf,
    uv0: Vec2,
    alpha: f32,
) -> Option<Shape> {
    if geom.idx.is_empty() || alpha * paint.opacity <= 0.002 {
        return None;
    }
    let size = vec2(bbox.width().max(1e-4), bbox.height().max(1e-4));
    let (tex, tile, aspect) = match paint.texture {
        Some((t, tile, aspect)) => (t, tile, aspect),
        None => (TextureId::default(), -1.0, 1.0),
    };
    // Cover: the part of the image that fills the box.
    let box_aspect = size.x / size.y;
    let (cx, cy) = if aspect > box_aspect {
        (box_aspect / aspect, 1.0)
    } else {
        (1.0, aspect / box_aspect)
    };
    let a = alpha * paint.opacity;
    // One colour all over: only the coverage makes a difference, and most
    // neighbours share it.
    let one =
        (paint.grad == Grad::Flat || paint.stops.len() < 2).then(|| sample(&paint.stops, 0.0));
    let plain = (one.is_some() && !geom.shades.is_empty()).then(|| geom.plain());
    let geom = plain.as_ref().unwrap_or(geom);
    let mut m = Mesh::with_texture(tex);
    m.vertices.reserve(geom.pts.len());
    let shade = paint.shade();
    let mut last = (f32::NAN, Color32::TRANSPARENT);
    for (p, &cov) in geom.pts.iter().zip(&geom.cov) {
        let u = (*p - bbox.min) / size;
        let color = match one {
            Some(c) => {
                if last.0 != cov {
                    last = (cov, to_color32(c, a * cov));
                }
                last.1
            }
            None => to_color32(shade(u), a * cov),
        };
        let uv = if tile < 0.0 {
            WHITE_UV
        } else if tile == 0.0 {
            pos2(0.5 + (u.x - 0.5) * cx, 0.5 + (u.y - 0.5) * cy)
        } else {
            ((p.to_vec2() + uv0) / tile).to_pos2()
        };
        m.vertices.push(Vertex {
            pos: xf.apply(*p),
            uv,
            color,
        });
    }
    m.indices.extend_from_slice(&geom.idx);
    Some(Shape::mesh(m))
}

/// A mesh showing an image (`uv` rectangle of it) over `bbox`, "cover"-fit
/// like CSS `object-fit: cover`.
pub fn image_mesh(
    geom: &Geom,
    tex: TextureId,
    image_aspect: f32,
    bbox: Rect,
    xf: Xf,
    tint: Color32,
    alpha: f32,
) -> Option<Shape> {
    if geom.idx.is_empty() || alpha <= 0.002 {
        return None;
    }
    let size = vec2(bbox.width().max(1e-4), bbox.height().max(1e-4));
    let box_aspect = size.x / size.y;
    // Part of the image that is shown.
    let (sx, sy) = if image_aspect > box_aspect {
        (box_aspect / image_aspect, 1.0)
    } else {
        (1.0, image_aspect / box_aspect)
    };
    let mut m = Mesh::with_texture(tex);
    m.vertices.reserve(geom.pts.len());
    for (p, &cov) in geom.pts.iter().zip(&geom.cov) {
        let u = (*p - bbox.min) / size;
        let uv = pos2(0.5 + (u.x - 0.5) * sx, 0.5 + (u.y - 0.5) * sy);
        m.vertices.push(Vertex {
            pos: xf.apply(*p),
            uv,
            color: tint.gamma_multiply(alpha * cov),
        });
    }
    m.indices.extend_from_slice(&geom.idx);
    Some(Shape::mesh(m))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn xf_composes_and_inverts() {
        let a = Xf::translate(10.0, 5.0)
            .then(Xf::rotate_deg(90.0))
            .then(Xf::scale(2.0));
        let p = a.apply(pos2(1.0, 0.0));
        // scale to (2,0), rotate clockwise 90 deg on screen to (0,2), move.
        assert!((p - pos2(10.0, 7.0)).length() < 1e-4, "{p:?}");
        let back = a.invert(p);
        assert!((back - pos2(1.0, 0.0)).length() < 1e-4);
    }

    #[test]
    #[ignore = "full"]
    fn phase_covers_its_share_of_the_disc() {
        // Coverage-weighted area of the phase shape is about p of the disc.
        for p in [0.25_f32, 0.5, 0.8] {
            let g = phase(Pos2::ZERO, 10.0, p, 0.0, 0.05).unwrap();
            let mut area = 0.0;
            for t in g.idx.chunks(3) {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| g.pts[i as usize]);
                let cov =
                    (g.cov[t[0] as usize] + g.cov[t[1] as usize] + g.cov[t[2] as usize]) / 3.0;
                area += ((b - a).x * (c - a).y - (b - a).y * (c - a).x).abs() * 0.5 * cov;
            }
            let want = std::f32::consts::PI * 100.0 * p;
            assert!((area - want).abs() / want < 0.04, "p {p}: {area} vs {want}");
        }
        assert!(phase(Pos2::ZERO, 10.0, 0.0, 0.0, 0.05).is_none());
    }

    #[test]
    #[ignore = "full"]
    fn gradients_reach_both_ends() {
        let stops = vec![(0.0, [1.0, 0.0, 0.0, 1.0]), (1.0, [0.0, 0.0, 1.0, 1.0])];
        let p = Paint {
            grad: Grad::Linear(90.0),
            stops,
            texture: None,
            opacity: 1.0,
        };
        assert!(p.color_at(vec2(0.5, 0.0))[0] > 0.99);
        assert!(p.color_at(vec2(0.5, 1.0))[2] > 0.99);
        let d = Paint {
            grad: Grad::Linear(45.0),
            ..p.clone()
        };
        assert!(d.color_at(vec2(0.0, 0.0))[0] > 0.99);
        assert!(d.color_at(vec2(1.0, 1.0))[2] > 0.99);
    }

    /// Every shape asks once for the memory it needs, and a shape of one
    /// colour gets the colours of a gradient between two equal ones.
    #[test]
    #[ignore = "full"]
    fn shapes_take_their_memory_once_and_keep_their_colours() {
        let px = 0.7;
        let box_ = Rect::from_min_size(Pos2::ZERO, vec2(100.0, 40.0));
        for g in [
            disc(Pos2::ZERO, 30.0, px),
            band(Pos2::ZERO, 10.0, 20.0, -20.0, 40.0, px),
            glow(Pos2::ZERO, 5.0, 20.0, px),
            round_rect(box_, corners([4.0, 16.0, 4.0, 4.0]), px),
        ] {
            assert_eq!(
                (g.pts.capacity(), g.cov.capacity(), g.idx.capacity()),
                (g.pts.len(), g.cov.len(), g.idx.len())
            );
            let c = [0.9, 0.4, 0.2, 0.8];
            let flat = Paint::flat(c);
            let graded = Paint {
                grad: Grad::Linear(30.0),
                stops: vec![(0.0, c), (1.0, c)],
                ..flat.clone()
            };
            let colours = |p: &Paint| match mesh(&g, p, box_, Xf::IDENTITY, Vec2::ZERO, 0.7) {
                Some(Shape::Mesh(m)) => m.vertices.iter().map(|v| v.color).collect::<Vec<_>>(),
                other => panic!("no mesh: {other:?}"),
            };
            // One colour leaves out the points that only a gradient needs.
            let kept: Vec<_> = (colours(&graded).into_iter().enumerate())
                .filter(|(i, _)| !g.shades.contains(&(i % g.row)))
                .map(|(_, c)| c)
                .collect();
            assert_eq!(colours(&flat), kept);
        }
    }

    #[test]
    fn geometry_has_no_nan() {
        let px = 0.7;
        for g in [
            disc(Pos2::ZERO, 0.2, px),
            disc(Pos2::ZERO, 30.0, px),
            band(Pos2::ZERO, 10.0, 10.3, -20.0, 40.0, px),
            band(Pos2::ZERO, 10.0, 20.0, 0.0, 360.0, px),
            round_rect(
                Rect::from_min_size(Pos2::ZERO, vec2(100.0, 40.0)),
                corners([4.0, 16.0, 4.0, 4.0]),
                px,
            ),
            round_rect(
                Rect::from_min_size(Pos2::ZERO, vec2(1.0, 0.5)),
                corners([4.0; 4]),
                px,
            ),
            hexagon(Rect::from_min_size(Pos2::ZERO, vec2(72.0, 64.0)), px),
            glow(Pos2::ZERO, 5.0, 20.0, px),
        ] {
            assert!(!g.idx.is_empty());
            assert!(g.pts.iter().all(|p| p.x.is_finite() && p.y.is_finite()));
            assert!(g.idx.iter().all(|&i| (i as usize) < g.pts.len()));
        }
    }
}
