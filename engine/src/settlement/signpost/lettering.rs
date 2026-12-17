//! The lettered faces of a signpost's boards: a small texture per signpost
//! that carries the board's own grain (from the material's texgen layer), its
//! paint, worn edges and the lettering, carved, painted, burnt, inlaid or
//! glowing, as albedo, normal, occlusion-roughness-metal and emission maps.

use super::{Finish, SignFont, SignStyle};
use crate::error::{EngineError, EngineResult};
use crate::mesh::{AlbedoMap, MaterialMaps};
use crate::settlement::building::Rgb;
use crate::texgen::TextureLayer;
use ab_glyph::{Font, FontVec, PxScale, ScaleFont, VariableFont};
use std::sync::OnceLock;

/// Texels per metre of board face: letters stay crisp at arm's length.
pub(super) const TEXELS_PER_M: f32 = 420.0;
/// Empty texels round each board's strip, so mip levels never bleed one
/// board into the next.
const PAD: usize = 4;

/// One font as loaded, with the weight a variable font is set to.
fn font(f: SignFont) -> &'static FontVec {
    macro_rules! slot {
        ($file:literal, $weight:expr) => {{
            static S: OnceLock<FontVec> = OnceLock::new();
            S.get_or_init(|| {
                let bytes = include_bytes!(concat!("../../../assets/fonts/", $file));
                let mut v = FontVec::try_from_vec(bytes.to_vec()).expect("a bundled font");
                if let Some(w) = $weight {
                    v.set_variation(b"wght", w);
                }
                v
            })
        }};
    }
    match f {
        SignFont::Roman => slot!("Cinzel.ttf", Some(700.0f32)),
        SignFont::Friendly => slot!("Elsie-Regular.ttf", None::<f32>),
        SignFont::Calligraphy => slot!("Fondamento-Regular.ttf", None::<f32>),
        SignFont::Organic => slot!("Almendra-Bold.ttf", None::<f32>),
        SignFont::Runic => slot!("Metamorphous-Regular.ttf", None::<f32>),
        SignFont::Blackletter => slot!("PirataOne-Regular.ttf", None::<f32>),
        SignFont::Stencil => slot!("StardosStencil-Bold.ttf", None::<f32>),
        SignFont::Noble => slot!("CinzelDecorative-Bold.ttf", None::<f32>),
        SignFont::Block => slot!("GermaniaOne-Regular.ttf", None::<f32>),
        SignFont::Engraved => slot!("MarcellusSC-Regular.ttf", None::<f32>),
    }
}

/// The size (px scale) that makes the font's capital H `cap_px` tall.
fn scale_for_cap(f: &FontVec, cap_px: f32) -> PxScale {
    let probe = PxScale::from(100.0);
    let id = f.glyph_id('H');
    let g = id.with_scale(probe);
    let cap = f
        .outline_glyph(g)
        .map(|o| o.px_bounds().height())
        .filter(|h| *h > 1.0)
        .unwrap_or(70.0);
    PxScale::from(100.0 * cap_px / cap)
}

/// How wide a line is, in pixels, at `scale`.
fn width(f: &FontVec, text: &str, scale: PxScale) -> f32 {
    let s = f.as_scaled(scale);
    let mut w = 0.0;
    let mut prev = None;
    for ch in text.chars() {
        let id = s.glyph_id(ch);
        if let Some(p) = prev {
            w += s.kern(p, id);
        }
        w += s.h_advance(id);
        prev = Some(id);
    }
    w
}

/// Draws a line's coverage (max-combined) into `cov` (`w` x `h`), its left
/// edge at `x0` and its baseline at `base`, in pixels.
#[allow(clippy::too_many_arguments)]
fn draw(
    f: &FontVec,
    text: &str,
    scale: PxScale,
    x0: f32,
    base: f32,
    cov: &mut [f32],
    w: usize,
    h: usize,
) {
    let s = f.as_scaled(scale);
    let mut x = x0;
    let mut prev = None;
    for ch in text.chars() {
        let id = s.glyph_id(ch);
        if let Some(p) = prev {
            x += s.kern(p, id);
        }
        let g = id.with_scale_and_position(scale, ab_glyph::point(x, base));
        if let Some(o) = f.outline_glyph(g) {
            let b = o.px_bounds();
            o.draw(|gx, gy, c| {
                let px = b.min.x as i32 + gx as i32;
                let py = b.min.y as i32 + gy as i32;
                if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h {
                    let i = py as usize * w + px as usize;
                    cov[i] = cov[i].max(c.min(1.0));
                }
            });
        }
        x += s.h_advance(id);
        prev = Some(id);
    }
}

/// One arm's two lines of lettering, measured for a board.
pub(super) struct Wording {
    name: String,
    note: String,
    name_scale: PxScale,
    note_scale: PxScale,
    /// Widest line, in metres.
    pub(super) width_m: f32,
}

/// Sizes an arm's name and note to the board's height; a long name is
/// set smaller so the board stays within `max_text_m`.
pub(super) fn word(style: &SignStyle, name: &str, note: &str, max_text_m: f32) -> Wording {
    let f = font(style.letters.font);
    let h = style.board.height * style.scale;
    let tpm = TEXELS_PER_M;
    let mut name_scale = scale_for_cap(f, style.letters.size * h * tpm);
    let note_scale = scale_for_cap(f, style.letters.size * 0.55 * h * tpm);
    let mut wn = width(f, name, name_scale);
    let max_px = max_text_m * tpm;
    if wn > max_px && wn > 0.0 {
        let k = (max_px / wn).max(0.55);
        name_scale = PxScale::from(name_scale.y * k);
        wn *= k;
    }
    let wt = width(f, note, note_scale);
    Wording {
        name: name.to_string(),
        note: note.to_string(),
        name_scale,
        note_scale,
        width_m: wn.max(wt) / tpm,
    }
}

/// A board face to letter: its outline (board metres: a from the post end,
/// y from the bottom edge), length, height and wording.
pub(super) struct Face<'a> {
    pub(super) outline: &'a [[f32; 2]],
    pub(super) length: f32,
    pub(super) height: f32,
    pub(super) wording: &'a Wording,
    pub(super) seed: u32,
}

/// The lettered faces of one signpost: maps, and where each board's strip
/// lies in them (v from, v to).
pub(super) struct Faces {
    pub(super) maps: (AlbedoMap, MaterialMaps),
    pub(super) strips: Vec<[f32; 2]>,
}

fn hash(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ seed.wrapping_mul(0xcb1a_b31f);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    (h & 0xffff) as f32 / 65535.0
}

/// Smooth value noise, 0..1, at cell size 1.
fn noise(x: f32, y: f32, seed: u32) -> f32 {
    let (xi, yi) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - xi as f32, y - yi as f32);
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let a = hash(xi, yi, seed);
    let b = hash(xi + 1, yi, seed);
    let c = hash(xi, yi + 1, seed);
    let d = hash(xi + 1, yi + 1, seed);
    let top = a + (b - a) * sx;
    let bot = c + (d - c) * sx;
    top + (bot - top) * sy
}

fn fbm(x: f32, y: f32, seed: u32) -> f32 {
    noise(x, y, seed) * 0.55
        + noise(x * 2.3, y * 2.3, seed ^ 0x51) * 0.3
        + noise(x * 5.1, y * 5.1, seed ^ 0x93) * 0.15
}

/// Distance (m) from `p` to the polygon's edge, positive inside.
fn edge_distance(poly: &[[f32; 2]], p: [f32; 2]) -> f32 {
    let mut best = f32::MAX;
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
        let l2 = (ex * ex + ey * ey).max(1e-12);
        let t = (((p[0] - a[0]) * ex + (p[1] - a[1]) * ey) / l2).clamp(0.0, 1.0);
        let (dx, dy) = (p[0] - a[0] - ex * t, p[1] - a[1] - ey * t);
        best = best.min((dx * dx + dy * dy).sqrt());
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < a[0] + (p[1] - a[1]) / (b[1] - a[1]) * ex {
            inside = !inside;
        }
    }
    if inside {
        best
    } else {
        -best
    }
}

/// A box blur of radius `r` px (two passes: close to a gaussian).
fn blur(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    if r == 0 {
        return src.to_vec();
    }
    let mut a = src.to_vec();
    let mut b = vec![0.0; src.len()];
    for _ in 0..2 {
        for y in 0..h {
            let row = &a[y * w..(y + 1) * w];
            let mut acc = 0.0;
            let span = (2 * r + 1) as f32;
            for x in 0..(r + 1).min(w) {
                acc += row[x];
            }
            acc += row[0] * r as f32;
            for x in 0..w {
                b[y * w + x] = acc / span;
                let add = row[(x + r + 1).min(w - 1)];
                let sub = row[x.saturating_sub(r)];
                acc += add - sub;
            }
        }
        for x in 0..w {
            let mut acc = 0.0;
            let span = (2 * r + 1) as f32;
            for y in 0..(r + 1).min(h) {
                acc += b[y * w + x];
            }
            acc += b[x] * r as f32;
            for y in 0..h {
                a[y * w + x] = acc / span;
                let add = b[(y + r + 1).min(h - 1) * w + x];
                let sub = b[y.saturating_sub(r) * w + x];
                acc += add - sub;
            }
        }
    }
    a
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn smooth(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn srgb_to_lin(c: f32) -> f32 {
    c.powf(2.2)
}

fn lin_to_srgb(c: f32) -> f32 {
    c.clamp(0.0, 1.0).powf(1.0 / 2.2)
}

fn rgb_f(c: Rgb) -> [f32; 3] {
    c.map(|v| srgb_to_lin(v as f32 / 255.0))
}

/// Samples a texgen layer at board metres (wrapping), giving linear albedo,
/// the layer's tangent normal and its occlusion and roughness.
struct LayerSample<'a> {
    l: &'a TextureLayer,
    ox: f32,
    oy: f32,
}

impl LayerSample<'_> {
    fn at(&self, a: f32, y: f32) -> ([f32; 3], [f32; 3], f32, f32) {
        let s = self.l.size as i32;
        let u = (a + self.ox) / self.l.tile_metres;
        let v = (y + self.oy) / self.l.tile_metres;
        let x = ((u * s as f32).floor() as i32).rem_euclid(s) as usize;
        // Image rows run top-down; board y runs up.
        let yy = ((-v * s as f32).floor() as i32).rem_euclid(s) as usize;
        let i = (yy * s as usize + x) * 4;
        let al = [
            srgb_to_lin(self.l.albedo[i] as f32 / 255.0),
            srgb_to_lin(self.l.albedo[i + 1] as f32 / 255.0),
            srgb_to_lin(self.l.albedo[i + 2] as f32 / 255.0),
        ];
        let n = [
            self.l.normal[i] as f32 / 127.5 - 1.0,
            self.l.normal[i + 1] as f32 / 127.5 - 1.0,
            self.l.normal[i + 2] as f32 / 127.5 - 1.0,
        ];
        (
            al,
            n,
            self.l.orm[i] as f32 / 255.0,
            self.l.orm[i + 1] as f32 / 255.0,
        )
    }
}

/// Letters every board's face into one set of maps.
pub(super) fn letter(
    style: &SignStyle,
    layer: &TextureLayer,
    face_tint: Rgb,
    faces: &[Face],
) -> EngineResult<Faces> {
    if faces.is_empty() {
        return Err(EngineError::InvalidValue(
            "a signpost needs at least one arm".into(),
        ));
    }
    let tpm = TEXELS_PER_M;
    let sizes: Vec<(usize, usize)> = faces
        .iter()
        .map(|f| {
            (
                ((f.length * tpm).ceil() as usize).max(8),
                ((f.height * tpm).ceil() as usize).max(8),
            )
        })
        .collect();
    let w = (sizes.iter().map(|s| s.0).max().unwrap_or(8) + 2 * PAD).next_multiple_of(4);
    let total_h = sizes
        .iter()
        .map(|s| s.1 + 2 * PAD)
        .sum::<usize>()
        .next_multiple_of(4);
    let mut albedo = vec![0u8; w * total_h * 4];
    let mut normal = vec![0u8; w * total_h * 4];
    let mut orm = vec![0u8; w * total_h * 4];
    let glow = style.letters.finish == Finish::Glowing;
    let mut emissive = if glow {
        vec![0u8; w * total_h * 4]
    } else {
        vec![]
    };
    let mut strips = Vec::with_capacity(faces.len());
    let mut row0 = 0usize;
    let f = font(style.letters.font);
    let paint = style.board.paint.map(rgb_f);
    let tint = rgb_f(face_tint);
    let ink = rgb_f(style.letters.color);
    let border = style.letters.border.map(rgb_f);
    for (fi, (face, &(sw, sh))) in faces.iter().zip(&sizes).enumerate() {
        let seed = face.seed.wrapping_mul(2654435761).wrapping_add(fi as u32);
        // Strip pixel (x, y) is board point (a, y): x from the post end, y
        // from the top edge down. The strip spans the board's whole box.
        let (bw, bh) = (sw + 2 * PAD, sh + 2 * PAD);
        let mut cov = vec![0.0f32; bw * bh];
        // Two lines, centred on the board's text box (the board is made
        // long enough for its widest line plus equal margins).
        let wd = face.wording;
        let name_cap = wd.name_scale.y * 0.7;
        let gap = sh as f32 * 0.09;
        let has_note = !wd.note.is_empty();
        let block = if has_note {
            name_cap + gap + wd.note_scale.y * 0.7
        } else {
            name_cap
        };
        let top = PAD as f32 + (sh as f32 - block) * 0.5;
        let name_w = width(f, &wd.name, wd.name_scale);
        let cx = PAD as f32 + sw as f32 * 0.5;
        draw(
            f,
            &wd.name,
            wd.name_scale,
            cx - name_w * 0.5,
            top + name_cap,
            &mut cov,
            bw,
            bh,
        );
        if has_note {
            let note_w = width(f, &wd.note, wd.note_scale);
            draw(
                f,
                &wd.note,
                wd.note_scale,
                cx - note_w * 0.5,
                top + name_cap + gap + wd.note_scale.y * 0.7,
                &mut cov,
                bw,
                bh,
            );
        }
        let cov_b = blur(&cov, bw, bh, 1);
        let halo = blur(&cov, bw, bh, 4);
        let sample = LayerSample {
            l: layer,
            ox: hash(fi as i32, 3, seed) * 7.0,
            oy: hash(fi as i32, 5, seed) * 7.0,
        };
        // Relief added on top of the layer's own: metres.
        let mut relief = vec![0.0f32; bw * bh];
        let mut col = vec![[0.0f32; 3]; bw * bh];
        let mut rough = vec![0.0f32; bw * bh];
        let mut metal = vec![0.0f32; bw * bh];
        let mut ao = vec![1.0f32; bw * bh];
        let mut lnorm = vec![[0.0f32, 0.0, 1.0]; bw * bh];
        let mut glow_px = vec![0.0f32; if glow { bw * bh } else { 0 }];
        let wear = style.age.clamp(0.0, 1.0);
        for y in 0..bh {
            for x in 0..bw {
                let i = y * bw + x;
                let a = (x as f32 - PAD as f32 + 0.5) / tpm;
                let by = face.height - (y as f32 - PAD as f32 + 0.5) / tpm;
                let (al, n, occ, ro) = sample.at(a, by);
                let mut c = [al[0] * tint[0], al[1] * tint[1], al[2] * tint[2]];
                let mut r = ro;
                let mut h = 0.0;
                let edge = edge_distance(face.outline, [a, by]);
                // Weather: the face darkens and greys towards its edges and foot.
                let grime = (1.0 - smooth(0.0, 0.05, edge)) * 0.25 * wear;
                if let Some(p) = paint {
                    // Paint, chipped where the board is old: more at the edges.
                    let n1 = fbm(a * 38.0, by * 38.0, seed ^ 0x77);
                    let edge_wear = 1.0 - smooth(0.004, 0.035, edge);
                    let chip = smooth(0.0, 0.07, n1 - (0.78 - 0.4 * wear * (0.35 + edge_wear)));
                    let keep = 1.0 - chip;
                    let lum = (al[0] + al[1] + al[2]) / 3.0;
                    // Under the paint the wood has silvered in the weather:
                    // a chip shows pale grey grain, not a dark hole.
                    let silver = 0.32 + 0.6 * lum;
                    for k in 0..3 {
                        c[k] = mix(c[k], silver * [0.92, 0.88, 0.8][k], 0.65);
                    }
                    let pc = [
                        p[0] * (0.78 + 0.5 * lum),
                        p[1] * (0.78 + 0.5 * lum),
                        p[2] * (0.78 + 0.5 * lum),
                    ];
                    for k in 0..3 {
                        c[k] = mix(c[k], pc[k], keep);
                    }
                    r = mix(r, 0.55, keep);
                    h += 0.0006 * keep;
                }
                if let Some(bc) = border {
                    // A line inset from the edge, painted or cut.
                    let inset = 0.022 * style.scale;
                    let line = smooth(0.0045, 0.0015, (edge - inset).abs());
                    for k in 0..3 {
                        c[k] = mix(c[k], bc[k], line);
                    }
                    if style.letters.finish == Finish::Carved {
                        h -= 0.0012 * line;
                    }
                }
                let cv = cov[i];
                let cb = cov_b[i];
                match style.letters.finish {
                    Finish::Carved => {
                        // A V-cut: the walls slope over the blurred edge, the
                        // floor is in shade and holds the letter colour.
                        h -= 0.0035 * cb;
                        for k in 0..3 {
                            c[k] = mix(
                                c[k],
                                ink[k] * (0.7 + 0.3 * al[k] / (al[k] + 0.05)),
                                cv * 0.9,
                            );
                        }
                        r = mix(r, 0.9, cv);
                        ao[i] = 1.0 - 0.35 * cb;
                    }
                    Finish::Painted => {
                        let n2 = fbm(a * 60.0, by * 60.0, seed ^ 0x2b);
                        let keep = 1.0 - smooth(0.0, 0.08, n2 - (0.85 - 0.25 * wear));
                        let lum = (al[0] + al[1] + al[2]) / 3.0;
                        for k in 0..3 {
                            c[k] = mix(c[k], ink[k] * (0.85 + 0.35 * lum), cv * keep);
                        }
                        r = mix(r, 0.5, cv * keep);
                        h += 0.0004 * cb * keep;
                    }
                    Finish::Burnt => {
                        let scorch = (halo[i] * 1.6).min(1.0);
                        for k in 0..3 {
                            c[k] *= 1.0 - 0.45 * scorch;
                            c[k] = mix(c[k], ink[k], cv);
                        }
                        h -= 0.0015 * cb;
                        r = mix(r, 0.95, cv);
                        ao[i] = 1.0 - 0.2 * cb;
                    }
                    Finish::Inlaid | Finish::Glowing => {
                        // Metal laid flush in a cut, with a hair-line groove round it.
                        let groove = (cb - cv).max(0.0) * 2.0;
                        h -= 0.0008 * groove.min(1.0);
                        for k in 0..3 {
                            c[k] = mix(c[k] * (1.0 - 0.4 * groove.min(1.0)), ink[k], cv);
                        }
                        r = mix(r, 0.32, cv);
                        if style.letters.finish == Finish::Inlaid {
                            metal[i] = cv;
                        } else {
                            glow_px[i] = cv;
                        }
                    }
                }
                for k in 0..3 {
                    c[k] *= 1.0 - grime;
                }
                col[i] = c;
                rough[i] = r;
                relief[i] = h;
                lnorm[i] = n;
                ao[i] *= occ;
            }
        }
        // The board's relief as normals (metres per texel), blended over the layer's.
        let step = 1.0 / tpm;
        for y in 0..bh {
            for x in 0..bw {
                let i = y * bw + x;
                let hx0 = relief[y * bw + x.saturating_sub(1)];
                let hx1 = relief[y * bw + (x + 1).min(bw - 1)];
                let hy0 = relief[y.saturating_sub(1) * bw + x];
                let hy1 = relief[(y + 1).min(bh - 1) * bw + x];
                // +x along the board, +y up the image (rows run down).
                let dx = (hx1 - hx0) / (2.0 * step);
                let dy = (hy0 - hy1) / (2.0 * step);
                let n1 = lnorm[i];
                let nx = n1[0] - dx;
                let ny = n1[1] - dy;
                let nz = n1[2].max(0.05);
                let l = (nx * nx + ny * ny + nz * nz).sqrt();
                let o = ((row0 + y) * w + x) * 4;
                normal[o] = ((nx / l * 0.5 + 0.5) * 255.0).round() as u8;
                normal[o + 1] = ((ny / l * 0.5 + 0.5) * 255.0).round() as u8;
                normal[o + 2] = ((nz / l * 0.5 + 0.5) * 255.0).round() as u8;
                normal[o + 3] = 255;
                for k in 0..3 {
                    albedo[o + k] = (lin_to_srgb(col[i][k]) * 255.0).round() as u8;
                }
                albedo[o + 3] = 255;
                orm[o] = (ao[i].clamp(0.0, 1.0) * 255.0) as u8;
                orm[o + 1] = (rough[i].clamp(0.05, 1.0) * 255.0) as u8;
                orm[o + 2] = (metal[i].clamp(0.0, 1.0) * 255.0) as u8;
                orm[o + 3] = 255;
                if glow {
                    for k in 0..3 {
                        emissive[o + k] = (lin_to_srgb(ink[k] * glow_px[i]) * 255.0).round() as u8;
                    }
                    emissive[o + 3] = 255;
                }
            }
        }
        let v0 = (row0 + PAD) as f32 / total_h as f32;
        let v1 = (row0 + PAD + sh) as f32 / total_h as f32;
        // Horizontal: the board's box starts PAD texels in and spans sw.
        strips.push([v0, v1]);
        row0 += bh;
    }
    let map = |rgba: Vec<u8>| AlbedoMap {
        width: w as u32,
        height: total_h as u32,
        rgba: rgba.into(),
    };
    let emissive_map = glow.then(|| map(emissive));
    let maps = MaterialMaps {
        normal: Some(map(normal)),
        orm: Some(map(orm)),
        emissive_factor: if glow {
            [style.letters.glow; 3]
        } else {
            [0.0; 3]
        },
        emissive: emissive_map,
        normal_scale: 1.0,
        roughness: 1.0,
        ..MaterialMaps::default()
    };
    Ok(Faces {
        maps: (map(albedo), maps),
        strips,
    })
}

/// The u of a board point `a` (m from the post end) in the maps: the strip
/// starts PAD texels in.
pub(super) fn u_of(a: f32, maps_width: u32) -> f32 {
    (PAD as f32 + a * TEXELS_PER_M) / maps_width as f32
}
