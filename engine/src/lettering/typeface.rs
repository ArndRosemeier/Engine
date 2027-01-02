//! Shared font cache, kerning and rasterisation for road signs and inscriptions.
use ab_glyph::{Font, FontVec, Glyph, GlyphId, PxScale, ScaleFont, VariableFont};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// The lettering's face.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignFont {
    /// Roman capitals, cut deep (Cinzel, bold).
    Roman,
    /// Round, cheerful sign-painter's hand (Elsie).
    Friendly,
    /// A flowing pen hand (Fondamento).
    Calligraphy,
    /// Heavy, grown-looking pen strokes (Almendra, bold).
    Organic,
    /// Angular, rune-like capitals (Metamorphous).
    Runic,
    /// Rough blackletter (Pirata One).
    Blackletter,
    /// Stencilled capitals (Stardos Stencil, bold).
    Stencil,
    /// Ornate engraved capitals (Cinzel Decorative, bold).
    Noble,
    /// Blocky, hammered letters (Germania One).
    Block,
    /// Fine engraved small capitals (Marcellus SC).
    Engraved,
    /// Plain letters of today, even strokes without feet (Outfit).
    Modern,
    /// The same in thin strokes, for large numbers (Outfit, light).
    ModernLight,
}

/// One font as loaded, with the weight a variable font is set to.
pub(crate) fn font(f: SignFont) -> &'static FontVec {
    macro_rules! slot {
        ($file:literal, $weight:expr) => {{
            static S: OnceLock<FontVec> = OnceLock::new();
            S.get_or_init(|| {
                let bytes = include_bytes!(concat!("../../assets/fonts/", $file));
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
        SignFont::Modern => slot!("Outfit.ttf", Some(500.0f32)),
        SignFont::ModernLight => slot!("Outfit.ttf", Some(300.0f32)),
    }
}

/// The size (px scale) that makes the font's capital H `cap_px` tall.
pub(crate) fn scale_for_cap(f: &FontVec, cap_px: f32) -> PxScale {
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

/// Visit each glyph at its kerned origin and return the full advance.
pub(crate) fn run(
    f: &FontVec,
    text: &str,
    scale: PxScale,
    mut visit: impl FnMut(GlyphId, f32),
) -> f32 {
    let s = f.as_scaled(scale);
    let mut x = 0.;
    let mut prev = None;
    for ch in text.chars() {
        let id = s.glyph_id(ch);
        if let Some(p) = prev {
            x += s.kern(p, id);
        }
        visit(id, x);
        x += s.h_advance(id);
        prev = Some(id);
    }
    x
}

pub(crate) fn width(f: &FontVec, text: &str, scale: PxScale) -> f32 {
    run(f, text, scale, |_, _| {})
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn draw(
    f: &FontVec,
    text: &str,
    scale: PxScale,
    x0: f32,
    base: f32,
    cov: &mut [f32],
    w: usize,
    h: usize,
) {
    run(f, text, scale, |id, x| {
        let g = id.with_scale_and_position(scale, ab_glyph::point(x0 + x, base));
        stamp(f, g, cov, w, h);
    });
}

pub(crate) fn stamp(f: &FontVec, glyph: Glyph, cov: &mut [f32], w: usize, h: usize) {
    if let Some(o) = f.outline_glyph(glyph) {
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
}
