//! Measure in native font units, including accents and overhanging swashes.
//! Fit once in that space so ink and metal agree about the baselines.
use super::{typeface, Inscription};
use crate::{EngineError, EngineResult};
use ab_glyph::{Font, FontVec, GlyphId, PxScale};
use glam::Vec2;

pub(super) struct Layout {
    pub scale: f32,
    pub glyphs: Vec<(GlyphId, Vec2)>,
}

struct Word {
    glyphs: Vec<(GlyphId, f32)>,
    left: f32,
    right: f32,
    advance: f32,
}

fn measure(f: &FontVec, word: &str) -> EngineResult<Word> {
    let mut glyphs = Vec::new();
    let mut left = f32::INFINITY;
    let mut right = f32::NEG_INFINITY;
    let advance = typeface::run(f, word, PxScale::from(f.height_unscaled()), |id, x| {
        if let Some(o) = f.outline(id) {
            left = left.min(x + o.bounds.min.x);
            right = right.max(x + o.bounds.max.x);
            glyphs.push((id, x));
        }
    });
    if glyphs.len() != word.chars().count() || glyphs.iter().any(|(id, _)| id.0 == 0) {
        return Err(EngineError::InvalidValue(format!(
            "missing letter in {word:?}"
        )));
    }
    Ok(Word {
        glyphs,
        left,
        right,
        advance,
    })
}

fn arrange(words: &[Option<Word>], space: f32, limit: f32) -> Vec<Vec<(&Word, f32)>> {
    let mut lines = Vec::new();
    let mut line = Vec::new();
    let mut pen = 0.;
    for word in words {
        if word
            .as_ref()
            .is_none_or(|w| !line.is_empty() && pen + w.right > limit)
        {
            lines.push(std::mem::take(&mut line));
        }
        if let Some(w) = word {
            if line.is_empty() {
                pen = -w.left;
            }
            line.push((w, pen));
            pen += w.advance + space;
        }
    }
    lines.push(line);
    lines
}

pub(super) fn fit(area: &Inscription, text: &str, f: &FontVec) -> EngineResult<Layout> {
    if text.trim().is_empty() {
        return Err(EngineError::InvalidValue("empty inscription".into()));
    }
    let mut words = Vec::new();
    for (i, p) in text.trim().lines().enumerate() {
        if i > 0 {
            words.push(None);
        }
        for word in p.split_whitespace() {
            words.push(Some(measure(f, word)?));
        }
    }
    let space = f.h_advance_unscaled(f.glyph_id(' '));
    let leading = f.height_unscaled() * 1.08;
    let mut limit = f32::INFINITY;
    if area.paragraph {
        // Find the narrowest line that fits the block's aspect ratio.
        let mut lo = words
            .iter()
            .flatten()
            .map(|w| w.right - w.left)
            .fold(0., f32::max);
        limit = words
            .iter()
            .flatten()
            .map(|w| w.advance + space)
            .sum::<f32>()
            .max(lo);
        for _ in 0..12 {
            let mid = (lo + limit) * 0.5;
            let rows = arrange(&words, space, mid).len();
            if rows as f32 * leading * area.width > mid * area.height {
                lo = mid;
            } else {
                limit = mid;
            }
        }
    }
    let mut glyphs = Vec::new();
    let mut min = Vec2::splat(f32::INFINITY);
    let mut max = -min;
    for (i, line) in arrange(&words, space, limit).into_iter().enumerate() {
        let w = line.last().map_or(0., |(word, x)| x + word.right);
        let offset = if area.paragraph { 0. } else { -w * 0.5 };
        for (word, pen) in line {
            for &(id, x) in &word.glyphs {
                let at = Vec2::new(offset + pen + x, -(i as f32) * leading);
                let b = f.outline(id).unwrap().bounds;
                min = min.min(at + Vec2::new(b.min.x, b.max.y));
                max = max.max(at + Vec2::new(b.max.x, b.min.y));
                glyphs.push((id, at));
            }
        }
    }
    for (_, p) in &mut glyphs {
        *p -= (min + max) * 0.5;
    }
    let scale = (Vec2::new(area.width, area.height) / (max - min)).min_element();
    Ok(Layout { glyphs, scale })
}
