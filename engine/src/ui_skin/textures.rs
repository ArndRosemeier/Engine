//! Procedural textures for skins, each tileable and drawn at the pixel size
//! it is seen at: `cracks` (fractured moon-glass), `frost` (ice crystals)
//! and `paper` (vellum fibres). White with alpha, except paper (grey).

use super::state::Rng;
use std::f32::consts::TAU;
use tiny_skia::{Color, LineCap, Paint, PathBuilder, Pixmap, Stroke, Transform};

/// Names a skin may use for `texture` besides image files.
pub const BUILT_IN: &[&str] = &["cracks", "frost", "paper"];

/// RGBA, premultiplied, `size`x`size`.
pub(crate) fn make(name: &str, size: u32) -> Option<Vec<u8>> {
    let size = size.clamp(32, 2048);
    let pix = match name {
        "cracks" => cracks(size),
        "frost" => frost(size),
        "paper" => return Some(paper(size)),
        _ => return None,
    };
    Some(pix.take())
}

fn paint(alpha: f32) -> Paint<'static> {
    let mut p = Paint::default();
    p.set_color(Color::from_rgba(1.0, 1.0, 1.0, alpha.clamp(0.0, 1.0)).unwrap_or(Color::WHITE));
    p.anti_alias = true;
    p
}

/// Draw a polyline nine times, shifted by a tile each way, so it wraps.
fn stroke_wrapped(pix: &mut Pixmap, pts: &[(f32, f32)], width: f32, alpha: f32, size: f32) {
    if pts.len() < 2 {
        return;
    }
    let mut pb = PathBuilder::new();
    pb.move_to(pts[0].0, pts[0].1);
    for p in &pts[1..] {
        pb.line_to(p.0, p.1);
    }
    let Some(path) = pb.finish() else { return };
    let stroke = Stroke {
        width,
        line_cap: LineCap::Round,
        ..Stroke::default()
    };
    let p = paint(alpha);
    for dx in [-1.0, 0.0, 1.0] {
        for dy in [-1.0, 0.0, 1.0] {
            pix.stroke_path(
                &path,
                &p,
                &stroke,
                Transform::from_translate(dx * size, dy * size),
                None,
            );
        }
    }
}

/// A crack: a jagged walk that thins out, with branches.
#[allow(clippy::too_many_arguments)]
fn crack(
    pix: &mut Pixmap,
    rng: &mut Rng,
    start: (f32, f32),
    angle: f32,
    len: f32,
    width: f32,
    alpha: f32,
    depth: u32,
    size: f32,
) {
    let step = size * rng.range(0.025, 0.05);
    let n = ((len / step) as usize).max(2);
    let mut pts = vec![start];
    let mut a = angle;
    let (mut x, mut y) = start;
    for i in 0..n {
        a += rng.range(-0.38, 0.38);
        x += a.cos() * step;
        y += a.sin() * step;
        pts.push((x, y));
        if depth > 0 && i > 0 && rng.next() < 0.22 {
            let side = if rng.next() < 0.5 { -1.0 } else { 1.0 };
            let bl = len * rng.range(0.2, 0.45);
            let ba = a + side * rng.range(0.5, 1.2);
            crack(
                pix,
                rng,
                (x, y),
                ba,
                bl,
                width * 0.6,
                alpha * 0.7,
                depth - 1,
                size,
            );
        }
    }
    // Taper: thick at the start, fine at the end, in three pieces.
    let thirds = [0, pts.len() / 3, 2 * pts.len() / 3, pts.len() - 1];
    for k in 0..3 {
        let seg = &pts[thirds[k]..=thirds[k + 1].max(thirds[k])];
        let w = width * (1.0 - k as f32 * 0.28);
        // A faint wide edge first: the glass refracts along a crack.
        stroke_wrapped(pix, seg, w * 3.2, alpha * 0.09, size);
        stroke_wrapped(pix, seg, w, alpha * (1.0 - k as f32 * 0.18), size);
    }
}

fn cracks(size: u32) -> Pixmap {
    let s = size as f32;
    let mut pix = Pixmap::new(size, size).expect("texture size");
    let mut rng = Rng::new(0x0051_A7E5);
    let px = (s / 512.0).max(0.6);
    // Long cracks right across the pane.
    for _ in 0..6 {
        let start = (rng.range(0.0, s), rng.range(0.0, s));
        let a = rng.range(0.0, TAU);
        let l = s * rng.range(0.45, 0.8);
        crack(&mut pix, &mut rng, start, a, l, 1.25 * px, 0.85, 2, s);
    }
    // Two impact stars with rings, where something struck the glass.
    for _ in 0..2 {
        let c = (rng.range(0.0, s), rng.range(0.0, s));
        let arms = 5 + (rng.next() * 3.0) as usize;
        let a0 = rng.range(0.0, TAU);
        let mut ends = vec![];
        for i in 0..arms {
            let a = a0 + TAU * i as f32 / arms as f32 + rng.range(-0.25, 0.25);
            let l = s * rng.range(0.12, 0.26);
            crack(&mut pix, &mut rng, c, a, l, 1.0 * px, 0.75, 1, s);
            ends.push(a);
        }
        // Concentric pieces between the arms.
        for (i, &a) in ends.iter().enumerate() {
            let b = ends[(i + 1) % ends.len()] + if i + 1 == ends.len() { TAU } else { 0.0 };
            let r = s * rng.range(0.04, 0.08);
            let pts: Vec<(f32, f32)> = (0..=6)
                .map(|k| {
                    let t = a + (b - a) * k as f32 / 6.0;
                    let rr = r * rng.range(0.9, 1.1);
                    (c.0 + t.cos() * rr, c.1 + t.sin() * rr)
                })
                .collect();
            stroke_wrapped(&mut pix, &pts, 0.8 * px, 0.5, s);
        }
    }
    // Fine hairlines everywhere.
    for _ in 0..26 {
        let start = (rng.range(0.0, s), rng.range(0.0, s));
        let a = rng.range(0.0, TAU);
        let l = s * rng.range(0.06, 0.16);
        crack(&mut pix, &mut rng, start, a, l, 0.6 * px, 0.45, 0, s);
    }
    pix
}

/// A six-armed ice crystal with side branches.
fn crystal(pix: &mut Pixmap, rng: &mut Rng, c: (f32, f32), r: f32, px: f32, s: f32) {
    let a0 = rng.range(0.0, TAU);
    let alpha = rng.range(0.25, 0.6);
    for arm in 0..6 {
        let a = a0 + TAU * arm as f32 / 6.0;
        let (dx, dy) = (a.cos(), a.sin());
        let len = r * rng.range(0.7, 1.0);
        stroke_wrapped(
            pix,
            &[c, (c.0 + dx * len, c.1 + dy * len)],
            0.8 * px,
            alpha,
            s,
        );
        let branches = 3;
        for b in 1..=branches {
            let t = len * b as f32 / (branches as f32 + 1.0);
            let base = (c.0 + dx * t, c.1 + dy * t);
            let bl = (len - t) * 0.55;
            for side in [-1.0f32, 1.0] {
                let ba = a + side * 1.047;
                stroke_wrapped(
                    pix,
                    &[base, (base.0 + ba.cos() * bl, base.1 + ba.sin() * bl)],
                    0.55 * px,
                    alpha * 0.75,
                    s,
                );
            }
        }
    }
}

fn frost(size: u32) -> Pixmap {
    let s = size as f32;
    let mut pix = Pixmap::new(size, size).expect("texture size");
    let mut rng = Rng::new(0xF0_57);
    let px = (s / 256.0).max(0.6);
    for _ in 0..34 {
        let c = (rng.range(0.0, s), rng.range(0.0, s));
        let r = s * rng.range(0.03, 0.11);
        crystal(&mut pix, &mut rng, c, r, px, s);
    }
    // Rime: tiny specks.
    let speck = paint(1.0);
    for _ in 0..(size * 3) {
        let (x, y) = (rng.range(0.0, s), rng.range(0.0, s));
        let r = rng.range(0.3, 0.9) * px;
        let mut p = speck.clone();
        p.set_color(Color::from_rgba(1.0, 1.0, 1.0, rng.range(0.15, 0.6)).unwrap_or(Color::WHITE));
        if let Some(path) = PathBuilder::from_circle(x, y, r) {
            pix.fill_path(
                &path,
                &p,
                tiny_skia::FillRule::Winding,
                Transform::identity(),
                None,
            );
        }
    }
    pix
}

/// Smooth value noise on a torus, so the tile wraps.
fn tile_noise(x: f32, y: f32, cells: u32, seed: u64) -> f32 {
    let fx = x * cells as f32;
    let fy = y * cells as f32;
    let (ix, iy) = (fx.floor() as i64, fy.floor() as i64);
    let (tx, ty) = (fx - ix as f32, fy - iy as f32);
    let c = cells as i64;
    let v = |i: i64, j: i64| {
        let (i, j) = (i.rem_euclid(c) as u64, j.rem_euclid(c) as u64);
        super::state::hash01(i * 7919 + j, seed)
    };
    let s = |t: f32| t * t * (3.0 - 2.0 * t);
    let (sx, sy) = (s(tx), s(ty));
    let a = v(ix, iy) + (v(ix + 1, iy) - v(ix, iy)) * sx;
    let b = v(ix, iy + 1) + (v(ix + 1, iy + 1) - v(ix, iy + 1)) * sx;
    a + (b - a) * sy
}

fn paper(size: u32) -> Vec<u8> {
    let s = size as f32;
    let mut shade = vec![0f32; (size * size) as usize];
    for y in 0..size {
        for x in 0..size {
            let (u, v) = (x as f32 / s, y as f32 / s);
            let mut n = 0.0;
            let mut amp = 0.5;
            for (o, cells) in [4u32, 9, 23, 61, 150].iter().enumerate() {
                n += (tile_noise(u, v, *cells, 17 + o as u64) - 0.5) * amp;
                amp *= 0.55;
            }
            // Blotches: rare darker patches where the vellum aged.
            let blot = (tile_noise(u, v, 6, 99) - 0.62).max(0.0) * 0.55;
            shade[(y * size + x) as usize] = 0.93 + n * 0.16 - blot;
        }
    }
    // Fibres: short light and dark strokes.
    let mut pix = Pixmap::new(size, size).expect("texture size");
    let mut rng = Rng::new(0xFAB);
    let px = (s / 512.0).max(0.6);
    for i in 0..(size / 2) {
        let (x, y) = (rng.range(0.0, s), rng.range(0.0, s));
        let a = rng.range(0.0, TAU);
        let l = s * rng.range(0.008, 0.03);
        let bend = rng.range(-0.6, 0.6);
        let pts: Vec<(f32, f32)> = (0..=4)
            .map(|k| {
                let t = k as f32 / 4.0;
                let aa = a + bend * t;
                (x + aa.cos() * l * t, y + aa.sin() * l * t)
            })
            .collect();
        stroke_wrapped(
            &mut pix,
            &pts,
            0.7 * px,
            if i % 3 == 0 { 0.5 } else { 0.25 },
            s,
        );
    }
    let fib = pix.take();
    let mut out = vec![0u8; (size * size * 4) as usize];
    for i in 0..(size * size) as usize {
        let f = fib[i * 4 + 3] as f32 / 255.0;
        // Every third fibre is light, the rest dark.
        let v =
            (shade[i] - f * 0.12 + if (i / 7) % 3 == 0 { f * 0.16 } else { 0.0 }).clamp(0.0, 1.0);
        let b = (v * 255.0) as u8;
        out[i * 4] = b;
        out[i * 4 + 1] = b;
        out[i * 4 + 2] = b;
        out[i * 4 + 3] = 255;
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "full"]
    fn built_in_textures_are_made() {
        for name in super::BUILT_IN {
            let px = super::make(name, 64).unwrap();
            assert_eq!(px.len(), 64 * 64 * 4);
            assert!(px.chunks(4).any(|p| p[3] > 0), "{name} is empty");
        }
        assert!(super::make("nope", 64).is_none());
    }
}
