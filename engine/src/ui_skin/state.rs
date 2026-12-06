//! What a skin remembers between frames: its textures (made procedurally
//! at the size they are seen, since egui has no mipmaps), images with their
//! own smaller copies, and the little animation states of widgets.

use egui::{ColorImage, Context, Id, TextureHandle, TextureOptions};
use std::collections::HashMap;

#[derive(Default)]
pub(crate) struct SkinState {
    pub textures: HashMap<(String, u32), TextureHandle>,
    pub images: HashMap<String, Option<ImageMips>>,
    pub fonts_set: bool,
    pub anims: HashMap<Id, Anim>,
    /// Time of this frame and the one before (from the game's clock).
    pub now: f32,
    pub prev: f32,
    pub drag: Option<Drag>,
    pub drop_done: bool,
    pub warned: std::collections::HashSet<String>,
}

#[derive(Clone)]
pub(crate) struct Drag {
    pub key: u64,
    pub image: Option<String>,
}

/// One widget's memory.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Anim {
    /// When it was last drawn.
    pub seen: f32,
    /// When it started being shown (this time round).
    pub since: f32,
    /// A remembered flag and when it last changed.
    pub flag: bool,
    pub flag_at: f32,
    /// When an event (a glint, a bump) last fired.
    pub event_at: f32,
    pub value: f32,
    /// A move from one value to another, started at `move_at`.
    pub from: f32,
    pub to: f32,
    pub move_at: f32,
}

impl Default for Anim {
    fn default() -> Self {
        Anim {
            seen: f32::NEG_INFINITY,
            since: 0.0,
            flag: false,
            flag_at: f32::NEG_INFINITY,
            event_at: f32::NEG_INFINITY,
            value: 0.0,
            from: f32::NAN,
            to: f32::NAN,
            move_at: f32::NEG_INFINITY,
        }
    }
}

pub(crate) struct ImageMips {
    /// Largest first; each the next one halved.
    pub levels: Vec<(TextureHandle, u32)>,
    pub aspect: f32,
}

impl ImageMips {
    /// The smallest copy at least `px` pixels across.
    pub fn level_for(&self, px: f32) -> &TextureHandle {
        let mut best = &self.levels[0].0;
        for (t, size) in &self.levels {
            if (*size as f32) >= px * 0.95 {
                best = t;
            } else {
                break;
            }
        }
        best
    }
}

pub(crate) fn load_image(
    ctx: &Context,
    path: &std::path::Path,
    key: &str,
) -> Result<ImageMips, String> {
    let base = std::env::current_dir().map_err(|e| e.to_string())?;
    let path = crate::model::resolve_allowed_path(path, &base).map_err(|e| e.to_string())?;
    let img = image::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut rgba = img.to_rgba8();
    let aspect = rgba.width() as f32 / rgba.height().max(1) as f32;
    let mut levels = vec![];
    let mut i = 0;
    loop {
        let (w, h) = rgba.dimensions();
        let color = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba.as_raw());
        let tex = ctx.load_texture(format!("skin-img:{key}:{i}"), color, TextureOptions::LINEAR);
        levels.push((tex, w.max(h)));
        if w.max(h) <= 24 {
            break;
        }
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        rgba = image::imageops::resize(&rgba, nw, nh, image::imageops::FilterType::Triangle);
        i += 1;
    }
    Ok(ImageMips { levels, aspect })
}

/// Small deterministic random numbers.
pub(crate) struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }
    pub fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.next()
    }
}

/// A hash of a few numbers to 0..1 (motes, flicker).
pub(crate) fn hash01(a: u64, b: u64) -> f32 {
    let mut r = Rng::new(a.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ b.wrapping_add(0x1234_5678));
    r.next();
    r.next()
}
