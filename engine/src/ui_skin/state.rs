//! What a skin remembers between frames: its textures (made procedurally
//! at the size they are seen, since egui has no mipmaps), images with their
//! own smaller copies, and the little animation states of widgets.

use egui::{ColorImage, Context, Id, TextureHandle, TextureOptions};
use std::collections::HashMap;

#[derive(Default)]
pub(crate) struct SkinState {
    pub textures: HashMap<(String, u32), TextureHandle>,
    pub images: HashMap<String, ImageSlot>,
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

/// An image file of the skin: being read, there, or not readable.
pub(crate) enum ImageSlot {
    /// A background thread reads and shrinks it; nothing is drawn yet.
    Reading(std::sync::mpsc::Receiver<Result<ImageRead, String>>),
    Ready(ImageMips),
    /// It could not be read (said once on stderr).
    Missing,
}

/// Decoded images by path, shared between copies of a skin.
pub(crate) type DecodedImages =
    std::sync::Arc<std::sync::Mutex<std::collections::HashMap<String, ImageRead>>>;

/// An image file read and shrunk to its smaller copies, largest first:
/// everything that takes time, done before the textures are made.
#[derive(Clone)]
pub(crate) struct ImageRead {
    levels: Vec<(ColorImage, u32)>,
    aspect: f32,
}

/// Open and decode `path` and make its smaller copies. Opening a file can
/// take tens of milliseconds the first time (the disk, a virus scanner),
/// so a running game calls this off the main thread ([`read_image_beside`]).
pub(crate) fn read_image(path: &std::path::Path) -> Result<ImageRead, String> {
    let base = std::env::current_dir().map_err(|e| e.to_string())?;
    let path = crate::model::resolve_allowed_path(path, &base).map_err(|e| e.to_string())?;
    let _watch = crate::cpu_trace::load_watch("UI image", &path);
    let img = image::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut rgba = img.to_rgba8();
    let aspect = rgba.width() as f32 / rgba.height().max(1) as f32;
    let mut levels = vec![];
    loop {
        let (w, h) = rgba.dimensions();
        let color = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba.as_raw());
        levels.push((color, w.max(h)));
        if w.max(h) <= 24 {
            break;
        }
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        rgba = image::imageops::resize(&rgba, nw, nh, image::imageops::FilterType::Triangle);
    }
    Ok(ImageRead { levels, aspect })
}

/// [`read_image`] on a background thread; the result arrives on the channel.
pub(crate) fn read_image_beside(
    path: std::path::PathBuf,
) -> std::sync::mpsc::Receiver<Result<ImageRead, String>> {
    let (tx, rx) = std::sync::mpsc::channel();
    crate::parallel::background_pool().spawn(move || {
        // (The skin may be gone by now: then nobody wants the image.)
        let _ = tx.send(read_image(&path));
    });
    rx
}

/// The textures of a read image (quick: egui copies them up after the frame).
pub(crate) fn image_textures(
    ctx: &Context,
    read: ImageRead,
    key: &str,
    options: TextureOptions,
) -> ImageMips {
    let levels = read
        .levels
        .into_iter()
        .enumerate()
        .map(|(i, (color, size))| {
            let name = format!("skin-img:{key}:{i}");
            (ctx.load_texture(name, color, options), size)
        })
        .collect();
    ImageMips {
        levels,
        aspect: read.aspect,
    }
}

/// Read an image and make its textures, all at once (setup, verify runs).
pub(crate) fn load_image(
    ctx: &Context,
    path: &std::path::Path,
    key: &str,
) -> Result<ImageMips, String> {
    Ok(image_textures(
        ctx,
        read_image(path)?,
        key,
        TextureOptions::LINEAR,
    ))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn an_image_is_read_on_a_background_thread_and_a_missing_one_says_so() {
        // (Image paths must lie in the working directory.)
        let name = format!("ui-image-test-{}.png", std::process::id());
        image::RgbaImage::from_pixel(64, 32, image::Rgba([200, 100, 50, 255]))
            .save(&name)
            .unwrap();
        let read =
            read_image_beside(name.clone().into()).recv_timeout(std::time::Duration::from_secs(20));
        std::fs::remove_file(&name).unwrap();
        let read = read.expect("the background thread answers").unwrap();
        assert_eq!(read.aspect, 2.0);
        // The file's own size first, then halves down to 24 pixels or less.
        let sizes: Vec<u32> = read.levels.iter().map(|l| l.1).collect();
        assert_eq!(sizes, [64, 32, 16]);
        assert_eq!(read.levels[0].0.size, [64, 32]);

        let missing = read_image_beside("no-such-ui-image.png".into())
            .recv_timeout(std::time::Duration::from_secs(20))
            .expect("the background thread answers");
        assert!(missing.is_err_and(|e| e.contains("no-such-ui-image.png")));
    }
}
