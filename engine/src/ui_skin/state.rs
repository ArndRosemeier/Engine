//! What a skin remembers between frames: its textures (made procedurally
//! at the size they are seen, since egui has no mipmaps), images with their
//! own smaller copies, and the little animation states of widgets.

use super::ui::SkinUi;
use crate::error::{EngineError, EngineResult};
use crate::fast_map::HashMap;
use egui::{ColorImage, Context, Id, TextureHandle, TextureOptions};

#[derive(Default)]
pub(crate) struct SkinState {
    pub textures: HashMap<(String, u32), TextureHandle>,
    // Mutate only via SkinState::image.
    images: HashMap<String, ImageSlot>,
    pub fonts_set: bool,
    pub anims: HashMap<Id, Anim>,
    /// Time of this frame and the one before (from the game's clock).
    pub now: f32,
    pub prev: f32,
    /// When widgets long gone were last forgotten.
    swept: f32,
    pub drag: Option<Drag>,
    pub drop_done: bool,
    pub warned: crate::fast_map::HashSet<String>,
}

#[derive(Clone)]
pub(crate) struct Drag {
    pub key: u64,
    pub image: Option<String>,
}

/// A widget not drawn for so long (seconds) starts anew when it comes back.
const FORGOTTEN_S: f32 = 120.0;

impl SkinState {
    /// Starts a frame at `time`. Widgets named after something that comes and
    /// goes (a foe's bar) are forgotten a while after they were last drawn:
    /// looked through twice in that time, not every frame.
    pub fn begin(&mut self, time: f32) {
        if time == self.now {
            return;
        }
        self.prev = self.now;
        self.now = time;
        self.drop_done = false;
        // (A clock that was set back starts the count again.)
        if (time - self.swept).abs() > FORGOTTEN_S * 0.5 {
            self.swept = time;
            self.anims
                .retain(|_, a| (time - a.seen).abs() < FORGOTTEN_S);
        }
    }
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

struct ImageMips {
    /// Largest first; each the next one halved.
    levels: Vec<(TextureHandle, u32)>,
    aspect: f32,
}

impl ImageMips {
    /// The smallest copy at least `px` pixels across.
    fn level_for(&self, px: f32) -> &TextureHandle {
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
enum ImageSlot {
    /// A background thread reads and shrinks it; nothing is drawn yet.
    Reading(std::sync::mpsc::Receiver<Result<ImageRead, String>>),
    Ready(ImageMips),
    /// Keep the cause even if a widget observed the failure first.
    Missing(String),
}

/// Decoded images by path. Mutate only via SkinState::image and UiSkin::forget_decoded.
pub(crate) type DecodedImages =
    std::sync::Arc<std::sync::Mutex<crate::fast_map::HashMap<String, ImageRead>>>;

/// An image file read and shrunk to its smaller copies, largest first:
/// everything that takes time, done before the textures are made.
#[derive(Clone)]
pub(crate) struct ImageRead {
    levels: Vec<(std::sync::Arc<ColorImage>, u32)>,
    aspect: f32,
}

/// Open and decode `path` and make its smaller copies. Opening a file can
/// take tens of milliseconds the first time (the disk, a virus scanner),
/// so a running game calls this off the main thread ([`read_image_beside`]).
fn read_image(path: &std::path::Path) -> Result<ImageRead, String> {
    let base = crate::platform::files::here().map_err(|e| e.to_string())?;
    let path = crate::model::resolve_allowed_path(path, &base).map_err(|e| e.to_string())?;
    let _watch = crate::cpu_trace::load_watch("UI image", &path);
    let img =
        crate::platform::files::image(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut rgba = img.to_rgba8();
    let aspect = rgba.width() as f32 / rgba.height().max(1) as f32;
    let mut levels = vec![];
    loop {
        let (w, h) = rgba.dimensions();
        let color = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], rgba.as_raw());
        levels.push((color.into(), w.max(h)));
        if w.max(h) <= 24 {
            break;
        }
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        rgba = image::imageops::resize(&rgba, nw, nh, image::imageops::FilterType::Triangle);
    }
    Ok(ImageRead { levels, aspect })
}

/// [`read_image`] on a background thread; the result arrives on the channel.
fn read_image_beside(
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
fn image_textures(ctx: &Context, read: ImageRead, key: &str, options: TextureOptions) -> ImageMips {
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

/// Limit both outstanding reads and newly registered mip chains when
/// polling the same list once per frame. Already cached paths cost no slot.
const PRELOAD_BATCH: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ImageRequest {
    Draw,
    Poll,
    Setup,
}

impl SkinState {
    /// One transition for drawing, required loading and synchronous setup.
    /// The worker owns file access and resizing. Only egui owns the handles.
    fn image(
        &mut self,
        ui: &SkinUi<'_>,
        path: &str,
        repeat: bool,
        request: ImageRequest,
    ) -> Result<Option<&ImageMips>, &str> {
        let repeated;
        let key = if repeat {
            repeated = format!("rep:{path}");
            repeated.as_str()
        } else {
            path
        };
        let decoded = || {
            let cache = ui.skin.decoded.as_ref()?;
            let cache = cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.get(path).cloned()
        };
        let stopped = || "the thread reading it stopped".to_owned();
        let result = match self.images.get(key) {
            None => {
                if let Some(read) = decoded() {
                    Ok(read)
                } else {
                    let full = ui.skin.dir.join(path);
                    // Only a first draw has the screenshot/verify exception.
                    let synchronous = match request {
                        ImageRequest::Draw => {
                            crate::verify::steady_frames()
                                || crate::env::is_set("ENGINE_SCREENSHOT")
                        }
                        ImageRequest::Poll => false,
                        ImageRequest::Setup => true,
                    };
                    if !synchronous {
                        let slot = ImageSlot::Reading(read_image_beside(full));
                        self.images.insert(key.to_owned(), slot);
                        return Ok(None);
                    }
                    read_image(&full)
                }
            }
            Some(ImageSlot::Reading(rx)) if request == ImageRequest::Setup => {
                rx.recv().unwrap_or_else(|_| Err(stopped()))
            }
            Some(ImageSlot::Reading(rx)) => match rx.try_recv() {
                Ok(read) => read,
                Err(std::sync::mpsc::TryRecvError::Empty) => return Ok(None),
                Err(std::sync::mpsc::TryRecvError::Disconnected) => Err(stopped()),
            },
            Some(ImageSlot::Ready(_) | ImageSlot::Missing(_)) => return self.cached(key),
        };
        let slot = match result {
            Ok(read) => {
                if let Some(cache) = &ui.skin.decoded {
                    let mut cache = cache.lock().unwrap_or_else(|e| e.into_inner());
                    cache.entry(path.to_owned()).or_insert_with(|| read.clone());
                }
                let options = if repeat {
                    TextureOptions::LINEAR_REPEAT
                } else {
                    TextureOptions::LINEAR
                };
                ImageSlot::Ready(image_textures(&ui.ctx, read, key, options))
            }
            Err(error) => {
                if self.warned.insert(error.clone()) {
                    eprintln!("[engine] UI image {path}: {error}");
                }
                ImageSlot::Missing(error)
            }
        };
        self.images.insert(key.to_owned(), slot);
        self.cached(key)
    }

    fn cached(&self, key: &str) -> Result<Option<&ImageMips>, &str> {
        match self.images.get(key) {
            Some(ImageSlot::Ready(image)) => Ok(Some(image)),
            Some(ImageSlot::Missing(error)) => Err(error),
            _ => Ok(None),
        }
    }

    pub(super) fn image_level(
        &mut self,
        ui: &SkinUi<'_>,
        path: &str,
        px: f32,
        repeat: bool,
    ) -> Option<(egui::TextureId, f32)> {
        let image = self.image(ui, path, repeat, ImageRequest::Draw).ok()??;
        Some((image.level_for(px).id(), image.aspect))
    }

    pub(super) fn preload(
        &mut self,
        ui: &SkinUi<'_>,
        paths: &[&str],
        synchronous: bool,
    ) -> EngineResult<bool> {
        let mode = if synchronous {
            ImageRequest::Setup
        } else {
            ImageRequest::Poll
        };
        let mut budget = PRELOAD_BATCH;
        let mut ready = true;
        for &path in paths {
            if matches!(self.images.get(path), Some(ImageSlot::Ready(_))) {
                continue;
            }
            if !synchronous {
                if budget == 0 {
                    return Ok(false);
                }
                budget -= 1;
            }
            let image = self
                .image(ui, path, false, mode)
                .map_err(|error| EngineError::InvalidValue(format!("UI image {path}: {error}")))?;
            ready &= image.is_some();
        }
        Ok(ready)
    }
}

/// Small deterministic random numbers.
pub(crate) struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03)
    }
    pub fn next(&mut self) -> f32 {
        crate::rng::unit_of_u64(crate::rng::xorshift64(&mut self.0))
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
    fn a_widget_long_gone_is_forgotten_and_one_in_view_is_not() {
        let mut st = SkinState::default();
        for second in 0..1000 {
            st.begin(second as f32);
            // One bar that stays, and one of a foe a second.
            for id in [Id::new("me"), Id::new(second)] {
                let anim = st.anims.entry(id).or_default();
                anim.seen = second as f32;
            }
        }
        assert!(st.anims.contains_key(&Id::new("me")));
        assert!(st.anims.len() < 200, "{} are kept", st.anims.len());
    }

    #[test]
    fn required_images_poll_in_batches_and_keep_the_drawn_texture_or_error() {
        let skin = super::super::UiSkin::moon_glass().share_images();
        let frame = crate::ui::UiFrame::new(Context::default(), Default::default());
        let read = ImageRead {
            levels: vec![(
                ColorImage::from_rgba_unmultiplied([1, 1], &[255; 4]).into(),
                1,
            )],
            aspect: 1.0,
        };
        // Feed the real cache without disk, threads or a GPU. A path that
        // hasn't completed must not prevent the rest of the batch starting.
        let (tx, rx) = std::sync::mpsc::channel();
        skin.state()
            .images
            .insert("first".into(), ImageSlot::Reading(rx));
        let paths = ["first", "a", "b", "c", "d", "e"];
        for path in &paths[1..] {
            skin.decoded
                .as_ref()
                .unwrap()
                .lock()
                .unwrap()
                .insert((*path).into(), read.clone());
        }
        frame.ctx().begin_pass(Default::default());
        {
            let ui = frame.skin(&skin, 0.0);
            assert!(!ui.poll_preload(&paths).unwrap());
            assert_eq!(skin.state().images.len(), PRELOAD_BATCH);
            let id = ui.image_texture("a", 1.0, false).unwrap();
            assert!(ui.image_texture("first", 1.0, false).is_none());
            tx.send(Ok(read.clone())).unwrap();
            assert!(ui.poll_preload(&paths).unwrap());
            assert!(ui.poll_preload(&paths).unwrap());
            ui.preload(&paths).unwrap();
            assert_eq!(ui.image_texture("a", 1.0, false), Some(id));
            assert_ne!(ui.image_texture("a", 1.0, true).unwrap(), id);

            let (tx, rx) = std::sync::mpsc::channel();
            skin.state()
                .images
                .insert("bad".into(), ImageSlot::Reading(rx));
            tx.send(Err("invalid pixels".into())).unwrap();
            assert!(ui.image_texture("bad", 1.0, false).is_none());
            for error in [
                ui.poll_preload(&["bad"]).unwrap_err(),
                ui.preload(&["bad"]).unwrap_err(),
            ] {
                assert!(error.to_string().contains("bad: invalid pixels"));
            }
            let (tx, rx) = std::sync::mpsc::channel();
            skin.state()
                .images
                .insert("lost".into(), ImageSlot::Reading(rx));
            drop(tx);
            assert!(ui
                .poll_preload(&["lost"])
                .unwrap_err()
                .to_string()
                .contains("lost: the thread"));
        }
        let _ = frame.ctx().end_pass();
    }

    #[test]
    #[ignore = "full"]
    fn an_image_is_read_on_a_background_thread_and_a_missing_one_says_so() {
        // (Image paths must lie in the working directory.)
        let name = format!("ui-image-test-{}.png", std::process::id());
        image::RgbaImage::from_pixel(64, 32, image::Rgba([200, 100, 50, 255]))
            .save(&name)
            .unwrap();
        let read = read_image_beside(name.clone().into())
            .recv_timeout(crate::platform::time::Duration::from_secs(20));
        std::fs::remove_file(&name).unwrap();
        let read = read.expect("the background thread answers").unwrap();
        assert_eq!(read.aspect, 2.0);
        // The file's own size first, then halves down to 24 pixels or less.
        let sizes: Vec<u32> = read.levels.iter().map(|l| l.1).collect();
        assert_eq!(sizes, [64, 32, 16]);
        assert_eq!(read.levels[0].0.size, [64, 32]);

        let missing = read_image_beside("no-such-ui-image.png".into())
            .recv_timeout(crate::platform::time::Duration::from_secs(20))
            .expect("the background thread answers");
        assert!(missing.is_err_and(|e| e.contains("no-such-ui-image.png")));
    }
}
