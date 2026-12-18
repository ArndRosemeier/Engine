//! Pictures of the window: what a game, a verify run or a player's
//! screenshot key asks for ([`Screenshot`], `World::take_screenshot`).

use crate::error::{EngineError, EngineResult};
use std::path::{Path, PathBuf};

/// A picture of the window, taken once the frame it is asked in is drawn.
///
/// ```no_run
/// # use engine::prelude::*;
/// # fn keys(world: &mut World, shift: bool) {
/// // A player's screenshot key: the whole window, or the world alone
/// // (no HUD, windows, names over heads or floating numbers), written on a
/// // worker so the frame does not wait for the PNG.
/// let shot = Screenshot::new("screenshots/shot-0001.png").in_background();
/// world.take_screenshot(if shift { shot.without_ui() } else { shot });
/// for written in world.take_written_screenshots() {
///     match written {
///         Ok(path) => println!("saved {}", path.display()),
///         Err(error) => eprintln!("screenshot failed: {error}"),
///     }
/// }
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Screenshot {
    pub(crate) path: PathBuf,
    pub(crate) ui: bool,
    pub(crate) background: bool,
}

impl Screenshot {
    /// The whole window, UI included, written to `path` (PNG) before the
    /// next frame starts. Its folder is made if it is missing.
    pub fn new(path: impl AsRef<Path>) -> Self {
        Screenshot {
            path: path.as_ref().to_path_buf(),
            ui: true,
            background: false,
        }
    }

    /// The world alone: the picture is kept before the UI is painted, so
    /// it holds no HUD, no windows, no names over heads and no floating
    /// numbers.
    pub fn without_ui(mut self) -> Self {
        self.ui = false;
        self
    }

    /// Write the PNG on a background thread: the frame only waits for the
    /// GPU's copy, not for the encoding. The outcome comes back through
    /// `World::take_written_screenshots`; the run waits for pictures still
    /// being written before it ends.
    pub fn in_background(mut self) -> Self {
        self.background = true;
        self
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether the UI is in the picture.
    pub fn with_ui(&self) -> bool {
        self.ui
    }
}

/// A frame read back from the GPU, not yet a file.
pub(crate) struct Pixels {
    pub width: u32,
    pub height: u32,
    /// Rows `padded` bytes apart, `width * 4` of them used.
    pub padded: u32,
    pub data: Vec<u8>,
    /// Blue first (the window's surface format), swapped to RGBA on save.
    pub bgra: bool,
}

impl Pixels {
    /// Make the folder, turn the rows into RGBA and write a PNG.
    pub fn save(self, path: &Path) -> EngineResult<()> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|error| {
                EngineError::InvalidValue(format!(
                    "failed to create screenshot directory {} for {}: {error}",
                    parent.display(),
                    path.display()
                ))
            })?;
        }
        let unpadded = (self.width * 4) as usize;
        let mut rgba = vec![0u8; unpadded * self.height as usize];
        for (y, dst) in rgba.chunks_exact_mut(unpadded).enumerate() {
            let start = y * self.padded as usize;
            let src = &self.data[start..start + unpadded];
            if self.bgra {
                for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                    d.copy_from_slice(&[s[2], s[1], s[0], s[3]]);
                }
            } else {
                dst.copy_from_slice(src);
            }
        }
        image::save_buffer(
            path,
            &rgba,
            self.width,
            self.height,
            image::ColorType::Rgba8,
        )
        .map_err(|source| EngineError::ScreenshotSave {
            path: path.to_path_buf(),
            source,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn rows_lose_their_padding_and_blue_comes_last() {
        let dir = std::env::temp_dir().join(format!("engine-shot-{}", std::process::id()));
        let path = dir.join("nested").join("shot.png");
        // 2x1 pixels, rows padded to 12 bytes, blue first.
        let pixels = Pixels {
            width: 2,
            height: 1,
            padded: 12,
            data: vec![1, 2, 3, 255, 4, 5, 6, 255, 9, 9, 9, 9],
            bgra: true,
        };
        pixels.save(&path).unwrap();
        let img = image::open(&path).unwrap().to_rgba8();
        assert_eq!(img.as_raw(), &vec![3, 2, 1, 255, 6, 5, 4, 255]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
