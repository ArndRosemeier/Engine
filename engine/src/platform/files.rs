//! The program's files: assets it reads and what it saves.
//!
//! In a native build these are `std::fs`'s own functions. On a page, the
//! files the web build packed (`tools/web.py --files`) are fetched before
//! the program starts and read from memory, under the same relative paths.
//! What the program writes is kept in the browser (IndexedDB, for this page
//! alone) and is there again at the next visit. The page's script does the
//! fetching and the keeping: `tools/web_page.html`, `engineFiles`.

#[cfg(not(target_arch = "wasm32"))]
pub use std::fs::{
    canonicalize, create_dir_all, exists, read, read_to_string, remove_file, rename, write,
};

#[cfg(target_arch = "wasm32")]
pub use page::{
    canonicalize, create_dir_all, exists, read, read_to_string, remove_file, rename, write,
};

/// A file opened to be read from start to end, or from a place in it.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn open(path: &std::path::Path) -> std::io::Result<std::fs::File> {
    std::fs::File::open(path)
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
pub(crate) use page::begin;
#[cfg(target_arch = "wasm32")]
pub(crate) use page::open;

/// The length of a file in bytes.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn len(path: &std::path::Path) -> std::io::Result<u64> {
    Ok(std::fs::metadata(path)?.len())
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn len(path: &std::path::Path) -> std::io::Result<u64> {
    Ok(page::shared(path)?.len() as u64)
}

/// Decodes a picture.
pub(crate) fn image(path: &std::path::Path) -> image::ImageResult<image::DynamicImage> {
    #[cfg(target_arch = "wasm32")]
    return image::load_from_memory(&page::shared(path)?);
    #[cfg(not(target_arch = "wasm32"))]
    image::open(path)
}

/// The folder relative paths start from.
pub(crate) fn here() -> std::io::Result<std::path::PathBuf> {
    #[cfg(target_arch = "wasm32")]
    return Ok("/".into());
    #[cfg(not(target_arch = "wasm32"))]
    std::env::current_dir()
}

/// The path's parts put in order, without looking at any disk: `.` and
/// empty parts gone, `..` taken back, no leading slash. A page's files all
/// lie in one folder, so nothing leads out of it.
#[cfg(any(test, target_arch = "wasm32"))]
fn plain(path: &std::path::Path) -> String {
    use std::path::Component;
    let mut parts: Vec<std::borrow::Cow<'_, str>> = vec![];
    for part in path.components() {
        match part {
            Component::Normal(p) => parts.push(p.to_string_lossy()),
            Component::ParentDir => {
                parts.pop();
            }
            _ => {}
        }
    }
    parts.join("/")
}

#[cfg(target_arch = "wasm32")]
mod page {
    use super::plain;
    use std::collections::BTreeMap;
    use std::io::{Cursor, Error, ErrorKind, Result};
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    extern "C" {
        /// `globalThis.engineFiles` of the page's script.
        type Kept;
        /// Name, bytes, name, bytes, ...
        #[wasm_bindgen(method, getter)]
        fn loaded(this: &Kept) -> js_sys::Array;
        #[wasm_bindgen(method)]
        fn put(this: &Kept, name: &str, bytes: js_sys::Uint8Array);
        #[wasm_bindgen(method)]
        fn remove(this: &Kept, name: &str);
    }

    /// The page's side. A page of another make may have none: then there are
    /// no packed files and nothing is kept.
    fn kept() -> Option<Kept> {
        let kept = js_sys::Reflect::get(&js_sys::global(), &"engineFiles".into()).ok()?;
        (!kept.is_undefined()).then(|| kept.unchecked_into())
    }

    type Files = BTreeMap<String, Arc<[u8]>>;
    static FILES: LazyLock<Mutex<Files>> = LazyLock::new(|| Mutex::new(fetched()));

    fn files() -> MutexGuard<'static, Files> {
        FILES.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Takes over what the page fetched. On the engine's own thread, before
    /// there is another: the page gave it to that one.
    #[cfg(target_feature = "atomics")]
    pub(crate) fn begin() {
        LazyLock::force(&FILES);
    }

    /// The packed files and what earlier visits kept.
    fn fetched() -> Files {
        let got = kept().map(|k| k.loaded()).unwrap_or_default();
        (0..got.length() / 2)
            .map(|i| {
                let name = got.get(2 * i).as_string().unwrap_or_default();
                let bytes = js_sys::Uint8Array::new(&got.get(2 * i + 1)).to_vec();
                (plain(Path::new(&name)), bytes.into())
            })
            .collect()
    }

    fn missing(path: &Path) -> Error {
        let text = format!("{} is not among the page's files", path.display());
        // (Said here too: an error `main` returns is not seen on a page.)
        eprintln!("[engine] {text}");
        Error::new(ErrorKind::NotFound, text)
    }

    pub(super) fn shared(path: &Path) -> Result<Arc<[u8]>> {
        let found = files().get(&plain(path)).cloned();
        found.ok_or_else(|| missing(path))
    }

    pub(crate) fn open(path: &Path) -> Result<Cursor<Arc<[u8]>>> {
        shared(path).map(Cursor::new)
    }

    /// The bytes of a file.
    pub fn read(path: impl AsRef<Path>) -> Result<Vec<u8>> {
        shared(path.as_ref()).map(|b| b.to_vec())
    }

    /// The text of a file.
    pub fn read_to_string(path: impl AsRef<Path>) -> Result<String> {
        String::from_utf8(read(path)?).map_err(|e| Error::new(ErrorKind::InvalidData, e))
    }

    /// Writes a file and keeps it for the next visit.
    pub fn write(path: impl AsRef<Path>, contents: impl AsRef<[u8]>) -> Result<()> {
        put(plain(path.as_ref()), contents.as_ref().into());
        Ok(())
    }

    fn put(name: String, bytes: Arc<[u8]>) {
        if let Some(k) = kept() {
            k.put(&name, js_sys::Uint8Array::from(&bytes[..]));
        }
        files().insert(name, bytes);
    }

    fn forget(name: &str) {
        if let Some(k) = kept() {
            k.remove(name);
        }
    }

    /// Removes a file. (One the page was built with is back at the next
    /// visit.)
    pub fn remove_file(path: impl AsRef<Path>) -> Result<()> {
        let name = plain(path.as_ref());
        let gone = files().remove(&name);
        gone.ok_or_else(|| missing(path.as_ref()))?;
        forget(&name);
        Ok(())
    }

    /// Renames a file, over one that has the new name.
    pub fn rename(from: impl AsRef<Path>, to: impl AsRef<Path>) -> Result<()> {
        let bytes = shared(from.as_ref())?;
        let (from, to) = (plain(from.as_ref()), plain(to.as_ref()));
        if from != to {
            put(to, bytes);
            files().remove(&from);
            forget(&from);
        }
        Ok(())
    }

    /// Folders need no making on a page.
    pub fn create_dir_all(_: impl AsRef<Path>) -> Result<()> {
        Ok(())
    }

    /// Whether there is a file, or a folder with one in it.
    pub fn exists(path: impl AsRef<Path>) -> Result<bool> {
        let name = plain(path.as_ref());
        let folder = format!("{name}/");
        let files = files();
        let below = files.range(folder.clone()..).next();
        Ok(name.is_empty()
            || files.contains_key(&name)
            || below.is_some_and(|(k, _)| k.starts_with(&folder)))
    }

    /// The path put in order. An error when nothing is there.
    pub fn canonicalize(path: impl AsRef<Path>) -> Result<PathBuf> {
        let path = path.as_ref();
        if !exists(path)? {
            return Err(missing(path));
        }
        Ok(PathBuf::from("/").join(plain(path)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn a_page_reads_a_file_by_any_spelling_of_its_path() {
        for p in [
            "assets/a.png",
            "./assets/a.png",
            "/assets//a.png",
            "x/../assets/./a.png",
            "../assets/a.png",
        ] {
            assert_eq!(plain(Path::new(p)), "assets/a.png", "{p}");
        }
        assert_eq!(plain(Path::new(".")), "");
    }
}
