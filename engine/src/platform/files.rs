//! The program's files: assets it reads and what it saves.
//!
//! In a native build these are `std::fs`'s own functions. On a page, the
//! files the web build packed (`tools/web.py`) are fetched before the
//! program's first frame and read from memory, under the same relative
//! paths. What the program writes is kept in the browser (IndexedDB, for this
//! page alone) and is there again at the next visit.
//!
//! On a page files can be read from the first frame on
//! (`if frame.first { .. }`), not yet in `main` before `Engine::run`.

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

#[cfg(target_arch = "wasm32")]
pub(crate) use page::{load, open};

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
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::io::{Cursor, Error, ErrorKind, Result};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen(inline_js = r#"
let db = null;
const store = mode => db.transaction('files', mode).objectStore('files');
const wait = r => new Promise((ok, no) => { r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); });
export async function engine_files_load() {
  const out = [];
  const list = await fetch('files.json');
  if (list.ok) {
    const { files } = await list.json();
    let next = 0;
    const some = async () => {
      while (next < files.length) {
        const name = files[next++];
        const got = await fetch(name.split('/').map(encodeURIComponent).join('/'));
        if (!got.ok) throw new Error(`${name}: ${got.status}`);
        out.push(name, new Uint8Array(await got.arrayBuffer()));
      }
    };
    await Promise.all(Array.from({ length: 8 }, some));
  }
  try {
    const r = indexedDB.open('engine-files ' + location.pathname, 1);
    r.onupgradeneeded = () => r.result.createObjectStore('files');
    db = await wait(r);
    const s = store('readonly');
    const [names, values] = await Promise.all([wait(s.getAllKeys()), wait(s.getAll())]);
    names.forEach((n, i) => out.push(n, values[i]));
  } catch (e) { console.warn('[engine] nothing can be kept for the next visit:', e); }
  return out;
}
const kept = r => { r.onerror = () => console.error('[engine] a file was not kept:', r.error); };
export function engine_files_put(name, bytes) { if (db) kept(store('readwrite').put(bytes, name)); }
export function engine_files_remove(name) { if (db) kept(store('readwrite').delete(name)); }
"#)]
    extern "C" {
        #[wasm_bindgen(catch)]
        async fn engine_files_load() -> std::result::Result<JsValue, JsValue>;
        fn engine_files_put(name: &str, bytes: js_sys::Uint8Array);
        fn engine_files_remove(name: &str);
    }

    thread_local! {
        static FILES: RefCell<BTreeMap<String, Arc<[u8]>>> = const { RefCell::new(BTreeMap::new()) };
    }

    /// Fetches the packed files and what earlier visits kept.
    pub(crate) async fn load() -> std::result::Result<(), String> {
        let got = engine_files_load()
            .await
            .map_err(|e| format!("the program's files could not be fetched: {e:?}"))?;
        let got = js_sys::Array::from(&got);
        FILES.with(|f| {
            let mut files = f.borrow_mut();
            for i in (0..got.length()).step_by(2) {
                let name = got.get(i).as_string().unwrap_or_default();
                let bytes = js_sys::Uint8Array::new(&got.get(i + 1)).to_vec();
                files.insert(plain(Path::new(&name)), bytes.into());
            }
        });
        Ok(())
    }

    fn missing(path: &Path) -> Error {
        Error::new(
            ErrorKind::NotFound,
            format!("{} is not among the page's files", path.display()),
        )
    }

    pub(super) fn shared(path: &Path) -> Result<Arc<[u8]>> {
        FILES
            .with(|f| f.borrow().get(&plain(path)).cloned())
            .ok_or_else(|| missing(path))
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
        engine_files_put(&name, js_sys::Uint8Array::from(&bytes[..]));
        FILES.with(|f| f.borrow_mut().insert(name, bytes));
    }

    /// Removes a file. (One the page was built with is back at the next
    /// visit.)
    pub fn remove_file(path: impl AsRef<Path>) -> Result<()> {
        let name = plain(path.as_ref());
        FILES
            .with(|f| f.borrow_mut().remove(&name))
            .ok_or_else(|| missing(path.as_ref()))?;
        engine_files_remove(&name);
        Ok(())
    }

    /// Renames a file, over one that has the new name.
    pub fn rename(from: impl AsRef<Path>, to: impl AsRef<Path>) -> Result<()> {
        let bytes = shared(from.as_ref())?;
        let (from, to) = (plain(from.as_ref()), plain(to.as_ref()));
        if from != to {
            put(to, bytes);
            FILES.with(|f| f.borrow_mut().remove(&from));
            engine_files_remove(&from);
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
        Ok(name.is_empty()
            || FILES.with(|f| {
                let files = f.borrow();
                files.contains_key(&name)
                    || files
                        .range(folder.clone()..)
                        .next()
                        .is_some_and(|(k, _)| k.starts_with(&folder))
            }))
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
