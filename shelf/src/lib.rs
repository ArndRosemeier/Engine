//! Slow results kept on disk between runs.
//!
//! A [`Shelf`] is a folder of pieces. [`Shelf::fetch`] gives back the piece
//! made on an earlier run, or makes it and keeps it. A piece is only given
//! back if its [`Print`] is the one it was made with: put into that whatever
//! the piece depends on (the program itself, the files it read, the numbers
//! it was asked with), and a change of any of them makes it anew. Nobody has
//! to remember to raise a version. A piece that is damaged is made anew too.
//!
//! What can be kept says how with [`Keep`], mostly by `#[derive(Keep)]`.
//!
//! All of it reads and writes files: call it off the main thread.

mod file;
mod keep;
mod pack;
mod print;

pub use engine_shelf_derive::Keep;
pub use keep::{Damaged, In, Keep, Out};
pub use print::{content_hash, Print};

// (The derive names the crate from outside; so do the tests in here.)
extern crate self as engine_shelf;

use std::path::{Path, PathBuf};

const PIECE: &str = "piece";

/// Runs a job now or later, on any thread.
pub type Later = fn(Box<dyn FnOnce() + Send>);

/// A folder of pieces. Any number of threads may use one, and more than one
/// program: a piece appears in the folder whole or not at all.
#[derive(Clone, Debug)]
pub struct Shelf {
    dir: PathBuf,
    /// What every piece depends on.
    base: Print,
    /// The most the folder may hold (bytes).
    room: u64,
    /// What was read or written since then stays.
    opened: std::time::SystemTime,
    later: Later,
}

impl Shelf {
    /// The pieces in `dir` that were made with `base` (the program and what
    /// all its pieces come from), of at most `room` bytes together. The one
    /// unused for longest goes first, but none that was used since: if a run
    /// needs more than there is room for, the first it asks for are kept
    /// (each start would push out what the next one needs).
    pub fn open(dir: impl Into<PathBuf>, base: Print, room: u64) -> std::io::Result<Self> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            base,
            room,
            opened: std::time::SystemTime::now(),
            later: |job| job(),
        })
    }

    /// Pieces are packed and written by `later`, so that who made one does
    /// not wait for it. A program that ends before that makes it again.
    pub fn writing(self, later: Later) -> Self {
        Self { later, ..self }
    }

    /// The same folder with more or less room, so that something always
    /// fits which the big pieces must not crowd out.
    pub fn with_room(&self, room: u64) -> Self {
        Self {
            room,
            ..self.clone()
        }
    }

    /// The same folder for pieces that depend on something else.
    pub fn with_base(&self, base: Print) -> Self {
        Self {
            base,
            ..self.clone()
        }
    }

    /// The piece `name` as made with `print`, from the disk or by `make`.
    /// There is one piece of a name: an older one gives way.
    pub fn fetch<T: Keep, E>(
        &self,
        name: &str,
        print: Print,
        make: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        if let Some(piece) = self.find(name, print) {
            return Ok(piece);
        }
        let piece = make()?;
        self.put(name, print, &piece);
        Ok(piece)
    }

    /// Keeps `piece` as `name` for the next [`Self::fetch`] with `print`.
    pub fn put<T: Keep>(&self, name: &str, print: Print, piece: &T) {
        let (path, print) = (self.path(name), self.full(print));
        let mut out = Out::default();
        piece.put(&mut out);
        let (shelf, name) = (self.clone(), name.to_string());
        (self.later)(Box::new(move || {
            // The piece itself is fine: only the next start is slower.
            if let Err(why) = shelf.keep(&path, print, out) {
                eprintln!("shelf: {name} is not kept: {why}");
            }
        }));
    }

    /// The piece `name` if the disk has it as made with `print`.
    pub fn find<T: Keep>(&self, name: &str, print: Print) -> Option<T> {
        read(&self.path(name), self.full(print)).unwrap_or_else(|why| {
            eprintln!("shelf: {name} is made again: {why}");
            None
        })
    }

    fn full(&self, print: Print) -> Print {
        self.base.and(&print.value().to_le_bytes())
    }

    fn path(&self, name: &str) -> PathBuf {
        let plain = |c: char| {
            if c.is_ascii_alphanumeric() || "-_.".contains(c) {
                c
            } else {
                '_'
            }
        };
        let file: String = name.chars().map(plain).collect();
        self.dir.join(format!("{file}.{PIECE}"))
    }

    fn keep(&self, path: &Path, print: Print, piece: Out) -> std::io::Result<()> {
        // One at a time: this gives way to what the program does meanwhile.
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        if piece.has_functions() && !self.base.has_program() {
            let why = "it holds functions, and the shelf's print is not of the program";
            return Err(std::io::Error::other(why));
        }
        let bytes = file::whole(print, &piece.packed())?;
        if !self.make_room(path, bytes.len() as u64)? {
            return Err(std::io::Error::other(format!(
                "there is no room for {} MB more",
                bytes.len() >> 20
            )));
        }
        // Beside its place and then moved there, so nobody reads half of it.
        let half = path.with_extension(
            format!("{}-{:?}", std::process::id(), std::thread::current().id())
                .replace(['(', ')'], ""),
        );
        let put = std::fs::write(&half, &bytes).and_then(|()| std::fs::rename(&half, path));
        if put.is_err() {
            // (What could not be written whole must not stay either.)
            let _ = std::fs::remove_file(&half);
        }
        put
    }

    /// Takes the pieces unused for longest away until `need` more bytes fit.
    /// `false`: they don't, for all others are in use.
    fn make_room(&self, path: &Path, need: u64) -> std::io::Result<bool> {
        if need > self.room {
            return Ok(false);
        }
        let mut pieces = vec![];
        for entry in std::fs::read_dir(&self.dir)? {
            let entry = entry?;
            let meta = entry.metadata()?;
            // The one that gives way to this does not count.
            if meta.is_file() && entry.path() != path {
                pieces.push((meta.modified()?, meta.len(), entry.path()));
            }
        }
        pieces.sort();
        let mut held: u64 = pieces.iter().map(|p| p.1).sum();
        for (used, len, old) in pieces {
            if held + need <= self.room || used >= self.opened {
                break;
            }
            match std::fs::remove_file(&old) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
                _ => held -= len,
            }
        }
        Ok(held + need <= self.room)
    }
}

/// `piece` as it comes back from the disk, for a test that both are the same.
pub fn copy<T: Keep>(piece: &T) -> Result<T, Damaged> {
    let mut out = Out::default();
    piece.put(&mut out);
    let bytes = out.packed();
    let mut from = In::new(&bytes, true);
    let piece = T::take(&mut from)?;
    from.end()?;
    Ok(piece)
}

/// The piece at `path` if it was made with `print`; `None`: there is none.
fn read<T: Keep>(path: &Path, print: Print) -> Result<Option<T>, Damaged> {
    let Some(body) = file::read(path, print)? else {
        return Ok(None);
    };
    // It was of use: the last to go when room is short. (A folder one may
    // only read keeps its order.)
    if let Ok(file) = std::fs::File::options().append(true).open(path) {
        let _ = file.set_modified(std::time::SystemTime::now());
    }
    let mut from = In::new(&body, print.has_program());
    let piece = T::take(&mut from)?;
    from.end()?;
    Ok(Some(piece))
}

#[cfg(test)]
mod tests;
