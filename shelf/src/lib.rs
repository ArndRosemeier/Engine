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
use keep::{ListId, Written};
pub use print::{content_hash, Print};

// (The derive names the crate from outside; so do the tests in here.)
extern crate self as engine_shelf;

use std::path::{Path, PathBuf};

const PIECE: &str = "piece";
/// A long list that any number of pieces read ([`Out`]).
const LIST: &str = "list";
/// The file that says with which base the pieces were made.
const BASE: &str = "base";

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
    /// (each start would push out what the next one needs). Pieces made with
    /// another base are of no use to anybody any more: they go at once. The
    /// folder is the shelf's alone, keep nothing else in it.
    pub fn open(dir: impl Into<PathBuf>, base: Print, room: u64) -> std::io::Result<Self> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)?;
        clear_of_others(&dir, base)?;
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
        // (One it shares with others is used now, so it is not what gives way.)
        let there = |id| file::open_used(&list_path(&self.dir, id)).is_ok();
        let Written { piece, lists } = piece.written(there);
        // The lists first: a piece never lies there without them.
        let list = |(id, bytes): (ListId, Vec<u8>)| {
            let whole = file::whole(Print::default(), &bytes)?;
            Ok((list_path(&self.dir, id), whole))
        };
        let mut new = lists
            .into_iter()
            .map(list)
            .collect::<std::io::Result<Vec<_>>>()?;
        new.push((path.to_path_buf(), file::whole(print, &piece)?));
        let need: usize = new.iter().map(|(_, bytes)| bytes.len()).sum();
        if !self.make_room(path, need as u64)? {
            return Err(std::io::Error::other(format!(
                "there is no room for {} MB more",
                need >> 20
            )));
        }
        new.iter()
            .try_for_each(|(path, bytes)| put_whole(path, bytes))
    }

    /// Takes the pieces unused for longest away until `need` more bytes fit.
    /// `false`: they don't, for all others are in use.
    fn make_room(&self, path: &Path, need: u64) -> std::io::Result<bool> {
        if need > self.room {
            return Ok(false);
        }
        let mut pieces = files(&self.dir)?;
        // The one that gives way to this does not count.
        pieces.retain(|p| p.2 != path);
        pieces.sort();
        let mut held: u64 = pieces.iter().map(|p| p.1).sum();
        for (used, len, old) in pieces {
            if held + need <= self.room || used >= self.opened {
                break;
            }
            remove(&old)?;
            held -= len;
        }
        Ok(held + need <= self.room)
    }
}

/// Writes `bytes` beside `path` and then moves them there, so nobody reads
/// half of them.
fn put_whole(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let half = path.with_extension(
        format!("{}-{:?}", std::process::id(), std::thread::current().id()).replace(['(', ')'], ""),
    );
    let put = std::fs::write(&half, bytes).and_then(|()| std::fs::rename(&half, path));
    if put.is_err() {
        // (What could not be written whole must not stay either.)
        let _ = std::fs::remove_file(&half);
    }
    put
}

fn list_path(dir: &Path, ListId([hash, len, item]): ListId) -> PathBuf {
    dir.join(format!("{hash:016x}-{len}-{item}.{LIST}"))
}

/// Every piece and list in `dir`, also those of which a program that was ended wrote
/// only half: when it was last of use, its length and its path.
fn files(dir: &Path) -> std::io::Result<Vec<(std::time::SystemTime, u64, PathBuf)>> {
    let mut out = vec![];
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let meta = entry.metadata()?;
        if meta.is_file() && entry.file_name() != BASE {
            out.push((meta.modified()?, meta.len(), entry.path()));
        }
    }
    Ok(out)
}

/// Takes a file away, unless another program was quicker.
fn remove(path: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Takes the pieces away that were made with another base.
fn clear_of_others(dir: &Path, base: Print) -> std::io::Result<()> {
    let (mark, now) = (dir.join(BASE), format!("{:016x}", base.value()));
    let before = match std::fs::read_to_string(&mark) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
        before => before.ok(),
    };
    if before.as_ref() == Some(&now) {
        return Ok(());
    }
    for (_, _, old) in files(dir)? {
        remove(&old)?;
    }
    std::fs::write(mark, now)
}

/// `piece` as it comes back from the disk, for a test that both are the same.
pub fn copy<T: Keep>(piece: &T) -> Result<T, Damaged> {
    let mut out = Out::default();
    piece.put(&mut out);
    let Written { piece, lists } = out.written(|_| false);
    let lists: Vec<_> = lists.into_iter().map(|(_, bytes)| bytes).collect();
    whole(&piece, true, |_| Ok(lists))
}

/// The piece in `body`; `lists` reads those that have files of their own.
fn whole<T: Keep>(
    body: &[u8],
    same_program: bool,
    lists: impl FnOnce(&[ListId]) -> Result<Vec<Vec<u8>>, Damaged>,
) -> Result<T, Damaged> {
    let (ids, body) = In::lists_of(body)?;
    let lists = lists(&ids)?;
    let mut from = In::new(body, &lists, same_program)?;
    let piece = T::take(&mut from)?;
    from.end()?;
    Ok(piece)
}

/// The piece at `path` if it was made with `print`; `None`: there is none.
fn read<T: Keep>(path: &Path, print: Print) -> Result<Option<T>, Damaged> {
    let Some(body) = file::read(path, print)? else {
        return Ok(None);
    };
    let dir = path.parent().unwrap_or(Path::new(""));
    let lists = |ids: &[ListId]| {
        let paths: Vec<_> = ids.iter().map(|id| list_path(dir, *id)).collect();
        file::read_all(&paths)
    };
    whole(&body, print.has_program(), lists).map(Some)
}

#[cfg(test)]
mod tests;
