//! Bytes that only wait to be read again, kept in a temporary file instead
//! of the program's memory.
//!
//! The packed copies of close-up meshes and of texture maps are hundreds of
//! megabytes in a big town, and most are never read again: the card has its
//! own. In a file they don't count as the program's memory. The system keeps
//! a temporary file's pages in memory it has to spare, so reading one back
//! is a copy; only a machine that is short of memory goes to the disk.
//!
//! The file is one per program, made at the first use and gone with the
//! program however it ends. Where it cannot be written (no room, no folder)
//! the bytes stay in memory, as they do with `ENGINE_SPILL=0`.

use crate::render::geometry::RangeAlloc;
use std::borrow::Cow;
use std::fs::File;
use std::io;
use std::ops::Range;
use std::sync::{Mutex, MutexGuard, OnceLock};

/// Places in the file start on whole blocks of this size.
const BLOCK: u64 = 4096;
/// Fewer bytes than this stay in memory.
const WORTH_IT: usize = 2 * BLOCK as usize;
/// The file's bookkeeping grows by this many blocks (64 MiB).
const GROW_BLOCKS: u64 = 16 << 10;

/// Bytes kept by [`Spilled::keep`], in the file or (few of them, or no
/// file) in memory. Dropping it frees its place.
pub(crate) struct Spilled {
    len: usize,
    at: Place,
}

enum Place {
    Memory(Vec<u8>),
    /// Blocks of the file. Mutate only via `Spilled::keep` and its `Drop`.
    File(Range<u64>),
}

struct Spill {
    file: File,
    blocks: Mutex<RangeAlloc>,
}

impl Spill {
    fn blocks(&self) -> MutexGuard<'_, RangeAlloc> {
        self.blocks.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn spill() -> Option<&'static Spill> {
    static SPILL: OnceLock<Option<Spill>> = OnceLock::new();
    SPILL
        .get_or_init(|| {
            if !crate::env::flag("ENGINE_SPILL", true) {
                return None;
            }
            match open() {
                Ok(file) => Some(Spill {
                    file,
                    blocks: Mutex::default(),
                }),
                Err(e) => {
                    eprintln!("engine: no temporary file, packed copies stay in memory: {e}");
                    None
                }
            }
        })
        .as_ref()
}

impl Spilled {
    /// Puts `bytes` away (a write to a file: call it off the main thread).
    pub(crate) fn keep(mut bytes: Vec<u8>) -> Self {
        let len = bytes.len();
        if Self::worth_it(len) {
            if let Some(range) = spill().and_then(|s| write(s, &bytes)) {
                return Self {
                    len,
                    at: Place::File(range),
                };
            }
        }
        bytes.shrink_to_fit();
        Self {
            len,
            at: Place::Memory(bytes),
        }
    }

    /// The bytes as they were kept.
    pub(crate) fn read(&self) -> Cow<'_, [u8]> {
        match &self.at {
            Place::Memory(bytes) => bytes.as_slice().into(),
            Place::File(_) => {
                let mut bytes = vec![0; self.len];
                self.read_into(&mut bytes);
                bytes.into()
            }
        }
    }

    /// [`Self::read`] into a place of the same length.
    ///
    /// # Panics
    /// When the disk fails to give back what it took: the file is this
    /// program's alone, so nothing else can have changed it.
    pub(crate) fn read_into(&self, out: &mut [u8]) {
        assert_eq!(out.len(), self.len, "the length that was kept");
        match &self.at {
            Place::Memory(bytes) => out.copy_from_slice(bytes),
            Place::File(range) => {
                let file = &spill().expect("bytes in the file mean there is one").file;
                read_at(file, out, range.start * BLOCK)
                    .expect("the temporary file gives back what was written");
            }
        }
    }

    /// Whether so many bytes go to the file at all.
    pub(crate) fn worth_it(len: usize) -> bool {
        len >= WORTH_IT
    }

    /// How many bytes were kept.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Bytes it takes in the program's memory.
    pub(crate) fn ram_bytes(&self) -> usize {
        match &self.at {
            Place::Memory(bytes) => bytes.capacity(),
            Place::File(_) => 0,
        }
    }
}

impl Drop for Spilled {
    fn drop(&mut self) {
        if let (Place::File(range), Some(s)) = (&self.at, spill()) {
            s.blocks().release(range.clone());
        }
    }
}

/// `bytes` in a free place of the file; `None` if they could not be written.
fn write(s: &Spill, bytes: &[u8]) -> Option<Range<u64>> {
    let need = (bytes.len() as u64).div_ceil(BLOCK);
    let range = {
        let mut blocks = s.blocks();
        match blocks.alloc(need) {
            Some(range) => range,
            None => {
                let grown = blocks.capacity + need.max(GROW_BLOCKS);
                blocks.grow(grown);
                blocks.alloc(need)?
            }
        }
    };
    match write_at(&s.file, bytes, range.start * BLOCK) {
        Ok(()) => Some(range),
        Err(_) => {
            s.blocks().release(range);
            None
        }
    }
}

/// A new file nobody else can open, deleted by the system when the program
/// ends.
fn open() -> io::Result<File> {
    if crate::platform::WEB {
        return Err(io::ErrorKind::Unsupported.into());
    }
    let now = crate::platform::time::SystemTime::now()
        .duration_since(crate::platform::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let path = std::env::temp_dir().join(format!("engine-spill-{}-{now}", std::process::id()));
    let mut options = File::options();
    options.read(true).write(true).create_new(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_ATTRIBUTE_TEMPORARY: u32 = 0x100;
        const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
        options
            .share_mode(0)
            .attributes(FILE_ATTRIBUTE_TEMPORARY)
            .custom_flags(FILE_FLAG_DELETE_ON_CLOSE);
    }
    let file = options.open(&path)?;
    #[cfg(not(windows))]
    std::fs::remove_file(&path)?;
    Ok(file)
}

#[cfg(unix)]
fn write_at(file: &File, bytes: &[u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, bytes, at)
}

#[cfg(unix)]
fn read_at(file: &File, bytes: &mut [u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, bytes, at)
}

// (A page has no file to spill to: `open` refused.)
#[cfg(target_arch = "wasm32")]
fn write_at(_: &File, _: &[u8], _: u64) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

#[cfg(target_arch = "wasm32")]
fn read_at(_: &File, _: &mut [u8], _: u64) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

#[cfg(windows)]
fn write_at(file: &File, mut bytes: &[u8], mut at: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !bytes.is_empty() {
        let n = file.seek_write(bytes, at)?;
        if n == 0 {
            return Err(io::ErrorKind::WriteZero.into());
        }
        bytes = &bytes[n..];
        at += n as u64;
    }
    Ok(())
}

#[cfg(windows)]
fn read_at(file: &File, mut bytes: &mut [u8], mut at: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !bytes.is_empty() {
        let n = file.seek_read(bytes, at)?;
        if n == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        bytes = &mut bytes[n..];
        at += n as u64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spilled_bytes_come_back_and_take_no_memory() {
        let bytes = |seed: usize, len: usize| -> Vec<u8> {
            (0..len)
                .map(|i| (i * 31 + seed * 7 + i / 256) as u8)
                .collect()
        };
        // Several at once, from several threads, of odd lengths; some
        // dropped in between so that places are used again.
        crate::platform::thread::scope(|s| {
            for t in 0..4 {
                s.spawn(move || {
                    let mut kept: Vec<(usize, usize, Spilled)> = Vec::new();
                    for k in 0..12 {
                        let (seed, len) = (t * 100 + k, WORTH_IT + k * 1777);
                        kept.push((seed, len, Spilled::keep(bytes(seed, len))));
                        if k % 3 == 2 {
                            kept.remove(0);
                        }
                    }
                    for (seed, len, one) in &kept {
                        assert!(one.read()[..] == bytes(*seed, *len)[..]);
                        assert_eq!(one.ram_bytes(), 0);
                    }
                });
            }
        });
        let few = Spilled::keep(bytes(1, 100));
        assert!(few.ram_bytes() >= 100 && few.read()[..] == bytes(1, 100)[..]);
    }
}
