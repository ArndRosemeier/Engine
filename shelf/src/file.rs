//! A piece as a file: its print, then its bytes in blocks that are packed
//! and checked each on its own, so a few threads read a large piece at once.

use crate::{content_hash, Damaged, Print};
use std::io::{Error, Read, Result, Seek, SeekFrom};
use std::path::Path;
use std::sync::Mutex;

const MAGIC: &[u8; 8] = b"SHELF005";
/// Magic, print and length of the bytes. Then [`ENTRY`] bytes a block.
const HEAD: usize = 24;
/// How long a block is in the file, and the hash of that.
const ENTRY: usize = 12;
/// Bytes of a block before it is packed. Small in the tests, so that a piece
/// of many blocks is quick to write there.
const BLOCK: usize = if cfg!(test) { 64 << 10 } else { 4 << 20 };
/// More would not be faster than most disks are.
const READERS: usize = 4;

/// The file that holds `bytes`.
pub(crate) fn whole(print: Print, bytes: &[u8]) -> Result<Vec<u8>> {
    let blocks = bytes.chunks(BLOCK).map(codec::pack);
    let blocks = blocks.collect::<Result<Vec<_>>>()?;
    let mut file = MAGIC.to_vec();
    file.extend_from_slice(&print.value().to_le_bytes());
    file.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    for block in &blocks {
        file.extend_from_slice(&(block.len() as u32).to_le_bytes());
        file.extend_from_slice(&content_hash(block).to_le_bytes());
    }
    for block in blocks {
        file.extend_from_slice(&block);
    }
    Ok(file)
}

struct Block<'a> {
    at: u64,
    len: usize,
    hash: u64,
    into: &'a mut [u8],
}

/// Opens the file at `path` and notes that it was of use: the last to go when
/// room is short. (A folder one may only read keeps its order.)
pub(crate) fn open_used(path: &Path) -> Result<std::fs::File> {
    let both = std::fs::File::options().read(true).append(true).open(path);
    if let Ok(file) = &both {
        let _ = file.set_modified(std::time::SystemTime::now());
    }
    match both {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => std::fs::File::open(path),
        both => both,
    }
}

/// The bytes in the file at `path` if it has this print; `None`: there is
/// no such file.
pub(crate) fn read(path: &Path, print: Print) -> std::result::Result<Option<Vec<u8>>, Damaged> {
    match read_blocks(path, print) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        read => read.map_err(|e| Damaged::new(e.to_string())),
    }
}

fn read_blocks(path: &Path, print: Print) -> Result<Option<Vec<u8>>> {
    let mut file = open_used(path)?;
    let mut head = [0; HEAD];
    file.read_exact(&mut head)?;
    let number = |at: usize| u64::from_le_bytes(head[at..at + 8].try_into().expect("8 bytes"));
    if head[..8] != *MAGIC || number(8) != print.value() {
        return Ok(None);
    }
    let there = file.metadata()?.len();
    let blocks = number(16).div_ceil(BLOCK as u64);
    if blocks.saturating_mul(ENTRY as u64) > there {
        return Err(Error::other("its length is wrong"));
    }
    let mut table = vec![0; blocks as usize * ENTRY];
    file.read_exact(&mut table)?;
    let mut bytes = vec![0; number(16) as usize];
    let mut at = (HEAD + table.len()) as u64;
    let mut wanted = vec![];
    for (entry, into) in table.chunks_exact(ENTRY).zip(bytes.chunks_mut(BLOCK)) {
        let len = u32::from_le_bytes(entry[..4].try_into().expect("4 bytes"));
        let hash = u64::from_le_bytes(entry[4..].try_into().expect("8 bytes"));
        wanted.push(Block {
            at,
            len: len as usize,
            hash,
            into,
        });
        at += u64::from(len);
    }
    if at != there {
        return Err(Error::other(format!("{there} bytes instead of {at}")));
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = threads.min(READERS).min(wanted.len());
    let wanted = Mutex::new(wanted);
    let next = || wanted.lock().unwrap_or_else(|e| e.into_inner()).pop();
    let some = |mut file: std::fs::File| {
        let mut packed = vec![];
        while let Some(b) = next() {
            packed.resize(b.len, 0);
            file.seek(SeekFrom::Start(b.at))?;
            file.read_exact(&mut packed)?;
            if content_hash(&packed) != b.hash {
                return Err(Error::other("its bytes changed"));
            }
            codec::unpack(&packed, b.into)?;
        }
        Ok(())
    };
    std::thread::scope(|scope| {
        let others: Vec<_> = (1..threads)
            .map(|_| scope.spawn(|| some(std::fs::File::open(path)?)))
            .collect();
        let own = some(file);
        let joined = |t: std::thread::ScopedJoinHandle<'_, Result<()>>| {
            t.join()
                .unwrap_or_else(|_| Err(Error::other("a reading thread failed")))
        };
        others.into_iter().map(joined).fold(own, Result::and)
    })?;
    Ok(Some(bytes))
}

/// The bytes of the files at `paths`, a few at once.
pub(crate) fn read_all(paths: &[std::path::PathBuf]) -> std::result::Result<Vec<Vec<u8>>, Damaged> {
    let next = Mutex::new(paths.iter().enumerate());
    let next = || next.lock().unwrap_or_else(|e| e.into_inner()).next();
    let some = || {
        let mut read_here = vec![];
        while let Some((i, path)) = next() {
            let bytes = read(path, Print::default());
            let bytes = bytes.and_then(|b| b.ok_or_else(|| Damaged::new("a list is gone".into())));
            read_here.push((i, bytes));
        }
        read_here
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = threads.min(READERS).min(paths.len());
    let mut all = std::thread::scope(|scope| {
        let others: Vec<_> = (1..threads).map(|_| scope.spawn(some)).collect();
        let mut all = some();
        for t in others {
            // (Who is missing is missed below.)
            all.extend(t.join().unwrap_or_default());
        }
        all
    });
    all.sort_by_key(|(i, _)| *i);
    if all.len() != paths.len() {
        return Err(Damaged::new("a reading thread failed".into()));
    }
    let bytes = |(i, bytes): (usize, std::result::Result<Vec<u8>, Damaged>)| {
        // What cannot be read must not stay in the way of the next one.
        bytes.inspect_err(|_| drop(std::fs::remove_file(&paths[i])))
    };
    // (All of them, so that all the bad ones go.)
    let all: Vec<_> = all.into_iter().map(bytes).collect();
    all.into_iter().collect()
}

/// A block's bytes, squeezed if that saves enough to be worth undoing: a
/// first byte says which.
mod codec {
    use super::{Error, Result};

    const PLAIN: u8 = 0;
    #[cfg(not(target_arch = "wasm32"))]
    const ZSTD: u8 = 1;

    pub(super) fn pack(block: &[u8]) -> Result<Vec<u8>> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            // (Level 3 takes a twentieth less room than level 1, 6 hardly less.)
            let packed = zstd::bulk::compress(block, 3)?;
            if packed.len() < block.len() / 100 * 95 {
                return Ok([&[ZSTD], &packed[..]].concat());
            }
        }
        Ok([&[PLAIN], block].concat())
    }

    pub(super) fn unpack(packed: &[u8], into: &mut [u8]) -> Result<()> {
        let len = match packed.split_first() {
            Some((&PLAIN, bytes)) if bytes.len() == into.len() => {
                into.copy_from_slice(bytes);
                into.len()
            }
            #[cfg(not(target_arch = "wasm32"))]
            Some((&ZSTD, bytes)) => zstd::bulk::decompress_to_buffer(bytes, into)?,
            _ => 0,
        };
        if len == into.len() {
            return Ok(());
        }
        Err(Error::other("a block is not as long as it was"))
    }
}
