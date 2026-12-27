//! What a piece was made from, as one number.

use std::path::Path;

/// A fast 64-bit hash of bytes (several GB/s), to tell contents apart; not
/// for security.
pub fn content_hash(bytes: &[u8]) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut lanes = [K, K ^ 1, K ^ 2, K ^ 3];
    let mut blocks = bytes.chunks_exact(32);
    for block in &mut blocks {
        for (i, lane) in lanes.iter_mut().enumerate() {
            let v = u64::from_le_bytes(block[i * 8..i * 8 + 8].try_into().expect("8 bytes"));
            *lane = (*lane ^ v).wrapping_mul(K).rotate_left(31);
        }
    }
    let mut h = bytes.len() as u64;
    for (i, &b) in blocks.remainder().iter().enumerate() {
        h ^= (b as u64) << ((i % 8) * 8);
        if i % 8 == 7 {
            h = h.wrapping_mul(K).rotate_left(27);
        }
    }
    for lane in lanes {
        h = (h ^ lane).wrapping_mul(K).rotate_left(27);
    }
    h ^ (h >> 32)
}

/// A number that differs when anything put into it differs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Print {
    all: u64,
    /// Whether this program's own file is in it ([`Print::and_program`]).
    program: bool,
}

impl Print {
    pub fn of(bytes: &[u8]) -> Self {
        Self::default().and(bytes)
    }

    pub fn value(self) -> u64 {
        self.all
    }

    pub(crate) fn has_program(self) -> bool {
        self.program
    }

    /// And of `bytes`.
    pub fn and(self, bytes: &[u8]) -> Self {
        let mut both = [0; 16];
        both[..8].copy_from_slice(&self.all.to_le_bytes());
        both[8..].copy_from_slice(&content_hash(bytes).to_le_bytes());
        Self {
            all: content_hash(&both),
            ..self
        }
    }

    /// And of a file's contents.
    pub fn and_file(self, path: &Path) -> std::io::Result<Self> {
        Ok(self.and(&std::fs::read(path)?))
    }

    /// And of the program that runs: another build makes its pieces anew.
    /// Only with this may a piece hold functions (`Keep` for `fn`).
    pub fn and_program(self) -> std::io::Result<Self> {
        let all = self.and_file(&std::env::current_exe()?)?;
        Ok(Self {
            program: true,
            ..all
        })
    }

    /// And of a file, or of every file in a folder and the folders in it:
    /// its path in there, its length and when it was last written. (Not its
    /// contents, so gigabytes take milliseconds.)
    pub fn and_stamps(self, path: &Path) -> std::io::Result<Self> {
        let mut files = vec![];
        stamps(path, path, &mut files)?;
        files.sort();
        Ok(files.iter().fold(self, |print, f| print.and(f.as_bytes())))
    }
}

fn stamps(root: &Path, at: &Path, files: &mut Vec<String>) -> std::io::Result<()> {
    let meta = std::fs::metadata(at)?;
    if !meta.is_dir() {
        return stamp(root, at, &meta, files);
    }
    for entry in std::fs::read_dir(at)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            // (On Windows the folder's listing has it: no file is opened.)
            stamp(root, &entry.path(), &entry.metadata()?, files)?;
        } else {
            stamps(root, &entry.path(), files)?;
        }
    }
    Ok(())
}

fn stamp(
    root: &Path,
    path: &Path,
    meta: &std::fs::Metadata,
    files: &mut Vec<String>,
) -> std::io::Result<()> {
    let written = meta.modified()?.duration_since(std::time::UNIX_EPOCH);
    let written = written.unwrap_or_else(|before| before.duration());
    let name = path.strip_prefix(root).unwrap_or(path).display();
    files.push(format!("{name} {} {}", meta.len(), written.as_nanos()));
    Ok(())
}
