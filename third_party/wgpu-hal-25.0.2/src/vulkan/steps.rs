//! Which passes the card has begun and which it has finished (Engine patch).
//!
//! Every labelled pass, and every debug marker inside one, gets a line in a
//! buffer in RAM. The card writes the line's number when it comes to the step
//! and again when all of the step is done (`VK_AMD_buffer_marker`). A step
//! begun and not finished when the card hangs is the one it hangs in.

use alloc::{string::String, vec, vec::Vec};
use std::sync::{Mutex, OnceLock};

use ash::vk;

/// Lines kept: some dozens of frames.
pub const LINES: usize = 8192;

struct Steps {
    fns: ash::amd::buffer_marker::Device,
    buffer: vk::Buffer,
    words: *const u32,
    names: Mutex<(u32, Vec<(u32, String)>)>,
}

// SAFETY: the function table and the handle may be used from any thread; the
// mapped words are only read, one at a time.
unsafe impl Send for Steps {}
unsafe impl Sync for Steps {}

static STEPS: OnceLock<Steps> = OnceLock::new();

/// From now on every pass is followed. `buffer` holds [`LINES`] pairs of `u32`.
///
/// # Safety
/// `words` is the buffer's memory, mapped, coherent and zeroed. Both stay for
/// the life of the program, and only one device is made with them.
pub unsafe fn follow(
    fns: ash::amd::buffer_marker::Device,
    buffer: vk::Buffer,
    words: *const u32,
) {
    let names = Mutex::new((0, vec![(0, String::new()); LINES]));
    let _ = STEPS.set(Steps {
        fns,
        buffer,
        words,
        names,
    });
}

/// A step begins; its number, 0 when nobody follows.
pub(super) fn begin(cmd: vk::CommandBuffer, name: &str) -> u32 {
    let Some(s) = STEPS.get() else { return 0 };
    let n = {
        let mut names = s.names.lock().unwrap_or_else(|e| e.into_inner());
        names.0 += 1;
        let n = names.0;
        names.1[n as usize % LINES] = (n, name.into());
        n
    };
    write(s, cmd, n, vk::PipelineStageFlags::TOP_OF_PIPE, 0);
    n
}

/// The step's commands end here.
pub(super) fn end(cmd: vk::CommandBuffer, n: u32) {
    if let (Some(s), true) = (STEPS.get(), n != 0) {
        write(s, cmd, n, vk::PipelineStageFlags::BOTTOM_OF_PIPE, 4);
    }
}

fn write(s: &Steps, cmd: vk::CommandBuffer, n: u32, stage: vk::PipelineStageFlags, word: u64) {
    let at = (n as usize % LINES) as u64 * 8 + word;
    // SAFETY: `cmd` is recording, on the device the functions belong to.
    unsafe { s.fns.cmd_write_buffer_marker(cmd, stage, s.buffer, at, n) };
}

/// The steps begun and not finished, in the order they were recorded, with the
/// last step finished before the first of them.
pub fn unfinished() -> Option<(String, Vec<String>)> {
    let s = STEPS.get()?;
    let names = s.names.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: mapped for the life of the program; the card may still write.
    let word = |i: usize, w: usize| unsafe { s.words.add(i * 2 + w).read_volatile() };
    let mut lines: Vec<(u32, &String, bool, bool)> = (names.1.iter().enumerate())
        .filter(|(_, (n, _))| *n != 0)
        .map(|(i, (n, name))| (*n, name, word(i, 0) == *n, word(i, 1) == *n))
        .collect();
    lines.sort_unstable_by_key(|l| l.0);
    let show = |l: &(u32, &String, bool, bool)| alloc::format!("{} ({})", l.1, l.0);
    let open: Vec<_> = lines.iter().filter(|l| l.2 && !l.3).map(show).collect();
    let first = lines.iter().position(|l| l.2 && !l.3).unwrap_or(lines.len());
    let before = lines[..first].iter().rev().find(|l| l.3).map(show);
    Some((before.unwrap_or_default(), open))
}
