//! What the game prints never waits for the console.
//!
//! A console window can stop a program that writes to it: on Windows a
//! click into the window starts a text selection (QuickEdit), and every
//! write then waits until the selection ends; a terminal held with Ctrl+S
//! does the same on Unix. A game started from a batch file or a terminal
//! would freeze, with its processors idle, on the next line it prints, for
//! as long as the window stays like that.
//!
//! While [`ConsoleRelay`] lives, stdout and stderr that were a console go
//! into a pipe instead, and a background thread passes the bytes on to the
//! console. A held console then holds only that thread; the pipe keeps
//! what is printed meanwhile (1 MiB) and the console gets it afterwards.
//! Output that is not a console (a file, a pipe to a test runner) is left
//! alone. Dropping the relay puts the console back and passes on what is
//! still in the pipe, waiting at most [`DRAIN_LIMIT`].

use std::io::{Read, Write};
use std::time::Duration;

/// Longest wait for the relay to pass on the last bytes when it stops.
pub(crate) const DRAIN_LIMIT: Duration = Duration::from_secs(2);

/// Room in the pipe, so output written while the console is held is kept.
#[cfg_attr(not(any(target_os = "linux", windows)), allow(dead_code))]
const PIPE_BYTES: u32 = 1 << 20;

/// stdout and stderr routed past the console (see the module docs).
pub(crate) struct ConsoleRelay {
    streams: Vec<platform::Relayed>,
}

impl ConsoleRelay {
    /// Relays each of stdout and stderr that is a console. `None` when
    /// neither is (or no pipe could be made: then output goes straight to
    /// the console, as before, and the reason is printed).
    pub(crate) fn start() -> Option<Self> {
        let streams: Vec<_> = [platform::Stream::Out, platform::Stream::Err]
            .into_iter()
            .filter_map(|stream| match platform::relay(stream) {
                Ok(relayed) => relayed,
                Err(e) => {
                    eprintln!("[engine] {stream:?} goes straight to the console: {e}");
                    None
                }
            })
            .collect();
        (!streams.is_empty()).then_some(Self { streams })
    }
}

impl Drop for ConsoleRelay {
    fn drop(&mut self) {
        let _ = std::io::stdout().flush();
        for stream in self.streams.drain(..) {
            stream.restore_and_drain(DRAIN_LIMIT);
        }
    }
}

/// Pass everything from `from` on to `to` until `from` ends. Text arrives
/// in pieces of any size, so a UTF-8 character split across two reads is
/// held back and written whole with the next.
pub(crate) fn pass_on(mut from: impl Read, mut to: impl FnMut(&str) -> std::io::Result<()>) {
    let mut buf = vec![0u8; 16 * 1024];
    let mut held: Vec<u8> = Vec::new();
    loop {
        let n = match from.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        held.extend_from_slice(&buf[..n]);
        let whole = match std::str::from_utf8(&held) {
            Ok(_) => held.len(),
            // An unfinished character at the end waits for its last bytes;
            // a broken one is written as it is (lossily) and dropped.
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => held.len(),
        };
        if whole > 0 {
            let text = String::from_utf8_lossy(&held[..whole]).into_owned();
            held.drain(..whole);
            // A console that cannot take it any more loses the text; the
            // game must go on either way.
            let _ = to(&text);
        }
    }
    if !held.is_empty() {
        let _ = to(&String::from_utf8_lossy(&held));
    }
}

/// Waits for `thread` at most `limit`.
#[cfg_attr(not(any(unix, windows)), allow(dead_code))]
fn join_within(thread: std::thread::JoinHandle<()>, limit: Duration) {
    let start = std::time::Instant::now();
    while !thread.is_finished() && start.elapsed() < limit {
        std::thread::sleep(Duration::from_millis(1));
    }
    if thread.is_finished() {
        let _ = thread.join();
    }
}

#[cfg(windows)]
mod platform {
    use super::{join_within, pass_on, PIPE_BYTES};
    use std::time::Duration;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::ReadFile;
    use windows_sys::Win32::System::Console::{
        GetConsoleMode, GetStdHandle, SetStdHandle, WriteConsoleW, STD_ERROR_HANDLE, STD_HANDLE,
        STD_OUTPUT_HANDLE,
    };
    use windows_sys::Win32::System::Pipes::CreatePipe;

    #[derive(Clone, Copy, Debug)]
    pub(super) enum Stream {
        Out,
        Err,
    }

    impl Stream {
        fn id(self) -> STD_HANDLE {
            match self {
                Stream::Out => STD_OUTPUT_HANDLE,
                Stream::Err => STD_ERROR_HANDLE,
            }
        }
    }

    pub(super) struct Relayed {
        stream: Stream,
        console: HANDLE,
        write: HANDLE,
        thread: std::thread::JoinHandle<()>,
    }

    /// A raw handle that may cross to the relay thread (it is only used
    /// there, and closed once the thread is done with it).
    struct Owned(HANDLE);
    unsafe impl Send for Owned {}

    struct PipeReader(Owned);

    impl std::io::Read for PipeReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let mut got = 0u32;
            let len = u32::try_from(buf.len()).unwrap_or(u32::MAX);
            // SAFETY: the handle is the pipe's read end, open until the
            // reader is dropped; `buf` is valid for `len` bytes.
            let ok = unsafe {
                ReadFile(
                    self.0 .0,
                    buf.as_mut_ptr(),
                    len,
                    &mut got,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                // A closed write end ends the relay.
                return Ok(0);
            }
            Ok(got as usize)
        }
    }

    impl Drop for PipeReader {
        fn drop(&mut self) {
            // SAFETY: the read end is owned here and closed once.
            unsafe { CloseHandle(self.0 .0) };
        }
    }

    pub(super) fn relay(stream: Stream) -> std::io::Result<Option<Relayed>> {
        // SAFETY: plain Win32 calls on the process's own standard handles.
        unsafe {
            let console = GetStdHandle(stream.id());
            let mut mode = 0;
            if console.is_null()
                || console == INVALID_HANDLE_VALUE
                || GetConsoleMode(console, &mut mode) == 0
            {
                return Ok(None);
            }
            let (mut read, mut write): (HANDLE, HANDLE) =
                (std::ptr::null_mut(), std::ptr::null_mut());
            if CreatePipe(&mut read, &mut write, std::ptr::null(), PIPE_BYTES) == 0 {
                return Err(std::io::Error::last_os_error());
            }
            let reader = PipeReader(Owned(read));
            let target = Owned(console);
            let thread =
                crate::parallel::spawn_background(format!("console {stream:?}"), move || {
                    let target = target;
                    pass_on(reader, |text| {
                        let wide: Vec<u16> = text.encode_utf16().collect();
                        let mut at = 0;
                        while at < wide.len() {
                            let mut wrote = 0u32;
                            let len = u32::try_from(wide.len() - at).unwrap_or(u32::MAX);
                            // SAFETY: `target` is the console handle the process
                            // had; `wide[at..]` is valid for `len` units.
                            let ok = WriteConsoleW(
                                target.0,
                                wide[at..].as_ptr().cast(),
                                len,
                                &mut wrote,
                                std::ptr::null(),
                            );
                            if ok == 0 || wrote == 0 {
                                return Err(std::io::Error::last_os_error());
                            }
                            at += wrote as usize;
                        }
                        Ok(())
                    });
                });
            let thread = match thread {
                Ok(t) => t,
                Err(e) => {
                    CloseHandle(write);
                    return Err(e);
                }
            };
            if SetStdHandle(stream.id(), write) == 0 {
                let e = std::io::Error::last_os_error();
                CloseHandle(write);
                return Err(e);
            }
            Ok(Some(Relayed {
                stream,
                console,
                write,
                thread,
            }))
        }
    }

    impl Relayed {
        pub(super) fn restore_and_drain(self, limit: Duration) {
            // SAFETY: puts back the handle the process had, then closes the
            // pipe's write end (owned here) so the relay reads to the end.
            unsafe {
                SetStdHandle(self.stream.id(), self.console);
                CloseHandle(self.write);
            }
            join_within(self.thread, limit);
        }
    }
}

#[cfg(unix)]
mod platform {
    use super::{join_within, pass_on};
    use std::fs::File;
    use std::io::Write;
    use std::os::fd::{FromRawFd, RawFd};
    use std::time::Duration;

    #[derive(Clone, Copy, Debug)]
    pub(super) enum Stream {
        Out,
        Err,
    }

    impl Stream {
        fn fd(self) -> RawFd {
            match self {
                Stream::Out => libc::STDOUT_FILENO,
                Stream::Err => libc::STDERR_FILENO,
            }
        }
    }

    pub(super) struct Relayed {
        stream: Stream,
        /// A copy of the terminal's descriptor, put back on stop.
        terminal: RawFd,
        thread: std::thread::JoinHandle<()>,
    }

    pub(super) fn relay(stream: Stream) -> std::io::Result<Option<Relayed>> {
        let fd = stream.fd();
        // SAFETY: plain libc calls on the process's own descriptors; every
        // descriptor made here is owned by one place and closed once.
        unsafe {
            if libc::isatty(fd) != 1 {
                return Ok(None);
            }
            let terminal = libc::dup(fd);
            if terminal < 0 {
                return Err(std::io::Error::last_os_error());
            }
            let for_relay = libc::dup(terminal);
            if for_relay < 0 {
                let e = std::io::Error::last_os_error();
                libc::close(terminal);
                return Err(e);
            }
            let mut ends = [0 as RawFd; 2];
            if libc::pipe(ends.as_mut_ptr()) != 0 {
                let e = std::io::Error::last_os_error();
                libc::close(terminal);
                libc::close(for_relay);
                return Err(e);
            }
            let [read, write] = ends;
            #[cfg(target_os = "linux")]
            libc::fcntl(write, libc::F_SETPIPE_SZ, super::PIPE_BYTES as libc::c_int);
            let reader = File::from_raw_fd(read);
            let mut out = File::from_raw_fd(for_relay);
            let thread =
                crate::parallel::spawn_background(format!("console {stream:?}"), move || {
                    pass_on(reader, |text| out.write_all(text.as_bytes()));
                });
            let thread = match thread {
                Ok(t) => t,
                Err(e) => {
                    libc::close(write);
                    libc::close(terminal);
                    return Err(e);
                }
            };
            let moved = libc::dup2(write, fd);
            libc::close(write);
            if moved < 0 {
                let e = std::io::Error::last_os_error();
                libc::close(terminal);
                return Err(e);
            }
            Ok(Some(Relayed {
                stream,
                terminal,
                thread,
            }))
        }
    }

    impl Relayed {
        pub(super) fn restore_and_drain(self, limit: Duration) {
            // SAFETY: putting the terminal back closes the last write end,
            // so the relay reads to the end of the pipe.
            unsafe {
                libc::dup2(self.terminal, self.stream.fd());
                libc::close(self.terminal);
            }
            join_within(self.thread, limit);
        }
    }
}

#[cfg(not(any(unix, windows)))]
mod platform {
    #[derive(Clone, Copy, Debug)]
    pub(super) enum Stream {
        Out,
        Err,
    }
    pub(super) struct Relayed;
    pub(super) fn relay(_: Stream) -> std::io::Result<Option<Relayed>> {
        Ok(None)
    }
    impl Relayed {
        pub(super) fn restore_and_drain(self, _: std::time::Duration) {}
    }
}

#[cfg(test)]
mod tests {
    /// Reads in tiny pieces, so characters arrive split.
    struct Dribble<'a>(&'a [u8], usize);
    impl std::io::Read for Dribble<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.1.min(buf.len()).min(self.0.len());
            buf[..n].copy_from_slice(&self.0[..n]);
            self.0 = &self.0[n..];
            Ok(n)
        }
    }

    #[test]
    fn relayed_text_keeps_every_character_whole() {
        let text = "Grüße aus Oakhaven — Würfel ✓\n";
        for piece in 1..5 {
            let mut got = String::new();
            super::pass_on(Dribble(text.as_bytes(), piece), |t| {
                got.push_str(t);
                Ok(())
            });
            assert_eq!(got, text, "pieces of {piece} bytes");
        }
    }
}
