//! The hitch log is written by a thread of its own. A slow frame must not
//! also wait for the disk: when every frame is slow, the main thread would
//! open and append to the file twenty times a second, and a virus scanner
//! or a busy disk can hold such a write for seconds, unseen by the log.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::OnceLock;

type Line = (PathBuf, String);

static WRITER: OnceLock<Sender<Line>> = OnceLock::new();

/// Append `text` to the log at `path`, in the order the calls came. The
/// line is written within milliseconds; one that is still queued when the
/// program exits is lost.
pub(super) fn append(path: &Path, text: String) {
    let writer = WRITER.get_or_init(|| {
        let (tx, rx) = channel();
        if let Err(e) = crate::parallel::spawn_service("hitch log", move || write_lines(rx)) {
            // The receiver is gone with the closure: lines are written below.
            eprintln!(
                "[engine] hitch log thread could not start ({e}); writing on the main thread"
            );
        }
        tx
    });
    if let Err(std::sync::mpsc::SendError((path, text))) = writer.send((path.to_path_buf(), text)) {
        write_line(&mut None, &path, &text);
    }
}

fn write_lines(rx: Receiver<Line>) {
    let mut open = None;
    for (path, text) in rx {
        write_line(&mut open, &path, &text);
    }
}

/// Write one line, keeping the file open between lines.
fn write_line(open: &mut Option<(PathBuf, std::fs::File)>, path: &Path, text: &str) {
    if open.as_ref().is_none_or(|(p, _)| p != path) {
        match std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            Ok(file) => *open = Some((path.to_path_buf(), file)),
            Err(e) => {
                // A diagnostics file must never stop the game.
                eprintln!(
                    "[engine] hitch log {} could not be opened: {e}",
                    path.display()
                );
                *open = None;
                return;
            }
        }
    }
    let Some((_, file)) = open.as_mut() else {
        return;
    };
    if let Err(e) = file.write_all(text.as_bytes()) {
        eprintln!(
            "[engine] hitch log {} could not be written: {e}",
            path.display()
        );
        *open = None;
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "full"]
    fn hitch_lines_reach_the_file_in_order() {
        let dir = std::env::temp_dir().join(format!("engine-hitch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("hitch.log");
        let _ = std::fs::remove_file(&path);
        for i in 0..3 {
            super::append(&path, format!("line {i}\n"));
        }
        let want = "line 0\nline 1\nline 2\n";
        let start = crate::platform::time::Instant::now();
        while std::fs::read_to_string(&path).unwrap_or_default() != want {
            assert!(
                start.elapsed().as_secs() < 5,
                "hitch log lines did not arrive"
            );
            crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(2));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
