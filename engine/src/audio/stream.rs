//! [`SoundStream`]: a sound file played while it is read, for music and
//! other long pieces that should not sit decoded in memory.

use super::mixer::LiveSound;
use crate::error::{EngineError, EngineResult};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::Duration;

/// Frames the reader decodes at a time (about 0.1 s).
const CHUNK_FRAMES: usize = 4096;
/// Chunks decoded ahead of the speakers (about 1.5 s).
const AHEAD: usize = 16;

/// A sound file (`.wav`, `.ogg`, `.mp3`, `.flac`) played while it is read:
/// a thread of its own decodes a second or two ahead, so a piece of any
/// length costs a few hundred kilobytes, where [`crate::Sound::load`]
/// holds every sample (a three minute piece is 60 MB). Made for music.
///
/// It is a [`LiveSound`]: start it with `world.play_live`, place, fade and
/// stop it like any sound. It ends by itself at the end of the file
/// (`world.audio().is_playing(id)` turns false).
///
/// ```no_run
/// # use engine::prelude::*;
/// # fn f(world: &mut World) -> EngineResult<()> {
/// let piece = SoundStream::open("music/downs.ogg")?;
/// let clock = piece.clock();                        // where it is, for later
/// let playing = world.play_live(piece, PlaySound::ambient().bus(Bus::Music).volume(0.3).fade_in(4.0));
/// // A fight: fade it out, and go on from the same bar afterwards.
/// world.stop_sound(playing, 1.5);
/// let again = SoundStream::open_at("music/downs.ogg", clock.seconds())?;
/// world.play_live(again, PlaySound::ambient().bus(Bus::Music).volume(0.3).fade_in(3.0));
/// # Ok(()) }
/// ```
///
/// `open` reads only the head of the file on the calling thread; the
/// decoding happens on the stream's own background thread. If that thread
/// falls behind (a stalled disk), the stream plays silence until it has
/// caught up.
pub struct SoundStream {
    chunks: Receiver<Vec<f32>>,
    /// The chunk being played (interleaved stereo) and the next sample of it.
    chunk: Vec<f32>,
    at: usize,
    rate: u32,
    seconds: Option<f32>,
    clock: StreamClock,
}

/// Where a [`SoundStream`] is, readable from the game while the stream
/// plays on the audio thread. Cheap to clone.
#[derive(Clone, Debug)]
pub struct StreamClock {
    /// Frames of the file handed to the mixer, counted from the file's start.
    frames: Arc<AtomicU64>,
    over: Arc<AtomicBool>,
    rate: u32,
}

impl StreamClock {
    /// Seconds into the file that have been played (a start with
    /// [`SoundStream::open_at`] counts from there).
    pub fn seconds(&self) -> f32 {
        (self.frames.load(Ordering::Relaxed) as f64 / self.rate as f64) as f32
    }

    /// Whether the stream has played the file to its end.
    pub fn over(&self) -> bool {
        self.over.load(Ordering::Relaxed)
    }
}

impl SoundStream {
    /// Open a sound file for playing from its start.
    pub fn open(path: impl AsRef<Path>) -> EngineResult<Self> {
        Self::open_at(path, 0.0)
    }

    /// Open a sound file for playing from `seconds` in (a start beyond the
    /// end plays nothing and ends at once).
    pub fn open_at(path: impl AsRef<Path>, seconds: f32) -> EngineResult<Self> {
        use rodio::Source;
        let path = path.as_ref();
        let _watch = crate::cpu_trace::load_watch("sound stream", path);
        if !seconds.is_finite() || seconds < 0.0 {
            return Err(EngineError::InvalidValue(format!(
                "a stream starts at 0 seconds or later, got {seconds}"
            )));
        }
        let bad =
            |e: String| EngineError::Audio(format!("{} could not be played: {e}", path.display()));
        let file = std::fs::File::open(path).map_err(|e| bad(e.to_string()))?;
        let mut decoder = rodio::Decoder::try_from(file).map_err(|e| bad(e.to_string()))?;
        let (channels, rate) = (decoder.channels() as usize, decoder.sample_rate());
        if channels == 0 || rate == 0 {
            return Err(bad("it has no channels".into()));
        }
        let length = decoder.total_duration().map(|d| d.as_secs_f32());
        let mut start_frame = 0u64;
        if seconds > 0.0 {
            if length.is_some_and(|l| seconds >= l) {
                // Nothing left: an empty stream that is over at once.
                let (_, chunks) = sync_channel(1);
                let clock = StreamClock {
                    frames: Arc::new(AtomicU64::new(0)),
                    over: Arc::new(AtomicBool::new(false)),
                    rate,
                };
                return Ok(Self {
                    chunks,
                    chunk: vec![],
                    at: 0,
                    rate,
                    seconds: length,
                    clock,
                });
            }
            decoder
                .try_seek(Duration::from_secs_f32(seconds))
                .map_err(|e| bad(format!("no start at {seconds} s: {e}")))?;
            start_frame = (seconds as f64 * rate as f64) as u64;
        }
        let (send, chunks) = sync_channel::<Vec<f32>>(AHEAD);
        std::thread::Builder::new()
            .name("sound stream".into())
            .spawn(move || {
                crate::parallel::background_thread();
                loop {
                    let mut chunk = Vec::with_capacity(CHUNK_FRAMES * 2);
                    while chunk.len() < CHUNK_FRAMES * 2 {
                        // One frame: the first two channels, mono on both sides.
                        let Some(left) = decoder.next() else { break };
                        let right = if channels == 1 {
                            left
                        } else {
                            decoder.next().unwrap_or(0.0)
                        };
                        for _ in 2..channels {
                            decoder.next();
                        }
                        chunk.extend([left, right]);
                    }
                    let last = chunk.len() < CHUNK_FRAMES * 2;
                    // Waits here while the stream is far enough ahead; fails
                    // when the stream was stopped and dropped.
                    if (!chunk.is_empty() && send.send(chunk).is_err()) || last {
                        return;
                    }
                }
            })
            .map_err(|e| bad(e.to_string()))?;
        Ok(Self {
            chunks,
            chunk: vec![],
            at: 0,
            rate,
            seconds: length,
            clock: StreamClock {
                frames: Arc::new(AtomicU64::new(start_frame)),
                over: Arc::new(AtomicBool::new(false)),
                rate,
            },
        })
    }

    /// The file's length in seconds, where the format tells it.
    pub fn duration(&self) -> Option<f32> {
        self.seconds
    }

    /// A handle that tells where the stream is while it plays.
    pub fn clock(&self) -> StreamClock {
        self.clock.clone()
    }
}

impl LiveSound for SoundStream {
    fn rate(&self) -> u32 {
        self.rate
    }

    fn fill(&mut self, out: &mut [f32]) -> bool {
        let (mut done, mut over) = (0, false);
        while done < out.len() {
            if self.at >= self.chunk.len() {
                match self.chunks.try_recv() {
                    Ok(chunk) => {
                        self.chunk = chunk;
                        self.at = 0;
                    }
                    // The reader is behind: silence now, the music goes on after.
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        over = true;
                        break;
                    }
                }
            }
            let n = (out.len() - done).min(self.chunk.len() - self.at);
            out[done..done + n].copy_from_slice(&self.chunk[self.at..self.at + n]);
            self.at += n;
            done += n;
        }
        self.clock
            .frames
            .fetch_add(done as u64 / 2, Ordering::Relaxed);
        if over {
            self.clock.over.store(true, Ordering::Relaxed);
        }
        !over
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 16-bit WAV file of `frames` frames where frame `i` holds `i` (left)
    /// and `-i` (right) as sample values.
    fn counting_wav(name: &str, frames: usize, rate: u32) -> std::path::PathBuf {
        let mut b = vec![];
        let data = frames * 4;
        b.extend(b"RIFF");
        b.extend(((36 + data) as u32).to_le_bytes());
        b.extend(b"WAVEfmt ");
        b.extend(16u32.to_le_bytes());
        b.extend(1u16.to_le_bytes()); // PCM
        b.extend(2u16.to_le_bytes()); // stereo
        b.extend(rate.to_le_bytes());
        b.extend((rate * 4).to_le_bytes());
        b.extend(4u16.to_le_bytes());
        b.extend(16u16.to_le_bytes());
        b.extend(b"data");
        b.extend((data as u32).to_le_bytes());
        for i in 0..frames {
            let v = (i % 30_000) as i16;
            b.extend(v.to_le_bytes());
            b.extend((-v).to_le_bytes());
        }
        let path = std::env::temp_dir().join(format!("{name}-{}.wav", std::process::id()));
        std::fs::write(&path, b).unwrap();
        path
    }

    /// Pull the whole stream the way the mixer does, waiting for the reader.
    fn drain(stream: &mut SoundStream) -> Vec<f32> {
        let clock = stream.clock();
        let mut all = vec![];
        let mut block = [0.0f32; 512];
        loop {
            let before = clock.frames.load(Ordering::Relaxed);
            block.fill(0.0);
            let more = stream.fill(&mut block);
            let got = (clock.frames.load(Ordering::Relaxed) - before) as usize;
            all.extend(&block[..got * 2]);
            if !more {
                return all;
            }
            if got == 0 {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    #[test]
    #[ignore = "full"]
    fn a_stream_plays_every_frame_of_its_file_in_order() {
        let frames = 3 * CHUNK_FRAMES + 123;
        let path = counting_wav("stream-whole", frames, 8000);
        let mut stream = SoundStream::open(&path).unwrap();
        assert_eq!(stream.rate(), 8000);
        let length = stream.duration().unwrap();
        assert!((length - frames as f32 / 8000.0).abs() < 0.01);
        let clock = stream.clock();
        let all = drain(&mut stream);
        std::fs::remove_file(&path).ok();
        assert_eq!(all.len(), frames * 2);
        for (i, f) in all.chunks(2).enumerate() {
            let v = i as f32 / 32768.0;
            assert!((f[0] - v).abs() < 1e-4 && (f[1] + v).abs() < 1e-4);
        }
        assert!(clock.over());
        assert!((clock.seconds() - length).abs() < 0.01);
    }

    #[test]
    #[ignore = "full"]
    fn a_stream_opened_part_way_goes_on_from_there() {
        let frames = 4 * CHUNK_FRAMES;
        let path = counting_wav("stream-part", frames, 8000);
        let mut stream = SoundStream::open_at(&path, 1.0).unwrap();
        let clock = stream.clock();
        assert!((clock.seconds() - 1.0).abs() < 1e-3);
        let all = drain(&mut stream);
        assert_eq!(all.len(), (frames - 8000) * 2);
        assert!((all[0] - 8000.0 / 32768.0).abs() < 1e-4);
        // Past the end: nothing to play, over at the first asking.
        let mut empty = SoundStream::open_at(&path, 100.0).unwrap();
        assert!(!empty.fill(&mut [0.0; 64]));
        std::fs::remove_file(&path).ok();
        assert!(SoundStream::open("no/such/file.ogg").is_err());
        assert!(SoundStream::open_at("no/such/file.ogg", -1.0).is_err());
    }
}
