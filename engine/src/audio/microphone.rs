//! A microphone the game listens to: voice chat, a voice meter, a game that
//! hears. See [`Microphone`].
// (A web page opens no device yet, so nothing there speaks to the reader.)
#![cfg_attr(target_arch = "wasm32", allow(dead_code))]

use crate::error::{EngineError, EngineResult};
use crate::platform::time::{Duration, Instant};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TryRecvError};

/// What the device's own thread tells the reader.
enum News {
    /// The device runs, under this name.
    Live(String),
    /// Mono samples at [`Microphone::RATE`].
    Heard(Vec<f32>),
    /// The system complained. It may go on all the same.
    Trouble(String),
    /// It could not be opened, or it is gone.
    Over(String),
}

/// How far a [`Microphone`] is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MicState {
    /// The system is still opening it (it may be asking the player).
    Opening,
    /// It runs. The device's name.
    Live(String),
}

/// An open microphone. The system's light for it goes out when this is dropped,
/// so keep one only as long as somebody is meant to be heard.
///
/// Opening a device can take a second, so [`open`](Self::open) returns at
/// once and the device lives on a thread of its own. What it hears comes as
/// mono samples at [`RATE`](Self::RATE), whatever the device itself does.
/// Read it from a thread of yours ([`wait`](Self::wait)) or once a frame
/// ([`read`](Self::read)).
///
/// ```no_run
/// # use engine::prelude::*;
/// # fn f() -> EngineResult<()> {
/// let mut mic = Microphone::open(None)?; // or Some("Headset"), one of Microphone::names()
/// let mut heard = Vec::new();
/// mic.wait(&mut heard, std::time::Duration::from_millis(40))?;
/// let loudest = heard.iter().fold(0.0f32, |a, s| a.max(s.abs()));
/// # let _ = loudest; Ok(()) }
/// ```
pub struct Microphone {
    news: Receiver<News>,
    state: MicState,
    /// The last thing the system complained about.
    trouble: Option<String>,
    /// When it last gave samples; before that, when it was opened.
    heard_at: Instant,
    /// Dropped with this: the device's thread then closes the device.
    _stop: std::sync::mpsc::Sender<()>,
}

/// An open device that gives nothing for this long is gone, whatever the
/// system says (one that is muted gives silence).
const SILENT_FOR: Duration = Duration::from_secs(3);
/// Pieces kept for a reader that does not come: about two seconds. What does
/// not fit is lost, so a late reader never hears the distant past.
const PIECES: usize = 200;

impl Microphone {
    /// Samples a second of what it gives.
    pub const RATE: u32 = 48_000;

    /// Opens the system's own choice of microphone, or the one of this name
    /// ([`names`](Self::names)). Returns at once: a microphone that is not
    /// there is an error of the first `read` that finds out.
    pub fn open(name: Option<&str>) -> EngineResult<Self> {
        let (tell, news) = std::sync::mpsc::sync_channel(PIECES);
        let (stop, stopped) = std::sync::mpsc::channel();
        device::start(name.map(String::from), tell, stopped)?;
        Ok(Self {
            news,
            state: MicState::Opening,
            trouble: None,
            heard_at: Instant::now(),
            _stop: stop,
        })
    }

    /// The names of the microphones there are now. It asks the system, which
    /// can take a moment: call it on a background thread.
    pub fn names() -> EngineResult<Vec<String>> {
        device::names()
    }

    /// How far it is, as of the last `read` or `wait`.
    pub fn state(&self) -> &MicState {
        &self.state
    }

    /// Adds what was heard since the last call to `out`, without waiting.
    /// An error means that it is over: no such device, no permission, or it was
    /// unplugged. Open another one then.
    pub fn read(&mut self, out: &mut Vec<f32>) -> EngineResult<()> {
        loop {
            match self.news.try_recv() {
                Ok(news) => self.take(news, out)?,
                Err(TryRecvError::Empty) => return self.still_there(),
                Err(TryRecvError::Disconnected) => return Err(self.lost()),
            }
        }
    }

    /// Like [`read`](Self::read), but waits up to `most` for something to
    /// hear. For a thread of its own.
    pub fn wait(&mut self, out: &mut Vec<f32>, most: Duration) -> EngineResult<()> {
        match self.news.recv_timeout(most) {
            Ok(news) => self.take(news, out)?,
            Err(RecvTimeoutError::Timeout) => return self.still_there(),
            Err(RecvTimeoutError::Disconnected) => return Err(self.lost()),
        }
        self.read(out)
    }

    fn take(&mut self, news: News, out: &mut Vec<f32>) -> EngineResult<()> {
        match news {
            News::Live(name) => {
                self.heard_at = Instant::now();
                self.state = MicState::Live(name);
            }
            News::Heard(samples) => {
                self.heard_at = Instant::now();
                out.extend(samples);
            }
            News::Trouble(what) => self.trouble = Some(what),
            News::Over(why) => return Err(EngineError::Audio(why)),
        }
        Ok(())
    }

    fn still_there(&self) -> EngineResult<()> {
        let live = matches!(self.state, MicState::Live(_));
        if live && self.heard_at.elapsed() > SILENT_FOR {
            return Err(self.lost());
        }
        Ok(())
    }

    fn lost(&self) -> EngineError {
        let why = self.trouble.as_deref().unwrap_or("it gives no sound");
        EngineError::Audio(format!("the microphone stopped: {why}"))
    }
}

/// Any device's samples as mono at [`Microphone::RATE`]: the channels' mean,
/// brought to the rate through a windowed sinc, so nothing above what either
/// rate can carry comes out as a false tone.
struct ToMono {
    channels: usize,
    /// Device samples per sample given out.
    step: f64,
    /// The filter at [`PHASES`] places between two device samples.
    taps: Vec<Vec<f32>>,
    /// Device samples (mono) still needed.
    kept: Vec<f32>,
    /// Where the next output lies in `kept`.
    at: f64,
}

/// Places between two samples that the filter is worked out for.
const PHASES: usize = 128;

impl ToMono {
    fn new(channels: u16, rate: u32) -> Self {
        let step = f64::from(rate.max(1)) / f64::from(Microphone::RATE);
        // The pass band ends a little below the lower of both limits.
        let cut = 0.94 * (1.0 / step).min(1.0);
        let half = (12.0 / cut).ceil() as usize;
        let taps = (0..PHASES)
            .map(|p| {
                let off = p as f64 / PHASES as f64;
                let raw: Vec<f64> = (0..2 * half)
                    .map(|i| {
                        let x = i as f64 - (half as f64 - 1.0) - off;
                        let turn = std::f64::consts::PI * x * cut;
                        let sinc = if turn == 0.0 { 1.0 } else { turn.sin() / turn };
                        let edge = (std::f64::consts::FRAC_PI_2 * x / half as f64).cos();
                        sinc * edge * edge
                    })
                    .collect();
                let sum: f64 = raw.iter().sum();
                raw.iter().map(|v| (v / sum) as f32).collect()
            })
            .collect();
        Self {
            channels: usize::from(channels.max(1)),
            step,
            taps,
            kept: vec![0.0; 2 * half],
            at: 0.0,
        }
    }

    /// The device's next samples (its channels side by side) in, mono out.
    fn feed(&mut self, samples: impl Iterator<Item = f32>) -> Vec<f32> {
        let (mut sum, mut n) = (0.0, 0);
        for s in samples {
            // (A driver's NaN must not live on in the filter.)
            sum += if s.is_finite() { s } else { 0.0 };
            n += 1;
            if n == self.channels {
                self.kept.push(sum / n as f32);
                (sum, n) = (0.0, 0);
            }
        }
        let width = self.taps[0].len();
        let mut out = Vec::with_capacity((self.kept.len() as f64 / self.step) as usize + 1);
        loop {
            // The nearest worked-out place, which may be the next sample.
            let place = (self.at * PHASES as f64).round() as usize;
            let (first, phase) = (place / PHASES, place % PHASES);
            let Some(near) = self.kept.get(first..first + width) else {
                break;
            };
            out.push(near.iter().zip(&self.taps[phase]).map(|(a, b)| a * b).sum());
            self.at += self.step;
        }
        let done = (self.at as usize).min(self.kept.len());
        self.kept.drain(..done);
        self.at -= done as f64;
        out
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod device {
    use super::*;
    use rodio::cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use rodio::cpal::{self, FromSample, Sample, SampleFormat, SizedSample, StreamError};

    pub(super) fn names() -> EngineResult<Vec<String>> {
        let all = cpal::default_host().input_devices().map_err(|e| {
            EngineError::Audio(format!("the system does not list its microphones: {e}"))
        })?;
        // (A device without a name could not be asked for by one either.)
        Ok(all.filter_map(|d| d.name().ok()).collect())
    }

    /// Opens the device on a thread of its own, which keeps it (some systems
    /// tie it to the thread that opened it) until `stopped` hears the end.
    pub(super) fn start(
        name: Option<String>,
        tell: SyncSender<News>,
        stopped: Receiver<()>,
    ) -> EngineResult<()> {
        // seam-ok: owns the microphone for as long as it is open
        crate::platform::thread::Builder::new()
            .name("engine-microphone".into())
            .spawn(move || match open(name.as_deref(), &tell) {
                Ok(stream) => {
                    // (Ends when the `Microphone` is dropped.)
                    let _ = stopped.recv();
                    drop(stream);
                }
                Err(why) => {
                    let _ = tell.send(News::Over(why));
                }
            })?;
        Ok(())
    }

    fn open(name: Option<&str>, tell: &SyncSender<News>) -> Result<cpal::Stream, String> {
        let host = cpal::default_host();
        let device = match name {
            None => host
                .default_input_device()
                .ok_or("there is no microphone on this computer")?,
            Some(name) => host
                .input_devices()
                .map_err(|e| format!("the system does not list its microphones: {e}"))?
                .find(|d| d.name().is_ok_and(|n| n == name))
                .ok_or_else(|| format!("the microphone \"{name}\" is not there"))?,
        };
        let called = device.name().map_err(|e| e.to_string())?;
        let cannot = |e: &dyn std::fmt::Display| format!("\"{called}\" does not open: {e}");
        let config = device.default_input_config().map_err(|e| cannot(&e))?;
        let stream = match config.sample_format() {
            SampleFormat::F32 => listen::<f32>(&device, &config, tell),
            SampleFormat::I16 => listen::<i16>(&device, &config, tell),
            SampleFormat::I24 => listen::<cpal::I24>(&device, &config, tell),
            SampleFormat::I32 => listen::<i32>(&device, &config, tell),
            SampleFormat::U8 => listen::<u8>(&device, &config, tell),
            SampleFormat::U16 => listen::<u16>(&device, &config, tell),
            SampleFormat::F64 => listen::<f64>(&device, &config, tell),
            other => return Err(cannot(&format!("its samples are {other}"))),
        }
        .map_err(|e| cannot(&e))?;
        // Told before it runs, so the news come in their order.
        let _ = tell.send(News::Live(called.clone()));
        stream.play().map_err(|e| cannot(&e))?;
        Ok(stream)
    }

    fn listen<T>(
        device: &cpal::Device,
        config: &cpal::SupportedStreamConfig,
        tell: &SyncSender<News>,
    ) -> Result<cpal::Stream, cpal::BuildStreamError>
    where
        T: SizedSample,
        f32: FromSample<T>,
    {
        let mut mono = ToMono::new(config.channels(), config.sample_rate().0);
        let (heard, trouble) = (tell.clone(), tell.clone());
        device.build_input_stream(
            &config.config(),
            move |samples: &[T], _: &cpal::InputCallbackInfo| {
                let out = mono.feed(samples.iter().map(|&s| f32::from_sample(s)));
                // (Full: nobody reads it, and what is heard now is lost.)
                let _ = heard.try_send(News::Heard(out));
            },
            move |e| {
                let news = match e {
                    StreamError::DeviceNotAvailable => News::Over("it was unplugged".into()),
                    StreamError::BackendSpecific { err } => News::Trouble(err.description),
                };
                let _ = trouble.try_send(news);
            },
            None,
        )
    }
}

#[cfg(target_arch = "wasm32")]
mod device {
    use super::*;

    fn none() -> EngineError {
        EngineError::Audio("a program on a web page has no microphone yet".into())
    }
    pub(super) fn names() -> EngineResult<Vec<String>> {
        Err(none())
    }
    pub(super) fn start(
        _: Option<String>,
        _: SyncSender<News>,
        _: Receiver<()>,
    ) -> EngineResult<()> {
        Err(none())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tone as a device of this rate and these channels gives it, in
    /// uneven pieces, brought to 48 kHz mono.
    fn through(rate: u32, channels: u16, hz: f32) -> Vec<f32> {
        let mut mono = ToMono::new(channels, rate);
        let tone: Vec<f32> = (0..rate / 5)
            .flat_map(|i| {
                let s = (std::f32::consts::TAU * hz * i as f32 / rate as f32).sin() * 0.5;
                std::iter::repeat_n(s, usize::from(channels))
            })
            .collect();
        tone.chunks(channels as usize * 331)
            .flat_map(|piece| mono.feed(piece.iter().copied()))
            .collect()
    }

    fn loudness(samples: &[f32]) -> f32 {
        let mid = &samples[samples.len() / 4..samples.len() * 3 / 4];
        (mid.iter().map(|s| s * s).sum::<f32>() / mid.len() as f32).sqrt()
    }

    #[test]
    fn every_microphone_comes_out_as_mono_at_one_rate() {
        for (rate, channels) in [(48_000, 1), (44_100, 2), (16_000, 1), (96_000, 4)] {
            let out = through(rate, channels, 440.0);
            assert!(
                (9_300..=9_650).contains(&out.len()),
                "{rate}: {}",
                out.len()
            );
            assert!(
                (loudness(&out) - 0.3535).abs() < 0.01,
                "{rate}: {}",
                loudness(&out)
            );
            // Smooth: a seam between two pieces would be a step.
            let most = out
                .windows(2)
                .map(|w| (w[1] - w[0]).abs())
                .fold(0.0, f32::max);
            assert!(most < 0.04, "{rate}: a step of {most}");
        }
        // Too high for 48 kHz: gone, not folded down to a tone one hears.
        assert!(loudness(&through(96_000, 1, 40_000.0)) < 0.005);
    }

    #[test]
    fn a_microphone_that_ends_says_why() {
        let (tell, news) = std::sync::mpsc::sync_channel(8);
        let (stop, _stopped) = std::sync::mpsc::channel();
        let mut mic = Microphone {
            news,
            state: MicState::Opening,
            trouble: None,
            heard_at: Instant::now(),
            _stop: stop,
        };
        let mut heard = Vec::new();
        assert!(mic.read(&mut heard).is_ok() && *mic.state() == MicState::Opening);
        tell.send(News::Live("Headset".into())).unwrap();
        tell.send(News::Heard(vec![0.5; 3])).unwrap();
        mic.wait(&mut heard, Duration::from_millis(1)).unwrap();
        assert_eq!(
            (heard.len(), mic.state()),
            (3, &MicState::Live("Headset".into()))
        );
        tell.send(News::Trouble("the driver sneezed".into()))
            .unwrap();
        assert!(mic.read(&mut heard).is_ok(), "trouble alone is no end");
        drop(tell);
        let why = mic.read(&mut heard).unwrap_err().to_string();
        assert!(why.contains("the driver sneezed"), "{why}");
    }
}
