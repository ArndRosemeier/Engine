//! What a jump sounds like, all of it made here: the drive that winds up and
//! the hull that groans under it, the blow, the place between, the blow on
//! the other side, and a head that rings.
use engine::prelude::*;
use engine::rng::{smoothstep, SplitMix64};
use std::f32::consts::TAU;

const RATE: u32 = 48_000;

/// `seconds` of mono sound from a function of the time.
fn made(seconds: f32, mut wave: impl FnMut(f32) -> f32) -> EngineResult<Sound> {
    let count = (seconds * RATE as f32) as usize;
    let samples = (0..count).map(|i| wave(i as f32 / RATE as f32).clamp(-1.0, 1.0));
    Sound::from_mono(samples.collect(), RATE)
}

/// A tone whose pitch may change: it keeps its own phase.
#[derive(Default)]
struct Tone(f32);

impl Tone {
    fn at(&mut self, hz: f32) -> f32 {
        self.0 = (self.0 + hz / RATE as f32).fract();
        (self.0 * TAU).sin()
    }
}

/// Noise through a filter that rings at one pitch.
struct Ring {
    rng: SplitMix64,
    low: f32,
    band: f32,
}

impl Ring {
    fn new(seed: u64) -> Self {
        Self {
            rng: SplitMix64::new(seed),
            low: 0.0,
            band: 0.0,
        }
    }
    /// `damp`: 0.02 rings like a bell, 1 only colours.
    fn at(&mut self, push: f32, hz: f32, damp: f32) -> f32 {
        let f = 2.0 * (std::f32::consts::PI * hz / RATE as f32).sin();
        let high = self.rng.range(-1.0, 1.0) * push - self.low - damp * self.band;
        self.band += f * high;
        self.low += f * self.band;
        self.band
    }
}

/// Metal under load: groans at odd moments, each sliding a little in pitch.
fn groans(seed: u64, from: f32, to: f32, many: u32) -> impl FnMut(f32) -> f32 {
    let mut rng = SplitMix64::new(seed);
    let mut all: Vec<(f32, f32, f32, f32, Tone, Ring)> = (0..many)
        .map(|i| {
            let at = from + (to - from) * ((i as f32 + rng.unit()) / many as f32);
            let (long, hz) = (rng.range(0.25, 1.1), rng.range(70.0, 260.0));
            (
                at,
                long,
                hz,
                rng.range(0.3, 1.0),
                Tone::default(),
                Ring::new(u64::from(i) + seed),
            )
        })
        .collect();
    move |t| {
        let mut sum = 0.0;
        for (at, long, hz, loud, tone, ring) in &mut all {
            let s = (t - *at) / *long;
            if !(0.0..1.0).contains(&s) {
                continue;
            }
            let swell = (s * std::f32::consts::PI).sin().powi(2);
            // Stick and slip: a rough, slow shudder under the tone.
            let slip = 0.55 + 0.45 * tone.at(*hz * 0.11).signum();
            let pitch = *hz * (1.0 + 0.25 * s);
            sum += ring.at(0.35 * slip, pitch, 0.05) * swell * *loud;
            sum += ring.at(0.10 * slip, pitch * 2.7, 0.05) * swell * *loud * 0.3;
        }
        sum
    }
}

pub struct Sounds {
    /// The drive winds up for so many seconds, and is cut off.
    pub before: Sound,
    pub gone: Sound,
    /// Goes round without a seam.
    pub between: Sound,
    pub there: Sound,
    /// In one's own head: a ringing that fades, and the heart.
    pub ringing: Sound,
    pub heart: Sound,
    /// The ship when all is well, and the one alarm that goes off.
    pub hum: Sound,
    pub alarm: Sound,
}

impl Sounds {
    pub fn make(before: f32, round: f32) -> EngineResult<Self> {
        let mut tones: [Tone; 4] = Default::default();
        let mut metal = groans(5, 1.6, before, 9);
        let mut hiss = Ring::new(3);
        let winds = made(before, |t| {
            let k = t / before;
            let hz = 34.0 + 62.0 * k * k;
            let beat = 0.7 + 0.3 * (TAU * (1.5 * t + 1.6 * t * t)).sin();
            let low =
                tones[0].at(hz) + 0.6 * tones[1].at(hz * 1.503) + 0.35 * tones[2].at(hz * 2.01);
            let glass = tones[3].at(900.0 + 2600.0 * k.powi(3)) * k.powi(5) * 0.16;
            let air = hiss.at(0.25, 300.0 + 3000.0 * k * k, 0.7) * k * k * 0.5;
            let up = smoothstep(0.0, 1.2, t) * (0.25 + 0.75 * k * k);
            let end = smoothstep(before, before - 0.004, t);
            ((low * 0.30 * beat * up + glass + air + metal(t) * (0.6 + 2.4 * k)) * 1.1).tanh() * end
        })?;
        Ok(Self {
            before: winds,
            gone: blow(11, 0.0, 4.0)?,
            between: between()?,
            there: {
                let mut boom = blow_wave(23, 0.28);
                let mut metal = groans(17, 0.5, 4.0, 8);
                made(5.0, |t| (boom(t) + 2.4 * metal(t) * (1.0 - t / 5.0)).tanh())?
            },
            ringing: {
                let (mut p, mut q, mut r) = (Tone::default(), Tone::default(), Tone::default());
                made(round, |t| {
                    let fade = smoothstep(0.0, 0.3, t) * (1.0 - t / round).powf(1.8);
                    (p.at(5210.0) + 0.7 * q.at(5223.0) + 0.3 * r.at(7630.0)) * 0.045 * fade
                })?
            },
            heart: heart(round)?,
            hum: {
                // Whole turns in eight seconds, so it goes round unheard.
                let (mut p, mut q, mut r) = (Tone::default(), Tone::default(), Tone::default());
                let mut air = Ring::new(9);
                let mut old = Ring::new(9);
                made(8.0, |t| {
                    let mix = smoothstep(7.0, 8.0, t);
                    let wind =
                        air.at(0.2, 420.0, 0.9) * (1.0 - mix) + old.at(0.2, 420.0, 0.9) * mix;
                    0.045 * p.at(50.0) + 0.05 * q.at(100.25) + 0.022 * r.at(301.0) + wind * 0.11
                })?
            },
            alarm: {
                let (mut p, mut q) = (Tone::default(), Tone::default());
                made(6.0, |t| {
                    let on = (t * 1.25).fract();
                    let gate = smoothstep(0.0, 0.02, on) * (1.0 - smoothstep(0.20, 0.30, on));
                    (p.at(742.0) + 0.5 * q.at(1113.0)) * 0.13 * gate
                })?
            },
        })
    }
}

/// A blow that space itself deals the hull: breath drawn in for `draw`
/// seconds, a crack, and a long weight under it.
fn blow_wave(seed: u64, draw: f32) -> impl FnMut(f32) -> f32 {
    let (mut low, mut sub) = (Tone::default(), Tone::default());
    let (mut crack, mut tail) = (Ring::new(seed), Ring::new(seed + 1));
    move |t| {
        let s = t - draw;
        if s < 0.0 {
            let k = (t / draw).powi(3);
            return tail.at(0.7 * k, 500.0 + 2500.0 * k, 0.5) * 0.5;
        }
        let hit = crack.at(1.0, 2200.0, 0.8) * (-s * 38.0).exp() * 1.3;
        let weight = low.at(30.0 + 55.0 * (-s * 7.0).exp()) * (-s * 1.5).exp() * 0.95;
        let under = sub.at(21.0) * (-s * 0.9).exp() * 0.4;
        let rush = tail.at(0.5, 90.0 + 900.0 * (-s * 3.0).exp(), 0.6) * (-s * 1.9).exp() * 0.6;
        hit + weight + under + rush
    }
}

fn blow(seed: u64, draw: f32, seconds: f32) -> EngineResult<Sound> {
    let mut wave = blow_wave(seed, draw);
    made(seconds, |t| wave(t).tanh() * (1.0 - t / seconds))
}

/// Nearly nothing: glass tones that come and go, each in its own time.
fn between() -> EngineResult<Sound> {
    const LONG: f32 = 16.0;
    // Whole numbers of turns in the piece, so that it goes round.
    let tones: Vec<(f32, f32, f32)> = [
        (41.0, 1.0, 0.085),
        (82.0, 2.0, 0.075),
        (220.0, 3.0, 0.070),
        (329.0, 2.0, 0.058),
        (493.0, 5.0, 0.040),
        (739.0, 4.0, 0.030),
        (1244.0, 7.0, 0.018),
        (1864.0, 6.0, 0.011),
    ]
    .map(|(hz, turns, loud): (f32, f32, f32)| ((hz * LONG).round() / LONG, turns, loud))
    .to_vec();
    made(LONG, |t| {
        let around = t / LONG;
        tones
            .iter()
            .enumerate()
            .map(|(i, &(hz, turns, loud))| {
                let come = 0.5 - 0.5 * (TAU * (around * turns + i as f32 * 0.37)).cos();
                let waver = 0.6 * (TAU * around * (3.0 + i as f32)).sin();
                // In f32 the phase of a high tone after 16 s is still good to
                // a thousandth of a turn.
                ((hz * t).fract() * TAU + waver).sin() * loud * come * come
            })
            .sum::<f32>()
            * 1.6
    })
}

/// One's own heart: fast and hard at first.
fn heart(seconds: f32) -> EngineResult<Sound> {
    let mut beats = Vec::new();
    let mut at = 0.35;
    while at < seconds {
        beats.push(at);
        at += 0.48 + 0.40 * smoothstep(0.0, seconds, at);
    }
    made(seconds, |t| {
        let fade = (1.0 - t / seconds).powf(1.2);
        let thud = |s: f32, hz: f32| {
            if s < 0.0 {
                return 0.0;
            }
            (TAU * hz * s).sin() * (-s * 17.0).exp() * smoothstep(0.0, 0.006, s)
        };
        let near = beats.iter().filter(|b| (-0.01..0.8).contains(&(t - **b)));
        near.map(|b| thud(t - b, 52.0) + 0.65 * thud(t - b - 0.17, 66.0))
            .sum::<f32>()
            * 0.55
            * fade
    })
}
