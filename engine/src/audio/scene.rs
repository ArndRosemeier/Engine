//! The game side of audio: which sounds play where, the listener, the
//! acoustics of the space around it, and music. Once per frame it turns all
//! of that into gains, filters and pitch for the real-time [`Mixer`].

use super::mixer::{Bus, LiveSound, Mixer, VoiceTarget};
use super::reverb::Reverb;
use super::sound::Sound;
use crate::fast_map::HashMap;
use crate::world::EntityId;
use glam::Vec3;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Speed of sound, m/s (for the Doppler shift).
const SPEED_OF_SOUND: f32 = 343.0;
/// Most voices mixed at once; the quietest one-shot gives way beyond it.
const MAX_VOICES: usize = 96;

/// A playing sound, from [`crate::World::play_sound`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SoundId(pub(crate) u64);

/// How to play a sound: where, how loud, looped or not.
///
/// ```no_run
/// # use engine::prelude::*;
/// # fn f(world: &mut World, boom: &Sound, door: EntityId) {
/// world.play_sound(boom, PlaySound::at([10.0, 0.0, 5.0]).volume(2.0));
/// world.play_sound(&Sound::fire_loop(1), PlaySound::following(door).looped());
/// world.play_sound(&Sound::tone(880.0, 0.1), PlaySound::ui());
/// # }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct PlaySound {
    pub(crate) at: Option<Vec3>,
    pub(crate) follow: Option<EntityId>,
    /// From the entity it follows, in that entity's own metres.
    pub(crate) offset: Vec3,
    pub(crate) volume: f32,
    pub(crate) pitch: f32,
    pub(crate) looped: bool,
    pub(crate) bus: Bus,
    /// Distance (m) at which the sound is at full volume.
    pub(crate) near: f32,
    /// Distance (m) beyond which it cannot be heard.
    pub(crate) range: f32,
    pub(crate) reverb: f32,
    pub(crate) doppler: f32,
    pub(crate) fade_in: f32,
    pub(crate) pan: f32,
}

impl PlaySound {
    fn base(at: Option<Vec3>, bus: Bus) -> Self {
        Self {
            at,
            follow: None,
            offset: Vec3::ZERO,
            volume: 1.0,
            pitch: 1.0,
            looped: false,
            bus,
            near: 2.0,
            range: 120.0,
            reverb: 1.0,
            doppler: 1.0,
            fade_in: 0.0,
            pan: 0.0,
        }
    }

    /// A sound at a point in the world: it gets quieter with distance,
    /// comes from its direction, echoes in rooms and caves, and is muffled
    /// behind walls.
    pub fn at(position: impl Into<Vec3>) -> Self {
        Self::base(Some(position.into()), Bus::Effects)
    }

    /// A sound that moves with an entity (a car engine, a torch).
    pub fn following(entity: EntityId) -> Self {
        let mut p = Self::base(Some(Vec3::ZERO), Bus::Effects);
        p.follow = Some(entity);
        p
    }

    /// Where on the entity it follows, in the entity's own metres: a machine
    /// in a ship, a wheel of a cart. It turns with the entity.
    pub fn offset(mut self, offset: impl Into<Vec3>) -> Self {
        self.offset = offset.into();
        self
    }

    /// Not placed in the world: plays straight to the speakers (menus,
    /// beeps). Never reverberated or muffled.
    pub fn ui() -> Self {
        let mut p = Self::base(None, Bus::Ui);
        p.reverb = 0.0;
        p
    }

    /// Not placed, but part of the world's sound (a wind bed, a distant
    /// city): muffled under water and slightly reverberated.
    pub fn ambient() -> Self {
        let mut p = Self::base(None, Bus::Ambience);
        p.reverb = 0.3;
        p
    }

    /// Loudness, 1 = as recorded.
    pub fn volume(mut self, volume: f32) -> Self {
        self.volume = volume;
        self
    }

    /// Playback speed: 2 = an octave higher and twice as fast.
    pub fn pitch(mut self, pitch: f32) -> Self {
        self.pitch = pitch;
        self
    }

    /// Repeat until stopped.
    pub fn looped(mut self) -> Self {
        self.looped = true;
        self
    }

    /// Full volume within `near` metres, silent beyond `range` metres
    /// (defaults 2 and 120). Loud things (explosions) want a long range.
    pub fn range(mut self, near: f32, range: f32) -> Self {
        self.near = near;
        self.range = range;
        self
    }

    /// How much of this sound goes into the room or cave reverb, 0..2
    /// (default 1).
    pub fn reverb(mut self, amount: f32) -> Self {
        self.reverb = amount;
        self
    }

    /// Strength of the Doppler pitch shift for moving sounds (default 1,
    /// 0 turns it off).
    pub fn doppler(mut self, amount: f32) -> Self {
        self.doppler = amount;
        self
    }

    /// Fade in over `seconds` instead of starting at full volume.
    pub fn fade_in(mut self, seconds: f32) -> Self {
        self.fade_in = seconds;
        self
    }

    /// Put it on another mixer group (see [`Bus`]).
    pub fn bus(mut self, bus: Bus) -> Self {
        self.bus = bus;
        self
    }

    /// Left (-1) to right (1), for sounds not placed in the world.
    pub fn pan(mut self, pan: f32) -> Self {
        self.pan = pan;
        self
    }

    fn sanitized(mut self) -> Self {
        let f = |v: f32, lo: f32, hi: f32, d: f32| if v.is_finite() { v.clamp(lo, hi) } else { d };
        self.volume = f(self.volume, 0.0, 16.0, 1.0);
        self.pitch = f(self.pitch, 0.05, 8.0, 1.0);
        self.near = f(self.near, 0.01, 10_000.0, 2.0);
        self.range = f(self.range, self.near + 0.01, 100_000.0, 120.0);
        self.reverb = f(self.reverb, 0.0, 2.0, 1.0);
        self.doppler = f(self.doppler, 0.0, 4.0, 1.0);
        self.fade_in = f(self.fade_in, 0.0, 60.0, 0.0);
        self.pan = f(self.pan, -1.0, 1.0, 0.0);
        if self.at.is_some_and(|p| !p.is_finite()) {
            self.at = Some(Vec3::ZERO);
        }
        if !self.offset.is_finite() {
            self.offset = Vec3::ZERO;
        }
        self
    }
}

/// What the space around the listener does to sound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Acoustics {
    pub reverb: Reverb,
    /// Low-pass on everything in the world (20000 = clear; about 500
    /// sounds like being under water).
    pub muffle_hz: f32,
}

impl Acoustics {
    pub const OUTDOORS: Self = Self {
        reverb: Reverb::OUTDOORS,
        muffle_hz: 20_000.0,
    };
    pub const UNDERWATER: Self = Self {
        reverb: Reverb::UNDERWATER,
        muffle_hz: 450.0,
    };

    pub fn with_reverb(reverb: Reverb) -> Self {
        Self {
            reverb,
            muffle_hz: 20_000.0,
        }
    }

    fn lerp(self, other: Self, t: f32) -> Self {
        // Muffling glides on a log scale so it sounds even.
        let (a, b) = (
            self.muffle_hz.max(20.0).ln(),
            other.muffle_hz.max(20.0).ln(),
        );
        Self {
            reverb: self.reverb.lerp(other.reverb, t),
            muffle_hz: (a + (b - a) * t.clamp(0.0, 1.0)).exp(),
        }
    }
}

impl Default for Acoustics {
    fn default() -> Self {
        Self::OUTDOORS
    }
}

/// One stem of a [`MusicTrack`], audible over a range of intensity.
#[derive(Clone, Debug, PartialEq)]
pub struct MusicLayer {
    pub sound: Sound,
    /// Silent at or below this intensity...
    pub from: f32,
    /// ...and at full volume from this intensity up.
    pub to: f32,
    pub volume: f32,
}

/// Music made of layers that loop in step and fade in and out with the
/// game's intensity ([`crate::World::set_music_intensity`]): calm
/// exploring plays the pad alone, a fight brings in drums.
///
/// Give every layer the same length so they stay in time.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct MusicTrack {
    pub layers: Vec<MusicLayer>,
}

impl MusicTrack {
    pub fn new() -> Self {
        Self::default()
    }

    /// A layer that always plays.
    pub fn layer(mut self, sound: Sound) -> Self {
        self.layers.push(MusicLayer {
            sound,
            from: -1.0,
            to: 0.0,
            volume: 1.0,
        });
        self
    }

    /// A layer that fades in as intensity rises from `from` to `to` (0..1).
    pub fn layer_between(mut self, sound: Sound, from: f32, to: f32) -> Self {
        self.layers.push(MusicLayer {
            sound,
            from,
            to,
            volume: 1.0,
        });
        self
    }

    /// Music made in code (8 bars at `bpm`, key and chords picked by
    /// `seed`): a pad that always plays, bass from intensity 0.2, an
    /// arpeggio from 0.45, drums from 0.7.
    pub fn procedural(seed: u64, bpm: f32) -> Self {
        let s = super::synth::music::stems(seed, bpm);
        let rate = super::synth::music::STEM_RATE;
        let stem = |v: Vec<f32>| Sound::from_mono(v, rate).expect("finite stems");
        Self::new()
            .layer(stem(s.pad))
            .layer_between(stem(s.bass), 0.15, 0.35)
            .layer_between(stem(s.arp), 0.4, 0.6)
            .layer_between(stem(s.drums), 0.65, 0.85)
    }

    fn gains(&self, intensity: f32) -> Vec<f32> {
        self.layers
            .iter()
            .map(|l| {
                let t = if l.to > l.from {
                    ((intensity - l.from) / (l.to - l.from)).clamp(0.0, 1.0)
                } else if intensity >= l.to {
                    1.0
                } else {
                    0.0
                };
                crate::ease::s_curve(t) * l.volume.max(0.0)
            })
            .collect()
    }
}

struct VoiceState {
    play: PlaySound,
    /// Current position (placed sounds).
    pos: Vec3,
    /// Seen from the ears: a sound in a ship stands still for who is aboard,
    /// however fast the ship flies.
    last_from_ears: Option<Vec3>,
    velocity: Vec3,
    /// How many walls are between it and the ears; `None` before the first
    /// look, which is taken over at once.
    walls: Option<f32>,
    walls_target: f32,
    /// It is in rooms that hold their own air, and so are the ears.
    in_our_air: bool,
    /// The share of it the air carries, on its way to what it should be.
    air: Option<f32>,
    /// When a one-shot will have finished (game clock), for bookkeeping
    /// when no device pulls the mixer.
    ends_at: Option<f64>,
    /// Last loudness sent, to pick a voice to steal.
    loudness: f32,
}

/// What a voice that waits for the next mixer update will play.
enum Start {
    Clip(Sound),
    /// In a mutex only so the world can be shared between threads (a
    /// live sound may hold a channel end, which cannot); never contended.
    Live(Mutex<Box<dyn LiveSound>>),
}

/// Where the ears are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ListenerPose {
    pub pos: Vec3,
    pub forward: Vec3,
    pub up: Vec3,
}

/// All of a world's sound. Reach it with [`crate::World::audio`] and
/// [`crate::World::audio_mut`]; the common calls are also on `World`.
pub struct AudioScene {
    mixer: Arc<Mutex<Mixer>>,
    connected: Arc<AtomicBool>,
    voices: HashMap<u64, VoiceState>,
    /// Starts and stops waiting for the next mixer update.
    pending_start: Vec<(u64, Start)>,
    pending_stop: Vec<(u64, f32)>,
    next_id: u64,
    listener: ListenerPose,
    /// How thick the air outside is ([`AudioScene::set_air`]).
    air: f32,
    acoustics: Acoustics,
    acoustics_target: Acoustics,
    acoustics_override: Option<Acoustics>,
    music: Option<(u64, MusicTrack)>,
    intensity: f32,
    master: f32,
    buses: [f32; Bus::COUNT],
    muted: bool,
    clock: f64,
    pub(crate) auto_sounds: bool,
    /// The highest pitch the listener hears (`World::set_dazed`).
    pub(crate) hears_hz: f32,
}

impl std::fmt::Debug for AudioScene {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioScene")
            .field("voices", &self.voices.len())
            .field("music", &self.music.is_some())
            .field("acoustics", &self.acoustics)
            .field("output", &self.has_output())
            .finish()
    }
}

impl Default for AudioScene {
    fn default() -> Self {
        Self::new()
    }
}

fn mixer_lock(m: &Mutex<Mixer>) -> std::sync::MutexGuard<'_, Mixer> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl AudioScene {
    pub fn new() -> Self {
        Self {
            mixer: Arc::new(Mutex::new(Mixer::new(48_000))),
            connected: Arc::new(AtomicBool::new(false)),
            voices: HashMap::default(),
            pending_start: Vec::new(),
            pending_stop: Vec::new(),
            next_id: 1,
            listener: ListenerPose {
                pos: Vec3::ZERO,
                forward: Vec3::NEG_Z,
                up: Vec3::Y,
            },
            air: 1.0,
            acoustics: Acoustics::OUTDOORS,
            acoustics_target: Acoustics::OUTDOORS,
            acoustics_override: None,
            music: None,
            intensity: 0.0,
            master: 1.0,
            buses: [1.0; Bus::COUNT],
            muted: false,
            clock: 0.0,
            auto_sounds: true,
            hears_hz: 20_000.0,
        }
    }

    /// Start a sound. See [`PlaySound`] for where and how.
    pub fn play(&mut self, sound: &Sound, play: PlaySound) -> SoundId {
        let play = play.sanitized();
        let id = self.next_id;
        self.next_id += 1;
        if self.voices.len() >= MAX_VOICES {
            self.steal_voice();
        }
        let ends_at = (!play.looped).then(|| {
            self.clock + (sound.duration() / play.pitch) as f64 + play.fade_in as f64 + 0.1
        });
        let pos = play.at.unwrap_or(Vec3::ZERO);
        self.voices.insert(
            id,
            VoiceState {
                pos,
                last_from_ears: None,
                velocity: Vec3::ZERO,
                walls: None,
                walls_target: 0.0,
                in_our_air: true,
                air: None,
                ends_at,
                loudness: play.volume,
                play,
            },
        );
        self.pending_start.push((id, Start::Clip(sound.clone())));
        SoundId(id)
    }

    /// Start a sound that is made while it plays (see [`LiveSound`]):
    /// music composed on the fly, a synthesizer, a stream. `play` places
    /// it like any sound (a placed one is mixed down to mono and comes
    /// from its point; `PlaySound::ambient().bus(Bus::Music)` is plain
    /// stereo music). It plays until [`AudioScene::stop`] or until the
    /// source says it is over; `looped` means nothing here.
    ///
    /// Without an output device nothing asks the source for samples (it
    /// stays silent and unasked until stopped), except through
    /// [`AudioScene::render_offline`].
    pub fn play_live(&mut self, source: impl LiveSound, play: PlaySound) -> SoundId {
        let mut play = play.sanitized();
        // Never ends by the clock and is never stolen for a one-shot.
        play.looped = true;
        let id = self.next_id;
        self.next_id += 1;
        let pos = play.at.unwrap_or(Vec3::ZERO);
        self.voices.insert(
            id,
            VoiceState {
                pos,
                last_from_ears: None,
                velocity: Vec3::ZERO,
                walls: None,
                walls_target: 0.0,
                in_our_air: true,
                air: None,
                ends_at: None,
                loudness: play.volume,
                play,
            },
        );
        self.pending_start
            .push((id, Start::Live(Mutex::new(Box::new(source)))));
        SoundId(id)
    }

    fn steal_voice(&mut self) {
        let quietest = self
            .voices
            .iter()
            .filter(|(_, v)| !v.play.looped)
            .min_by(|a, b| a.1.loudness.total_cmp(&b.1.loudness))
            .map(|(id, _)| *id);
        if let Some(id) = quietest {
            self.stop(SoundId(id), 0.03);
        }
    }

    /// Stop a sound, fading out over `fade` seconds (0 = at once).
    pub fn stop(&mut self, id: SoundId, fade: f32) {
        if self.voices.remove(&id.0).is_some() {
            self.pending_start.retain(|(v, _)| *v != id.0);
            self.pending_stop.push((id.0, fade.max(0.0)));
        }
    }

    /// Stop every placed and ambient sound (not the music).
    pub fn stop_all(&mut self, fade: f32) {
        let ids: Vec<u64> = self.voices.keys().copied().collect();
        for id in ids {
            self.stop(SoundId(id), fade);
        }
    }

    /// After [`crate::World::reset`]: every sound and the music stop (a short
    /// fade, no click) and the place's acoustics go; the device, master and
    /// bus volumes and mute stay.
    pub(crate) fn reset_scene(&mut self) {
        self.stop_all(0.05);
        self.stop_music(0.05);
        self.intensity = 0.0;
        self.acoustics_override = None;
        self.acoustics_target = Acoustics::OUTDOORS;
        self.air = 1.0;
    }

    /// How well the air outside carries sound: 1 as on the ground, 0 in
    /// empty space, where nothing is heard. What sounds in the rooms one is
    /// in (a house, a ship: everything with one set of rooms) is heard as
    /// ever, and so are sounds that are not placed.
    pub fn set_air(&mut self, share: f32) {
        self.air = if share.is_finite() {
            share.clamp(0.0, 1.0)
        } else {
            1.0
        };
    }

    pub fn air(&self) -> f32 {
        self.air
    }

    /// Whether the sound is still playing (one-shots end by themselves).
    pub fn is_playing(&self, id: SoundId) -> bool {
        self.voices.contains_key(&id.0)
    }

    /// Move a placed sound.
    pub fn set_position(&mut self, id: SoundId, position: impl Into<Vec3>) {
        let p = position.into();
        if let Some(v) = self.voices.get_mut(&id.0) {
            if p.is_finite() {
                v.pos = p;
                v.play.at = Some(p);
            }
        }
    }

    pub fn set_volume(&mut self, id: SoundId, volume: f32) {
        if let Some(v) = self.voices.get_mut(&id.0) {
            v.play.volume = if volume.is_finite() {
                volume.clamp(0.0, 16.0)
            } else {
                0.0
            };
        }
    }

    pub fn set_pitch(&mut self, id: SoundId, pitch: f32) {
        if let Some(v) = self.voices.get_mut(&id.0) {
            if pitch.is_finite() {
                v.play.pitch = pitch.clamp(0.05, 8.0);
            }
        }
    }

    /// Sounds playing now.
    pub fn voice_count(&self) -> usize {
        self.voices.len()
    }

    /// Overall volume (default 1).
    pub fn set_master_volume(&mut self, volume: f32) {
        self.master = if volume.is_finite() {
            volume.clamp(0.0, 4.0)
        } else {
            1.0
        };
    }

    pub fn master_volume(&self) -> f32 {
        self.master
    }

    /// Volume of one mixer group (default 1 each).
    pub fn set_bus_volume(&mut self, bus: Bus, volume: f32) {
        self.buses[bus.index()] = if volume.is_finite() {
            volume.clamp(0.0, 4.0)
        } else {
            1.0
        };
    }

    pub fn bus_volume(&self, bus: Bus) -> f32 {
        self.buses[bus.index()]
    }

    /// Silence everything without losing what plays.
    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
    }

    pub fn muted(&self) -> bool {
        self.muted
    }

    /// Play `track`, cross-fading from the current music over `fade`
    /// seconds.
    pub fn play_music(&mut self, track: MusicTrack, fade: f32) {
        let fade = fade.max(0.0);
        let id = self.next_id;
        self.next_id += 1;
        let gains = track.gains(self.intensity);
        let layers = track
            .layers
            .iter()
            .zip(&gains)
            .map(|(l, g)| (l.sound.0.clone(), *g))
            .collect();
        let mut m = mixer_lock(&self.mixer);
        if let Some((old, _)) = self.music.take() {
            m.stop_track(old, fade.max(0.05));
        }
        m.start_track(id, layers, fade);
        drop(m);
        self.music = Some((id, track));
    }

    pub fn stop_music(&mut self, fade: f32) {
        if let Some((id, _)) = self.music.take() {
            mixer_lock(&self.mixer).stop_track(id, fade.max(0.05));
        }
    }

    /// 0 (calm) to 1 (fierce): which music layers play.
    pub fn set_music_intensity(&mut self, intensity: f32) {
        if intensity.is_finite() {
            self.intensity = intensity.clamp(0.0, 1.0);
        }
    }

    pub fn music_intensity(&self) -> f32 {
        self.intensity
    }

    pub fn music_playing(&self) -> bool {
        self.music.is_some()
    }

    /// The acoustics heard right now (gliding toward the space the
    /// listener is in).
    pub fn acoustics(&self) -> Acoustics {
        self.acoustics
    }

    /// Force these acoustics instead of working them out from rooms, caves
    /// and water (`None` goes back to automatic).
    pub fn set_acoustics_override(&mut self, acoustics: Option<Acoustics>) {
        self.acoustics_override = acoustics;
    }

    /// Whether sounds reach a speaker (an output device opened).
    pub fn has_output(&self) -> bool {
        self.connected.load(Ordering::Relaxed)
    }

    /// Mix the next `frames` stereo frames yourself, at the mixer's rate
    /// (48 kHz without a device): for recording, tests and tools. Not for
    /// use while an output device is playing the same scene.
    pub fn render_offline(&mut self, frames: usize) -> Vec<f32> {
        let mut out = vec![0.0; frames * 2];
        mixer_lock(&self.mixer).render(&mut out);
        out
    }

    pub(crate) fn mixer_handle(&self) -> (Arc<Mutex<Mixer>>, Arc<AtomicBool>) {
        (self.mixer.clone(), self.connected.clone())
    }

    /// Ids and positions of placed voices, with the entity they follow.
    pub(crate) fn placed_voices(&self) -> Vec<PlacedVoice> {
        self.voices
            .iter()
            .filter(|(_, v)| v.play.at.is_some() && v.play.bus != Bus::Ui)
            .map(|(id, v)| PlacedVoice {
                id: *id,
                pos: v.pos,
                follow: v.play.follow,
                offset: v.play.offset,
                new: v.walls.is_none(),
            })
            .collect()
    }

    pub(crate) fn set_voice_pos(&mut self, id: u64, pos: Vec3) {
        if let Some(v) = self.voices.get_mut(&id) {
            if pos.is_finite() {
                v.pos = pos;
            }
        }
    }

    /// How many walls are in between, 0 (a clear line) and up, and whether
    /// the sound is in the rooms the ears are in.
    pub(crate) fn set_voice_walls(&mut self, id: u64, walls: f32, in_our_air: bool) {
        if let Some(v) = self.voices.get_mut(&id) {
            v.walls_target = walls.clamp(0.0, 4.0);
            v.in_our_air = in_our_air;
        }
    }

    /// Advance by `dt` with the ears at `listener` in a space that sounds
    /// like `acoustics`, and hand the mixer its new targets.
    pub(crate) fn update(&mut self, dt: f32, listener: ListenerPose, acoustics: Acoustics) {
        let dt = if dt.is_finite() {
            dt.clamp(0.0, 0.25)
        } else {
            0.0
        };
        self.clock += dt as f64;
        let mut l = listener;
        l.forward = l.forward.try_normalize().unwrap_or(Vec3::NEG_Z);
        l.up = l.up.try_normalize().unwrap_or(Vec3::Y);
        let right = l.forward.cross(l.up).try_normalize().unwrap_or(Vec3::X);
        self.listener = l;

        self.acoustics_target = self.acoustics_override.unwrap_or(acoustics);
        // About half a second to settle into a new space.
        let k = 1.0 - (-dt * 5.0).exp();
        self.acoustics = self.acoustics.lerp(self.acoustics_target, k);

        let occ_k = 1.0 - (-dt * 8.0).exp();
        let mut targets = Vec::with_capacity(self.voices.len());
        for (id, v) in self.voices.iter_mut() {
            let from_ears = v.pos - l.pos;
            if dt > 0.0 {
                if let Some(last) = v.last_from_ears {
                    let vel = (from_ears - last) / dt;
                    // Teleports are not motion.
                    let vel = if vel.length() > 300.0 {
                        Vec3::ZERO
                    } else {
                        vel
                    };
                    v.velocity = v.velocity.lerp(vel, 0.3);
                }
            }
            v.last_from_ears = Some(from_ears);
            let glide = |from: Option<f32>, to: f32| from.map_or(to, |v| v + (to - v) * occ_k);
            let walls = glide(v.walls, v.walls_target);
            let air = glide(v.air, if v.in_our_air { 1.0 } else { self.air });
            (v.walls, v.air) = (Some(walls), Some(air));
            let t = voice_target(&v.play, v.pos, v.velocity, walls, air, &l, right);
            v.loudness = t.gain_l.max(t.gain_r);
            targets.push((*id, t));
        }

        // Without a device nothing pulls the mixer: retire one-shots by
        // the clock instead.
        let connected = self.connected.load(Ordering::Relaxed);
        if !connected {
            let clock = self.clock;
            let done: Vec<u64> = self
                .voices
                .iter()
                .filter(|(_, v)| v.ends_at.is_some_and(|e| clock > e))
                .map(|(id, _)| *id)
                .collect();
            for id in done {
                self.voices.remove(&id);
                self.pending_stop.push((id, 0.0));
            }
        }

        let master = if self.muted { 0.0 } else { self.master };
        let music_gains = self
            .music
            .as_ref()
            .map(|(id, t)| (*id, t.gains(self.intensity)));
        let mut m = mixer_lock(&self.mixer);
        for (id, start) in self.pending_start.drain(..) {
            if let Some(v) = self.voices.get(&id) {
                let target = targets
                    .iter()
                    .find(|(t, _)| *t == id)
                    .map(|(_, t)| *t)
                    .unwrap_or(VoiceTarget::SILENT);
                let spatial = v.play.at.is_some();
                match start {
                    Start::Clip(sound) => m.start(
                        id,
                        sound.0.clone(),
                        v.play.looped,
                        spatial,
                        v.play.bus,
                        target,
                        v.play.fade_in,
                    ),
                    Start::Live(source) => {
                        let source = source.into_inner().unwrap_or_else(|e| e.into_inner());
                        m.start_live(id, source, spatial, v.play.bus, target, v.play.fade_in)
                    }
                }
            }
        }
        for (id, fade) in self.pending_stop.drain(..) {
            m.stop(id, fade);
        }
        for (id, t) in &targets {
            m.set_target(*id, *t);
        }
        if let Some((id, gains)) = music_gains {
            m.set_layer_gains(id, &gains);
        }
        m.master = master;
        m.buses = self.buses;
        m.set_reverb(self.acoustics.reverb);
        m.set_muffle(self.acoustics.muffle_hz.min(self.hears_hz));
        let ended = m.take_ended();
        drop(m);
        for id in ended {
            self.voices.remove(&id);
        }
    }
}

/// A sound that is somewhere in the world.
pub(crate) struct PlacedVoice {
    pub id: u64,
    pub pos: Vec3,
    pub follow: Option<EntityId>,
    pub offset: Vec3,
    /// Nobody has looked yet what is in between.
    pub new: bool,
}

/// Gains, filter and pitch for one voice heard from `l`; `velocity` is its
/// own against the ears.
fn voice_target(
    p: &PlaySound,
    pos: Vec3,
    velocity: Vec3,
    walls: f32,
    air: f32,
    l: &ListenerPose,
    right: Vec3,
) -> VoiceTarget {
    let Some(_) = p.at else {
        // Not placed: equal-power pan only.
        let a = (p.pan + 1.0) * std::f32::consts::FRAC_PI_4;
        let s = std::f32::consts::SQRT_2;
        return VoiceTarget {
            gain_l: p.volume * a.cos() * s,
            gain_r: p.volume * a.sin() * s,
            send: p.reverb * 0.3,
            lowpass_hz: 20_000.0,
            speed: p.pitch,
        };
    };
    let d = pos - l.pos;
    let dist = d.length();
    let dir = if dist > 1e-3 { d / dist } else { l.forward };
    // Inverse-distance roll-off past `near`, faded to silence at `range`.
    let mut gain = p.near / (p.near + (dist - p.near).max(0.0));
    gain *= crate::ease::ease((p.range - dist) / (p.range * 0.25));
    // Direction: equal-power pan, a little blended to the middle so close
    // sounds are not stuck in one ear.
    let closeness = (dist / p.near.max(0.5)).min(1.0);
    let x = dir.dot(right) * 0.85 * closeness;
    let a = (x + 1.0) * std::f32::consts::FRAC_PI_4;
    let s = std::f32::consts::SQRT_2;
    // Air absorbs highs over distance; the head shadows sounds from behind.
    let mut lowpass = 20_000.0 / (1.0 + dist / 150.0);
    let front = dir.dot(l.forward);
    if front < 0.0 {
        lowpass *= 1.0 - 0.4 * (-front) * closeness;
    }
    // Walls in between: duller and quieter.
    let (one, more) = (walls.min(1.0), (walls - 1.0).max(0.0));
    lowpass = lowpass * (1.0 - one) + 650.0 * one;
    gain *= 1.0 - 0.6 * one;
    // Each further wall takes as much again.
    lowpass /= 1.0 + more;
    gain *= 0.4f32.powf(more) * air;
    // Doppler.
    let mut speed = p.pitch;
    if p.doppler > 0.0 {
        let away = velocity.dot(dir); // the two moving apart
        let shift = (SPEED_OF_SOUND / (SPEED_OF_SOUND + away).max(1.0)).clamp(0.5, 2.0);
        speed *= 1.0 + (shift - 1.0) * p.doppler;
    }
    // Far sounds are relatively more reverberant.
    let send = p.reverb * (0.4 + 0.6 * (dist / 30.0).min(1.0)) * gain * p.volume;
    VoiceTarget {
        gain_l: p.volume * gain * a.cos() * s,
        gain_r: p.volume * gain * a.sin() * s,
        send,
        lowpass_hz: lowpass.max(200.0),
        speed,
    }
}

/// The audio device, kept on its own thread (some platforms do not let
/// the stream move between threads). Dropping it stops playback.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct AudioOutput {
    stop: Option<std::sync::mpsc::Sender<()>>,
    thread: Option<crate::platform::thread::JoinHandle<()>>,
}

/// The page's speakers.
#[cfg(target_arch = "wasm32")]
pub(crate) struct AudioOutput {
    _speaker: crate::platform::speaker::Speaker,
    connected: Arc<AtomicBool>,
}

#[cfg(target_arch = "wasm32")]
impl AudioOutput {
    /// Plays `scene` on the page. `None` with `ENGINE_AUDIO=0` and on a page
    /// without threads.
    pub(crate) fn start(scene: &AudioScene) -> Option<Self> {
        if !crate::env::flag("ENGINE_AUDIO", true) {
            return None;
        }
        let (mixer, connected) = scene.mixer_handle();
        mixer_lock(&mixer).set_rate(crate::platform::speaker::RATE);
        let speaker =
            crate::platform::speaker::Speaker::play(move |out| mixer_lock(&mixer).render(out))
                .ok()?;
        connected.store(true, Ordering::Relaxed);
        Some(Self {
            _speaker: speaker,
            connected,
        })
    }
}

#[cfg(target_arch = "wasm32")]
impl Drop for AudioOutput {
    fn drop(&mut self) {
        self.connected.store(false, Ordering::Relaxed);
    }
}

/// Pulls blocks from the shared mixer for the device.
#[cfg(not(target_arch = "wasm32"))]
struct MixSource {
    mixer: Arc<Mutex<Mixer>>,
    buf: Vec<f32>,
    at: usize,
    rate: u32,
}

#[cfg(not(target_arch = "wasm32"))]
impl Iterator for MixSource {
    type Item = f32;
    #[inline]
    fn next(&mut self) -> Option<f32> {
        if self.at >= self.buf.len() {
            // 256 frames (about 5 ms): small enough for quick reactions,
            // big enough that the lock is rare.
            self.buf.resize(512, 0.0);
            mixer_lock(&self.mixer).render(&mut self.buf);
            self.at = 0;
        }
        let s = self.buf[self.at];
        self.at += 1;
        Some(s)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl rodio::Source for MixSource {
    fn current_span_len(&self) -> Option<usize> {
        None
    }
    fn channels(&self) -> rodio::ChannelCount {
        2
    }
    fn sample_rate(&self) -> rodio::SampleRate {
        self.rate
    }
    fn total_duration(&self) -> Option<crate::platform::time::Duration> {
        None
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl AudioOutput {
    /// Open the default output device for `scene`. Returns `None` (and the
    /// game stays silent) when there is no device or `ENGINE_AUDIO=0`.
    pub(crate) fn start(scene: &AudioScene) -> Option<Self> {
        if !crate::env::flag("ENGINE_AUDIO", true) {
            return None;
        }
        let (mixer, connected) = scene.mixer_handle();
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        // seam-ok: owns the sound device for the whole run
        let thread = crate::platform::thread::Builder::new()
            .name("engine-audio".into())
            .spawn(move || {
                let mut stream = match rodio::OutputStreamBuilder::open_default_stream() {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("[engine] no audio output ({e}); the game runs silent");
                        return;
                    }
                };
                stream.log_on_drop(false);
                let rate = stream.config().sample_rate();
                mixer_lock(&mixer).set_rate(rate);
                stream.mixer().add(MixSource {
                    mixer,
                    buf: Vec::new(),
                    at: 0,
                    rate,
                });
                connected.store(true, Ordering::Relaxed);
                // Keep the stream alive until the game ends.
                let _ = stop_rx.recv();
                connected.store(false, Ordering::Relaxed);
                drop(stream);
            })
            .ok()?;
        Some(Self {
            stop: Some(stop_tx),
            thread: Some(thread),
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for AudioOutput {
    fn drop(&mut self) {
        drop(self.stop.take());
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose_at(pos: Vec3) -> ListenerPose {
        ListenerPose {
            pos,
            forward: Vec3::NEG_Z,
            up: Vec3::Y,
        }
    }

    fn energy(buf: &[f32], ch: usize) -> f32 {
        buf.iter().skip(ch).step_by(2).map(|v| v * v).sum()
    }

    fn hear(play: PlaySound, listener: Vec3) -> (f32, f32) {
        let mut scene = AudioScene::new();
        scene.play(&Sound::tone(300.0, 2.0), play.looped());
        scene.update(0.016, pose_at(listener), Acoustics::OUTDOORS);
        let out = scene.render_offline(4096);
        (energy(&out, 0), energy(&out, 1))
    }

    #[test]
    fn a_sound_on_the_right_is_louder_in_the_right_ear() {
        let (l, r) = hear(PlaySound::at([5.0, 0.0, 0.0]), Vec3::ZERO);
        assert!(r > l * 4.0, "left {l} right {r}");
    }

    #[test]
    fn distance_makes_sounds_quieter_and_range_silences_them() {
        let (near, _) = hear(PlaySound::at([0.0, 0.0, -3.0]), Vec3::ZERO);
        let (far, _) = hear(PlaySound::at([0.0, 0.0, -60.0]), Vec3::ZERO);
        let (gone, _) = hear(PlaySound::at([0.0, 0.0, -500.0]), Vec3::ZERO);
        assert!(near > far * 10.0);
        assert!(gone < 1e-6);
    }

    #[test]
    fn music_intensity_brings_in_layers() {
        let track = MusicTrack::new()
            .layer(Sound::tone(220.0, 1.0))
            .layer_between(Sound::tone(330.0, 1.0), 0.5, 0.7);
        let g = track.gains(0.0);
        assert_eq!(g[0], 1.0);
        assert_eq!(g[1], 0.0);
        assert_eq!(track.gains(1.0)[1], 1.0);
    }

    /// Noise made as it plays, without end.
    struct LiveNoise(u32);

    impl LiveSound for LiveNoise {
        fn rate(&self) -> u32 {
            44_100
        }
        fn fill(&mut self, out: &mut [f32]) -> bool {
            for v in out.iter_mut() {
                self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *v = (self.0 >> 8) as f32 / (1 << 23) as f32 - 1.0;
            }
            true
        }
    }

    #[test]
    fn a_live_sound_is_placed_like_any_sound_and_plays_until_stopped() {
        let mut scene = AudioScene::new();
        let id = scene.play_live(LiveNoise(1), PlaySound::at([5.0, 0.0, 0.0]));
        // It does not end by the clock, device or not.
        for _ in 0..200 {
            scene.update(0.016, pose_at(Vec3::ZERO), Acoustics::OUTDOORS);
        }
        assert!(scene.is_playing(id));
        let out = scene.render_offline(4096);
        let (l, r) = (energy(&out, 0), energy(&out, 1));
        assert!(r > l * 4.0 && r > 1.0, "left {l} right {r}");
        scene.stop(id, 0.0);
        scene.update(0.016, pose_at(Vec3::ZERO), Acoustics::OUTDOORS);
        assert!(!scene.is_playing(id));
        assert!(energy(&scene.render_offline(4096)[2 * 2048..], 1) < 1e-3);
    }

    #[test]
    fn one_shots_retire_without_a_device() {
        let mut scene = AudioScene::new();
        let id = scene.play(&Sound::tone(440.0, 0.1), PlaySound::ui());
        assert!(scene.is_playing(id));
        for _ in 0..30 {
            scene.update(0.016, pose_at(Vec3::ZERO), Acoustics::OUTDOORS);
        }
        assert!(!scene.is_playing(id));
        assert_eq!(scene.voice_count(), 0);
    }

    #[test]
    #[ignore = "full"]
    fn too_many_voices_steal_the_quietest() {
        let mut scene = AudioScene::new();
        for _ in 0..(MAX_VOICES + 10) {
            scene.play(&Sound::tone(440.0, 5.0), PlaySound::at([0.0, 0.0, -10.0]));
        }
        assert!(scene.voice_count() <= MAX_VOICES);
    }

    #[test]
    fn empty_space_carries_only_what_is_in_our_own_rooms() {
        for (ours, heard) in [(false, false), (true, true)] {
            let mut scene = AudioScene::new();
            scene.set_air(0.0);
            let id = scene.play(
                &Sound::tone(300.0, 2.0),
                PlaySound::at([0.0, 0.0, -5.0]).looped(),
            );
            scene.set_voice_walls(id.0, 0.0, ours);
            scene.update(0.016, pose_at(Vec3::ZERO), Acoustics::OUTDOORS);
            let loud = energy(&scene.render_offline(4096), 0);
            assert_eq!(loud > 1e-3, heard, "{loud}");
        }
    }

    #[test]
    fn a_sound_that_flies_along_with_the_ears_keeps_its_pitch() {
        let speed = |with: f32| {
            let mut scene = AudioScene::new();
            let id = scene.play(&Sound::tone(300.0, 9.0), PlaySound::at([0.0; 3]).looped());
            for i in 0..60 {
                let z = i as f32 * -2.0; // 125 m/s
                scene.set_voice_pos(id.0, Vec3::new(0.0, 0.0, z * with - 5.0));
                scene.update(0.016, pose_at(Vec3::new(0.0, 0.0, z)), Acoustics::OUTDOORS);
            }
            let (v, l) = (&scene.voices[&id.0], scene.listener);
            voice_target(&v.play, v.pos, v.velocity, 0.0, 1.0, &l, Vec3::X).speed
        };
        assert_eq!(speed(1.0), 1.0);
        assert!(
            (speed(0.0) - 1.0).abs() > 0.2,
            "one that stays behind does not"
        );
    }

    #[test]
    fn walls_muffle_a_sound() {
        let mut clear = AudioScene::new();
        let mut walled = AudioScene::new();
        for (scene, occ) in [(&mut clear, 0.0), (&mut walled, 1.0)] {
            let id = scene.play(
                &Sound::tone(3000.0, 2.0),
                PlaySound::at([0.0, 0.0, -5.0]).looped(),
            );
            scene.set_voice_walls(id.0, occ, false);
            for _ in 0..20 {
                scene.update(0.05, pose_at(Vec3::ZERO), Acoustics::OUTDOORS);
            }
        }
        // The first block glides there; measure the second.
        let _ = (clear.render_offline(1024), walled.render_offline(1024));
        let a = energy(&clear.render_offline(4096), 0);
        let b = energy(&walled.render_offline(4096), 0);
        assert!(b < a * 0.1, "clear {a} walled {b}");
    }
}
