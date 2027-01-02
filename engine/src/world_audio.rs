//! Sound in the world: `World`'s audio calls, the listener riding on the
//! camera, acoustics worked out from rooms, caves and water, sounds muffled
//! behind walls, and automatic sounds for destruction, fire, splashes,
//! impacts and flowing water.

use super::World;
use crate::audio::bank;
use crate::audio::scene::{ListenerPose, PlacedVoice};
use crate::audio::{
    Acoustics, AudioScene, LiveSound, MusicTrack, PlaySound, Reverb, Sound, SoundId,
};
use crate::fast_map::HashMap;
use crate::place::Place;
use crate::rooms::{RoomId, SoundWays};
use glam::Vec3;

/// Bookkeeping for automatic sounds and acoustics.
#[derive(Debug, Default)]
pub(crate) struct AutoAudio {
    room_reverb: HashMap<RoomId, Reverb>,
    /// Acoustics last worked out (recomputed a few times a second).
    acoustics: Option<Acoustics>,
    acoustics_timer: f32,
    /// The rays of the acoustics being worked out: from where, how many
    /// are cast, and how far each went (one ray a frame: in a town on
    /// voxel ground six rays at once took 9 ms).
    probe: Option<(Vec3, usize, [Option<f32>; ACOUSTIC_RAYS])>,
    occlusion_cursor: usize,
    /// Where the ears are when they are not at the camera.
    ears: Option<Place>,
    ways: SoundWays,
    water_timer: f32,
    river: Option<SoundId>,
    surf: Option<SoundId>,
    /// Entities that just made an impact sound (seconds of quiet left).
    impact_quiet: HashMap<crate::world::EntityId, f32>,
}

impl World {
    /// All of the world's sound: volumes, music, acoustics.
    pub fn audio(&self) -> &AudioScene {
        &self.audio
    }

    pub fn audio_mut(&mut self) -> &mut AudioScene {
        &mut self.audio
    }

    /// Play a sound. See [`PlaySound`] for placing it, looping it and
    /// more; [`World::play_sound_at`] is the short form for a one-shot.
    pub fn play_sound(&mut self, sound: &Sound, play: PlaySound) -> SoundId {
        self.audio.play(sound, play)
    }

    /// Play a sound once at a point in the world.
    pub fn play_sound_at(&mut self, sound: &Sound, at: impl Into<Vec3>) -> SoundId {
        self.audio.play(sound, PlaySound::at(at))
    }

    /// Play a sound that is made while it plays: the mixer asks `source`
    /// for its next samples as the device needs them (music composed on
    /// the fly, a synthesizer, a stream). Placed, faded and stopped like
    /// any sound; see [`LiveSound`] and [`crate::AudioScene::play_live`].
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// /// A tone the game can retune while it sounds.
    /// struct Hum {
    ///     phase: f32,
    ///     hz: f32,
    ///     pitch: std::sync::mpsc::Receiver<f32>,
    /// }
    /// impl LiveSound for Hum {
    ///     fn rate(&self) -> u32 {
    ///         48_000
    ///     }
    ///     fn fill(&mut self, out: &mut [f32]) -> bool {
    ///         // On the audio thread: take what the game sent, never wait.
    ///         while let Ok(hz) = self.pitch.try_recv() {
    ///             self.hz = hz;
    ///         }
    ///         for frame in out.chunks_mut(2) {
    ///             self.phase = (self.phase + self.hz / 48_000.0).fract();
    ///             frame.fill((self.phase * std::f32::consts::TAU).sin() * 0.2);
    ///         }
    ///         true // false: the sound is over
    ///     }
    /// }
    /// # fn f(world: &mut World, machine: EntityId) {
    /// let (set_pitch, pitch) = std::sync::mpsc::channel();
    /// let hum = Hum { phase: 0.0, hz: 110.0, pitch };
    /// let id = world.play_live(hum, PlaySound::following(machine));
    /// set_pitch.send(220.0).ok();
    /// world.stop_sound(id, 1.0);
    /// # }
    /// ```
    pub fn play_live(&mut self, source: impl LiveSound, play: PlaySound) -> SoundId {
        self.audio.play_live(source, play)
    }

    /// Stop a sound, fading out over `fade` seconds.
    pub fn stop_sound(&mut self, id: SoundId, fade: f32) {
        self.audio.stop(id, fade);
    }

    /// Play music, cross-fading from what plays now over `fade` seconds.
    pub fn play_music(&mut self, track: MusicTrack, fade: f32) {
        self.audio.play_music(track, fade);
    }

    pub fn stop_music(&mut self, fade: f32) {
        self.audio.stop_music(fade);
    }

    /// 0 (calm) to 1 (fierce): which layers of the music play.
    pub fn set_music_intensity(&mut self, intensity: f32) {
        self.audio.set_music_intensity(intensity);
    }

    /// Sounds the engine makes by itself: explosions, digging, crumbling,
    /// fire, splashes, hard impacts and flowing water (on by default).
    pub fn set_auto_sounds(&mut self, on: bool) {
        self.audio.auto_sounds = on;
        if !on {
            for id in [self.auto_audio.river.take(), self.auto_audio.surf.take()]
                .into_iter()
                .flatten()
            {
                self.audio.stop(id, 1.0);
            }
        }
    }

    pub fn auto_sounds(&self) -> bool {
        self.audio.auto_sounds
    }

    /// Hear from here instead of from the camera (`None`: from the camera
    /// again): a view from outside on a ship one sits in. The ears look
    /// along the place's +Z with +Y up. Set it every frame while they move.
    pub fn set_ears(&mut self, ears: Option<Place>) {
        self.auto_audio.ears = ears;
    }

    /// How a room sounds, instead of the reverb guessed from its size.
    pub fn set_room_reverb(&mut self, room: RoomId, reverb: Option<Reverb>) {
        match reverb {
            Some(r) => {
                self.auto_audio.room_reverb.insert(room, r);
            }
            None => {
                self.auto_audio.room_reverb.remove(&room);
            }
        }
        self.auto_audio.acoustics = None;
    }

    /// Play one of the engine's own sounds, if automatic sounds are on and
    /// the sounds are ready.
    fn auto_play(
        &mut self,
        pick: impl FnOnce(&'static bank::Bank) -> &'static Sound,
        play: PlaySound,
    ) {
        if !self.audio.auto_sounds {
            return;
        }
        if let Some(b) = bank::get() {
            self.audio.play(pick(b), play);
        }
    }

    pub(crate) fn sound_explosion(&mut self, at: Vec3, radius: f32) {
        let r = radius.clamp(0.2, 50.0);
        self.auto_play(
            |b| bank::pick(&b.explosion, at.x + at.z),
            PlaySound::at(at)
                .volume((r / 3.0).sqrt().clamp(0.4, 3.0))
                .pitch((1.15 - 0.12 * r.ln()).clamp(0.6, 1.3))
                .range(r * 3.0, 300.0 + 60.0 * r)
                .reverb(1.3),
        );
    }

    pub(crate) fn sound_dig(&mut self, at: Vec3, radius: f32) {
        self.auto_play(
            |b| bank::pick(&b.dig, at.x - at.z),
            PlaySound::at(at)
                .volume(1.5 * (radius / 1.5).sqrt().clamp(0.3, 2.0))
                .pitch((1.2 - 0.1 * radius).clamp(0.7, 1.3))
                .range(3.0, 80.0 + 10.0 * radius),
        );
    }

    pub(crate) fn sound_crumble(&mut self, at: Vec3, radius: f32) {
        self.auto_play(
            |b| bank::pick(&b.crumble, at.y + at.x),
            PlaySound::at(at)
                .volume((radius / 2.0).sqrt().clamp(0.3, 2.0))
                .pitch((1.25 - 0.08 * radius).clamp(0.7, 1.3))
                .range(3.0 + radius, 100.0 + 15.0 * radius),
        );
    }

    /// A crackling loop at a fire, `size` metres across.
    pub(crate) fn sound_fire(&mut self, at: Vec3, size: f32) -> Option<SoundId> {
        if !self.audio.auto_sounds {
            return None;
        }
        let b = bank::get()?;
        Some(
            self.audio.play(
                &b.fire,
                PlaySound::at(at)
                    .looped()
                    .volume((0.9 * size.sqrt()).clamp(0.3, 3.0))
                    .range(1.0 + size, 30.0 + 10.0 * size)
                    .bus(crate::audio::Bus::Ambience)
                    .fade_in(0.8),
            ),
        )
    }

    pub(crate) fn sound_splashes(&mut self, splashes: &[(Vec3, f32)]) {
        for &(at, speed) in splashes.iter().take(3) {
            if speed < 1.0 {
                continue;
            }
            self.auto_play(
                |b| bank::pick(&b.splash, at.x * 3.0 + at.z),
                PlaySound::at(at)
                    .volume((speed / 5.0).clamp(0.15, 1.5))
                    .pitch((1.3 - speed * 0.04).clamp(0.7, 1.3))
                    .range(2.0, 60.0),
            );
        }
    }

    pub(crate) fn sound_impacts(&mut self, impacts: &[crate::physics::Impact], dt: f32) {
        self.auto_audio.impact_quiet.retain(|_, t| {
            *t -= dt;
            *t > 0.0
        });
        let mut made = 0;
        for i in impacts {
            if made >= 4 {
                break;
            }
            if i.speed < 2.0 || self.auto_audio.impact_quiet.contains_key(&i.a) {
                continue;
            }
            self.auto_audio.impact_quiet.insert(i.a, 0.15);
            made += 1;
            // Hitting the ground is dull, body on body is harder.
            let hard = i.b.is_some();
            let key = i.point.x * 5.0 + i.point.z * 3.0;
            self.auto_play(
                |b| bank::pick(if hard { &b.knock_hard } else { &b.knock_soft }, key),
                PlaySound::at(i.point)
                    .volume((i.speed / 4.0).clamp(0.2, 3.0))
                    .pitch(0.9 + (key.fract().abs()) * 0.25)
                    .range(1.5, 60.0),
            );
        }
    }

    /// Where a sound on an entity is now.
    fn on_entity(&self, id: crate::world::EntityId, offset: Vec3) -> Option<Vec3> {
        self.matrix_of(id).map(|m| m.transform_point3(offset))
    }

    /// Move the ears with the camera, work out the acoustics, muffle
    /// sounds behind walls, keep water ambience going, and hand everything
    /// to the mixer. The engine calls this every frame.
    pub fn tick_audio(&mut self, dt: f32) {
        let cam = self.camera();
        let listener = match self.auto_audio.ears {
            Some(ears) => {
                let m = ears.to_matrix();
                ListenerPose {
                    pos: m.w_axis.truncate(),
                    forward: m.z_axis.truncate(),
                    up: m.y_axis.truncate(),
                }
            }
            None => ListenerPose {
                pos: cam.eye(),
                forward: cam.target() - cam.eye(),
                up: cam.up(),
            },
        };

        let mut t = crate::platform::time::Instant::now();
        // Sounds that follow entities.
        let mut placed = self.audio.placed_voices();
        for v in &mut placed {
            if let Some(at) = v.follow.and_then(|e| self.on_entity(e, v.offset)) {
                v.pos = at;
                self.audio.set_voice_pos(v.id, at);
            }
        }

        // What is in between: for a new voice at once, for the others in
        // turn, a few a frame.
        if !placed.is_empty() {
            let ears = self.rooms.room_at(listener.pos);
            let mut ways = std::mem::take(&mut self.auto_audio.ways);
            let (n, from) = (placed.len(), self.auto_audio.occlusion_cursor);
            for (i, v) in placed.iter().enumerate() {
                if v.new || (i + n - from % n) % n < 6 {
                    let (walls, in_our_air) = self.walls_between(&mut ways, &listener, ears, v);
                    self.audio.set_voice_walls(v.id, walls, in_our_air);
                }
            }
            self.auto_audio.ways = ways;
            self.auto_audio.occlusion_cursor = (from + 6) % n;
        }
        self.step_spans.mark("audio.occlusion", &mut t);

        // Acoustics, a few times a second.
        self.auto_audio.acoustics_timer -= dt;
        if self.auto_audio.acoustics.is_none() {
            self.auto_audio.acoustics_timer = 0.2;
            self.auto_audio.acoustics = Some(self.acoustics_at(listener.pos));
        } else if self.auto_audio.probe.is_none() && self.auto_audio.acoustics_timer <= 0.0 {
            self.auto_audio.acoustics_timer = 0.2;
            match self.acoustics_known(listener.pos) {
                Some(a) => self.auto_audio.acoustics = Some(a),
                None => self.auto_audio.probe = Some((listener.pos, 0, [None; ACOUSTIC_RAYS])),
            }
        }
        if let Some((at, k, mut hits)) = self.auto_audio.probe.take() {
            hits[k] = self.acoustic_ray(at, k);
            if k + 1 == ACOUSTIC_RAYS {
                self.auto_audio.acoustics = Some(acoustics_from_rays(&hits));
            } else {
                self.auto_audio.probe = Some((at, k + 1, hits));
            }
        }
        self.step_spans.mark("audio.acoustics", &mut t);

        self.auto_audio.water_timer -= dt;
        if self.auto_audio.water_timer <= 0.0 {
            self.auto_audio.water_timer = 0.3;
            self.update_water_ambience(listener.pos);
            self.step_spans.mark("audio.water", &mut t);
        }

        let acoustics = self.auto_audio.acoustics.unwrap_or_default();
        self.audio.hears_hz = self.dazed().map_or(20_000.0, |d| d.hears_hz());
        self.audio.update(dt, listener, acoustics);
        self.step_spans.mark("audio.mix", &mut t);
    }

    /// How many walls a sound comes through to the ears, and whether it is in
    /// the same house or ship. Between rooms it comes by the doorways, round
    /// any corner; within a room, and out in the open, a ray tells.
    fn walls_between(
        &self,
        ways: &mut SoundWays,
        listener: &ListenerPose,
        ears: Option<RoomId>,
        v: &PlacedVoice,
    ) -> (f32, bool) {
        let room = match ears {
            Some(_) => self.rooms.room_beside(v.pos),
            None => self.rooms.room_at(v.pos),
        };
        let in_our_air = self.rooms.share_air(ears, room);
        if room != ears {
            return (ways.walls(&self.rooms, ears, room), in_our_air);
        }
        let d = v.pos - listener.pos;
        let dist = d.length();
        let hit = (dist > 1.0 && dist < 400.0)
            .then(|| self.cast_ray(listener.pos, d, dist - 0.5))
            .flatten()
            // Not the body that makes the sound.
            .filter(|hit| v.follow.is_none() || hit.entity != v.follow);
        (if hit.is_some() { 1.0 } else { 0.0 }, in_our_air)
    }

    /// What the space at `p` sounds like: under water, in a room, in a
    /// cave or in the open.
    pub fn acoustics_at(&self, p: Vec3) -> Acoustics {
        if let Some(a) = self.acoustics_known(p) {
            return a;
        }
        let hits: Vec<Option<f32>> = (0..ACOUSTIC_RAYS)
            .map(|k| self.acoustic_ray(p, k))
            .collect();
        acoustics_from_rays(&hits)
    }

    /// The acoustics at `p` when no rays are needed: under water or in a room.
    fn acoustics_known(&self, p: Vec3) -> Option<Acoustics> {
        if self.water().is_some_and(|w| w.is_submerged(p)) {
            return Some(Acoustics::UNDERWATER);
        }
        let room = self.room_at(p)?;
        if let Some(r) = self.auto_audio.room_reverb.get(&room) {
            return Some(Acoustics::with_reverb(*r));
        }
        let volume = self.room(room).map_or(100.0, |r| r.volume());
        // Small rooms sound like rooms, big ones like halls.
        let t =
            ((volume.max(1.0).ln() - 150f32.ln()) / (4000f32.ln() - 150f32.ln())).clamp(0.0, 1.0);
        Some(Acoustics::with_reverb(Reverb::ROOM.lerp(Reverb::HALL, t)))
    }

    /// How far ray `k` of [`ACOUSTIC_DIRS`] from `p` goes before it meets
    /// the ground (within 40 m).
    fn acoustic_ray(&self, p: Vec3, k: usize) -> Option<f32> {
        self.ground_ray(p, ACOUSTIC_DIRS[k].normalize(), 40.0)
            .map(|h| h.distance)
    }

    /// Keep a stream/river loop and a surf loop where the water near the
    /// listener flows or breaks on a shore.
    fn update_water_ambience(&mut self, eye: Vec3) {
        let wanted = self.audio.auto_sounds && bank::get().is_some();
        let (mut river, mut surf) = ((0.0f32, Vec3::ZERO, 0.0f32), (0.0f32, Vec3::ZERO, 0.0f32));
        if let (true, Some(water)) = (wanted, self.water()) {
            let sea = water.sea();
            let (step, half) = (6.0f32, 5i32);
            for iz in -half..=half {
                for ix in -half..=half {
                    let x = eye.x + ix as f32 * step;
                    let z = eye.z + iz as f32 * step;
                    let Some(surface) = water.surface_at(Vec3::new(x, eye.y + 20.0, z)) else {
                        continue;
                    };
                    let at = Vec3::new(x, surface, z);
                    let Some(s) = water.sample(at - Vec3::Y * 0.05) else {
                        continue;
                    };
                    let d2 = (at - eye).length_squared();
                    let w = 1.0 / (1.0 + d2 / 60.0);
                    let flow = s.current.length() * s.water_depth.min(1.5);
                    if flow > 0.05 {
                        river.0 += flow * w;
                        river.1 += at * flow * w;
                        river.2 += flow * w * s.current.length();
                    }
                    if sea.is_some_and(|sea| breaks_as_surf(sea, &s)) {
                        surf.0 += w;
                        surf.1 += at * w;
                    }
                }
            }
        }
        let river_loud = (river.0 / 4.0).clamp(0.0, 1.0);
        let fast = if river.0 > 0.0 {
            river.2 / river.0
        } else {
            0.0
        };
        let river_at = if river.0 > 0.0 {
            river.1 / river.0
        } else {
            eye
        };
        let surf_loud = (surf.0 / 3.0).clamp(0.0, 1.0);
        let surf_at = if surf.0 > 0.0 { surf.1 / surf.0 } else { eye };
        let big = fast > 1.5;
        self.auto_audio.river = self.keep_loop(
            self.auto_audio.river,
            river_loud,
            river_at,
            |b| if big { &b.river } else { &b.stream },
            1.3,
        );
        self.auto_audio.surf =
            self.keep_loop(self.auto_audio.surf, surf_loud, surf_at, |b| &b.surf, 1.6);
    }

    fn keep_loop(
        &mut self,
        id: Option<SoundId>,
        loudness: f32,
        at: Vec3,
        pick: impl FnOnce(&'static bank::Bank) -> &'static Sound,
        gain: f32,
    ) -> Option<SoundId> {
        if loudness < 0.02 {
            if let Some(id) = id {
                self.audio.stop(id, 1.5);
            }
            return None;
        }
        let id = match id.filter(|id| self.audio.is_playing(*id)) {
            Some(id) => id,
            None => {
                let b = bank::get()?;
                self.audio.play(
                    pick(b),
                    PlaySound::at(at)
                        .looped()
                        .volume(0.0)
                        .range(4.0, 90.0)
                        .doppler(0.0)
                        .bus(crate::audio::Bus::Ambience),
                )
            }
        };
        self.audio.set_position(id, at);
        self.audio.set_volume(id, loudness * gain);
        Some(id)
    }
}

/// Shallow water at the sea's own level breaks as surf. A river or lake
/// stands above the sea (or below it, behind a dam), so its shallows keep
/// quiet here: they sound only as flowing water, when they flow.
pub(crate) fn breaks_as_surf(sea: &crate::water::Sea, s: &crate::water::WaterSample) -> bool {
    let swell = sea
        .swell
        .iter()
        .map(|w| w.height)
        .fold(sea.surf.map_or(0.0, |s| s.height), f32::max);
    s.water_depth < 1.2 && (s.surface_y - sea.level).abs() <= 0.5 * swell + 0.4
}

/// The rays that tell a cave (or a narrow gorge) from the open: up, four
/// ways round a little upwards, and one up at a slant.
const ACOUSTIC_RAYS: usize = 6;
const ACOUSTIC_DIRS: [Vec3; ACOUSTIC_RAYS] = [
    Vec3::Y,
    Vec3::new(1.0, 0.3, 0.0),
    Vec3::new(-1.0, 0.3, 0.0),
    Vec3::new(0.0, 0.3, 1.0),
    Vec3::new(0.0, 0.3, -1.0),
    Vec3::new(0.7, 0.7, 0.7),
];

/// Enclosed by ground on most sides: a cave; on some: a gorge; else the open.
fn acoustics_from_rays(hits: &[Option<f32>]) -> Acoustics {
    let found: Vec<f32> = hits.iter().flatten().copied().collect();
    let up_hit = hits.first().is_some_and(|h| h.is_some());
    let n = found.len();
    if up_hit && n >= 4 {
        let mean = found.iter().sum::<f32>() / n as f32;
        let size = (mean / 25.0).clamp(0.0, 1.0);
        let small_cave = Reverb {
            size: 0.65,
            damping: 0.3,
            wet: 0.35,
            predelay_ms: 10.0,
        };
        return Acoustics::with_reverb(small_cave.lerp(Reverb::CAVE, size));
    }
    if n >= 3 {
        return Acoustics::with_reverb(Reverb::OUTDOORS.lerp(Reverb::ROOM, 0.4));
    }
    Acoustics::OUTDOORS
}

#[cfg(test)]
mod tests {
    use crate::audio::{PlaySound, Sound};
    use crate::World;

    #[test]
    fn explosions_make_a_sound_by_themselves() {
        let _ = crate::audio::bank::wait();
        let mut world = World::new();
        world.explosion([0.0, 0.0, -10.0], 3.0).unwrap();
        assert!(world.audio().voice_count() >= 1);
        world.set_auto_sounds(false);
        let before = world.audio().voice_count();
        world.explosion([0.0, 0.0, -10.0], 3.0).unwrap();
        assert_eq!(world.audio().voice_count(), before);
    }

    #[test]
    fn a_fire_crackles_until_put_out() {
        let _ = crate::audio::bank::wait();
        let mut world = World::new();
        let fire = world.start_fire([0.0, 0.0, -5.0], 1.0).unwrap();
        world.tick_audio(0.016);
        assert_eq!(world.audio().voice_count(), 1);
        world.stop_fire(fire);
        world.tick_audio(0.016);
        assert_eq!(world.audio().voice_count(), 0);
    }

    #[test]
    fn open_ground_sounds_like_outdoors() {
        let world = World::new();
        assert_eq!(
            world.acoustics_at([0.0, 2.0, 0.0].into()),
            crate::audio::Acoustics::OUTDOORS
        );
    }

    #[test]
    fn a_sound_following_an_entity_moves_with_it() {
        let mut world = World::new();
        let mut m = crate::mesh::Mesh::new();
        let a = m.add_point((0.0, 0.0, 0.0)).unwrap();
        let b = m.add_point((1.0, 0.0, 0.0)).unwrap();
        let c = m.add_point((1.0, 0.0, 1.0)).unwrap();
        m.add_face(&[a, b, c]).unwrap();
        let id = world.spawn(m);
        let s = world.play_sound(&Sound::tone(200.0, 1.0), PlaySound::following(id).looped());
        world.tick_audio(0.016);
        assert!(world.audio().is_playing(s));
    }

    /// A machine on a ship that moves and turns, heard from aboard while the
    /// camera is elsewhere; and the same behind a door that shuts.
    #[test]
    fn ears_aboard_hear_the_ships_machine_where_it_is() {
        use crate::rooms::{Opening, Room};
        use glam::Vec3;
        let mut world = World::new();
        let ship = world.spawn_pivot(crate::Place::new(50.0, 0.0, 0.0).with_yaw_deg(90.0));
        let hum = PlaySound::following(ship).offset([0.0, 1.0, 4.0]).looped();
        let id = world.play_sound(&Sound::tone(200.0, 1.0), hum);
        let here = world
            .add_room(Room::new((50.0, 1.5, 0.0), (1.9, 1.5, 2.0)))
            .unwrap();
        let next = world
            .add_room(Room::new((54.0, 1.5, 0.0), (1.9, 1.5, 2.0)))
            .unwrap();
        let way = Opening::rect(
            here,
            Some(next),
            Vec3::new(52.0, 0.0, 0.0),
            Vec3::X,
            1.0,
            2.0,
        );
        let door = world.add_opening(way, true).unwrap();
        world.audio_mut().set_air(0.0);
        let loud = |world: &mut World| {
            (0..90).for_each(|_| world.tick_audio(0.016));
            world.audio_mut().render_offline(1024);
            let out = world.audio_mut().render_offline(4096);
            out.iter().map(|v| v * v).sum::<f32>()
        };
        assert!(loud(&mut world) < 1e-6, "the camera is out in empty space");
        world.set_ears(Some(crate::Place::new(50.0, 1.7, 0.0)));
        let open = loud(&mut world);
        let at = world.audio.placed_voices()[0].pos;
        assert!(at.distance(Vec3::new(54.0, 1.0, 0.0)) < 1e-3, "{at}");
        world.set_opening_open(door, false).unwrap();
        let shut = loud(&mut world);
        assert!(open > 1e-3 && shut < open * 0.6, "open {open} shut {shut}");
        assert!(world.audio().is_playing(id));
    }

    #[test]
    #[ignore = "full"]
    fn only_the_sea_breaks_as_surf_not_river_or_lake_shallows() {
        use crate::water::{Sea, Swell, WaterSample};
        use glam::Vec2;
        let sea = Sea::calm(0.0).with_swell(Swell {
            height: 0.5,
            period: 7.0,
            direction_deg: 250.0,
        });
        let shallow = |surface_y: f32| WaterSample {
            surface_y,
            depth: 0.3,
            water_depth: 0.6,
            capped: false,
            pressure_head: 0.3,
            current: Vec2::ZERO,
        };
        assert!(super::breaks_as_surf(&sea, &shallow(0.2)), "a beach");
        assert!(super::breaks_as_surf(&sea, &shallow(-0.25)), "a trough");
        assert!(
            !super::breaks_as_surf(&sea, &shallow(11.6)),
            "a river bank inland"
        );
        assert!(
            !super::breaks_as_surf(&sea, &shallow(3.0)),
            "a lake above the sea"
        );
        let deep = WaterSample {
            water_depth: 4.0,
            ..shallow(0.0)
        };
        assert!(!super::breaks_as_surf(&sea, &deep), "open water");
    }
}

#[cfg(test)]
mod cave_tests {
    use crate::advanced::Volume;
    use crate::VoxelTerrain;
    use crate::World;
    use glam::Vec3;

    #[test]
    fn a_hollow_in_the_ground_sounds_like_a_cave() {
        let mut terrain = VoxelTerrain::new(Volume::new(1.0));
        terrain.generate(Vec3::splat(-40.0), Vec3::splat(40.0), |p| {
            // Solid below y = 30, with a hollow ball of 10 m at the origin.
            let ground = (30.0 - p.y).clamp(-6.0, 6.0);
            ground.min((p.length() - 10.0).clamp(-6.0, 6.0))
        });
        let mut world = World::new();
        world.set_voxel_terrain(Some(terrain));
        let a = world.acoustics_at(Vec3::ZERO);
        assert!(a.reverb.size > 0.6, "{a:?}");
        let open = world.acoustics_at(Vec3::new(0.0, 33.0, 0.0));
        assert!(open.reverb.size < 0.3, "{open:?}");
    }
}
