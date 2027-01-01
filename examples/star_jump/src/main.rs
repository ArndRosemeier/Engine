//! A jump from one star into the system of another, in an instant, and what
//! it does to those aboard.
//!
//! * **Before:** the ship's drive bends space: the stars and the planet
//!   behind it are drawn out into rings (`SkyLens`).
//! * **Gone:** the ship is not there any more, and rings of bent space run
//!   out from where it was (`Ripple`).
//! * **Between:** nobody aboard is awake. Seen from outside, the hull is
//!   clear as glass and crosses a place that is none. It lasts as long as the
//!   system ahead takes to make, and a little at least.
//! * **There:** another sun, another sky (`StarField` gives every star its
//!   place, so the constellations are others), and the rings again.
//! * **Coming round:** blurred, double, pale and narrow sight and dull
//!   hearing that clear up bit by bit (`Dazed`).
//!
//! J jumps on to the next star, `STAR_JUMP_AT=<seconds>` starts that
//! far into the jump, `STAR_JUMP_TRACK=<file>` writes what is heard (raw f32,
//! two channels, 48 kHz).
// The ship of the ship_drives example, on the hull of zero_g.
#[path = "../../zero_g/src/hull.rs"]
#[allow(dead_code)]
mod hull;
mod inside;
mod sounds;
#[path = "../../ship_drives/src/stern.rs"]
#[allow(dead_code)]
mod stern;
mod systems;
mod vessel;
mod void;

use engine::ease;
use engine::parallel::Job;
use engine::prelude::*;
use engine::rng::smoothstep;
use engine::space_sky::glow_colour;
use sounds::Sounds;
use std::sync::Arc;
use systems::Reached;
use vessel::Vessel;
use void::Void;

/// How long each part lasts, seconds. The third goes on while the system
/// ahead is not ready.
const BEFORE: f32 = 5.5;
const GONE: f32 = 1.6;
const BETWEEN: f32 = 8.0;
/// How far the way between goes while the system ahead is not ready.
const NEARLY: f32 = 0.82;
const THERE: f32 = 4.0;
const ROUND: f32 = 11.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    Before,
    Gone,
    Between,
    There,
    Round,
    Free,
}

struct Trip {
    field: Arc<StarField>,
    here: Reached,
    /// The system ahead, while it is being made, and when it is.
    job: Option<Job<EngineResult<Reached>>>,
    next: Option<Reached>,
    ahead: FieldStar,
    ship: Ship,
    anchor: SpaceAnchor,
    vessel: Vessel,
    void: Void,
    sounds: Sounds,
    /// What plays until the next part: the place between, the ship's hum.
    playing: Vec<SoundId>,
    /// How far the way between has come, 0 to 1.
    come: f32,
    part: Part,
    since: f32,
    time: f64,
    /// Light years of the last jump: the longer, the worse one feels.
    way: f64,
    jumps: u32,
}

/// A star some way off that the ship can go to: bright enough to matter.
fn pick(field: &StarField, from: DVec3, far: f64, kelvin: (f32, f32)) -> FieldStar {
    let near = field.near(from, far * 1.25);
    let fits = |s: &&FieldStar| {
        s.at.distance(from) > far * 0.7
            && (kelvin.0..kelvin.1).contains(&s.kelvin)
            && (0.0..8.5).contains(&s.magnitude)
    };
    *near.iter().find(fits).unwrap_or(&near[near.len() - 1])
}

/// The view's way round the ship, by its angle: from ahead to behind it.
const STARTS_AT: f32 = 1.0;
const ENDS_AT: f32 = 3.62;
fn round_ship(a: f32) -> Vec3 {
    Vec3::new(a.sin() * 47.0, 18.0, a.cos() * 47.0)
}

/// Near the world of a system, `high` of its radii over the ground, going
/// round it. `day`: how far over its day side, 0 over the edge of night.
fn beside(r: &Reached, time: f64, high: f64, day: f64, nose_down: f32) -> SpaceMotion {
    let b = r.system.body(r.goal);
    let sun = -r.system.place(r.goal, time).normalize();
    let side = sun.cross(DVec3::Y).normalize();
    let up = (sun * day + side * 0.8 + DVec3::Y * 0.3).normalize();
    let ahead = (-side - up * (-side).dot(up)).normalize();
    let far = b.radius_m * (1.0 + high);
    let axes = engine::glam::DMat3::from_cols(up.cross(ahead), up, ahead);
    let turn = DQuat::from_mat3(&axes) * DQuat::from_rotation_x(f64::from(nose_down).to_radians());
    SpaceMotion {
        at: up * far,
        velocity: ahead * (b.gm() / far).sqrt(),
        turn: turn.normalize(),
    }
}

impl Trip {
    fn new(world: &mut World) -> EngineResult<Self> {
        world.set_sky(None);
        world.set_haze(None);
        world.set_view_distance(20_000.0)?;
        world.set_ambient_occlusion(Some(AmbientOcclusion::default()));
        world.set_weathering(Weathering::new(0.9, 0.9)?.edge_width(0.05)?);
        let field = Arc::new(systems::galaxy());
        let star = pick(&field, DVec3::ZERO, 20.0, (5200.0, 6300.0));
        let here = systems::reach(&field, star, 1.0)?;
        let time = 4.0e5;
        let motion = beside(&here, time, 0.22, 0.75, 14.0);
        let frame = SpaceFrame::Around(here.goal);
        let mut ship = Ship::new(ShipSpec::default(), motion, frame);
        ship.set_mode(FlightMode::Free);
        let mut trip = Self {
            ahead: star,
            anchor: SpaceAnchor::new(frame, motion.at),
            vessel: Vessel::build(world)?,
            void: Void::build(world)?,
            sounds: Sounds::make(BEFORE, ROUND)?,
            playing: Vec::new(),
            come: 0.0,
            field,
            here,
            job: None,
            next: None,
            ship,
            part: Part::Before,
            since: 0.0,
            time,
            way: 0.0,
            jumps: 0,
        };
        trip.aim()?;
        trip.begin(world, Part::Before);
        Ok(trip)
    }

    /// Choose the next star, and begin to make its system beside the game.
    fn aim(&mut self) -> EngineResult<()> {
        let from = self.here.star.at;
        let hues = [(3600.0, 4700.0), (7200.0, 9800.0), (5200.0, 6300.0)];
        let star = pick(&self.field, from, 160.0, hues[self.jumps as usize % 3]);
        let warm = [2.0, 0.3, 1.0][self.jumps as usize % 3];
        self.ahead = star;
        self.way = star.at.distance(from);
        let field = Arc::clone(&self.field);
        self.job = Some(Job::start("next system", move || {
            systems::reach(&field, star, warm)
        })?);
        Ok(())
    }

    /// Take the system ahead if it is ready. A run that must repeat waits.
    fn look_ahead(&mut self, wait: bool) -> EngineResult<()> {
        let done = match self.job.take() {
            Some(job) if wait => Some(job.wait()),
            Some(job) => {
                let done = job.poll();
                if done.is_none() {
                    self.job = Some(job);
                }
                done
            }
            None => None,
        };
        if let Some(made) = done {
            self.next = Some(made.map_err(EngineError::InvalidValue)??);
        }
        Ok(())
    }

    /// The instant itself: out of one system and into the other. The ship
    /// keeps its autopilot's spec, the world its axes among the stars.
    fn cross(&mut self, there: Reached) {
        let axes = self
            .anchor
            .in_frame(&self.here.system, SpaceFrame::System, self.time);
        self.here = there;
        let r = &self.here;
        let motion = beside(r, self.time, 1.5, 0.75, 82.0);
        let frame = SpaceFrame::Around(r.goal);
        self.ship.set_motion(motion, frame);
        self.anchor = SpaceAnchor {
            at: r
                .system
                .convert(motion, frame, SpaceFrame::System, self.time)
                .at,
            ..axes
        };
        self.jumps += 1;
    }

    fn begin(&mut self, world: &mut World, part: Part) {
        self.part = part;
        self.since = 0.0;
        let s = &self.sounds;
        let mut play = |sound: &Sound, how: PlaySound| world.play_sound(sound, how.reverb(0.0));
        let hum = |volume: f32| PlaySound::ambient().looped().volume(volume).fade_in(1.5);
        let now = match part {
            Part::Before => vec![play(&s.before, PlaySound::ambient())],
            Part::Gone => vec![play(&s.gone, PlaySound::ambient())],
            Part::Between => vec![play(&s.between, hum(1.0))],
            Part::There => vec![play(&s.there, PlaySound::ambient()), play(&s.hum, hum(0.5))],
            Part::Round => {
                // The ringing and the heart are one's own: no ear dulls them.
                play(&s.ringing, PlaySound::ui());
                play(&s.heart, PlaySound::ui());
                vec![
                    play(&s.hum, hum(1.0)),
                    play(&s.alarm, PlaySound::ambient().volume(0.8)),
                ]
            }
            Part::Free => return,
        };
        for id in std::mem::replace(&mut self.playing, now) {
            world.stop_sound(id, if part == Part::Gone { 0.02 } else { 0.6 });
        }
    }

    /// Time passes, and one part follows the other.
    fn step(&mut self, world: &mut World, dt: f32) -> EngineResult<()> {
        self.since += dt;
        self.time += f64::from(dt);
        if self.part != Part::Between {
            let helm = Helm::default();
            self.ship
                .step(&self.here.system, self.time, f64::from(dt), &helm);
        }
        let since = self.since;
        let over = |seconds: f32| since >= seconds;
        match self.part {
            Part::Before if over(BEFORE) => {
                // What was there is missing: space falls in and rings.
                world.send_ripple(
                    Ripple::new(Vec3::ZERO, 6.0)
                        .speed(105.0)
                        .bend_deg(5.0)
                        .rim(0.16)
                        .light(Vec3::new(0.0025, 0.0035, 0.005))
                        .seconds(3.0),
                )?;
                world.send_ripple(
                    Ripple::new(Vec3::ZERO, 1.0)
                        .speed(62.0)
                        .bend_deg(3.0)
                        .rim(0.13)
                        .seconds(3.0),
                )?;
                self.vessel.show(world, false)?;
                self.begin(world, Part::Gone);
            }
            Part::Gone if over(GONE) => {
                world.clear_ripples();
                self.vessel.show(world, true)?;
                self.void.show(world, true)?;
                self.come = 0.0;
                self.begin(world, Part::Between);
            }
            Part::Between => {
                // The way goes on to its last part only when the system ahead
                // is there.
                let wait = engine::env::verify_run() && self.come >= NEARLY;
                self.look_ahead(wait)?;
                let end = if self.next.is_some() { 1.0 } else { NEARLY };
                self.come = (self.come + dt / BETWEEN).min(end);
                if self.come >= 1.0 {
                    if let Some(there) = self.next.take() {
                        world.report("system_ms", there.took[0]);
                        world.report("sky_ms", there.took[1]);
                        self.cross(there);
                        self.void.show(world, false)?;
                        self.vessel.glass(world, None)?;
                        world.send_ripple(
                            Ripple::new(Vec3::ZERO, 32.0)
                                .speed(85.0)
                                .bend_deg(5.0)
                                .rim(0.16)
                                .light(Vec3::new(0.0025, 0.0035, 0.005))
                                .seconds(3.5),
                        )?;
                        world.send_ripple(
                            Ripple::new(Vec3::ZERO, 27.0)
                                .speed(48.0)
                                .bend_deg(3.0)
                                .rim(0.13)
                                .seconds(3.5),
                        )?;
                        self.begin(world, Part::There);
                    }
                }
            }
            Part::There if over(THERE) => self.begin(world, Part::Round),
            Part::Round if over(ROUND) => {
                world.set_dazed(None)?;
                self.begin(world, Part::Free);
            }
            _ => {}
        }
        Ok(())
    }

    /// How far space is bent round the ship: degrees, and how far it drags.
    fn bent(&self) -> (f32, f32) {
        let t = self.since;
        match self.part {
            Part::Before => {
                let k = smoothstep(0.6, BEFORE - 0.1, t);
                // It tightens in pulses, and all at once at the end.
                let pulse = 1.0 + 0.06 * (t * t * 1.9).sin() * k;
                let snap = smoothstep(BEFORE - 0.16, BEFORE, t);
                (17.0 * k * k * pulse * (1.0 - snap), 0.55 * k.powi(3))
            }
            Part::There => {
                let fade = (-t * 2.2).exp();
                (
                    16.0 * fade * (1.0 + 0.25 * (t * 11.0).cos() * fade),
                    0.5 * fade,
                )
            }
            _ => (0.0, 0.0),
        }
    }

    fn show(&mut self, world: &mut World) -> EngineResult<()> {
        let t = self.since;
        if self.part == Part::Between {
            return self.show_between(world);
        }
        let system = &self.here.system;
        let (motion, frame) = (self.ship.motion(), self.ship.frame());
        self.anchor.near(system, motion, frame, 0.0, self.time);
        let turn = self
            .anchor
            .to_world(system, motion, frame, self.time)
            .turn
            .as_quat();
        self.vessel.put(world, turn)?;
        // It falls free: all its power goes into space itself.
        self.vessel.burn(world, 0.0);

        let aboard = matches!(self.part, Part::Round);
        let eye = if aboard {
            // In the third seat, hanging in the straps and then sitting up.
            let up = ease::ease((t / 7.0).min(1.0));
            let sway = Vec3::new((t * 0.8).sin(), (t * 1.1).sin(), 0.0) * 0.03 * (1.0 - up);
            let eye = inside::EYE - Vec3::Y * 0.28 * (1.0 - up) + sway;
            let fall =
                Quat::from_rotation_z(0.30 * (1.0 - up)) * Quat::from_rotation_x(0.30 * (1.0 - up));
            let ahead = turn * (fall * Vec3::Z);
            world.set_camera_lens(62.0, 0.05);
            world.look_at_up(turn * eye, turn * eye + ahead, turn * (fall * Vec3::Y));
            turn * eye
        } else {
            let eye = turn
                * match self.part {
                    Part::There => round_ship(ENDS_AT + t * 0.02) - Vec3::Y * 1.0 * t,
                    Part::Gone => Vec3::new(-56.0 + (BEFORE + t) * 1.1, 20.0, -44.0),
                    _ => Vec3::new(-56.0 + t * 1.1, 20.0, -44.0),
                };
            // What bends space shakes whoever watches, once it comes past.
            let hit = (t - 0.75).max(0.0);
            let shake = match self.part {
                Part::Gone | Part::There => (-hit * 3.0).exp() * f32::from(hit > 0.0),
                _ => 0.0,
            };
            let jolt =
                Vec3::new((t * 61.0).sin(), (t * 47.0).sin(), (t * 53.0).sin()) * 0.5 * shake;
            world.set_camera_lens(50.0, 0.3);
            world.look_at_up(
                eye + jolt * 0.4,
                turn * Vec3::new(0.0, 2.0, 6.0) + jolt,
                turn * Vec3::Y,
            );
            eye
        };

        let mut sky = self.anchor.sky(system, &self.here.stars, eye, self.time);
        let (ring, drag) = self.bent();
        if ring > 0.05 {
            sky.lens = Some(SkyLens::new(-eye, ring).drag(drag));
        }
        world.set_space_sky(Some(sky))?;
        if aboard {
            world.set_dazed(Some(self.dazed()))?;
        }
        Ok(())
    }

    /// The crew is out. The view leaves them, goes out through the hull, and
    /// goes round the ship while it crosses.
    fn show_between(&mut self, world: &mut World) -> EngineResult<()> {
        let t = self.since;
        let light = smoothstep(0.0, 0.6, t);
        let come = self.come;
        self.vessel.put(world, Quat::IDENTITY)?;
        let whole = smoothstep(0.0, 2.5, t) * (1.0 - 0.8 * smoothstep(0.82, 1.0, come));
        self.vessel.glass(world, Some((light, whole)))?;
        let suns = [&self.here.star, &self.ahead].map(|s| glow_colour(s.kelvin));
        self.void.set(world, suns, come, light)?;

        // From beside its nose to behind it, where the sun ahead is in sight.
        // While it has to wait, the view still drifts.
        let out = ease::ease((t / 3.6).min(1.0));
        let drift = 0.012 * (t - BETWEEN * come);
        let round = round_ship(STARTS_AT + (ENDS_AT - STARTS_AT) * come + drift);
        let from = inside::EYE + Vec3::new(0.0, 0.5, -0.6);
        let eye = from.lerp(round, out);
        let to = Vec3::new(0.0, -0.3, 19.0).lerp(Vec3::new(0.0, 0.0, 1.0), out);
        world.set_camera_lens(50.0, 0.1);
        world.look_at_up(eye, to, Vec3::Y);
        // No sun: what light there is comes from the edges of things.
        let mut dark = SpaceSky::new(Vec::new());
        dark.lights = true;
        world.set_space_sky(Some(dark))
    }

    /// What is left of the shock, at its own pace for each sense.
    fn dazed(&self) -> Dazed {
        let t = self.since;
        let bad = (self.way as f32 / 200.0).clamp(0.35, 1.0);
        let gone = |from: f32, to: f32| bad * (1.0 - smoothstep(from, to, t));
        // Two tries to open the eyes, and then they stay open.
        let lids = [
            (0.0, 1.0),
            (0.35, 1.0),
            (1.1, 0.45),
            (1.6, 1.0),
            (1.9, 1.0),
            (2.8, 0.2),
            (3.2, 0.6),
            (3.8, 0.08),
            (4.2, 0.0),
        ];
        let next = lids.iter().position(|l| l.0 > t).unwrap_or(lids.len());
        let lid = match next {
            n if n == lids.len() => 0.0,
            n => {
                let (a, b) = (lids[n - 1], lids[n]);
                a.1 + (b.1 - a.1) * smoothstep(a.0, b.0, t)
            }
        };
        Dazed {
            double: 0.06 * gone(2.0, 9.0),
            narrow: 0.6 * gone(2.5, 8.5),
            blur: gone(2.0, 7.5),
            pale: 0.85 * gone(4.0, 10.5),
            lids: lid,
            deaf: gone(1.5, 9.0),
        }
    }
}

fn main() -> EngineResult<()> {
    let skip: f32 = engine::env::number("STAR_JUMP_AT").unwrap_or(0.0);
    let mut trip: Option<Trip> = None;
    let wide: u32 = engine::env::number("STAR_JUMP_WIDE").unwrap_or(1280);
    let settings = Settings::default().window(wide, wide * 9 / 16).vsync(false);
    let track = engine::env::text("STAR_JUMP_TRACK");
    let mut heard: Vec<u8> = Vec::new();
    Engine::run_with_settings("star jump", settings, move |world, frame| {
        if trip.is_none() {
            let mut t = Trip::new(world)?;
            for _ in 0..(skip * 60.0) as u32 {
                t.step(world, 1.0 / 60.0)?;
            }
            trip = Some(t);
        }
        let Some(t) = &mut trip else { return Ok(()) };
        if t.part == Part::Free && frame.input.pressed(Key::J) {
            t.aim()?;
            t.begin(world, Part::Before);
        }
        t.step(world, frame.dt)?;
        t.show(world)?;
        if t.part == Part::Free {
            let pale = rgb(176, 190, 212);
            let text = format!("{:.0} light years from where you were. J: jump on", t.way);
            frame.ui.text_styled(Anchor::BottomLeft, text, 16.0, pale);
        }
        if let Some(file) = &track {
            let count = (frame.dt * 48_000.0).round() as usize;
            let mixed = world.audio_mut().render_offline(count);
            heard.extend(mixed.iter().flat_map(|s| s.to_le_bytes()));
            if t.part == Part::Free {
                std::fs::write(file, &heard)
                    .map_err(|e| EngineError::InvalidValue(e.to_string()))?;
                world.request_exit();
            }
        }
        world.report("part", format!("{:?}", t.part));
        world.report("jumps", t.jumps);
        world.report("light_years", t.way);
        world.report("stars_seen", t.here.stars.stars.len());
        world.check("the ship is where the camera looks", {
            let m = t
                .anchor
                .to_world(&t.here.system, t.ship.motion(), t.ship.frame(), t.time);
            t.part == Part::Between || m.at.length() < 1.0
        });
        Ok(())
    })
}
