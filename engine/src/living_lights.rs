//! Living lights: creatures that carry their own light and live where it is
//! dark. Glow-jellies that pulse through a cave's air, wisps that drift over
//! still water and shy from a passer-by, and glow-worm ceilings that hang a
//! night sky in the rock.
//!
//! Unlike [`crate::critters`], which keeps the open sky alive round the
//! player, living lights are placed by the game: a [`Swarm`] lives in a box
//! of air round a home point, under a roof or not, and the game says which
//! points are open air (a cave's carved space), so nothing drifts into the
//! rock. Every drifter can carry a lamp that moves with it and breathes with
//! its pulse, so a jelly lights the wet wall it passes.
//!
//! Meshes are built in [`Swarm::prepare`] and [`GlowCeiling::prepare`], which
//! need no world: call them on a background thread and hand the result to
//! [`LivingLights::add`] / [`LivingLights::add_ceiling`] while the game
//! plays. A swarm is stepped and drawn only while the focus (the player) is
//! within [`LivingLights::wake_m`] of its home; asleep, it costs nothing and
//! its lamps are taken away.
//!
//! ```no_run
//! use engine::prelude::*;
//!
//! fn setup(world: &mut World, lights: &mut LivingLights) -> EngineResult<()> {
//!     let jellies = Swarm::new(Drifter::Jelly, Vec3::new(0.0, 3.0, 0.0))
//!         .reach(Vec3::new(8.0, 2.0, 8.0))
//!         .count(7)
//!         .look(LivingLook::jelly(rgb(90, 220, 255), rgb(150, 230, 255)));
//!     lights.add(world, jellies.prepare()?)?;
//!     Ok(())
//! }
//!
//! fn every_frame(world: &mut World, lights: &mut LivingLights, player: Vec3, dt: f32) -> EngineResult<()> {
//!     // Open air: here, anything below 6 m. A cave game asks its carved field.
//!     let air = |p: Vec3| p.y > 0.3 && p.y < 6.0;
//!     lights.update(world, &air, player, &[player], dt)
//! }
//! ```

use crate::color::{rgb, rgba, Color};
use crate::error::{EngineError, EngineResult};
use crate::lamps::{Lamp, LampId};
use crate::mesh::{Mesh, SurfaceMaterial};
use crate::particles::{
    EmitterId, ParticleBlend, ParticleEmitter, ParticleShape, ParticleSilhouette, SizeOverLife,
};
use crate::place::Place;
use crate::world::{EntityId, World};
use glam::Vec3;
use std::f32::consts::{PI, TAU};

/// What kind of living light a swarm is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drifter {
    /// A glowing jelly: a translucent bell that contracts and swims up,
    /// then sinks slowly with its tentacles trailing.
    Jelly,
    /// A wisp: a small bright core in soft halos that wanders, bobs, shies
    /// away from whoever comes close, and leaves a faint trail of motes.
    Wisp,
}

/// How a swarm's drifters look and how much they light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LivingLook {
    /// The glowing heart (and the lamp's colour).
    pub core: Color,
    /// The bell, halo and tentacles (translucent).
    pub skin: Color,
    /// Bell or halo diameter, m (each drifter is 0.6 to 1.3 times this).
    pub size_m: f32,
    /// Emission of the body (linear; 1.5 shines, 4 blooms).
    pub glow: f32,
    /// The carried lamp: intensity at full pulse and reach, m.
    pub lamp_intensity: f32,
    pub lamp_range_m: f32,
}

impl LivingLook {
    /// A cave jelly of the given heart and bell colours, about 0.8 m across.
    pub fn jelly(core: Color, skin: Color) -> Self {
        Self {
            core,
            skin,
            size_m: 0.8,
            glow: 0.45,
            lamp_intensity: 1.4,
            lamp_range_m: 6.0,
        }
    }

    /// A small wisp of the given colour.
    pub fn wisp(core: Color) -> Self {
        Self {
            core,
            skin: core,
            size_m: 0.32,
            glow: 3.2,
            lamp_intensity: 0.9,
            lamp_range_m: 4.5,
        }
    }

    fn validate(&self) -> EngineResult<()> {
        let ok = |v: f32, lo: f32, hi: f32| v.is_finite() && (lo..=hi).contains(&v);
        if !ok(self.size_m, 0.02, 20.0)
            || !ok(self.glow, 0.0, 50.0)
            || !ok(self.lamp_intensity, 0.0, 50.0)
            || !ok(self.lamp_range_m, 0.0, 100.0)
        {
            return Err(EngineError::InvalidValue(format!(
                "living light look out of range: {self:?}"
            )));
        }
        Ok(())
    }
}

/// A group of drifters of one kind and look, living in a box of air round
/// their home.
#[derive(Clone, Debug, PartialEq)]
pub struct Swarm {
    pub kind: Drifter,
    pub look: LivingLook,
    /// Middle of the space they live in.
    pub home: Vec3,
    /// Half extents of that space (x, y, z), m. They may stray a little
    /// past it and turn back.
    pub reach: Vec3,
    pub count: u32,
    /// How many of them carry a lamp (the biggest first). The rest only glow.
    pub lamps: u32,
    pub seed: u64,
    /// Wisps only: where one of them leads a passer-by (a hidden alcove). When
    /// someone comes within 7 m of the home, the leader drifts there, waits
    /// a while, and comes back. Keep the way there in open air.
    pub lead_to: Option<Vec3>,
}

impl Swarm {
    pub fn new(kind: Drifter, home: Vec3) -> Self {
        let look = match kind {
            Drifter::Jelly => LivingLook::jelly(rgb(60, 220, 255), rgb(90, 200, 255)),
            Drifter::Wisp => LivingLook::wisp(rgb(255, 214, 140)),
        };
        Self {
            kind,
            look,
            home,
            reach: Vec3::new(5.0, 1.5, 5.0),
            count: 5,
            lamps: u32::MAX,
            seed: 1,
            lead_to: None,
        }
    }
    pub fn look(mut self, look: LivingLook) -> Self {
        self.look = look;
        self
    }
    pub fn reach(mut self, half_extents: Vec3) -> Self {
        self.reach = half_extents;
        self
    }
    pub fn count(mut self, n: u32) -> Self {
        self.count = n;
        self
    }
    pub fn lamps(mut self, n: u32) -> Self {
        self.lamps = n;
        self
    }
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
    pub fn lead_to(mut self, at: Option<Vec3>) -> Self {
        self.lead_to = at;
        self
    }

    pub fn validate(&self) -> EngineResult<()> {
        self.look.validate()?;
        let fin = |v: Vec3| v.is_finite();
        if !fin(self.home)
            || !fin(self.reach)
            || self.reach.min_element() < 0.1
            || self.count == 0
            || self.count > MAX_PER_SWARM
            || self.lead_to.is_some_and(|p| !fin(p))
        {
            return Err(EngineError::InvalidValue(format!(
                "swarm: home and reach must be finite, reach at least 0.1 m, 1 to {MAX_PER_SWARM} drifters (got {self:?})"
            )));
        }
        Ok(())
    }

    /// Builds its meshes (no world needed: call it off the main thread).
    pub fn prepare(self) -> EngineResult<PreparedSwarm> {
        self.validate()?;
        let frames = match self.kind {
            Drifter::Jelly => (0..JELLY_FRAMES)
                .map(|f| jelly_mesh(&self.look, f))
                .collect::<EngineResult<Vec<_>>>()?,
            Drifter::Wisp => vec![wisp_mesh(&self.look)?],
        };
        Ok(PreparedSwarm {
            swarm: self,
            frames,
        })
    }
}

/// The most drifters in one swarm.
pub const MAX_PER_SWARM: u32 = 64;
const JELLY_FRAMES: usize = 8;

/// A swarm with its meshes built, ready for [`LivingLights::add`].
pub struct PreparedSwarm {
    swarm: Swarm,
    frames: Vec<Mesh>,
}

impl PreparedSwarm {
    pub fn swarm(&self) -> &Swarm {
        &self.swarm
    }
}

/// A ceiling hung with glow-worms: tiny blue lights, each with a few
/// beaded silk threads below it, and a faint lamp over each cluster.
#[derive(Clone, Debug, PartialEq)]
pub struct GlowCeiling {
    /// Where each worm clings (the rock's underside).
    pub points: Vec<Vec3>,
    pub color: Color,
    /// Emission of the worms (linear).
    pub glow: f32,
    /// Longest silk thread, m.
    pub thread_m: f32,
    /// A lamp for every this many worms in a 6 m cell (0: none).
    pub worms_per_lamp: u32,
    pub seed: u64,
}

impl GlowCeiling {
    pub fn new(points: Vec<Vec3>) -> Self {
        Self {
            points,
            color: rgb(70, 170, 255),
            glow: 4.0,
            thread_m: 0.25,
            worms_per_lamp: 60,
            seed: 1,
        }
    }

    /// Builds its mesh and the lamps' places (no world needed).
    pub fn prepare(self) -> EngineResult<PreparedCeiling> {
        if self.points.is_empty()
            || self.points.len() > 20_000
            || self.points.iter().any(|p| !p.is_finite())
            || !(0.0..=50.0).contains(&self.glow)
            || !(0.0..=5.0).contains(&self.thread_m)
        {
            return Err(EngineError::InvalidValue(
                "glow ceiling: 1 to 20000 finite points, glow 0..50, thread 0..5 m".into(),
            ));
        }
        let mut rng = Rng::new(self.seed);
        let mut worms = Mesh::new();
        let mut silk = Mesh::new();
        let thread = rgba(110, 130, 150, 26);
        for &p in &self.points {
            octahedron(&mut worms, p - Vec3::Y * 0.01, 0.009, self.color)?;
            let n = 2 + (rng.next() % 4) as usize;
            for _ in 0..n {
                let (dx, dz) = rng.disc();
                let top = p + Vec3::new(dx * 0.03, -0.01, dz * 0.03);
                let len = rng.range(0.25, 1.0) * self.thread_m;
                strand(&mut silk, top, len, 0.0012, thread)?;
                // Sticky beads catch the light down the thread.
                let beads = 1 + (rng.next() % 2) as usize;
                for b in 0..beads {
                    let t = (b as f32 + rng.range(0.3, 0.9)) / beads as f32;
                    octahedron(
                        &mut worms,
                        top - Vec3::Y * len * t,
                        0.0035,
                        self.color.with_alpha(0.7),
                    )?;
                }
            }
        }
        worms.set_surface_material(SurfaceMaterial {
            emission: self.glow,
            ..SurfaceMaterial::DEFAULT
        });
        silk.set_surface_material(SurfaceMaterial {
            emission: self.glow * 0.015,
            roughness: 0.3,
            ..SurfaceMaterial::DEFAULT
        });
        // One faint lamp per cluster: cells of 6 m.
        let mut lamps = vec![];
        if self.worms_per_lamp > 0 {
            let mut cells: std::collections::BTreeMap<(i32, i32, i32), (Vec3, u32)> =
                Default::default();
            for p in &self.points {
                let k = (
                    (p.x / 6.0).floor() as i32,
                    (p.y / 6.0).floor() as i32,
                    (p.z / 6.0).floor() as i32,
                );
                let c = cells.entry(k).or_insert((Vec3::ZERO, 0));
                c.0 += *p;
                c.1 += 1;
            }
            for (sum, n) in cells.into_values() {
                if n * 3 >= self.worms_per_lamp {
                    let at = sum / n as f32 - Vec3::Y * 0.6;
                    let strength = (n as f32 / self.worms_per_lamp as f32).min(2.0);
                    lamps.push(Lamp::point(at, self.color, 0.18 * strength, 6.0).shadows(false));
                }
            }
        }
        Ok(PreparedCeiling { worms, silk, lamps })
    }
}

/// A glow-worm ceiling built, ready for [`LivingLights::add_ceiling`].
pub struct PreparedCeiling {
    worms: Mesh,
    silk: Mesh,
    lamps: Vec<Lamp>,
}

/// Names a swarm or ceiling added to [`LivingLights`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LivingId(u32);

/// Counts for checks and reports.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LivingStats {
    pub swarms: usize,
    pub awake: usize,
    pub drifters: usize,
    pub lamps: usize,
    pub ceilings: usize,
    /// Times a drifter turned back from rock (its air test said no).
    pub turned_back: u64,
}

struct One {
    pos: Vec3,
    vel: Vec3,
    yaw: f32,
    /// Pulse phase 0..1 and its period, s.
    phase: f32,
    period: f32,
    scale: f32,
    /// Wisps: where it drifts to now, and for how long.
    target: Vec3,
    wait: f32,
    lamp: Option<LampId>,
    trail: Option<EmitterId>,
}

struct SwarmState {
    id: LivingId,
    swarm: Swarm,
    /// One instanced entity per animation frame.
    ents: Vec<EntityId>,
    ones: Vec<One>,
    awake: bool,
    rng: Rng,
    /// Wisps: the leader's errand (time left), and whether it was done.
    leading: f32,
    led: bool,
}

struct CeilingState {
    id: LivingId,
    ents: [EntityId; 2],
    lamps: Vec<LampId>,
}

/// Every living light of a world (see the module doc).
pub struct LivingLights {
    swarms: Vec<SwarmState>,
    ceilings: Vec<CeilingState>,
    next: u32,
    /// Swarms wake when the focus comes this near their home (m).
    pub wake_m: f32,
    turned_back: u64,
    places: Vec<Vec<Place>>,
}

impl Default for LivingLights {
    fn default() -> Self {
        Self::new()
    }
}

impl LivingLights {
    pub fn new() -> Self {
        Self {
            swarms: vec![],
            ceilings: vec![],
            next: 1,
            wake_m: 70.0,
            turned_back: 0,
            places: vec![],
        }
    }

    /// Adds a prepared swarm (cheap: the meshes are built already). It
    /// shows from the next [`Self::update`] near it.
    pub fn add(&mut self, world: &mut World, prepared: PreparedSwarm) -> EngineResult<LivingId> {
        let PreparedSwarm { swarm, frames } = prepared;
        let mut ents = Vec::with_capacity(frames.len());
        for mesh in frames {
            let e = world.spawn_instanced(mesh);
            world.set_casts_shadow(e, false)?;
            ents.push(e);
        }
        let mut rng = Rng::new(swarm.seed ^ 0x5157_4D42);
        let mut ones = Vec::with_capacity(swarm.count as usize);
        for _ in 0..swarm.count {
            let pos = swarm.home
                + Vec3::new(
                    rng.range(-0.7, 0.7) * swarm.reach.x,
                    rng.range(-0.6, 0.6) * swarm.reach.y,
                    rng.range(-0.7, 0.7) * swarm.reach.z,
                );
            ones.push(One {
                pos,
                vel: Vec3::ZERO,
                yaw: rng.range(0.0, TAU),
                phase: rng.f(),
                period: match swarm.kind {
                    Drifter::Jelly => rng.range(2.4, 3.8),
                    Drifter::Wisp => rng.range(1.6, 2.6),
                },
                scale: rng.range(0.6, 1.3),
                target: pos,
                wait: rng.range(0.0, 2.0),
                lamp: None,
                trail: None,
            });
        }
        // The biggest carry the lamps.
        ones.sort_by(|a, b| b.scale.total_cmp(&a.scale));
        let id = LivingId(self.next);
        self.next += 1;
        self.swarms.push(SwarmState {
            id,
            swarm,
            ents,
            ones,
            awake: false,
            rng,
            leading: 0.0,
            led: false,
        });
        Ok(id)
    }

    /// Adds a prepared glow-worm ceiling: static, always drawn (the LOD of
    /// a few thousand specks is cheap), its lamps lit.
    pub fn add_ceiling(
        &mut self,
        world: &mut World,
        prepared: PreparedCeiling,
    ) -> EngineResult<LivingId> {
        let PreparedCeiling { worms, silk, lamps } = prepared;
        let a = world.spawn(worms);
        let b = world.spawn(silk);
        world.set_casts_shadow(a, false)?;
        world.set_casts_shadow(b, false)?;
        let mut ids = vec![];
        for l in lamps {
            ids.push(world.add_lamp(l)?);
        }
        let id = LivingId(self.next);
        self.next += 1;
        self.ceilings.push(CeilingState {
            id,
            ents: [a, b],
            lamps: ids,
        });
        Ok(id)
    }

    /// Takes a swarm or ceiling away, with its lamps and trails.
    pub fn remove(&mut self, world: &mut World, id: LivingId) {
        if let Some(i) = self.swarms.iter().position(|s| s.id == id) {
            let mut s = self.swarms.remove(i);
            sleep(world, &mut s);
            for e in s.ents {
                world.despawn(e);
            }
        }
        if let Some(i) = self.ceilings.iter().position(|c| c.id == id) {
            let c = self.ceilings.remove(i);
            for e in c.ents {
                world.despawn(e);
            }
            for l in c.lamps {
                world.remove_lamp(l);
            }
        }
    }

    /// Where a swarm's drifters are now.
    pub fn positions(&self, id: LivingId) -> Vec<Vec3> {
        self.swarms
            .iter()
            .find(|s| s.id == id)
            .map(|s| s.ones.iter().map(|o| o.pos).collect())
            .unwrap_or_default()
    }

    pub fn stats(&self) -> LivingStats {
        let awake: Vec<_> = self.swarms.iter().filter(|s| s.awake).collect();
        LivingStats {
            swarms: self.swarms.len(),
            awake: awake.len(),
            drifters: awake.iter().map(|s| s.ones.len()).sum(),
            lamps: awake
                .iter()
                .map(|s| s.ones.iter().filter(|o| o.lamp.is_some()).count())
                .sum::<usize>()
                + self.ceilings.iter().map(|c| c.lamps.len()).sum::<usize>(),
            ceilings: self.ceilings.len(),
            turned_back: self.turned_back,
        }
    }

    /// Steps and draws every swarm near `focus`. `air(p)` says whether `p`
    /// is open air (not rock, not under the floor, not under water);
    /// `movers` are the people they shy from and lead.
    pub fn update(
        &mut self,
        world: &mut World,
        air: &dyn Fn(Vec3) -> bool,
        focus: Vec3,
        movers: &[Vec3],
        dt: f32,
    ) -> EngineResult<()> {
        let dt = dt.clamp(0.0, 0.1);
        for s in &mut self.swarms {
            let near = s.swarm.home.distance(focus) - s.swarm.reach.max_element();
            let wake = near < self.wake_m;
            if !wake {
                if s.awake {
                    sleep(world, s);
                    for e in &s.ents {
                        world.set_instances(*e, &[])?;
                    }
                }
                continue;
            }
            if !s.awake {
                wake_up(world, s)?;
            }
            match s.swarm.kind {
                Drifter::Jelly => step_jellies(s, air, movers, dt, &mut self.turned_back),
                Drifter::Wisp => step_wisps(s, air, movers, dt, &mut self.turned_back),
            }
            // Draw: each drifter in the frame of its pulse.
            let frames = s.ents.len();
            self.places.resize(frames.max(self.places.len()), vec![]);
            for p in &mut self.places {
                p.clear();
            }
            let size = s.swarm.look.size_m;
            for o in &s.ones {
                let f = ((o.phase * frames as f32) as usize).min(frames - 1);
                let mut place = Place::new(o.pos.x, o.pos.y, o.pos.z).with_scale(o.scale * size);
                if s.swarm.kind == Drifter::Jelly {
                    // Lean the way it swims.
                    let lean = (o.vel.length() * 40.0).min(22.0);
                    place = place.with_yaw_deg(o.yaw.to_degrees()).with_pitch_deg(lean);
                } else {
                    let breath = 1.0 + 0.12 * (o.phase * TAU).sin();
                    place = place.with_scale(o.scale * size * breath);
                }
                self.places[f].push(place);
                let pulse = pulse_light(s.swarm.kind, o.phase);
                if let Some(l) = o.lamp {
                    let look = &s.swarm.look;
                    let lamp = Lamp::point(
                        o.pos - Vec3::Y * size * o.scale * 0.15,
                        look.core,
                        look.lamp_intensity * o.scale.min(1.1) * pulse,
                        look.lamp_range_m * (0.75 + 0.25 * o.scale),
                    )
                    .shadows(false);
                    world.set_lamp(l, lamp)?;
                }
                if let Some(t) = o.trail {
                    world.particles_mut().set_emitter_position(t, o.pos)?;
                }
            }
            for (f, e) in s.ents.iter().enumerate() {
                world.set_instances(*e, &self.places[f])?;
            }
        }
        Ok(())
    }
}

fn wake_up(world: &mut World, s: &mut SwarmState) -> EngineResult<()> {
    s.awake = true;
    let look = s.swarm.look;
    let lamps = s.swarm.lamps as usize;
    for (i, o) in s.ones.iter_mut().enumerate() {
        if i < lamps {
            o.lamp = Some(
                world.add_lamp(
                    Lamp::point(o.pos, look.core, look.lamp_intensity, look.lamp_range_m)
                        .shadows(false),
                )?,
            );
        }
        if s.swarm.kind == Drifter::Wisp {
            let e = ParticleEmitter::new(o.pos)
                .with_seed(s.rng.next() as u32)
                .with_rate(5.0)
                .with_lifetime(1.8)
                .with_shape(ParticleShape::Sphere)
                .with_spread(Vec3::splat(look.size_m * 0.2))
                .with_velocity(Vec3::new(0.0, 0.06, 0.0))
                .with_velocity_jitter(Vec3::splat(0.05))
                .with_drag(0.6)
                .with_size(look.size_m * 0.06)
                .with_size_variation(0.4)
                .with_size_over_life(SizeOverLife::FadeInOut)
                .with_silhouette(ParticleSilhouette::SoftOrb)
                .with_blend(ParticleBlend::Additive)
                .with_color(look.core)
                .with_secondary_color(look.skin.lerp(rgb(255, 255, 255), 0.3))
                .with_emissive_intensity(look.glow)
                .validate()?;
            o.trail = Some(world.particles_mut().start(e)?);
        }
    }
    Ok(())
}

fn sleep(world: &mut World, s: &mut SwarmState) {
    s.awake = false;
    for o in &mut s.ones {
        if let Some(l) = o.lamp.take() {
            world.remove_lamp(l);
        }
        if let Some(t) = o.trail.take() {
            let _ = world.particles_mut().stop(t);
        }
    }
}

/// How bright a drifter's light is at a pulse phase (about 0.6 to 1).
fn pulse_light(kind: Drifter, phase: f32) -> f32 {
    match kind {
        // Brightest just as the bell closes.
        Drifter::Jelly => 0.7 + 0.3 * contraction(phase),
        Drifter::Wisp => 0.8 + 0.2 * (phase * TAU).sin(),
    }
}

/// How closed a jelly's bell is (0 open .. 1 closed) at a pulse phase: a
/// quick squeeze in the first third, a slow relax after.
fn contraction(phase: f32) -> f32 {
    if phase < 0.3 {
        (phase / 0.3 * PI * 0.5).sin()
    } else {
        let t = (phase - 0.3) / 0.7;
        (1.0 - t) * (1.0 - t)
    }
}

/// Keeps a drifter in its box and out of the rock: returns the steering
/// push, and counts a turn-back.
fn keep_in(
    swarm: &Swarm,
    pos: Vec3,
    ahead: Vec3,
    air: &dyn Fn(Vec3) -> bool,
    turned: &mut u64,
) -> (Vec3, bool) {
    let rel = (pos - swarm.home) / swarm.reach;
    let mut push = Vec3::ZERO;
    for (i, r) in rel.to_array().iter().enumerate() {
        if r.abs() > 0.8 {
            let mut v = Vec3::ZERO;
            v[i] = -r.signum() * (r.abs() - 0.8) * 2.0;
            push += v;
        }
    }
    let blocked = !air(ahead);
    if blocked {
        *turned += 1;
        push += (swarm.home - pos).normalize_or_zero() * 1.5;
    }
    (push, blocked)
}

fn shy(pos: Vec3, movers: &[Vec3], within: f32) -> Vec3 {
    let mut push = Vec3::ZERO;
    for m in movers {
        // Movers are feet: they shy from the body, a metre up.
        let d = pos - (*m + Vec3::Y);
        let l = d.length();
        if l < within && l > 1e-3 {
            push += d / l * (within - l) / within;
        }
    }
    push
}

fn step_jellies(
    s: &mut SwarmState,
    air: &dyn Fn(Vec3) -> bool,
    movers: &[Vec3],
    dt: f32,
    turned: &mut u64,
) {
    let swarm = &s.swarm;
    let size = swarm.look.size_m;
    for o in &mut s.ones {
        let before = o.phase;
        o.phase = (o.phase + dt / o.period).fract();
        let squeezing = o.phase < 0.3 && before <= o.phase;
        // Swim along the bell's axis, leaning toward its heading.
        let heading = Vec3::new(o.yaw.sin(), 0.0, o.yaw.cos());
        let axis = (Vec3::Y * 1.0 + heading * 0.45).normalize();
        let mut acc = Vec3::new(0.0, -0.06, 0.0);
        if squeezing {
            acc += axis * 0.9 * (o.phase / 0.3 * PI).sin();
        }
        let radius = size * o.scale * 0.6;
        let ahead = o.pos + o.vel * 1.2 + o.vel.normalize_or_zero() * radius;
        let (push, blocked) = keep_in(swarm, o.pos, ahead, air, turned);
        acc += push * 0.6 + shy(o.pos, movers, 2.5) * 0.8;
        if blocked {
            // Turn its heading toward home.
            let to = swarm.home - o.pos;
            o.yaw = to.x.atan2(to.z);
            o.vel *= 0.5;
        } else {
            o.yaw += s.rng.range(-0.5, 0.5) * dt;
        }
        o.vel += acc * dt;
        o.vel *= (1.0 - 0.9 * dt).max(0.0);
        let next = o.pos + o.vel * dt;
        if air(next) {
            o.pos = next;
        } else {
            o.vel = -o.vel * 0.3;
        }
    }
}

fn step_wisps(
    s: &mut SwarmState,
    air: &dyn Fn(Vec3) -> bool,
    movers: &[Vec3],
    dt: f32,
    turned: &mut u64,
) {
    let swarm = s.swarm.clone();
    // The leader's errand: someone came near, so it drifts to the alcove.
    let near = movers.iter().any(|m| m.distance(swarm.home) < 7.0);
    if let Some(to) = swarm.lead_to {
        if near && !s.led && s.leading <= 0.0 {
            s.leading = 25.0;
            s.led = true;
            if let Some(o) = s.ones.first_mut() {
                o.target = to;
                o.wait = 0.0;
            }
        }
        if !near && s.leading <= 0.0 {
            s.led = false;
        }
    }
    s.leading = (s.leading - dt).max(0.0);
    for (i, o) in s.ones.iter_mut().enumerate() {
        o.phase = (o.phase + dt / o.period).fract();
        let leader = i == 0 && s.leading > 0.0;
        o.wait -= dt;
        if !leader && (o.wait <= 0.0 || o.pos.distance(o.target) < 0.3) {
            // A new spot to drift to, in open air.
            for _ in 0..4 {
                let t = swarm.home
                    + Vec3::new(
                        s.rng.range(-0.8, 0.8) * swarm.reach.x,
                        s.rng.range(-0.6, 0.6) * swarm.reach.y,
                        s.rng.range(-0.8, 0.8) * swarm.reach.z,
                    );
                if air(t) {
                    o.target = t;
                    break;
                }
            }
            o.wait = s.rng.range(3.0, 7.0);
        }
        let to = o.target - o.pos;
        let speed = if leader { 1.1 } else { 0.45 };
        let want = to.normalize_or_zero() * speed * (to.length() / 1.5).min(1.0);
        let mut acc = (want - o.vel) * 1.2;
        acc.y += (o.phase * TAU).cos() * 0.18;
        let ahead = o.pos + o.vel * 0.8;
        let (push, blocked) = if leader {
            // The leader may leave the box, but not into rock.
            let b = !air(ahead);
            if b {
                *turned += 1;
            }
            (Vec3::ZERO, b)
        } else {
            keep_in(&swarm, o.pos, ahead, air, turned)
        };
        acc += push + shy(o.pos, movers, if leader { 1.2 } else { 3.0 }) * 2.0;
        if blocked {
            o.vel *= 0.3;
            if !leader {
                o.target = swarm.home;
            }
        }
        o.vel += acc * dt;
        o.vel *= (1.0 - 0.6 * dt).max(0.0);
        let next = o.pos + o.vel * dt;
        if air(next) {
            o.pos = next;
        }
    }
    if s.leading <= 0.0 && swarm.lead_to.is_some() {
        if let Some(o) = s.ones.first_mut() {
            if swarm.lead_to.is_some_and(|t| o.target == t) {
                o.target = swarm.home;
            }
        }
    }
}

// ---------------------------------------------------------------- meshes

/// A unit jelly (bell 1 m across, top at y 0.35) in pulse frame `f`.
fn jelly_mesh(look: &LivingLook, f: usize) -> EngineResult<Mesh> {
    let phase = f as f32 / JELLY_FRAMES as f32;
    let c = contraction(phase);
    let mut m = Mesh::new();
    let (rings, segs) = (7usize, 18usize);
    // Bell: a lathe, narrower and taller when closed; drawn on both sides.
    let bell = |t: f32| -> (f32, f32) {
        let th = t * PI * 0.5 * 1.08;
        let r = 0.5 * th.sin() * (1.0 - 0.22 * c);
        let y = 0.35 * th.cos() * (1.0 + 0.25 * c) - 0.05 * c;
        (r, y)
    };
    let skin = |t: f32| {
        // Clear in the crown, denser at the rim; dim, so the heart's glow
        // shows through it.
        let a = 0.16 + 0.3 * t;
        look.skin.lerp(rgb(0, 0, 0), 0.55 - 0.25 * t).with_alpha(a)
    };
    let mut grid = vec![];
    for j in 0..=rings {
        let t = j as f32 / rings as f32;
        let (r, y) = bell(t);
        let mut row = vec![];
        for k in 0..segs {
            let a = k as f32 / segs as f32 * TAU;
            // Eight gentle lobes round the rim.
            let lobe = 1.0 + 0.04 * t * (a * 8.0).cos();
            let p = Vec3::new(a.cos() * r * lobe, y, a.sin() * r * lobe);
            row.push(p);
        }
        grid.push((row, skin(t)));
    }
    for j in 0..rings {
        for k in 0..segs {
            let k2 = (k + 1) % segs;
            let (r0, c0) = &grid[j];
            let (r1, c1) = &grid[j + 1];
            let q = [r0[k], r0[k2], r1[k2], r1[k]];
            let cs = [*c0, *c0, *c1, *c1];
            for outside in [true, false] {
                let ids = [
                    point(&mut m, q[0], cs[0])?,
                    point(&mut m, q[1], cs[1])?,
                    point(&mut m, q[2], cs[2])?,
                    point(&mut m, q[3], cs[3])?,
                ];
                if outside {
                    m.add_quad(ids[0], ids[3], ids[2], ids[1])?;
                } else {
                    m.add_quad(ids[0], ids[1], ids[2], ids[3])?;
                }
            }
        }
    }
    // The glowing heart: four lobes under the crown.
    let heart = look.core;
    for k in 0..4 {
        let a = k as f32 / 4.0 * TAU + 0.4;
        let at = Vec3::new(a.cos() * 0.09, 0.2 + 0.03 * c, a.sin() * 0.09);
        octahedron(&mut m, at, 0.07, heart)?;
    }
    octahedron(&mut m, Vec3::new(0.0, 0.24, 0.0), 0.06, heart)?;
    // Oral arms: four frilled ribbons from the middle.
    let arm = look
        .core
        .lerp(look.skin, 0.5)
        .lerp(rgb(0, 0, 0), 0.3)
        .with_alpha(0.5);
    for k in 0..4 {
        let a = k as f32 / 4.0 * TAU;
        let dir = Vec3::new(a.cos(), 0.0, a.sin());
        let path: Vec<Vec3> = (0..=8)
            .map(|i| {
                let s = i as f32 / 8.0;
                let sway = 0.05 * s * ((s * 5.0 - phase * TAU) + a).sin();
                Vec3::new(0.0, 0.12 - s * 0.7 * (1.0 - 0.2 * c), 0.0)
                    + dir * (0.03 + s * 0.06 + sway)
            })
            .collect();
        ribbon(&mut m, &path, 0.05, arm)?;
    }
    // Tentacles from the rim: thin, long, trailing; pulled up when closed.
    let tent = look.skin.lerp(rgb(0, 0, 0), 0.35).with_alpha(0.4);
    let n = 14;
    let (rim_r, rim_y) = bell(1.0);
    for k in 0..n {
        let a = k as f32 / n as f32 * TAU;
        let dir = Vec3::new(a.cos(), 0.0, a.sin());
        let len = 1.1 + 0.35 * ((k * 7 % 5) as f32 / 4.0);
        let path: Vec<Vec3> = (0..=9)
            .map(|i| {
                let s = i as f32 / 9.0;
                let wave = (s * 4.0 - phase * TAU + k as f32).sin();
                let side = Vec3::new(-dir.z, 0.0, dir.x);
                dir * (rim_r * (1.0 - 0.15 * s) + 0.05 * s * c)
                    + Vec3::Y * (rim_y - s * len * (1.0 - 0.25 * c))
                    + side * wave * 0.06 * s
            })
            .collect();
        ribbon(&mut m, &path, 0.012, tent)?;
    }
    m.set_surface_material(SurfaceMaterial {
        emission: look.glow,
        roughness: 0.15,
        ..SurfaceMaterial::DEFAULT
    });
    Ok(m)
}

/// A unit wisp (halo 1 m across).
fn wisp_mesh(look: &LivingLook) -> EngineResult<Mesh> {
    let mut m = Mesh::ball(Vec3::ZERO, 0.08, look.core.lerp(rgb(255, 255, 255), 0.5))?;
    m.append_translated(
        &Mesh::ball(Vec3::ZERO, 0.2, look.skin.with_alpha(0.28))?,
        Vec3::ZERO,
    )?;
    m.append_translated(
        &Mesh::ball(Vec3::ZERO, 0.5, look.skin.with_alpha(0.07))?,
        Vec3::ZERO,
    )?;
    m.set_surface_material(SurfaceMaterial {
        emission: look.glow,
        ..SurfaceMaterial::DEFAULT
    });
    Ok(m)
}

fn point(m: &mut Mesh, p: Vec3, c: Color) -> EngineResult<crate::mesh::PointId> {
    let id = m.add_point(p)?;
    m.set_point_color(id, c)?;
    Ok(id)
}

/// A small eight-faced gem: a cheap glowing speck.
fn octahedron(m: &mut Mesh, at: Vec3, r: f32, c: Color) -> EngineResult<()> {
    let v = [
        Vec3::X,
        Vec3::Z,
        Vec3::NEG_X,
        Vec3::NEG_Z,
        Vec3::Y,
        Vec3::NEG_Y,
    ];
    for k in 0..4 {
        let (a, b) = (v[k], v[(k + 1) % 4]);
        for (tip, up) in [(v[4], true), (v[5], false)] {
            let ids = [
                point(m, at + a * r, c)?,
                point(m, at + b * r, c)?,
                point(m, at + tip * r, c)?,
            ];
            if up {
                m.add_triangle(ids[0], ids[2], ids[1])?;
            } else {
                m.add_triangle(ids[0], ids[1], ids[2])?;
            }
        }
    }
    Ok(())
}

/// A ribbon along `path`, `width` wide, as two crossed strips seen from both
/// sides (so it reads from every angle).
fn ribbon(m: &mut Mesh, path: &[Vec3], width: f32, c: Color) -> EngineResult<()> {
    for strip in 0..2 {
        for i in 0..path.len() - 1 {
            let (a, b) = (path[i], path[i + 1]);
            let along = (b - a).normalize_or_zero();
            let base = if strip == 0 { Vec3::X } else { Vec3::Z };
            let side = (base - along * base.dot(along)).normalize_or_zero();
            let taper = |t: usize| width * (1.0 - 0.7 * t as f32 / path.len() as f32);
            let q = [
                a - side * taper(i),
                a + side * taper(i),
                b + side * taper(i + 1),
                b - side * taper(i + 1),
            ];
            for front in [true, false] {
                let ids = [
                    point(m, q[0], c)?,
                    point(m, q[1], c)?,
                    point(m, q[2], c)?,
                    point(m, q[3], c)?,
                ];
                if front {
                    m.add_quad(ids[0], ids[1], ids[2], ids[3])?;
                } else {
                    m.add_quad(ids[0], ids[3], ids[2], ids[1])?;
                }
            }
        }
    }
    Ok(())
}

/// A silk thread hanging straight down from `top`.
fn strand(m: &mut Mesh, top: Vec3, len: f32, width: f32, c: Color) -> EngineResult<()> {
    ribbon(m, &[top, top - Vec3::Y * len], width, c)
}

/// splitmix64, so a seed gives the same swarm everywhere.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f()
    }
    fn disc(&mut self) -> (f32, f32) {
        let a = self.f() * TAU;
        let r = self.f().sqrt();
        (a.cos() * r, a.sin() * r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Drifters never leave the open air they are given (a cave's rock).
    #[test]
    #[ignore = "full"]
    fn drifters_stay_in_the_air() {
        let home = Vec3::new(0.0, 2.0, 0.0);
        // A cave: a ball of air 4 m across.
        let air = |p: Vec3| p.distance(home) < 4.0;
        for kind in [Drifter::Jelly, Drifter::Wisp] {
            let swarm = Swarm::new(kind, home)
                .reach(Vec3::new(5.0, 3.0, 5.0))
                .count(12)
                .seed(7);
            let mut s = SwarmState {
                id: LivingId(1),
                ones: vec![],
                ents: vec![],
                awake: true,
                rng: Rng::new(3),
                leading: 0.0,
                led: false,
                swarm: swarm.clone(),
            };
            let mut rng = Rng::new(9);
            for _ in 0..12 {
                let (x, z) = rng.disc();
                let pos = home + Vec3::new(x, 0.0, z) * 2.0;
                s.ones.push(One {
                    pos,
                    vel: Vec3::ZERO,
                    yaw: 0.0,
                    phase: rng.f(),
                    period: 3.0,
                    scale: 1.0,
                    target: pos,
                    wait: 0.0,
                    lamp: None,
                    trail: None,
                });
            }
            let mut turned = 0;
            for _ in 0..600 {
                match kind {
                    Drifter::Jelly => step_jellies(&mut s, &air, &[], 1.0 / 30.0, &mut turned),
                    Drifter::Wisp => step_wisps(&mut s, &air, &[], 1.0 / 30.0, &mut turned),
                }
                assert!(s.ones.iter().all(|o| air(o.pos)), "{kind:?} left the air");
            }
            let moved = s.ones.iter().map(|o| o.vel.length()).sum::<f32>();
            assert!(moved > 0.0, "{kind:?} never moved");
        }
    }
}
