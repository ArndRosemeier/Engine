//! Exhaust plumes: what streams out of a ship's engine, a rocket, a
//! thruster or a gas torch ([`Plume`]).
//!
//! A plume is light, not smoke: a thin bright core with standing shock
//! diamonds in it, wrapped in a wide faint sheath that spreads and fades.
//! One number drives it while the game runs, its [`Plume::throttle`]: the
//! jet grows out of the nozzle, brightens and lights what stands round it.
//! It may be a metre long or ten kilometres. However far off it is, it
//! stays a clean fine line and never breaks up into flickering dots.
//!
//! ```no_run
//! # use engine::prelude::*;
//! # fn f(world: &mut World, ship: EntityId) -> EngineResult<()> {
//! // In the ship's own metres: the mouth of the nozzle, and which way out.
//! let main = world.plumes_mut().spawn_on(
//!     ship, Plume::drive((0.0, 0.0, -40.0), Vec3::NEG_Z, 3.0))?;
//! // Every frame: how hard it burns.
//! if let Some(p) = world.plumes_mut().get_mut(main) {
//!     p.throttle = 0.8;
//! }
//! # Ok(()) }
//! ```
use crate::lamps::Lamp;
use crate::portal::SpaceId;
use crate::world::EntityId;
use crate::{Color, EngineError, EngineResult};
use glam::{Mat4, Vec3};

/// Most plumes at once.
pub const MAX_PLUMES: usize = 256;

/// The jet of one nozzle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plume {
    /// The middle of the nozzle's mouth: in the world, or in the metres of
    /// the entity it rides on ([`Plumes::spawn_on`]).
    pub position: Vec3,
    /// Which way the jet streams (any length but zero).
    pub direction: Vec3,
    /// Radius of the nozzle's mouth, metres.
    pub radius: f32,
    /// How far the jet reaches at full throttle, metres.
    pub length: f32,
    /// How hard the engine burns: 0 is off, 1 full.
    pub throttle: f32,
    /// The colour of the core. Where it is bright it burns out to white.
    pub core: Color,
    /// The colour of the sheath round it.
    pub sheath: Color,
    /// Light the core gives off at full throttle, in linear light like
    /// emission: bloom starts around 1, a ship's drive is 4 to 12.
    pub brightness: f32,
    /// How bright the sheath is beside the core (0 none).
    pub sheath_strength: f32,
    /// How thick the core is, as a share of the mouth's radius.
    pub core_width: f32,
    /// Degrees by which the sheath widens to each side. In empty space a
    /// jet spreads wide (8 to 30), in thick air it hardly does (1 to 4).
    pub spread_deg: f32,
    /// How clearly shock diamonds stand in the core (0 none, 1 plain).
    pub diamonds: f32,
    /// From one diamond to the next, in radii of the mouth.
    pub diamond_spacing: f32,
    /// How the jet trembles and streaks: 0 a steady beam, 1 a wild flame.
    pub flicker: f32,
    /// How fast the streaks run along the jet, in its radii a second.
    pub speed: f32,
    /// How brightly it lights what stands round the nozzle at full
    /// throttle, on the scale of the sun's brightness (a midday sun is
    /// about 3) one mouth's width away. 0 makes no lamp.
    pub light: f32,
    /// Whether that light throws shadows (see [`Lamp::shadows`]). Without
    /// them it also reaches through thin walls near the nozzle.
    pub shadows: bool,
    /// Sets apart plumes that look alike.
    pub seed: u32,
}

impl Plume {
    /// A ship's drive in empty space: a long blue-white core with standing
    /// diamonds in a violet sheath.
    pub fn drive(position: impl Into<Vec3>, direction: impl Into<Vec3>, radius: f32) -> Self {
        Self {
            position: position.into(),
            direction: direction.into(),
            radius,
            length: radius * 40.0,
            throttle: 1.0,
            core: Color::rgb(150, 188, 255),
            sheath: Color::rgb(120, 112, 255),
            brightness: 6.0,
            sheath_strength: 0.035,
            core_width: 0.055,
            spread_deg: 1.7,
            diamonds: 0.8,
            diamond_spacing: 3.2,
            flicker: 0.4,
            speed: 14.0,
            light: 3.5,
            shadows: false,
            seed: 1,
        }
    }

    /// A small thruster that turns or stops a ship: a short faint fan of
    /// cold gas.
    pub fn thruster(position: impl Into<Vec3>, direction: impl Into<Vec3>, radius: f32) -> Self {
        Self {
            length: radius * 22.0,
            core: Color::rgb(214, 226, 255),
            sheath: Color::rgb(170, 192, 255),
            brightness: 0.8,
            sheath_strength: 0.4,
            core_width: 0.4,
            spread_deg: 14.0,
            diamonds: 0.0,
            flicker: 0.6,
            speed: 30.0,
            light: 1.5,
            ..Self::drive(position, direction, radius)
        }
    }

    /// A rocket climbing through air: a yellow-white flame that hardly
    /// spreads, with an orange edge.
    pub fn rocket(position: impl Into<Vec3>, direction: impl Into<Vec3>, radius: f32) -> Self {
        Self {
            length: radius * 24.0,
            core: Color::rgb(255, 214, 150),
            sheath: Color::rgb(255, 118, 36),
            brightness: 9.0,
            sheath_strength: 0.12,
            core_width: 0.42,
            spread_deg: 1.8,
            diamonds: 0.6,
            diamond_spacing: 2.6,
            flicker: 0.7,
            speed: 20.0,
            light: 6.0,
            ..Self::drive(position, direction, radius)
        }
    }

    pub fn length(mut self, metres: f32) -> Self {
        self.length = metres;
        self
    }
    pub fn throttle(mut self, v: f32) -> Self {
        self.throttle = v;
        self
    }
    /// The colours of the core and of the sheath.
    pub fn colors(mut self, core: Color, sheath: Color) -> Self {
        self.core = core;
        self.sheath = sheath;
        self
    }
    pub fn brightness(mut self, v: f32) -> Self {
        self.brightness = v;
        self
    }
    pub fn sheath_strength(mut self, v: f32) -> Self {
        self.sheath_strength = v;
        self
    }
    pub fn core_width(mut self, share: f32) -> Self {
        self.core_width = share;
        self
    }
    pub fn spread_deg(mut self, v: f32) -> Self {
        self.spread_deg = v;
        self
    }
    /// How clear the shock diamonds are and how many radii apart they stand.
    pub fn diamonds(mut self, strength: f32, spacing: f32) -> Self {
        self.diamonds = strength;
        self.diamond_spacing = spacing;
        self
    }
    pub fn flicker(mut self, v: f32) -> Self {
        self.flicker = v;
        self
    }
    pub fn light(mut self, v: f32) -> Self {
        self.light = v;
        self
    }
    pub fn shadows(mut self, on: bool) -> Self {
        self.shadows = on;
        self
    }
    pub fn seed(mut self, v: u32) -> Self {
        self.seed = v;
        self
    }

    /// How far the jet reaches at its present throttle, metres.
    pub fn reach(&self) -> f32 {
        self.length * (0.2 + 0.8 * self.throttle)
    }

    /// The jet as `m` carries it (its scale included).
    pub(crate) fn carried(&self, m: Mat4) -> Self {
        let way = m.transform_vector3(self.direction.normalize_or(Vec3::Z));
        let scale = way.length();
        Self {
            position: m.transform_point3(self.position),
            direction: way,
            radius: self.radius * scale,
            length: self.length * scale,
            ..*self
        }
    }

    /// The lamp that lights the stern, if the plume makes one.
    pub(crate) fn lamp(&self) -> Option<Lamp> {
        let strength = self.light * self.throttle;
        if strength <= 0.0 {
            return None;
        }
        // Behind the mouth, so the light falls back on the ship. Its colour
        // is mostly the core's, with some of the sheath's.
        let away = self.radius * 2.2;
        let at = self.position + self.direction.normalize_or(Vec3::Z) * away;
        let color = self.core.lerp(self.sheath, 0.35);
        let near = 2.0 * self.radius;
        let range = (self.radius * 26.0).clamp(0.1, 1000.0);
        let lamp = Lamp::point(at, color, strength * near * near, range);
        let lamp = lamp.shadows(self.shadows).flicker(self.flicker * 0.25);
        lamp.validate().ok().map(|()| lamp)
    }

    pub fn validate(&self) -> EngineResult<()> {
        let bad = |what: String| Err(EngineError::InvalidValue(format!("plume {what}")));
        if !self.position.is_finite() || !self.direction.is_finite() {
            return bad("position and direction must be finite".into());
        }
        if self.direction.length_squared() < 1e-12 {
            return bad("direction must not be zero".into());
        }
        for (name, v, least, most) in [
            ("radius", self.radius, 0.001, 10_000.0),
            ("length", self.length, 0.001, 1.0e6),
            ("throttle", self.throttle, 0.0, 1.0),
            ("brightness", self.brightness, 0.0, 10_000.0),
            ("sheath_strength", self.sheath_strength, 0.0, 10.0),
            ("core_width", self.core_width, 0.01, 1.0),
            ("spread_deg", self.spread_deg, 0.0, 60.0),
            ("diamonds", self.diamonds, 0.0, 1.0),
            ("diamond_spacing", self.diamond_spacing, 0.5, 100.0),
            ("flicker", self.flicker, 0.0, 1.0),
            ("speed", self.speed, 0.0, 1000.0),
            ("light", self.light, 0.0, 1000.0),
        ] {
            if !(least..=most).contains(&v) {
                return bad(format!("{name} must be {least} to {most}, got {v}"));
            }
        }
        Ok(())
    }
}

/// A plume made with [`Plumes::spawn`] or [`Plumes::spawn_on`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PlumeId(u64);

impl PlumeId {
    pub(crate) fn raw(self) -> u64 {
        self.0
    }
}

/// Where a plume is told.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum PlumeBase {
    World(SpaceId),
    Entity(EntityId),
}

/// The world's plumes (`World::plumes_mut`).
#[derive(Debug, Default)]
pub struct Plumes {
    items: Vec<(PlumeId, Plume, PlumeBase)>,
    next: u64,
}

impl Plumes {
    /// A plume at a place in the world.
    pub fn spawn(&mut self, plume: Plume) -> EngineResult<PlumeId> {
        self.spawn_in(SpaceId::DEFAULT, plume)
    }

    /// [`Self::spawn`] in `space`.
    pub fn spawn_in(&mut self, space: SpaceId, plume: Plume) -> EngineResult<PlumeId> {
        self.add(plume, PlumeBase::World(space))
    }

    /// A plume that rides on `entity`, its place and direction told in the
    /// entity's own frame. It goes with the entity, hides with it and ends
    /// with it. On an entity that is not there it shows nothing.
    pub fn spawn_on(&mut self, entity: EntityId, plume: Plume) -> EngineResult<PlumeId> {
        self.add(plume, PlumeBase::Entity(entity))
    }

    fn add(&mut self, plume: Plume, base: PlumeBase) -> EngineResult<PlumeId> {
        plume.validate()?;
        if self.items.len() >= MAX_PLUMES {
            return Err(EngineError::ResourceLimit(format!(
                "at most {MAX_PLUMES} plumes at once: remove those no longer needed"
            )));
        }
        self.next += 1;
        let id = PlumeId(self.next);
        self.items.push((id, plume, base));
        Ok(id)
    }

    /// Change a plume in place. Values are checked when it is drawn: a bad
    /// one hides it for that frame.
    pub fn get_mut(&mut self, id: PlumeId) -> Option<&mut Plume> {
        (self.items.iter_mut())
            .find(|(i, _, _)| *i == id)
            .map(|(_, p, _)| p)
    }

    pub fn get(&self, id: PlumeId) -> Option<&Plume> {
        (self.items.iter())
            .find(|(i, _, _)| *i == id)
            .map(|(_, p, _)| p)
    }

    pub fn remove(&mut self, id: PlumeId) -> bool {
        let before = self.items.len();
        self.items.retain(|(i, _, _)| *i != id);
        before != self.items.len()
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// `entity` is gone, and its plumes with it.
    pub(crate) fn remove_on(&mut self, entity: EntityId) {
        self.items
            .retain(|(_, _, b)| *b != PlumeBase::Entity(entity));
    }

    /// Every plume that burns and is sound.
    pub(crate) fn burning(&self) -> impl Iterator<Item = (PlumeId, &Plume, PlumeBase)> {
        (self.items.iter())
            .map(|(id, p, b)| (*id, p, *b))
            .filter(|(_, p, _)| p.throttle > 0.0 && p.validate().is_ok())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn a_plume_rides_on_its_ship_and_goes_with_it() {
        let mut world = World::new();
        let ship = world.spawn(Shape::box_at((0., 0., 0.), (1., 1., 1.), Color::WHITE).unwrap());
        let turned = Place::new(10.0, 0.0, 0.0)
            .with_yaw_deg(90.0)
            .with_scale(2.0);
        world.set_place(ship, turned).unwrap();
        let jet = Plume::drive((0.0, 0.0, -1.0), Vec3::NEG_Z, 0.5);
        let id = world.plumes_mut().spawn_on(ship, jet).unwrap();
        let shown = |w: &World| w.plumes_shown().map(|(_, p, _)| p).collect::<Vec<_>>();
        let p = shown(&world)[0];
        assert!((p.position - Vec3::new(8.0, 0.0, 0.0)).length() < 1e-4);
        assert!((p.direction.normalize() - Vec3::NEG_X).length() < 1e-4);
        assert!((p.radius - 1.0).abs() < 1e-4 && p.lamp().is_some());
        world.set_unseen(ship, true).unwrap();
        assert!(shown(&world).is_empty(), "hidden with its ship");
        world.set_unseen(ship, false).unwrap();
        // A dead engine shows nothing, nor does a broken number.
        for throttle in [0.0, f32::NAN] {
            world.plumes_mut().get_mut(id).unwrap().throttle = throttle;
            assert!(shown(&world).is_empty());
        }
        world.despawn(ship);
        assert!(world.plumes().is_empty());
        assert!(world.plumes_mut().spawn(jet.length(-1.0)).is_err());
    }

    #[test]
    fn throttle_drives_reach_and_light() {
        let full = Plume::drive(Vec3::ZERO, Vec3::Z, 2.0);
        let low = full.throttle(0.2);
        assert!(low.reach() < full.reach() * 0.5);
        let (a, b) = (full.lamp().unwrap(), low.lamp().unwrap());
        assert!(b.intensity < a.intensity * 0.3);
        assert!(full.light(0.0).lamp().is_none());
        for p in [
            Plume::thruster(Vec3::ZERO, Vec3::X, 0.2),
            Plume::rocket(Vec3::ZERO, Vec3::X, 1.0),
        ] {
            p.validate().unwrap();
        }
    }
}
