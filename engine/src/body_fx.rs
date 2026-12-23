//! Looks that grow on a body: frost rime, charred skin with glowing cracks,
//! shadow veins, holy light (like Unreal's overlay materials), and the veil
//! of an invisible body: glass that bends what is behind it.
//!
//! A [`BodyFx`] draws a thin shell over an animated entity's own mesh, in
//! the same pose, every frame. Its pattern lives on the body (it moves with
//! the skin as the creature walks), and `amount` grows it: frost spreads
//! from the tops and the cold side, veins creep outward, char crusts over.
//! The shell is lit like the scene, so rime sparkles in the sun and char is
//! dark where no light falls, while the glowing parts (embers in the cracks,
//! the pulse in a vein, holy filigree) add their own light.
//!
//! ```no_run
//! # use engine::prelude::*;
//! # fn f(world: &mut World, deer: EntityId) -> EngineResult<()> {
//! let frost = world.body_fx_mut().spawn(BodyFx::frost(deer).amount(0.2))?;
//! // Every frame: let it creep further.
//! if let Some(f) = world.body_fx_mut().get_mut(frost) {
//!     f.amount = 0.8;
//! }
//! world.body_fx_mut().remove(frost);
//! # Ok(()) }
//! ```
use crate::{Color, EngineError, EngineResult, EntityId};

/// Most body looks at once.
pub const MAX_BODY_FX: usize = 64;

/// What grows on the body.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BodyLook {
    /// Ice rime: white-blue crystal crust, thickest on the tops, glinting
    /// in the light; a faint cold glow at grazing angles.
    Frost,
    /// Burnt: a black, cracked crust with embers glowing in the cracks.
    Char,
    /// Dark veins creeping under the skin, a pulse of `color` running
    /// through them (shadow curses, poison, corruption).
    Veins,
    /// Light on the body: a golden rim and a fine filigree of light
    /// drifting over it (blessings, holy shields, heals).
    Holy,
    /// A soft rim of `color` around the body (marks, auras, highlights).
    Glow,
    /// Unseen (invisibility, hiding): from `amount` 0.5 on the body itself
    /// is not drawn (nor its shadow), and a glassy shell in its shape bends
    /// the scene behind it, with a faint rim of `color` at its edges and a
    /// slow ripple running up it. Below 0.5 the shell shimmers over the
    /// still visible body, so a fade in turns the body to glass. Things
    /// held or worn as separate entities: [`crate::World::set_unseen`].
    Veil,
    /// A ghost: the body itself is not drawn (nor its shadow). In its place
    /// stands the same shape in light and thin air, lit softly, brightest at
    /// its edges, with slow currents running through it. It hides
    /// [`BodyFx::density`] of what is behind it, and from [`BodyFx::fray`]
    /// metres above its feet downwards it frays into drifting wisps.
    /// `amount` fades it in and out.
    Ghost,
}

/// From this amount on a [`BodyLook::Veil`] hides the body it is on.
pub const VEIL_HIDES_AT: f32 = 0.5;

/// One look on one animated entity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyFx {
    pub entity: EntityId,
    pub look: BodyLook,
    /// How far it has grown over the body: 0 nothing, 1 all over.
    pub amount: f32,
    /// The look's colour: the glow in cracks, veins, filigree and rims.
    pub color: Color,
    /// Brightness of the glowing parts, in linear light (bloom starts
    /// around 1).
    pub glow: f32,
    /// Varies the pattern between bodies.
    pub seed: u32,
    /// [`BodyLook::Ghost`]: how much of what is behind one layer of it is
    /// hidden, 0 (light only) to 1.
    pub density: f32,
    /// [`BodyLook::Ghost`]: the height above its feet (metres, in the bind
    /// pose) below which it frays into wisps; 0 for a ghost whole to the hem.
    pub fray: f32,
}

impl BodyFx {
    fn base(entity: EntityId, look: BodyLook, color: Color, glow: f32) -> Self {
        Self {
            entity,
            look,
            amount: 1.0,
            color,
            glow,
            seed: 1,
            density: 0.0,
            fray: 0.0,
        }
    }
    /// White-blue rime crystals.
    pub fn frost(entity: EntityId) -> Self {
        Self::base(entity, BodyLook::Frost, Color::rgb(150, 205, 255), 0.6)
    }
    /// Black crust with ember cracks.
    pub fn char(entity: EntityId) -> Self {
        Self::base(entity, BodyLook::Char, Color::rgb(255, 110, 30), 4.0)
    }
    /// Creeping veins pulsing with `color`.
    pub fn veins(entity: EntityId, color: Color) -> Self {
        Self::base(entity, BodyLook::Veins, color, 2.5)
    }
    /// Golden light on the body.
    pub fn holy(entity: EntityId) -> Self {
        Self::base(entity, BodyLook::Holy, Color::rgb(255, 214, 140), 1.4)
    }
    /// A rim of `color`.
    pub fn glow(entity: EntityId, color: Color) -> Self {
        Self::base(entity, BodyLook::Glow, color, 1.5)
    }
    /// The body turns to bending glass (see [`BodyLook::Veil`]).
    pub fn veil(entity: EntityId) -> Self {
        Self::base(entity, BodyLook::Veil, Color::rgb(170, 215, 255), 0.35)
    }
    /// A ghost of `color`, frayed below its knees (see [`BodyLook::Ghost`]).
    pub fn ghost(entity: EntityId, color: Color) -> Self {
        Self {
            density: 0.35,
            fray: 0.7,
            ..Self::base(entity, BodyLook::Ghost, color, 0.6)
        }
    }
    pub fn density(mut self, v: f32) -> Self {
        self.density = v;
        self
    }
    pub fn fray(mut self, v: f32) -> Self {
        self.fray = v;
        self
    }
    pub fn amount(mut self, v: f32) -> Self {
        self.amount = v;
        self
    }
    pub fn color(mut self, c: Color) -> Self {
        self.color = c;
        self
    }
    pub fn with_glow(mut self, v: f32) -> Self {
        self.glow = v;
        self
    }
    pub fn seed(mut self, v: u32) -> Self {
        self.seed = v;
        self
    }

    pub fn validate(&self) -> EngineResult<()> {
        if !(self.amount.is_finite() && (0.0..=1.0).contains(&self.amount)) {
            return Err(EngineError::InvalidValue(format!(
                "body fx amount must be 0 to 1, got {}",
                self.amount
            )));
        }
        if !(self.glow.is_finite() && self.glow >= 0.0) {
            return Err(EngineError::InvalidValue(format!(
                "body fx glow must be 0 or more, got {}",
                self.glow
            )));
        }
        if !(self.density.is_finite() && (0.0..=1.0).contains(&self.density)) {
            return Err(EngineError::InvalidValue(format!(
                "body fx density must be 0 to 1, got {}",
                self.density
            )));
        }
        if !(self.fray.is_finite() && self.fray >= 0.0) {
            return Err(EngineError::InvalidValue(format!(
                "body fx fray must be 0 or more, got {}",
                self.fray
            )));
        }
        Ok(())
    }
}

/// A look made with [`BodyFxs::spawn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BodyFxId(u64);

/// The world's body looks (`World::body_fx_mut`). A look on an entity
/// that is gone, or is not animated, draws nothing.
#[derive(Debug, Default)]
pub struct BodyFxs {
    items: Vec<(BodyFxId, BodyFx)>,
    next: u64,
}

impl BodyFxs {
    pub fn spawn(&mut self, fx: BodyFx) -> EngineResult<BodyFxId> {
        fx.validate()?;
        if self.items.len() >= MAX_BODY_FX {
            return Err(EngineError::ResourceLimit(format!(
                "at most {MAX_BODY_FX} body looks at once: remove finished ones"
            )));
        }
        self.next += 1;
        let id = BodyFxId(self.next);
        self.items.push((id, fx));
        Ok(id)
    }

    /// Change a look in place. Values are checked when it is drawn: a bad
    /// one hides the look for that frame.
    pub fn get_mut(&mut self, id: BodyFxId) -> Option<&mut BodyFx> {
        self.items
            .iter_mut()
            .find(|(i, _)| *i == id)
            .map(|(_, v)| v)
    }

    pub fn get(&self, id: BodyFxId) -> Option<&BodyFx> {
        self.items.iter().find(|(i, _)| *i == id).map(|(_, v)| v)
    }

    pub fn remove(&mut self, id: BodyFxId) -> bool {
        let before = self.items.len();
        self.items.retain(|(i, _)| *i != id);
        before != self.items.len()
    }

    /// Remove every look on `entity` (when it dies or is despawned).
    pub fn remove_on(&mut self, entity: EntityId) {
        self.items.retain(|(_, v)| v.entity != entity);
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

    /// The bodies that are not drawn themselves now: under a
    /// [`BodyLook::Veil`], or a [`BodyLook::Ghost`] (also while that is
    /// faded out all the way).
    pub fn veiled(&self) -> impl Iterator<Item = EntityId> + '_ {
        (self.items.iter().map(|(_, v)| v))
            .filter(|v| match v.look {
                BodyLook::Veil => v.amount >= VEIL_HIDES_AT,
                BodyLook::Ghost => true,
                _ => false,
            })
            .filter(|v| v.validate().is_ok())
            .map(|v| v.entity)
    }

    /// Whether `entity` is one of [`Self::veiled`].
    pub fn veils(&self, entity: EntityId) -> bool {
        self.veiled().any(|e| e == entity)
    }

    /// Every look that is valid and shows, for the renderer.
    pub(crate) fn visible(&self) -> impl Iterator<Item = &BodyFx> {
        self.items
            .iter()
            .map(|(_, v)| v)
            .filter(|v| v.amount > 0.0 && v.validate().is_ok())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn body_fx_are_checked_and_removed_with_their_entity() {
        let mut world = crate::World::new();
        let a = world.spawn(crate::Shape::ball((0.0, 0.0, 0.0), 0.5, Color::WHITE).unwrap());
        let fx = world.body_fx_mut();
        assert!(fx.spawn(BodyFx::frost(a).amount(1.5)).is_err());
        let id = fx.spawn(BodyFx::char(a)).unwrap();
        fx.spawn(BodyFx::veins(a, Color::rgb(140, 60, 255)))
            .unwrap();
        assert_eq!(fx.visible().count(), 2);
        fx.get_mut(id).unwrap().amount = 0.0;
        assert_eq!(fx.visible().count(), 1);
        fx.remove_on(a);
        assert!(fx.is_empty());
        // Despawning the entity takes its looks along.
        fx.spawn(BodyFx::frost(a)).unwrap();
        world.despawn(a);
        assert!(world.body_fx_mut().is_empty());
    }

    #[test]
    #[ignore = "full"]
    fn a_ghost_never_shows_its_solid_body() {
        let mut world = crate::World::new();
        let a = world.spawn(crate::Shape::ball((0.0, 0.0, 0.0), 0.5, Color::WHITE).unwrap());
        let fx = world.body_fx_mut();
        assert!(fx
            .spawn(BodyFx::ghost(a, Color::WHITE).density(1.5))
            .is_err());
        assert!(fx.spawn(BodyFx::ghost(a, Color::WHITE).fray(-1.0)).is_err());
        let id = fx.spawn(BodyFx::ghost(a, Color::WHITE)).unwrap();
        for amount in [1.0, 0.2, 0.0] {
            fx.get_mut(id).unwrap().amount = amount;
            assert!(fx.veils(a), "faded to {amount} the body shows");
        }
    }

    #[test]
    #[ignore = "full"]
    fn a_veil_hides_its_body_from_half_way() {
        let mut world = crate::World::new();
        let a = world.spawn(crate::Shape::ball((0.0, 0.0, 0.0), 0.5, Color::WHITE).unwrap());
        let b = world.spawn(crate::Shape::ball((2.0, 0.0, 0.0), 0.5, Color::WHITE).unwrap());
        let fx = world.body_fx_mut();
        let veil = fx.spawn(BodyFx::veil(a).amount(0.3)).unwrap();
        fx.spawn(BodyFx::glow(b, Color::WHITE)).unwrap();
        assert!(!fx.veils(a), "a thin veil still shows the body");
        fx.get_mut(veil).unwrap().amount = 0.5;
        assert!(fx.veils(a));
        assert!(!fx.veils(b), "only a veil hides");
        // A sword in the veiled hand goes unseen by hand, until despawned.
        world.set_unseen(b, true).unwrap();
        let vw = world.view();
        let mut lists = crate::scene::FrameLists::default();
        lists.fill(&world, &vw);
        assert!(world.is_unseen(b) && crate::scene::Scene::new(&world, &vw, &lists).not_drawn(b));
        world.despawn(b);
        assert!(!world.is_unseen(b));
        assert!(world.set_unseen(b, true).is_err(), "no such entity");
        let person = crate::world::world_fuzz::person_model();
        let c = world.spawn_animated_shared(person, crate::Place::default());
        assert!(
            world.set_unseen(c.unwrap(), true).is_ok(),
            "an animated body too"
        );
    }
}
