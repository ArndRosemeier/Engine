//! Looks that grow on a body: frost rime, charred skin with glowing cracks,
//! shadow veins, holy light (like Unreal's overlay materials).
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
}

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
    }
}
