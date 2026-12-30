//! The one store for effects a world draws by id: glowing lines, volumes,
//! liquids, plumes, local fogs and looks on bodies. Each kind says what it is
//! ([`Effect`]); adding, changing and removing them is written once, here.

use crate::error::{EngineError, EngineResult};
use crate::portal::SpaceId;

/// One kind of effect.
pub trait Effect: Sized {
    /// What names one of them ([`Effects::spawn`] gives it).
    type Id: Copy + PartialEq + std::fmt::Debug;
    /// Where it is told: its space, the entity it rides on, or nothing.
    type Base: Default;
    /// What several of them are called, in an error.
    const KIND: &'static str;
    /// How many a world holds at once.
    const MOST: usize;

    #[doc(hidden)]
    fn id(n: u64) -> Self::Id;
    /// Whether every value of it is sound.
    ///
    /// # Errors
    /// When one is not, saying which.
    fn validate(&self) -> EngineResult<()>;
    /// Whether anything of it would be seen (it is not faded out).
    fn shows(&self) -> bool;
}

/// The world's effects of one kind.
#[derive(Debug)]
pub struct Effects<T: Effect> {
    items: Vec<(T::Id, T, T::Base)>,
    next: u64,
}

impl<T: Effect> Default for Effects<T> {
    fn default() -> Self {
        Self {
            items: vec![],
            next: 0,
        }
    }
}

impl<T: Effect> Effects<T> {
    /// Add one (checked; past the most a world holds is an error).
    pub fn spawn(&mut self, effect: T) -> EngineResult<T::Id> {
        self.add(effect, T::Base::default())
    }

    pub(crate) fn add(&mut self, effect: T, base: T::Base) -> EngineResult<T::Id> {
        effect.validate()?;
        if self.items.len() >= T::MOST {
            return Err(EngineError::ResourceLimit(format!(
                "at most {} {} at once: remove those no longer needed",
                T::MOST,
                T::KIND
            )));
        }
        self.next += 1;
        let id = T::id(self.next);
        self.items.push((id, effect, base));
        Ok(id)
    }

    /// Replace one (checked; an unknown id is an error).
    pub fn set(&mut self, id: T::Id, effect: T) -> EngineResult<()> {
        effect.validate()?;
        match self.get_mut(id) {
            Some(own) => {
                *own = effect;
                Ok(())
            }
            None => Err(EngineError::InvalidValue(format!(
                "{}: {id:?} does not exist (removed?)",
                T::KIND
            ))),
        }
    }

    /// Change one in place. Values are checked when it is drawn: a bad one
    /// hides it for that frame.
    pub fn get_mut(&mut self, id: T::Id) -> Option<&mut T> {
        (self.items.iter_mut())
            .find(|(i, _, _)| *i == id)
            .map(|(_, v, _)| v)
    }

    pub fn get(&self, id: T::Id) -> Option<&T> {
        (self.items.iter())
            .find(|(i, _, _)| *i == id)
            .map(|(_, v, _)| v)
    }

    /// Take one away; whether it was there.
    pub fn remove(&mut self, id: T::Id) -> bool {
        let before = self.items.len();
        self.items.retain(|(i, _, _)| *i != id);
        before != self.items.len()
    }

    /// Take away all that `gone` accepts.
    pub(crate) fn remove_where(&mut self, gone: impl Fn(&T, &T::Base) -> bool) {
        self.items.retain(|(_, v, b)| !gone(v, b));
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

    /// All of them, sound and seen or not.
    pub fn iter(&self) -> impl Iterator<Item = (T::Id, &T)> {
        self.items.iter().map(|(i, v, _)| (*i, v))
    }

    /// Those to draw: sound, and with something to see.
    pub(crate) fn drawn(&self) -> impl Iterator<Item = (T::Id, &T, &T::Base)> {
        (self.items.iter())
            .map(|(i, v, b)| (*i, v, b))
            .filter(|(_, v, _)| v.shows() && v.validate().is_ok())
    }
}

impl<T: Effect<Base: From<SpaceId>>> Effects<T> {
    /// [`Self::spawn`] in `space`: drawn only in views of that space (the
    /// outdoor space's views draw every other space's too, unless a
    /// [`crate::world::ScreenView`] shows it).
    pub fn spawn_in(&mut self, space: SpaceId, effect: T) -> EngineResult<T::Id> {
        self.add(effect, space.into())
    }
}

impl<T: Effect<Base = SpaceId>> Effects<T> {
    /// Those to draw in a space `show` accepts.
    pub(crate) fn visible(
        &self,
        show: impl Fn(SpaceId) -> bool,
    ) -> impl Iterator<Item = (T::Id, &T)> {
        (self.drawn())
            .filter(move |(_, _, space)| show(**space))
            .map(|(i, v, _)| (i, v))
    }
}
