//! A list its copies share until one of them changes it.
//!
//! A model's arrays (vertices, morphs, animation keys) are copied far more
//! often than they are changed: every dressed character starts as a copy of
//! its body. With plain `Vec`s a crowd held the same body, face shapes and
//! clips dozens of times over (Solvane, 2026-12-19: about 1 GB at one town).
//! [`Shared`] reads like a `Vec` and clones for the price of a counter;
//! writing to a shared copy copies it first, so a change never shows
//! through another model. Make one from a `Vec` with `.into()`.
//!
//! A long list that is seldom read can be put away ([`Shared::put_away`]) in
//! a temporary file, where it takes none of the program's memory.
//! [`Shared::read`] looks at it there; used like a `Vec` it comes back into
//! memory and stays, so nothing has to know, it is only smaller for those
//! who do.

use crate::spill::Spilled;
use std::borrow::Cow;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, OnceLock};

/// See the module docs. Mutate only through [`DerefMut`] (it unshares).
pub struct Shared<T>(Arc<List<T>>);

/// A list in memory, put away, or both (read like a `Vec` since).
struct List<T> {
    here: OnceLock<Vec<T>>,
    away: Option<Away<T>>,
}

struct Away<T> {
    bytes: Spilled,
    len: usize,
    read: fn(&Spilled, usize) -> Vec<T>,
}

impl<T> List<T> {
    fn here(v: Vec<T>) -> Self {
        Self {
            here: v.into(),
            away: None,
        }
    }

    fn get(&self) -> &Vec<T> {
        self.here.get_or_init(|| {
            let a = self.away.as_ref().expect("a list is here or away");
            (a.read)(&a.bytes, a.len)
        })
    }
}

impl<T: bytemuck::Pod> Shared<T> {
    /// Puts a long list in a temporary file until somebody reads it; a
    /// short one stays. Call it off the main thread, on a list that is
    /// finished; its clones from then on are the same put away list.
    pub fn put_away(&mut self) {
        let bytes: &[u8] = match self.0.here.get() {
            Some(v) => bytemuck::cast_slice(v),
            None => return,
        };
        if !Spilled::worth_it(bytes.len()) {
            return;
        }
        let bytes = Spilled::keep(bytes.to_vec());
        let len = self.len();
        self.0 = Arc::new(List {
            here: OnceLock::new(),
            away: Some(Away {
                bytes,
                len,
                read: |bytes, len| {
                    let mut v = vec![T::zeroed(); len];
                    bytes.read_into(bytemuck::cast_slice_mut(&mut v));
                    v
                },
            }),
        });
    }
}

impl<T: Clone> Shared<T> {
    /// The list for one reader: one that is put away stays so.
    pub fn read(&self) -> Cow<'_, [T]> {
        match (self.0.here.get(), &self.0.away) {
            (None, Some(a)) => (a.read)(&a.bytes, a.len).into(),
            _ => self.0.get().as_slice().into(),
        }
    }
}

impl<T> Shared<T> {
    /// Whether two lists are the same memory.
    pub fn shares(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Whether another list is this memory too.
    pub fn is_shared(&self) -> bool {
        Arc::strong_count(&self.0) > 1
    }

    /// How many entries it has (without bringing back a list put away).
    pub fn len(&self) -> usize {
        match (self.0.here.get(), &self.0.away) {
            (None, Some(a)) => a.len,
            _ => self.0.get().len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<T: Clone> Shared<T> {
    /// The list itself (a copy if others still share it).
    pub fn into_vec(self) -> Vec<T> {
        match Arc::try_unwrap(self.0) {
            Ok(mut list) => {
                list.get();
                list.here.take().expect("just read")
            }
            Err(shared) => Self(shared).read().into_owned(),
        }
    }
}

/// Shared again by all who shared it, and in memory: whoever puts lists away
/// does so again ([`Shared::put_away`]).
impl<T: engine_shelf::Keep + Clone + Send + Sync + 'static> engine_shelf::Keep for Shared<T> {
    fn put(&self, out: &mut engine_shelf::Out) {
        out.shared(Arc::as_ptr(&self.0), |out| T::put_list(&self.read(), out));
    }
    fn take(from: &mut engine_shelf::In<'_>) -> Result<Self, engine_shelf::Damaged> {
        let list = from.shared(|from| Ok(Arc::new(List::here(T::take_list(from)?))))?;
        Ok(Self(list))
    }
}

impl<T> Clone for Shared<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T> Default for Shared<T> {
    fn default() -> Self {
        Self(Arc::new(List::here(Vec::new())))
    }
}

impl<T> From<Vec<T>> for Shared<T> {
    /// Takes the list and gives back its spare room.
    fn from(mut v: Vec<T>) -> Self {
        v.shrink_to_fit();
        Self(Arc::new(List::here(v)))
    }
}

impl<T> FromIterator<T> for Shared<T> {
    fn from_iter<I: IntoIterator<Item = T>>(it: I) -> Self {
        it.into_iter().collect::<Vec<T>>().into()
    }
}

impl<T> Deref for Shared<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Vec<T> {
        self.0.get()
    }
}

impl<T: Clone> DerefMut for Shared<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        if self.is_shared() {
            let own = self.read().into_owned();
            self.0 = Arc::new(List::here(own));
        }
        let list = Arc::get_mut(&mut self.0).expect("nobody else has it");
        list.get();
        // What is put away is the list as it was.
        list.away = None;
        list.here.get_mut().expect("just read")
    }
}

impl<'a, T> IntoIterator for &'a Shared<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.get().iter()
    }
}

impl<'a, T: Clone> IntoIterator for &'a mut Shared<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.deref_mut().iter_mut()
    }
}

impl<T: Clone> IntoIterator for Shared<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;
    fn into_iter(self) -> Self::IntoIter {
        self.into_vec().into_iter()
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for Shared<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.get().fmt(f)
    }
}

impl<T: PartialEq> PartialEq for Shared<T> {
    fn eq(&self, other: &Self) -> bool {
        self.shares(other) || self.0.get() == other.0.get()
    }
}

impl<T: PartialEq> PartialEq<Vec<T>> for Shared<T> {
    fn eq(&self, other: &Vec<T>) -> bool {
        self.0.get() == other
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_put_away_reads_the_same_and_comes_back_to_stay() {
        let long: Vec<glam::Vec3> = (0..5000).map(|i| glam::Vec3::splat(i as f32)).collect();
        let mut a: Shared<glam::Vec3> = long.clone().into();
        a.put_away();
        let here = |s: &Shared<glam::Vec3>| s.0.here.get().is_some();
        let b = a.clone();
        assert!(b.shares(&a) && !here(&a));
        assert!(a.len() == 5000 && !a.is_empty() && a.read()[..] == long[..]);
        assert!(!here(&a), "neither brought it back");
        // Writing a copy leaves the other put away; so does taking one.
        let mut c = a.clone();
        c[3].x = -1.0;
        c.push(glam::Vec3::ONE);
        assert!((c.len(), c[3].x, c[4]) == (5001, -1.0, long[4]) && !here(&a));
        c.put_away();
        assert!(c.read()[3].x == -1.0 && c.len() == 5001);
        assert!(b.into_vec() == long && !here(&a));
        assert!(a[7] == long[7] && here(&a), "read like a list it is here");
        assert!(a == long && a.into_vec() == long);
        let mut few: Shared<u32> = vec![1, 2, 3].into();
        few.put_away();
        assert!(few.0.here.get().is_some(), "a short one stays");
    }

    #[test]
    fn copies_share_until_one_is_written() {
        let mut room = Vec::with_capacity(100);
        room.extend([1, 2, 3]);
        let a: Shared<i32> = room.into();
        assert!(a.capacity() < 100, "spare room is given back");
        let mut b = a.clone();
        assert!(b.shares(&a));
        b[0] = 9;
        assert!(!b.shares(&a));
        assert_eq!((a[0], b[0]), (1, 9));
        assert_eq!(b, vec![9, 2, 3]);
        for x in &mut b {
            *x += 1;
        }
        assert_eq!(b.into_vec(), [10, 3, 4]);
    }
}
