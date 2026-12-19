//! A list its copies share until one of them changes it.
//!
//! A model's arrays (vertices, morphs, animation keys) are copied far more
//! often than they are changed: every dressed character starts as a copy of
//! its body. With plain `Vec`s a crowd held the same body, face shapes and
//! clips dozens of times over (Solvane, 2026-12-19: about 1 GB at one town).
//! [`Shared`] reads like a `Vec` and clones for the price of a counter;
//! writing to a shared copy copies it first, so a change never shows
//! through another model. Make one from a `Vec` with `.into()`.

use std::ops::{Deref, DerefMut};
use std::sync::Arc;

/// See the module docs. Mutate only through [`DerefMut`] (it unshares).
pub struct Shared<T>(Arc<Vec<T>>);

impl<T> Shared<T> {
    /// Whether two lists are the same memory.
    pub fn shares(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Whether another list is this memory too.
    pub fn is_shared(&self) -> bool {
        Arc::strong_count(&self.0) > 1
    }
}

impl<T: Clone> Shared<T> {
    /// The list itself (a copy if others still share it).
    pub fn into_vec(self) -> Vec<T> {
        Arc::try_unwrap(self.0).unwrap_or_else(|a| (*a).clone())
    }
}

impl<T> Clone for Shared<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T> Default for Shared<T> {
    fn default() -> Self {
        Self(Arc::new(Vec::new()))
    }
}

impl<T> From<Vec<T>> for Shared<T> {
    /// Takes the list and gives back its spare room.
    fn from(mut v: Vec<T>) -> Self {
        v.shrink_to_fit();
        Self(Arc::new(v))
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
        &self.0
    }
}

impl<T: Clone> DerefMut for Shared<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        Arc::make_mut(&mut self.0)
    }
}

impl<'a, T> IntoIterator for &'a Shared<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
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
        self.0.fmt(f)
    }
}

impl<T: PartialEq> PartialEq for Shared<T> {
    fn eq(&self, other: &Self) -> bool {
        self.shares(other) || self.0 == other.0
    }
}

impl<T: PartialEq> PartialEq<Vec<T>> for Shared<T> {
    fn eq(&self, other: &Vec<T>) -> bool {
        *self.0 == *other
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
