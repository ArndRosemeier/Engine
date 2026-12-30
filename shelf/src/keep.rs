//! How a value becomes bytes and is read back.

use crate::{content_hash, pack};
use std::any::Any;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::hash::Hash;
use std::ops::Range;
use std::sync::Arc;

/// A piece that cannot be read back.
#[derive(Debug)]
pub struct Damaged(String);

impl Damaged {
    pub fn new(why: String) -> Self {
        Self(why)
    }

    /// (For the derive.)
    pub fn variant(of: &str, n: u32) -> Self {
        Self(format!("{of} has no variant {n}"))
    }
}

impl std::fmt::Display for Damaged {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Damaged {}

/// Can be written to a shelf and read back the same. Derive it; write it by
/// hand only for a type that holds more than its value (a cache, a lock).
pub trait Keep: Sized {
    fn put(&self, out: &mut Out);
    fn take(from: &mut In<'_>) -> Result<Self, Damaged>;

    /// A list of these. (Plain numbers go in one copy.)
    fn put_list(list: &[Self], out: &mut Out) {
        list.len().put(out);
        for item in list {
            item.put(out);
        }
    }

    fn take_list(from: &mut In<'_>) -> Result<Vec<Self>, Damaged> {
        let n = usize::take(from)?;
        // (A list is no longer than the bytes left, or the number is wrong.)
        let mut list = Vec::with_capacity(n.min(from.left.len()));
        for _ in 0..n {
            list.push(Self::take(from)?);
        }
        Ok(list)
    }
}

/// Instead of a list's packed length: it is the same as an earlier one,
/// whose number follows.
const AGAIN: u64 = u64::MAX;

/// Where a piece is written to.
#[derive(Default)]
pub struct Out {
    bytes: Vec<u8>,
    /// The long lists of numbers in `bytes`: where, and how long an item is.
    lists: Vec<(Range<usize>, usize)>,
    /// What is shared, by its address, and the number it got.
    shared: BTreeMap<usize, u32>,
    /// It holds functions of this very program.
    functions: bool,
}

impl Out {
    pub(crate) fn has_functions(&self) -> bool {
        self.functions
    }

    /// What is to be read by [`In`]; a long list that comes again is in it
    /// once. Packing it is most of the work of
    /// keeping a piece, and needs the piece no more.
    pub(crate) fn packed(self) -> Vec<u8> {
        let mut all = vec![];
        let mut from = 0;
        // (Other models with the same picture, the same stone in two places.)
        let mut known: BTreeMap<(usize, u64, &[u8]), u64> = BTreeMap::new();
        for (list, item) in &self.lists {
            all.extend_from_slice(&self.bytes[from..list.start]);
            from = list.end;
            let plain = &self.bytes[list.clone()];
            let n = known.len() as u64;
            let first = *known
                .entry((*item, content_hash(plain), plain))
                .or_insert(n);
            if first < n {
                all.extend_from_slice(&AGAIN.to_le_bytes());
                all.extend_from_slice(&first.to_le_bytes());
                continue;
            }
            let packed = pack::pack(plain, *item);
            // (0: as it is.)
            let len = packed.as_ref().map_or(0, Vec::len) as u64;
            all.extend_from_slice(&len.to_le_bytes());
            all.extend_from_slice(packed.as_deref().unwrap_or(plain));
        }
        all.extend_from_slice(&self.bytes[from..]);
        all
    }

    /// The bytes of a list of numbers of `item` bytes each, packed on the
    /// disk ([`In::numbers`]).
    fn numbers(&mut self, list: &[u8], item: usize) {
        let from = self.bytes.len();
        self.bytes(list);
        if list.len() >= pack::WORTH_IT {
            self.lists.push((from..self.bytes.len(), item));
        }
    }

    /// Bytes as they are ([`In::bytes`] of the same length).
    pub fn bytes(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }

    /// Something many hold in common, whose address is `at`: written the
    /// first time only. It must not move or go while the piece is written.
    pub fn shared<T>(&mut self, at: *const T, put: impl FnOnce(&mut Self)) {
        let n = self.shared.len() as u32;
        let known = *self.shared.entry(at.addr()).or_insert(n);
        known.put(self);
        if known == n {
            put(self);
        }
    }
}

/// Where a piece is read from.
pub struct In<'a> {
    left: &'a [u8],
    /// The long lists so far, each once: as written, and whether packed.
    lists: Vec<(&'a [u8], bool)>,
    shared: Vec<Option<Arc<dyn Any + Send + Sync>>>,
    /// Written by this very program.
    same_program: bool,
}

impl<'a> In<'a> {
    pub(crate) fn new(bytes: &'a [u8], same_program: bool) -> Self {
        Self {
            left: bytes,
            lists: vec![],
            shared: vec![],
            same_program,
        }
    }

    pub(crate) fn end(&self) -> Result<(), Damaged> {
        if self.left.is_empty() {
            return Ok(());
        }
        Err(Damaged(format!("{} bytes too many", self.left.len())))
    }

    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8], Damaged> {
        let Some((bytes, left)) = self.left.split_at_checked(n) else {
            return Err(Damaged("it ends too early".into()));
        };
        self.left = left;
        Ok(bytes)
    }

    /// What [`Out::numbers`] wrote, into a list of the same length.
    fn numbers(&mut self, list: &mut [u8], item: usize) -> Result<(), Damaged> {
        if list.len() < pack::WORTH_IT {
            list.copy_from_slice(self.bytes(list.len())?);
            return Ok(());
        }
        let (written, packed) = match u64::take(self)? {
            AGAIN => {
                let n = usize::take(self)?;
                let known = self.lists.get(n).copied();
                known.ok_or_else(|| Damaged(format!("no list has the number {n}")))?
            }
            len => {
                let written = match len {
                    0 => self.bytes(list.len())?,
                    _ => self.bytes(len as usize)?,
                };
                self.lists.push((written, len != 0));
                (written, len != 0)
            }
        };
        if packed && pack::unpack(written, list, item) {
            return Ok(());
        }
        if !packed && written.len() == list.len() {
            list.copy_from_slice(written);
            return Ok(());
        }
        Err(Damaged("a list does not come back".into()))
    }

    /// What [`Out::shared`] wrote: one for all who hold it.
    pub fn shared<T: Any + Send + Sync>(
        &mut self,
        take: impl FnOnce(&mut Self) -> Result<Arc<T>, Damaged>,
    ) -> Result<Arc<T>, Damaged> {
        let n = u32::take(self)? as usize;
        if n == self.shared.len() {
            // (Its number first: what it holds may be shared in turn.)
            self.shared.push(None);
            let made = take(self)?;
            self.shared[n] = Some(made.clone());
            return Ok(made);
        }
        let known = self.shared.get(n).cloned().flatten();
        let known = known.and_then(|k| k.downcast::<T>().ok());
        known.ok_or_else(|| Damaged(format!("nothing shared has the number {n}")))
    }
}

macro_rules! plain {
    ($($t:ty),* $(,)?) => {$(
        impl Keep for $t {
            fn put(&self, out: &mut Out) {
                out.bytes(bytemuck::bytes_of(self));
            }
            fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
                Ok(bytemuck::pod_read_unaligned(from.bytes(size_of::<Self>())?))
            }
            fn put_list(list: &[Self], out: &mut Out) {
                list.len().put(out);
                out.numbers(bytemuck::cast_slice(list), size_of::<Self>());
            }
            fn take_list(from: &mut In<'_>) -> Result<Vec<Self>, Damaged> {
                let n = usize::take(from)?;
                // (No codec makes a byte into more than a few thousand.)
                if n / 4096 > from.left.len() {
                    return Err(Damaged(format!("a list of {n} in {} bytes", from.left.len())));
                }
                let mut list = vec![bytemuck::Zeroable::zeroed(); n];
                let bytes = bytemuck::cast_slice_mut::<Self, u8>(&mut list);
                from.numbers(bytes, size_of::<Self>())?;
                Ok(list)
            }
        }
    )*};
}

plain!(
    u8,
    u16,
    u32,
    u64,
    u128,
    i8,
    i16,
    i32,
    i64,
    f32,
    f64,
    glam::Vec2,
    glam::Vec3,
    glam::Vec4,
    glam::Quat,
    glam::Mat3,
    glam::Mat4,
    glam::IVec2,
    glam::IVec3,
);

impl Keep for usize {
    fn put(&self, out: &mut Out) {
        (*self as u64).put(out);
    }
    fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
        let n = u64::take(from)?;
        n.try_into()
            .map_err(|_| Damaged(format!("{n} is too large a number")))
    }
}

impl Keep for bool {
    fn put(&self, out: &mut Out) {
        u8::from(*self).put(out);
    }
    fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
        match u8::take(from)? {
            0 => Ok(false),
            1 => Ok(true),
            n => Err(Damaged(format!("{n} is neither yes nor no"))),
        }
    }
}

impl Keep for char {
    fn put(&self, out: &mut Out) {
        u32::from(*self).put(out);
    }
    fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
        let n = u32::take(from)?;
        char::from_u32(n).ok_or_else(|| Damaged(format!("{n} is no letter")))
    }
}

impl Keep for String {
    fn put(&self, out: &mut Out) {
        u8::put_list(self.as_bytes(), out);
    }
    fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
        String::from_utf8(u8::take_list(from)?).map_err(|e| Damaged(e.to_string()))
    }
}

/// A word of the program's own, one of a kind for each text: a program has
/// few, and they stay for as long as it runs.
impl Keep for &'static str {
    fn put(&self, out: &mut Out) {
        u8::put_list(self.as_bytes(), out);
    }
    fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
        use std::sync::Mutex;
        static WORDS: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
        let word = String::take(from)?;
        let mut words = WORDS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(known) = words.get(word.as_str()) {
            return Ok(known);
        }
        let word: &'static str = word.leak();
        words.insert(word);
        Ok(word)
    }
}

impl<T: Keep> Keep for Vec<T> {
    fn put(&self, out: &mut Out) {
        T::put_list(self, out);
    }
    fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
        T::take_list(from)
    }
}

impl<T: Keep> Keep for Box<[T]> {
    fn put(&self, out: &mut Out) {
        T::put_list(self, out);
    }
    fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
        T::take_list(from).map(Vec::into_boxed_slice)
    }
}

impl<T: Keep> Keep for Arc<[T]> {
    fn put(&self, out: &mut Out) {
        T::put_list(self, out);
    }
    fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
        T::take_list(from).map(Into::into)
    }
}

impl<T: Keep> Keep for Box<T> {
    fn put(&self, out: &mut Out) {
        (**self).put(out);
    }
    fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
        T::take(from).map(Box::new)
    }
}

/// Shared again by all who shared it.
impl<T: Keep + Any + Send + Sync> Keep for Arc<T> {
    fn put(&self, out: &mut Out) {
        out.shared(Arc::as_ptr(self), |out| (**self).put(out));
    }
    fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
        from.shared(|from| T::take(from).map(Arc::new))
    }
}

impl<T: Keep> Keep for Option<T> {
    fn put(&self, out: &mut Out) {
        self.is_some().put(out);
        if let Some(it) = self {
            it.put(out);
        }
    }
    fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
        bool::take(from)?.then(|| T::take(from)).transpose()
    }
}

/// As far as it is worked out.
impl<T: Keep> Keep for std::sync::OnceLock<T> {
    fn put(&self, out: &mut Out) {
        self.get().is_some().put(out);
        if let Some(it) = self.get() {
            it.put(out);
        }
    }
    fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
        let it = <Option<T> as Keep>::take(from)?;
        Ok(it.map_or_else(Self::new, Self::from))
    }
}

impl<T: Keep, const N: usize> Keep for [T; N] {
    fn put(&self, out: &mut Out) {
        self.iter().for_each(|it| it.put(out));
    }
    fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
        let mut wrong = None;
        let all: [Option<T>; N] = std::array::from_fn(|_| {
            if wrong.is_some() {
                return None;
            }
            T::take(from).map_err(|e| wrong = Some(e)).ok()
        });
        match wrong {
            Some(why) => Err(why),
            None => Ok(all.map(|it| it.expect("nothing was wrong"))),
        }
    }
    fn put_list(list: &[Self], out: &mut Out) {
        T::put_list(list.as_flattened(), out);
    }
    fn take_list(from: &mut In<'_>) -> Result<Vec<Self>, Damaged> {
        let flat = T::take_list(from)?;
        let rows = flat.len().checked_div(N).unwrap_or(0);
        if rows * N != flat.len() {
            return Err(Damaged(format!("{} are no rows of {N}", flat.len())));
        }
        let mut flat = flat.into_iter();
        let mut row = || std::array::from_fn(|_| flat.next().expect("rows of N"));
        Ok((0..rows).map(|_| row()).collect())
    }
}

macro_rules! tuple {
    ($($t:ident $i:tt),*) => {
        impl<$($t: Keep),*> Keep for ($($t,)*) {
            fn put(&self, out: &mut Out) {
                $(self.$i.put(out);)*
            }
            fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
                Ok(($($t::take(from)?,)*))
            }
        }
    };
}
tuple!(A 0);
tuple!(A 0, B 1);
tuple!(A 0, B 1, C 2);
tuple!(A 0, B 1, C 2, D 3);
tuple!(A 0, B 1, C 2, D 3, E 4);
tuple!(A 0, B 1, C 2, D 3, E 4, F 5);

/// Functions lie as far from this one in every run of the same program,
/// wherever the system loads it to.
fn landmark() {}

macro_rules! function {
    ($($a:ident),*) => {
        /// Kept only if the shelf's print holds the program itself
        /// ([`crate::Print::and_program`]): then it was this program that
        /// wrote it, and the function is where it was.
        impl<R $(, $a)*> Keep for fn($($a),*) -> R {
            fn put(&self, out: &mut Out) {
                out.functions = true;
                let from = landmark as fn() as usize;
                (*self as usize).wrapping_sub(from).put(out);
            }
            fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
                if !from.same_program {
                    return Err(Damaged("a function of another program".into()));
                }
                let at = (landmark as fn() as usize).wrapping_add(usize::take(from)?);
                // SAFETY: this very program (its file's hash is in the print
                // of the piece) wrote a `fn` of this type there, whole (the
                // piece's own hash was checked), as the distance from
                // `landmark`; both are parts of the one file it is made of.
                Ok(unsafe { std::mem::transmute::<*const (), Self>(at as *const ()) })
            }
        }
    };
}
function!();
function!(A);
function!(A, B);
function!(A, B, C);

impl Keep for () {
    fn put(&self, _: &mut Out) {}
    fn take(_: &mut In<'_>) -> Result<Self, Damaged> {
        Ok(())
    }
}

macro_rules! gathered {
    ($t:ident<$($p:ident),*>, $item:ty $(, $bound:path)*) => {
        impl<$($p: Keep),*> Keep for $t<$($p),*> $(where K: $bound)* {
            fn put(&self, out: &mut Out) {
                self.len().put(out);
                for it in self {
                    gathered!(@put it, out, $($p),*);
                }
            }
            fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
                (0..usize::take(from)?).map(|_| <$item>::take(from)).collect()
            }
        }
    };
    (@put $it:ident, $out:ident, $k:ident, $v:ident) => {{ $it.0.put($out); $it.1.put($out); }};
    (@put $it:ident, $out:ident, $k:ident) => { $it.put($out) };
}
gathered!(BTreeMap<K, V>, (K, V), Ord);
gathered!(BTreeSet<K>, K, Ord);
gathered!(VecDeque<V>, V);

/// (In the order it happens to have: the same map may give other bytes.)
#[allow(clippy::disallowed_types)] // whatever its hasher
impl<K, V, S> Keep for std::collections::HashMap<K, V, S>
where
    K: Keep + Eq + Hash,
    V: Keep,
    S: std::hash::BuildHasher + Default,
{
    fn put(&self, out: &mut Out) {
        self.len().put(out);
        for (k, v) in self {
            k.put(out);
            v.put(out);
        }
    }
    fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
        (0..usize::take(from)?)
            .map(|_| <(K, V)>::take(from))
            .collect()
    }
}

/// (The same.)
#[allow(clippy::disallowed_types)]
impl<K, S> Keep for std::collections::HashSet<K, S>
where
    K: Keep + Eq + Hash,
    S: std::hash::BuildHasher + Default,
{
    fn put(&self, out: &mut Out) {
        self.len().put(out);
        for k in self {
            k.put(out);
        }
    }
    fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
        (0..usize::take(from)?).map(|_| K::take(from)).collect()
    }
}
