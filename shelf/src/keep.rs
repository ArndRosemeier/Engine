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

/// A list this long (bytes) gets a file of its own, which every piece with
/// the same list reads: two towns with one stone, twenty people with one coat.
const ON_ITS_OWN: usize = if cfg!(test) { 64 << 10 } else { 256 << 10 };

/// Which list it is: the hash of its bytes, their number and an item's length.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ListId(pub [u64; 3]);

/// A piece as it goes to the disk.
pub(crate) struct Written {
    pub piece: Vec<u8>,
    /// What the files of its lists hold, but for those that are there.
    pub lists: Vec<(ListId, Vec<u8>)>,
}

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
    /// once, and a very long one is a file of its own (`there`: it is on the
    /// disk). Packing it is most of the work of keeping a piece, and needs
    /// the piece no more.
    pub(crate) fn written(self, there: impl Fn(ListId) -> bool) -> Written {
        // (Other models with the same picture, the same stone in two places.)
        let mut known: BTreeMap<(usize, u64, &[u8]), u64> = BTreeMap::new();
        let lists: Vec<_> = (self.lists.iter())
            .map(|(at, item)| {
                let plain = &self.bytes[at.clone()];
                (at, (*item, content_hash(plain), plain))
            })
            .collect();
        // First those with a file of their own: they have the first numbers.
        let (mut ids, mut files) = (vec![], vec![]);
        for (_, key) in lists.iter().filter(|(at, _)| at.len() >= ON_ITS_OWN) {
            let (item, hash, plain) = *key;
            let n = known.len() as u64;
            if *known.entry(*key).or_insert(n) < n {
                continue;
            }
            let id = ListId([hash, plain.len() as u64, item as u64]);
            ids.push(id);
            if !there(id) {
                let packed = pack::pack(plain, item);
                let bytes = packed.as_deref().unwrap_or(plain);
                files.push((id, [&[u8::from(packed.is_some())], bytes].concat()));
            }
        }
        let mut all = vec![];
        all.extend_from_slice(&(ids.len() as u64).to_le_bytes());
        for n in ids.iter().flat_map(|id| id.0) {
            all.extend_from_slice(&n.to_le_bytes());
        }
        let mut from = 0;
        for (at, key) in lists {
            all.extend_from_slice(&self.bytes[from..at.start]);
            from = at.end;
            let (item, _, plain) = key;
            let n = known.len() as u64;
            let first = *known.entry(key).or_insert(n);
            if first < n {
                all.extend_from_slice(&AGAIN.to_le_bytes());
                all.extend_from_slice(&first.to_le_bytes());
                continue;
            }
            let packed = pack::pack(plain, item);
            // (0: as it is.)
            let len = packed.as_ref().map_or(0, Vec::len) as u64;
            all.extend_from_slice(&len.to_le_bytes());
            all.extend_from_slice(packed.as_deref().unwrap_or(plain));
        }
        all.extend_from_slice(&self.bytes[from..]);
        Written {
            piece: all,
            lists: files,
        }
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
    /// The lists with a file of their own that the piece in `bytes` needs,
    /// and what follows.
    pub(crate) fn lists_of(bytes: &'a [u8]) -> Result<(Vec<ListId>, &'a [u8]), Damaged> {
        let mut head = Self::new(bytes, &[], false)?;
        let n = usize::take(&mut head)?;
        let ids = (0..n).map(|_| {
            Ok(ListId([
                u64::take(&mut head)?,
                u64::take(&mut head)?,
                u64::take(&mut head)?,
            ]))
        });
        Ok((ids.collect::<Result<_, Damaged>>()?, head.left))
    }

    /// `files`: what is in the files of [`Self::lists_of`], in that order.
    pub(crate) fn new(
        bytes: &'a [u8],
        files: &'a [Vec<u8>],
        same_program: bool,
    ) -> Result<Self, Damaged> {
        let list = |file: &'a Vec<u8>| {
            let (packed, list) = file
                .split_first()
                .ok_or_else(|| Damaged("a list is empty".into()))?;
            Ok((list, *packed != 0))
        };
        Ok(Self {
            left: bytes,
            lists: files.iter().map(list).collect::<Result<_, Damaged>>()?,
            shared: vec![],
            same_program,
        })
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

    /// What [`Out::numbers`] wrote of `n` items that are `item` bytes long.
    fn numbers<T: bytemuck::Pod>(&mut self, n: usize) -> Result<Vec<T>, Damaged> {
        let item = size_of::<T>();
        let len = n.checked_mul(item);
        let len = len.ok_or_else(|| Damaged(format!("a list of {n}")))?;
        let (written, packed) = match len < pack::WORTH_IT {
            true => (self.bytes(len)?, false),
            false => self.long_list(len)?,
        };
        // (No codec makes a byte into more than a few thousand.)
        if len / 4096 > written.len() || (!packed && written.len() != len) {
            return Err(Damaged(format!("a list of {n} in {} bytes", written.len())));
        }
        let mut list = vec![T::zeroed(); n];
        let bytes = bytemuck::cast_slice_mut::<T, u8>(&mut list);
        if !packed {
            bytes.copy_from_slice(written);
        } else if !pack::unpack(written, bytes, item) {
            return Err(Damaged("a list does not come back".into()));
        }
        Ok(list)
    }

    /// Where a list of `len` bytes is, and whether packed: here, or where it
    /// was the first time.
    fn long_list(&mut self, len: usize) -> Result<(&'a [u8], bool), Damaged> {
        let list = match u64::take(self)? {
            AGAIN => {
                let n = usize::take(self)?;
                let known = self.lists.get(n).copied();
                return known.ok_or_else(|| Damaged(format!("no list has the number {n}")));
            }
            0 => (self.bytes(len)?, false),
            packed => (self.bytes(packed as usize)?, true),
        };
        self.lists.push(list);
        Ok(list)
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
                from.numbers(n)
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
