//! Texture maps kept compressed, one copy for each content, in a temporary
//! file ([`crate::spill`]).
//!
//! The card has its own copy of every map; this one is only for the
//! next upload (a character that comes back, another size). It is packed
//! without loss by meshoptimizer's vertex codec, a texel being a vertex of
//! four bytes: flat and smooth maps and constant channels take little, and
//! a 512 x 512 map unpacks in well under a millisecond.
//!
//! Used through [`crate::mesh::MapBytes::pack`].

use crate::fast_map::HashMap;
use crate::mesh::{MapBytes, MapData};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// Smaller maps stay as they are.
pub(crate) const WORTH_IT: usize = 16 << 10;

/// The packed maps in use, by the hash and length of their texels.
type Shelf = HashMap<(u64, usize), Weak<MapData>>;

fn shelf() -> std::sync::MutexGuard<'static, Shelf> {
    static SHELF: OnceLock<Mutex<Shelf>> = OnceLock::new();
    SHELF
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// `map`'s texels packed, or the packed map that already has the same;
/// `None` if packing saves too little. Reads all of the texels either way:
/// only [`MapBytes::pack`] calls it, once for a map and its clones.
pub(crate) fn pack(map: &MapBytes) -> Option<Arc<MapData>> {
    let key = (map.content_hash(), map.len());
    let had = shelf().get(&key).and_then(Weak::upgrade);
    if let Some(had) = had {
        if had.texels() == map.texels() {
            return Some(had);
        }
    }
    let (texels, rest) = map.as_chunks::<4>();
    let packed = if rest.is_empty() {
        meshopt::encode_vertex_buffer(texels).ok()
    } else {
        None
    };
    let packed = packed.filter(|p| p.len() < map.len() / 10 * 9)?;
    let data = Arc::new(MapData::packed(map, crate::spill::Spilled::keep(packed)));
    remember(key, &data);
    Some(data)
}

/// A map packed on an earlier run ([`crate::mesh::MapBytes`] from an
/// [`engine_shelf`]): `data` made of it, or the same one if it is in use.
pub(crate) fn adopt(
    packed: Vec<u8>,
    data: impl FnOnce(crate::spill::Spilled) -> MapData,
    key: (u64, usize),
) -> Arc<MapData> {
    let had = shelf().get(&key).and_then(Weak::upgrade);
    if let Some(had) = had.filter(|had| had.packed_as(&packed)) {
        return had;
    }
    let data = Arc::new(data(crate::spill::Spilled::keep(packed)));
    remember(key, &data);
    data
}

fn remember(key: (u64, usize), data: &Arc<MapData>) {
    let mut shelf = shelf();
    if shelf.len() == shelf.capacity() {
        shelf.retain(|_, m| m.strong_count() > 0);
    }
    shelf.insert(key, Arc::downgrade(data));
}

pub(crate) fn unpack(packed: &[u8], len: usize) -> Vec<u8> {
    let texels: Vec<[u8; 4]> =
        meshopt::decode_vertex_buffer(packed, len / 4).expect("a map packed in RAM unpacks");
    texels.into_flattened()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(seed: u8) -> MapBytes {
        (0..128 * 128u32)
            .flat_map(|i| [(i / 128) as u8 ^ seed, (i % 7) as u8, seed, 255])
            .collect()
    }

    #[test]
    fn packed_maps_read_the_same_take_less_and_are_shared_by_content() {
        let raw = map(3);
        let mut a = map(3);
        a.pack();
        assert!(a.ram_bytes() * 2 < raw.ram_bytes(), "{}", a.ram_bytes());
        assert_eq!((a.len(), a.content_hash()), (raw.len(), raw.content_hash()));
        assert!(a == raw && a.texels() == raw.texels());
        // Another map with the same texels (the same cloth of another
        // people) is the same memory; one with others is not.
        let (mut b, mut c) = (map(3), map(4));
        b.pack();
        c.pack();
        assert!(b.shares(&a) && !c.shares(&a));
        // So are the clones of a map that is not packed itself, without
        // another look at the texels; a write forgets what was packed.
        let (mut d, mut e) = (raw.clone(), raw.clone());
        d.pack();
        assert!(d.shares(&a) && raw.data().twin_ready());
        e[0] = 9;
        assert!(!e.data().twin_ready());
        // Writing unpacks a copy of its own.
        b[0] = 200;
        assert!(!b.shares(&a) && b[0] == 200 && b != a);
        assert_eq!(a.texels()[0], raw[0]);
        assert_eq!(a.clone().into_vec(), raw.clone().into_vec());
        assert!(!a.texel_alpha().non_opaque);
        // Read like a slice, it is there for good.
        assert_eq!(a[..], raw[..]);
        assert!(a.ram_bytes() > raw.len());
    }
}
