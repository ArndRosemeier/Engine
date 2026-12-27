//! Lists of plain numbers packed without loss.
//!
//! Most of a piece is points, normals, heights and texels: neighbours differ
//! little. meshoptimizer's vertex codec keeps the differences byte by byte
//! and unpacks some gigabytes a second, faster than a disk reads them.

/// Shorter lists stay as they are (bytes).
pub(crate) const WORTH_IT: usize = 1 << 10;

/// Bytes that belong together in a list of items this large.
fn row(item: usize) -> usize {
    if item.is_multiple_of(4) && item <= 64 {
        item
    } else {
        4
    }
}

/// `list` (items of `item` bytes) packed; `None` if that saves too little.
pub(crate) fn pack(list: &[u8], item: usize) -> Option<Vec<u8>> {
    fn rows<const N: usize>(list: &[u8]) -> Option<Vec<u8>> {
        let (rows, rest) = list.as_chunks::<N>();
        let mut packed = meshopt::encode_vertex_buffer(rows).ok()?;
        packed.extend_from_slice(rest);
        Some(packed)
    }
    let packed = match row(item) {
        4 => rows::<4>(list),
        8 => rows::<8>(list),
        12 => rows::<12>(list),
        16 => rows::<16>(list),
        36 => rows::<36>(list),
        64 => rows::<64>(list),
        _ => None,
    };
    packed.filter(|p| p.len() < list.len() / 10 * 9)
}

/// Back into `list`, which is as long as what was packed; `false`: these
/// bytes are not that list.
pub(crate) fn unpack(packed: &[u8], list: &mut [u8], item: usize) -> bool {
    fn rows<const N: usize>(packed: &[u8], list: &mut [u8]) -> bool
    where
        [u8; N]: Copy,
    {
        let (rows, rest) = list.as_chunks_mut::<N>();
        let Some((packed, tail)) = packed.split_at_checked(packed.len().wrapping_sub(rest.len()))
        else {
            return false;
        };
        rest.copy_from_slice(tail);
        // SAFETY: the decoder writes `rows.len()` rows of N bytes at most,
        // all of them inside `rows`, and checks `packed` as it reads it.
        let code = unsafe {
            meshopt::ffi::meshopt_decodeVertexBuffer(
                rows.as_mut_ptr().cast(),
                rows.len(),
                N,
                packed.as_ptr(),
                packed.len(),
            )
        };
        code == 0
    }
    match row(item) {
        4 => rows::<4>(packed, list),
        8 => rows::<8>(packed, list),
        12 => rows::<12>(packed, list),
        16 => rows::<16>(packed, list),
        36 => rows::<36>(packed, list),
        64 => rows::<64>(packed, list),
        _ => false,
    }
}
