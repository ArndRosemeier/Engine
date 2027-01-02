//! Which parts of a picture a rewrite changed, so that only those drop their
//! history in the temporal smoothing (`render::motion`): a display counts on
//! without old digits under the new ones, and its still lettering stays calm.

/// Cells along each side of a picture.
pub(crate) const SIDE: usize = 16;
/// One bit for each cell, row after row from the picture's first texel.
pub(crate) type Cells = [u32; SIDE * SIDE / 32];

/// The whole picture is new.
pub(crate) const ALL: Cells = [u32::MAX; SIDE * SIDE / 32];
/// Texels round a cell that count as its own: what is drawn small is
/// filtered from that far.
const EDGE: usize = 4;

/// The cells in which `new` differs from `old`, both RGBA8 and `width` wide.
pub(crate) fn changed(old: &[u8], new: &[u8], width: usize) -> Cells {
    let mut cells = Cells::default();
    let height = new.len() / 4 / width.max(1);
    let span = |i: usize, n: usize| {
        let (a, b) = (i * n / SIDE, ((i + 1) * n).div_ceil(SIDE));
        (a.saturating_sub(EDGE), (b + EDGE).min(n))
    };
    for j in 0..SIDE {
        let (top, bottom) = span(j, height);
        let rows = top * width * 4..bottom * width * 4;
        if old[rows.clone()] == new[rows] {
            continue;
        }
        for i in 0..SIDE {
            let (left, right) = span(i, width);
            let differs = (top..bottom).any(|y| {
                let row = (y * width + left) * 4..(y * width + right) * 4;
                old[row.clone()] != new[row]
            });
            if differs {
                let bit = j * SIDE + i;
                cells[bit / 32] |= 1 << (bit % 32);
            }
        }
    }
    cells
}

#[test]
fn only_the_cells_round_a_changed_texel_are_new() {
    let (w, h) = (256, 256);
    let old = vec![0u8; w * h * 4];
    let mut new = old.clone();
    assert_eq!(changed(&old, &new, w), Cells::default());
    // The middle of cell (3, 2), then a texel at its left edge.
    new[(40 * w + 56) * 4] = 9;
    let lit = |c: Cells| {
        (0..SIDE * SIDE)
            .filter(|b| c[b / 32] >> (b % 32) & 1 == 1)
            .collect::<Vec<_>>()
    };
    assert_eq!(lit(changed(&old, &new, w)), [2 * SIDE + 3]);
    new[(40 * w + 48) * 4] = 9;
    assert_eq!(lit(changed(&old, &new, w)), [2 * SIDE + 2, 2 * SIDE + 3]);
    // A picture smaller than the cells.
    assert_ne!(changed(&[0; 8], &[1; 8], 2), Cells::default());
}
