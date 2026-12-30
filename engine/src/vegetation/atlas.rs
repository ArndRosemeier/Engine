//! The vegetation's textures, one atlas for every species: a sheet of
//! pictured leaf sprays ([`LEAF_ROWS`] rows of four cells) above a bark atlas of
//! [`BARK_STRIPS`] strips in two rows, plus the matching relief of both. The
//! sprays and the barks are pictures with their own relief
//! (`engine/assets/vegetation`, packed by `tools/twig_sheet.py` and
//! `tools/bark_sheet.py`), so every leaf catches the light its own way.

use super::grow::{BARK_COLS, BARK_STRIPS};
use crate::mesh::MapBytes;
use std::sync::OnceLock;

/// Atlas size in texels.
pub const ATLAS_W: u32 = 2048;
/// Side of a leaf cell.
pub const LEAF_CELL: u32 = ATLAS_W / 4;
/// Leaf atlas: [`LEAF_ROWS`] rows of four cells.
pub const LEAF_H: u32 = LEAF_CELL * LEAF_ROWS;
/// Rows of leaf cells (four cells to a row).
pub const LEAF_ROWS: u32 = TWIG_ROWS + PLANT_ROWS;
/// Rows of twigs and clumps; the rows under them are the wild plants'.
const TWIG_ROWS: u32 = 9;
/// Rows of what the wild plants wear.
const PLANT_ROWS: u32 = 3;
/// Leaf cells in the atlas.
pub const LEAF_CELLS: u32 = 4 * LEAF_ROWS;
/// The cell of a sickly crown's twig: few leaves, wide gaps.
pub const WORN_TWIG: u32 = 23;

/// A willow's long strands. Other hanging curtains are moss.
pub const WILLOW: u32 = 16;
/// Ponderosa pine's long needles.
pub const PONDEROSA: u32 = 25;
/// Silver fir's combed sprays.
pub const FIR: u32 = 26;
/// One fern frond, its stalk at the cell's foot.
pub const FERN: u32 = 28;
/// Ivy: lobed leaves on a climbing shoot.
pub const IVY: u32 = 31;
/// Whole masses of foliage, for distant crowns: broad leaves, fine loose
/// leaves, needles in cushions, layered boughs. Grey, of the mean tone
/// [`CLUMP_TONE`]: the crown's colour is the card's.
pub const CLUMP_LEAF: u32 = 32;
pub const CLUMP_FINE: u32 = 33;
pub const CLUMP_NEEDLE: u32 = 34;
pub const CLUMP_SPRUCE: u32 = 35;
/// The first of the wild plants' cells (`super::plants`): their skins, and
/// sprigs of shrubs. `tools/plants/skins.py` says which is which.
pub const PLANT_SKIN: u32 = 4 * TWIG_ROWS;
/// The clump cells' mean colour (sRGB): `CLUMP` in `tools/twig_sheet.py`.
pub const CLUMP_TONE: [f32; 3] = [150.0 / 255.0, 158.0 / 255.0, 140.0 / 255.0];

/// The cell a card wears: some kinds have a second spray, so neighbours in a
/// crown differ. `pick` is the card's own random, 0..1.
pub fn spray(cell: u32, pick: f32) -> u32 {
    let second = (pick * 97.0).fract() < 0.5;
    match cell {
        3 if second => 24,
        4 if second => 29,
        2 if second => 30,
        _ => cell,
    }
}
pub const BARK_H: u32 = 2048;
/// Height of one bark strip (a row of the bark atlas).
const STRIP_H: u32 = BARK_H / (BARK_STRIPS / BARK_COLS);
pub const ATLAS_H: u32 = LEAF_H + BARK_H;

/// Where the leaf atlas sits in the combined atlas (fraction of its height).
pub const LEAF_V_SCALE: f32 = LEAF_H as f32 / ATLAS_H as f32;

pub(crate) struct Atlas {
    /// sRGB colour, straight alpha. Shared by every mesh that wears it
    /// (16 MB with the normals: copied per tree and per ivy it was gigabytes).
    pub color: MapBytes,
    /// Tangent-space normals (glTF convention), alpha 255.
    pub normal: MapBytes,
}

/// The shared atlas, built on first use.
pub(crate) fn atlas() -> &'static Atlas {
    static ATLAS: OnceLock<Atlas> = OnceLock::new();
    ATLAS.get_or_init(build)
}

fn build() -> Atlas {
    // Two plain threads, never `rayon::join`: this runs while `atlas()`
    // holds its once-lock, and trees are made on rayon's workers
    // (`build_all`). A worker waiting in a join here takes other waiting
    // work meanwhile, another tree for one, which asks for the atlas on the
    // same thread and waits for itself: the program hung at start, now and
    // then. A thread that only waits for its own thread takes nothing.
    let ((bark_col, bark_nrm), (mut color, mut normal)) = crate::platform::thread::scope(|s| {
        let bark = s.spawn(bark_textures);
        let leaves = leaf_sheets();
        (bark.join().expect("bark textures"), leaves)
    });
    color.extend_from_slice(&bark_col);
    normal.extend_from_slice(&bark_nrm);
    let mut atlas = Atlas {
        color: color.into(),
        normal: normal.into(),
    };
    atlas.color.pack();
    atlas.normal.pack();
    atlas
}

// -------------------------------------------------------------------------
// Bark
// -------------------------------------------------------------------------

/// Top-left texel of bark strip `s` in the bark atlas.
fn strip_origin(s: u32) -> (usize, usize) {
    let sw = ATLAS_W / BARK_COLS;
    (
        (s % BARK_COLS * sw) as usize,
        (s / BARK_COLS * STRIP_H) as usize,
    )
}

/// What a bark strip averages to, linear: what a vertex colour multiplies.
/// Tints meant as a colour of their own (soot) divide by it.
pub(super) fn strip_mean(s: u32) -> [f32; 3] {
    static MEANS: OnceLock<Vec<[f32; 3]>> = OnceLock::new();
    let means = MEANS.get_or_init(|| {
        let color = &atlas().color;
        let of = |s: u32| {
            let (ox, oy) = strip_origin(s);
            let (mut sum, mut n) = ([0.0f32; 3], 0.0f32);
            for y in (0..STRIP_H as usize).step_by(8) {
                for x in (0..(ATLAS_W / BARK_COLS) as usize).step_by(8) {
                    let i = ((LEAF_H as usize + oy + y) * ATLAS_W as usize + ox + x) * 4;
                    for (c, total) in sum.iter_mut().enumerate() {
                        *total += crate::srgb::to_linear(color[i + c] as f32 / 255.0);
                    }
                    n += 1.0;
                }
            }
            sum.map(|v| (v / n).max(1e-3))
        };
        (0..BARK_STRIPS).map(of).collect()
    });
    means[s.min(BARK_STRIPS - 1) as usize]
}

/// Texels to a side of the blocks [`leaf_mean`] adds up.
const BLOCK: usize = 16;

/// What the leaf pictures between two corners (`uv` of the whole atlas)
/// average to, linear, by how much of each texel is leaf: what a leaf's vertex
/// colour multiplies. White where nothing is pictured.
pub(super) fn leaf_mean(lo: [f32; 2], hi: [f32; 2]) -> [f32; 3] {
    const WIDE: usize = ATLAS_W as usize / BLOCK;
    const HIGH: usize = LEAF_H as usize / BLOCK;
    // Of each block: its colour times its cover, and its cover.
    static BLOCKS: OnceLock<Vec<[f32; 4]>> = OnceLock::new();
    let blocks = BLOCKS.get_or_init(|| {
        let texels: &[u8] = &atlas().color;
        let of = |i: usize| {
            let (ox, oy) = (i % WIDE * BLOCK, i / WIDE * BLOCK);
            let mut sum = [0.0f32; 4];
            for y in (2..BLOCK).step_by(4) {
                for x in (2..BLOCK).step_by(4) {
                    let at = ((oy + y) * ATLAS_W as usize + ox + x) * 4;
                    let cover = texels[at + 3] as f32 / 255.0;
                    for c in 0..3 {
                        sum[c] += cover * crate::srgb::to_linear(texels[at + c] as f32 / 255.0);
                    }
                    sum[3] += cover;
                }
            }
            sum
        };
        (0..WIDE * HIGH).map(of).collect()
    });
    let span = |lo: f32, hi: f32, texels: u32, most: usize| {
        let block = |t: f32| (t.clamp(0.0, 1.0) * texels as f32) as usize / BLOCK;
        let first = block(lo).min(most - 1);
        first..=(block(hi).min(most - 1))
    };
    let mut sum = [0.0f32; 4];
    for y in span(lo[1], hi[1], ATLAS_H, HIGH) {
        for x in span(lo[0], hi[0], ATLAS_W, WIDE) {
            for (total, v) in sum.iter_mut().zip(blocks[y * WIDE + x]) {
                *total += v;
            }
        }
    }
    if sum[3] < 1e-3 {
        return [1.0; 3];
    }
    [0, 1, 2].map(|c| sum[c] / sum[3])
}

/// The trunks' colour and relief: pictures of bark and of cut wood, packed
/// by `tools/bark_sheet.py`, one kind to a strip.
fn bark_textures() -> (Vec<u8>, Vec<u8>) {
    sheets(
        BARK_H,
        include_bytes!("../../assets/vegetation/barks.webp"),
        include_bytes!("../../assets/vegetation/barks_relief.webp"),
    )
}

// -------------------------------------------------------------------------
// Leaves
// -------------------------------------------------------------------------

/// The twigs' colour (with coverage) and relief: pictures of real sprays,
/// packed by `tools/twig_sheet.py`, one to a cell, and what the wild plants
/// wear under them.
fn leaf_sheets() -> (Vec<u8>, Vec<u8>) {
    let (mut color, mut relief) = sheets(
        LEAF_CELL * TWIG_ROWS,
        include_bytes!("../../assets/vegetation/twigs.webp"),
        include_bytes!("../../assets/vegetation/twigs_relief.webp"),
    );
    let skins = sheets(
        LEAF_CELL * PLANT_ROWS,
        include_bytes!("../../assets/plants/skins.webp"),
        include_bytes!("../../assets/plants/skins_relief.webp"),
    );
    color.extend_from_slice(&skins.0);
    relief.extend_from_slice(&skins.1);
    (color, relief)
}

/// A built-in colour sheet as wide as the atlas and its relief, decoded.
fn sheets(height: u32, colour: &[u8], relief: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let read = |bytes: &[u8]| {
        let map = image::load_from_memory_with_format(bytes, image::ImageFormat::WebP)
            .unwrap_or_else(|e| panic!("a built-in vegetation sheet does not decode: {e}"))
            .into_rgba8();
        assert_eq!(
            map.dimensions(),
            (ATLAS_W, height),
            "a vegetation sheet's size"
        );
        map.into_raw()
    };
    crate::platform::thread::scope(|s| {
        let relief = s.spawn(|| read(relief));
        (read(colour), relief.join().expect("the relief decodes"))
    })
}

/// Autumn colour per leaf-atlas cell (sRGB; alpha 0 = never turns).
pub(crate) const AUTUMN: [[f32; 4]; LEAF_CELLS as usize] = [
    [0.62, 0.42, 0.12, 1.0],
    [0.85, 0.7, 0.18, 1.0],
    [0.85, 0.22, 0.06, 1.0],
    [0.5, 0.3, 0.1, 1.0],
    [0.92, 0.78, 0.2, 1.0],
    [0.72, 0.45, 0.14, 1.0],
    [1.0, 0.82, 0.12, 1.0],
    [0.75, 0.3, 0.12, 1.0],
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    // 16 willow strands, 17 hedge (hawthorn), 18 hedge field maple, 19 bank herbs.
    [0.95, 0.82, 0.22, 1.0],
    [0.7, 0.32, 0.12, 1.0],
    [0.9, 0.62, 0.12, 1.0],
    [0.62, 0.5, 0.2, 1.0],
    // 20-21 hanging moss (never turns), 22 olive (evergreen), 23 worn twig
    // (a tree wears its own species' colour).
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    // 24 oak again, 25 ponderosa, 26 fir, 27 bald cypress, 28 fern, 29 birch
    // again, 30 maple again, 31 ivy. (A tree wears its first cell's colour.)
    [0.5, 0.3, 0.1, 1.0],
    [0.0; 4],
    [0.0; 4],
    [0.6, 0.3, 0.12, 1.0],
    [0.0; 4],
    [0.92, 0.78, 0.2, 1.0],
    [0.85, 0.22, 0.06, 1.0],
    [0.0; 4],
    // 32-35 clumps (they wear their species' colour).
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    // 36-47 what the wild plants wear (evergreen).
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
    [0.0; 4],
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn atlas_has_leaves_and_opaque_bark() {
        let a = atlas();
        assert_eq!(a.color.len(), (ATLAS_W * ATLAS_H * 4) as usize);
        assert_eq!(a.normal.len(), a.color.len());
        // Every leaf cell has a drawn twig cluster: some opaque texels.
        for cell in 0..LEAF_CELLS {
            let (cx, cy) = ((cell % 4) * LEAF_CELL, (cell / 4) * LEAF_CELL);
            let mut opaque = 0;
            for y in cy + 16..cy + LEAF_CELL - 16 {
                for x in cx + 16..cx + LEAF_CELL - 16 {
                    if a.color[((y * ATLAS_W + x) * 4 + 3) as usize] > 128 {
                        opaque += 1;
                    }
                }
            }
            assert!(
                opaque > 20_000,
                "leaf cell {cell} has {opaque} opaque texels"
            );
        }
        // Leaves are mostly green, bark is fully opaque.
        let (mut g, mut n) = (0.0, 0.0);
        for i in 0..(ATLAS_W * LEAF_H) as usize {
            if a.color[i * 4 + 3] > 200 {
                g += a.color[i * 4 + 1] as f32 - a.color[i * 4] as f32;
                n += 1.0;
            }
        }
        assert!(g / n > 5.0, "leaf texels lean green");
        let bark = &a.color[(ATLAS_W * LEAF_H * 4) as usize..];
        assert!(bark.chunks(4).all(|p| p[3] == 255));
    }

    #[test]
    #[ignore = "full"]
    fn the_shader_reads_the_bark_atlas_as_it_is_laid_out() {
        // The lit shader hard-codes the atlas size, where the bark starts
        // and the strips per row: they must match the atlas built here.
        let src = crate::render::lit_shader_source(None);
        let size = format!("vec2<f32>({}.0, {}.0)", ATLAS_W, ATLAS_H);
        assert!(src.contains(&format!("const VEG_ATLAS: vec2<f32> = {size};")));
        assert!(src.contains(&format!("const VEG_LEAF_V: f32 = {};", LEAF_V_SCALE)));
        assert!(src.contains(&format!("const VEG_LEAF_ROWS: f32 = {LEAF_ROWS}.0;")));
        assert!(src.contains("floor(strip / 8.0)") && BARK_COLS == 8);
        assert_eq!(BARK_STRIPS / BARK_COLS, 2, "the shader reads two rows");
        // Every strip is its own bark: no two strips alike.
        let a = atlas();
        let byte_mean = |s: u32| {
            let (ox, oy) = strip_origin(s);
            let mut sum = [0u64; 3];
            for y in 0..STRIP_H as usize {
                for x in 0..(ATLAS_W / BARK_COLS) as usize {
                    let i = ((LEAF_H as usize + oy + y) * ATLAS_W as usize + ox + x) * 4;
                    for (c, total) in sum.iter_mut().enumerate() {
                        *total += a.color[i + c] as u64;
                    }
                }
            }
            sum.map(|v| v as f32 / (STRIP_H * ATLAS_W / BARK_COLS) as f32)
        };
        let spruce = byte_mean(8);
        let fir = byte_mean(9);
        let shrub = byte_mean(7);
        assert_ne!(spruce, shrub);
        assert_ne!(fir, shrub);
        assert_ne!(spruce, fir);
        // The wood tints were chosen for barks of these tones.
        let (oak, pine, char) = (byte_mean(1), byte_mean(4), byte_mean(14));
        assert!(
            oak[0] - oak[2] < 20.0,
            "oak is weathered grey-brown: {oak:?}"
        );
        assert!(
            pine[0] < 90.0 && pine[0] - pine[2] < 36.0,
            "pine is dark brown, not brick red: {pine:?}"
        );
        assert!(
            (char[0] - char[2]).abs() < 8.0,
            "charcoal is neutral grey: {char:?}"
        );
    }
}
