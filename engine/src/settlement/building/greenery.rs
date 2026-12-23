//! What grows on and before a house: climbing roses by the door, flowers in
//! boxes under the windows and in pots, the greens of a kitchen garden, herbs
//! hung up to dry. Sprays and blossoms are cards cut
//! out of one small sheet of pictures ([`sheet`], made by
//! `tools/leaf_sheet.py`); the blossoms are pale there and take the tint.

use super::*;
use crate::error::EngineResult;
use crate::mesh::{AlbedoMap, MapBytes, Mesh, SurfaceMaterial};
use crate::vegetation::PROFILE_LEAF;
use std::sync::OnceLock;

/// The sheet's pictures, in its order: two across, [`ROWS`] down.
#[derive(Clone, Copy)]
enum Spray {
    RoseShoot = 0,
    Roses = 1,
    BoxLeaves = 2,
    BoxFlowers = 3,
    Beans = 4,
    CabbageLeaf = 5,
    Leek = 6,
    Herbs = 7,
}

const ROWS: f64 = 4.0;

/// The leaves' tint: the picture's own green, a little weathered.
const LEAF: Rgb = [226, 228, 214];

/// A card growing from `foot` along `up`, `w` wide and `h` long, turned as
/// far towards `out` as that lets it; seen from both sides.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(test, track_caller)]
fn card(o: &mut Out, foot: V3, up: V3, out: V3, [w, h]: V2, what: Spray, c: Rgb) {
    let up = normalise(up);
    let side = normalise(cross(up, out));
    let p = |s: f64, t: f64| std::array::from_fn(|k| foot[k] + side[k] * s * w + up[k] * t * h);
    let (u, v) = (
        (what as usize % 2) as f64 * 0.5,
        (what as usize / 2) as f64 / ROWS,
    );
    // Lit as one bush, from outside and above, not card by card.
    let lit = normalise([out[0], out[1] + 0.7, out[2]]);
    o.quad_smooth(
        [p(-0.5, 0.0), p(0.5, 0.0), p(0.5, 1.0), p(-0.5, 1.0)],
        [lit; 4],
        // (Just inside the picture: `sway` tells its foot from its tip.)
        [
            [u + 0.004, v + 0.992 / ROWS],
            [u + 0.496, v + 0.992 / ROWS],
            [u + 0.496, v + 0.008 / ROWS],
            [u + 0.004, v + 0.008 / ROWS],
        ],
        BuildingMat::Leaf,
        c,
    );
    let back: Vec<u32> = o.m.index[o.m.index.len() - 6..]
        .chunks_exact(3)
        .flat_map(|t| [t[0], t[2], t[1]])
        .collect();
    o.m.index.extend(back);
}

/// A direction in the frame of a wall: along it, up, and out of it.
fn from_wall(w: &Run, s: f64, t: f64, d: f64) -> V3 {
    [w.da * s + w.na * d, t, w.db * s + w.nb * d]
}

/// A climbing rose on its stem `pts` (from the ground up, then over the
/// door): shoots all the way, clusters of blossom between them.
pub(super) fn climbing_rose(o: &mut Out, w: &Run, pts: &[V3], bloom: Rgb, seed: u32) {
    let out = w.n();
    for (k, &p) in pts.iter().enumerate() {
        let k = k as u32;
        for j in 0..5u32 {
            let r = |salt: u32| wobble(k * 5 + j, seed ^ salt);
            // Fanned out over the wall, some reaching out from it.
            let turn = 1.35 * (0.4 * j as f64 - 0.8 + 0.35 * r(0x55));
            // (Each leans its own way: no two that share a foot in one plane.)
            let lift = [0.2, 0.47, 0.33, 0.6, 0.07][j as usize] + 0.03 * r(0x33);
            let size = 0.4 + 0.08 * r(0x21);
            let shade = 0.9 + 0.1 * r(0x17);
            card(
                o,
                p,
                from_wall(w, turn.sin(), turn.cos(), lift),
                out,
                [size, size],
                Spray::RoseShoot,
                shade_rgb(LEAF, shade),
            );
        }
        for j in 0..2u32 {
            let r = |salt: u32| wobble(k * 2 + j, seed ^ salt);
            if r(0x99) < -0.25 {
                continue;
            }
            let size = 0.21 + 0.05 * r(0x71);
            card(
                o,
                p,
                from_wall(w, 0.9 * r(0x43), 0.55 + 0.4 * r(0x39), 0.6),
                out,
                [size, size * 1.05],
                Spray::Roses,
                shade_rgb(bloom, 0.95 + 0.1 * r(0x13)),
            );
        }
    }
}

/// Flowers in a box under a window, from `s0` to `s1` along the wall, their
/// earth at `t`: leaves standing behind, others hanging over the rim.
pub(super) fn box_of_flowers(
    o: &mut Out,
    w: &Run,
    s0: f64,
    s1: f64,
    t: f64,
    bloom: Rgb,
    seed: u32,
) {
    let out = w.n();
    let n = ((s1 - s0 - 0.12) / 0.17).round().max(1.0) as u32;
    for k in 0..n {
        let r = |salt: u32| wobble(k, seed ^ salt);
        let s = s0 + 0.06 + (s1 - s0 - 0.12) * (k as f64 + 0.5 + 0.25 * r(0x11)) / n as f64;
        let high = 0.23 + 0.04 * r(0x23);
        // Neighbours overlap: three depths and three slopes in turn keep
        // them out of each other's plane.
        let row = (k % 3) as usize;
        let back = [0.08, 0.125, 0.1][row];
        card(
            o,
            w.p(s, t, back),
            from_wall(w, 0.3 * r(0x31), 1.0, [0.14, 0.46, 0.3][row]),
            out,
            [high * 1.45, high],
            Spray::BoxLeaves,
            shade_rgb(LEAF, 0.86 + 0.1 * r(0x37)),
        );
        card(
            o,
            w.p(s + 0.05 * r(0x41), t, back + 0.07),
            from_wall(
                w,
                0.4 * r(0x43),
                [0.6, 0.12, 0.36][row] + 0.06 * r(0x47),
                1.0,
            ),
            out,
            [0.29, 0.2],
            Spray::BoxLeaves,
            LEAF,
        );
        if r(0x53) > -0.6 {
            let high = 0.31 + 0.05 * r(0x59);
            card(
                o,
                w.p(s, t, back + 0.04),
                from_wall(
                    w,
                    0.35 * r(0x61),
                    1.0,
                    [0.3, 0.68, 0.48][row] + 0.05 * r(0x67),
                ),
                out,
                [high * 0.9, high],
                Spray::BoxFlowers,
                shade_rgb(bloom, 0.95 + 0.1 * r(0x71)),
            );
        }
    }
}

/// [`box_of_flowers`] before a front that faces -b at `front`, between two
/// places along it.
pub(in crate::settlement) fn flowers_before(
    o: &mut Out,
    [a0, a1]: V2,
    front: f64,
    t: f64,
    bloom: Rgb,
    seed: u32,
) {
    let w = Run {
        a0: 0.0,
        b0: front,
        da: 1.0,
        db: 0.0,
        na: 0.0,
        nb: -1.0,
    };
    box_of_flowers(o, &w, a0, a1, t, bloom, seed);
}

/// A tuft of weeds at the foot of a wall, its root at `at`: broad leaves low
/// down, a few long blades between them.
pub(super) fn weeds(o: &mut Out, w: &Run, at: V3, seed: u32) {
    for k in 0..5u32 {
        let r = |salt: u32| wobble(k, seed ^ salt);
        let blade = k < 3;
        let high = [0.46, 0.38, 0.3, 0.2, 0.17][k as usize] * (1.0 + 0.3 * r(0x15));
        card(
            o,
            at,
            // (Each leans its own way: no two that share a root in one plane.)
            from_wall(
                w,
                [-0.45, 0.4, 0.05, -0.9, 0.95][k as usize] + 0.15 * r(0x19),
                1.0,
                [0.1, 0.24, 0.5, 0.75, 1.1][k as usize] + 0.05 * r(0x23),
            ),
            w.n(),
            [high * if blade { 0.75 } else { 1.7 }, high],
            if blade { Spray::Leek } else { Spray::BoxLeaves },
            // (The leek's blades are blue: grass is not.)
            shade_rgb(
                if blade { [226, 206, 104] } else { LEAF },
                0.66 + 0.12 * r(0x29),
            ),
        );
    }
}

/// The plant in a pot of radius `r` whose earth is at `at`, in bloom or not.
pub(in crate::settlement) fn potted(o: &mut Out, at: V3, r: f64, bloom: Option<Rgb>, seed: u32) {
    let turn = wobble(3, seed);
    let out = |k: u32, n: u32| {
        let a = turn + std::f64::consts::TAU * k as f64 / n as f64;
        [a.cos(), 0.0, a.sin()]
    };
    for k in 0..4 {
        let d = out(k, 4);
        let high = r * (2.0 + 0.4 * wobble(k + 20, seed));
        card(
            o,
            at,
            [d[0] * 0.45, 1.0, d[2] * 0.45],
            d,
            [high * 1.4, high],
            Spray::BoxLeaves,
            shade_rgb(LEAF, 0.92 + 0.08 * wobble(k + 30, seed)),
        );
    }
    for k in 0..if bloom.is_some() { 3 } else { 0 } {
        let d = out(k, 3);
        let high = r * (2.7 + 0.4 * wobble(k + 40, seed));
        card(
            o,
            at,
            [d[0] * 0.3, 1.0, d[2] * 0.3],
            d,
            [high * 0.85, high],
            Spray::BoxFlowers,
            bloom.unwrap_or(LEAF),
        );
    }
}

/// The way `k` of `n` round a plant, turned by `turn`.
fn round(k: u32, n: u32, turn: f64) -> V3 {
    let a = turn + std::f64::consts::TAU * k as f64 / n as f64;
    [a.cos(), 0.0, a.sin()]
}

/// A cabbage standing in the bed at `at`: loose outer leaves, closer ones
/// round the head.
pub(in crate::settlement) fn cabbage(o: &mut Out, at: V3, seed: u32) {
    let size = 1.0 + 0.15 * wobble(1, seed);
    let turn = 3.0 * wobble(2, seed);
    for (ring, n, lean, foot, long) in [
        (0u32, 7u32, 0.62, 0.02, 0.2),
        (1, 5, 1.2, 0.045, 0.165),
        (2, 5, 4.0, 0.052, 0.145),
    ] {
        for k in 0..n {
            let r = |salt: u32| wobble(k + 10 * ring, seed ^ salt);
            let d = round(k, n, turn + ring as f64 * 0.5 + 0.15 * r(0x11));
            let long = long * size * (1.0 + 0.12 * r(0x21));
            card(
                o,
                [at[0] + d[0] * foot, at[1], at[2] + d[2] * foot],
                [d[0], lean + 0.12 * r(0x31), d[2]],
                d,
                [long * 1.05, long],
                Spray::CabbageLeaf,
                shade_rgb([236, 246, 182], 0.92 + 0.08 * r(0x41)),
            );
        }
    }
    o.ball(
        [at[0], at[1] + 0.075 * size, at[2]],
        [0.05 * size, 0.06 * size, 0.05 * size],
        6,
        BuildingMat::Plaster,
        [126, 156, 92],
    );
}

/// A cut cabbage of radius `r`, its middle at `at`: a firm head in two rounds
/// of leaves.
pub(in crate::settlement) fn cabbage_head(o: &mut Out, at: V3, r: f64, seed: u32) {
    let turn = 3.0 * wobble(2, seed);
    for (ring, n, lean, foot) in [(0u32, 5u32, 1.5, 0.62), (1, 4, 3.0, 0.5)] {
        for k in 0..n {
            let w = |salt: u32| wobble(k + 10 * ring, seed ^ salt);
            let d = round(k, n, turn + ring as f64 * 0.6 + 0.15 * w(0x11));
            let long = r * (1.75 + 0.15 * w(0x21));
            card(
                o,
                [
                    at[0] + d[0] * foot * r,
                    at[1] - r * 0.75,
                    at[2] + d[2] * foot * r,
                ],
                [d[0], lean + 0.2 * w(0x31), d[2]],
                d,
                [long * 1.05, long],
                Spray::CabbageLeaf,
                shade_rgb([236, 246, 182], 0.92 + 0.08 * w(0x41)),
            );
        }
    }
    o.ball(at, [r * 0.86; 3], 5, BuildingMat::Plaster, [150, 178, 104]);
}

/// A leek in the bed at `at`, its fan of leaves seen from every side.
pub(in crate::settlement) fn leek(o: &mut Out, at: V3, seed: u32) {
    let turn = 3.0 * wobble(1, seed);
    let high = 0.44 + 0.06 * wobble(2, seed);
    for k in 0..2 {
        let d = round(k, 4, turn);
        card(
            o,
            at,
            [d[0] * 0.08, 1.0, d[2] * 0.08],
            d,
            [high * 0.85, high],
            Spray::Leek,
            shade_rgb([240, 244, 206], 0.94 + 0.06 * wobble(k + 5, seed)),
        );
    }
}

/// Beans that climb a cane from its foot to `top`.
pub(in crate::settlement) fn beans(o: &mut Out, foot: V3, top: V3, seed: u32) {
    let up: V3 = std::array::from_fn(|k| top[k] - foot[k]);
    let high = (up[0] * up[0] + up[1] * up[1] + up[2] * up[2]).sqrt();
    let turn = 3.0 * wobble(1, seed);
    for k in 0..3 {
        let high = high * (0.96 + 0.08 * wobble(k + 5, seed));
        card(
            o,
            foot,
            up,
            round(k, 6, turn),
            [high * 0.34, high],
            Spray::Beans,
            shade_rgb(LEAF, 0.94 + 0.08 * wobble(k + 9, seed)),
        );
    }
}

/// The head of a bunch of herbs hung upside down: its stalks at `neck`,
/// `long` down from there and `r` to either side, in the hue of `c`.
#[cfg_attr(test, track_caller)]
pub(in crate::settlement) fn herbs(o: &mut Out, neck: V3, long: f64, r: f64, c: Rgb, seed: u32) {
    let turn = 3.0 * wobble(1, seed);
    // The picture is grey-green: brighter than itself, leaning to `c`.
    let most = c.iter().copied().max().unwrap_or(1).max(1) as f64;
    let tint = c.map(|v| (150.0 + 105.0 * v as f64 / most) as u8);
    for k in 0..3 {
        let d = round(k, 6, turn);
        let long = long * (1.0 + 0.08 * wobble(k + 5, seed));
        card(
            o,
            neck,
            [d[0] * 0.05, -1.0, d[2] * 0.05],
            d,
            [r * 2.6, long],
            Spray::Herbs,
            shade_rgb(tint, 0.95 + 0.08 * wobble(k + 9, seed)),
        );
    }
}

/// The sheet the cards are cut from: colour with alpha, one for all towns.
fn sheet() -> AlbedoMap {
    static SHEET: OnceLock<(u32, u32, MapBytes)> = OnceLock::new();
    let (width, height, rgba) = SHEET.get_or_init(|| {
        let bytes = include_bytes!("../../../assets/surfaces/leaf/sheet.webp");
        let map = image::load_from_memory_with_format(bytes, image::ImageFormat::WebP)
            .unwrap_or_else(|e| panic!("the built-in leaf sheet does not decode: {e}"))
            .into_rgba8();
        let (w, h) = map.dimensions();
        let mut rgba: MapBytes = map.into_raw().into();
        rgba.pack();
        (w, h, rgba)
    });
    AlbedoMap {
        width: *width,
        height: *height,
        rgba: rgba.clone(),
    }
}

/// Makes `mesh`, whose points are `m`'s, foliage: the sheet, light through
/// the leaves, and wind that moves a card's tip and leaves its foot.
pub(in crate::settlement) fn dress_leaves(mesh: &mut Mesh, m: &BuildingMesh) -> EngineResult<()> {
    let sway = |i: usize| {
        let [s, t] = m.uv[i];
        // (Herbs hang in kitchens, out of the wind.)
        let still = s as f64 > 0.5 && t as f64 * ROWS > 3.0;
        if still {
            0.0
        } else {
            0.14 * (1.0 - (t * ROWS as f32).fract())
        }
    };
    let leaf = |i: usize| SurfaceMaterial {
        roughness: 0.62,
        // Light through the leaf, sway, the card's own shade, shelter.
        detail_scale: 0.5,
        strata_strength: sway(i),
        seed: wobble(i as u32 / 4, 0x1eaf) as f32 * 0.5 + 0.5,
        warp_strength: 0.1,
        noise_gain: 0.0,
        profile: PROFILE_LEAF,
        coverage_level: 0.0,
        ..SurfaceMaterial::DEFAULT
    };
    let surfaces: Vec<SurfaceMaterial> = (0..m.position.len()).map(leaf).collect();
    mesh.set_surface_overrides(surfaces.into());
    // Snow lies tuft by tuft on a tree's crown. A rose under the eaves came
    // out as white blobs, for its cards are few and seen from close by.
    mesh.set_sheds_snow(true);
    mesh.set_albedo_map(sheet())
}

#[cfg(test)]
mod tests {
    use super::super::super::draw::engine_mesh;
    use super::super::super::town::{plan_town, TownSite};
    use super::*;

    #[test]
    #[ignore = "full"]
    fn flowers_are_cut_out_and_hold_on_to_their_foot() {
        let plan = plan_town(&TownSite::new(1, 0.0, 0.0, 1.0, &|_, _| 0.0));
        let green = (plan.buildings.iter())
            .map(|b| building_mesh_with(b, [b.cx, 0.0, b.cz], true, true))
            .flat_map(|m| crate::settlement::draw::split_by_mat(&m))
            .filter(|m| m.mat.first() == Some(&BuildingMat::Leaf))
            .max_by_key(|m| m.index.len())
            .expect("a town has flowers");
        let mesh = engine_mesh(&green, BuildingMat::Leaf, 0.7).unwrap();
        assert!(sheet().rgba.texel_alpha().cutout);
        assert!(mesh.material_maps().is_some_and(|m| m.sheds_snow));
        for (i, uv) in green.uv.iter().enumerate() {
            let at_foot = (uv[1] * ROWS as f32).fract() > 0.9;
            let sway = mesh
                .surface_overrides()
                .iter()
                .nth(i)
                .unwrap()
                .strata_strength;
            assert_eq!(sway < 0.01, at_foot, "{uv:?} sways {sway}");
        }
    }
}
