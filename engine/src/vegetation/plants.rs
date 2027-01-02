//! Wild plants of every climate, from bog moss to a dragon's blood tree:
//! meshes grown beforehand by an outside plant generator
//! (`engine/assets/plants/README.md`). They wear rows of the vegetation atlas
//! of their own and sway, shade and let the sun through like every other leaf.

use super::grow::{Part, VegVertex};
use super::{atlas, textured_mesh_with, TreeModel};
use crate::error::{EngineError, EngineResult};
use glam::Vec3;
use std::io::Read;
use std::sync::OnceLock;

const LEVELS: u32 = 3;
/// A part that wears bark: this and the strip.
const BARK: u32 = 1000;

/// The kinds of [`wild_plant_model`]. What is too small to stand alone comes
/// as a patch of several plants, half a metre across.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WildPlant {
    /// A banana: a stout stalk under torn leaves, with its fruit, 4.2 m.
    Banana,
    /// Great dark leaves full of holes, arching to the ground, 1.7 m.
    Monstera,
    /// A few upright leaves as long as an arm, 2.8 m.
    ElephantEar,
    /// Tall paddle leaves with hanging chains of pink bracts, 3.3 m.
    HangingHeliconia,
    /// Red claws standing among leaves, 1.7 m.
    ClawHeliconia,
    /// Canes with red torches on stems of their own, 2.3 m.
    TorchGinger,
    /// A knee-high rosette round a scarlet star, 0.5 m.
    Bromeliad,
    /// Velvet leaves with pale veins close to the ground, 0.8 m.
    Philodendron,
    /// A tree fern: a shaggy trunk under a wheel of fronds, 5 m.
    TreeFern,
    /// A slender heliconia with orange beaks, 1.4 m.
    ParrotHeliconia,
    /// A great fig on buttressed roots, wider than high, 17 m.
    FigTree,
    /// A tussock of sedge on a foot of its own dead leaves, 1.1 m.
    TussockSedge,
    /// Bulrushes with their brown maces, 1.8 m.
    Cattail,
    /// Cotton grass: white tufts over thin blades, 0.4 m.
    CottonGrass,
    /// Bogbean: threefold leaves and fringed white flowers, 0.4 m.
    Bogbean,
    /// Sundews: red rosettes of sticky leaves, flat on the ground.
    Sundew,
    /// Trumpet pitchers, veined and hooded, 0.7 m.
    PitcherPlant,
    /// A mangrove on looping stilt roots, 12 m.
    Mangrove,
    /// Red bog moss in cushions, a hand high.
    BogMoss,
    /// Bluebells, 0.3 m.
    Bluebell,
    /// Foxgloves, 1.5 m.
    Foxglove,
    /// A bramble with its berries, 1.2 m high and wider.
    Bramble,
    /// Red toadstools with white flecks, 0.2 m.
    FlyAgaric,
    /// Morels, a hand high.
    Morel,
    /// A hollow log, 2.5 m long.
    HollowLog,
    /// A hazel bush of many stems, 4.4 m.
    Hazel,
    /// Moss in deep green cushions, a hand high.
    CushionMoss,
    /// Lavender, 0.6 m.
    Lavender,
    /// Field poppies, 0.6 m.
    Poppy,
    /// A rockrose bush in white flowers, 0.8 m.
    Rockrose,
    /// Broom: green switches in yellow flowers, 1.9 m.
    Broom,
    /// Feather grass, pale and fine, 0.7 m.
    FeatherGrass,
    /// Gorse in flower, 1.1 m.
    Gorse,
    /// Dandelions, in flower and in seed, 0.3 m.
    Dandelion,
    /// A spear thistle, 1.1 m.
    Thistle,
    /// A prickly pear with its fruit, 2.1 m.
    PricklyPear,
    /// A blue agave, 1.3 m high and 3 m across.
    Agave,
    /// Spinifex: a hedgehog of hard yellow blades, 0.6 m.
    Spinifex,
    /// Sagebrush, silver grey, 1.3 m.
    Sagebrush,
    /// A golden barrel cactus, 0.8 m.
    BarrelCactus,
    /// A Joshua tree: shaggy arms ending in heads of daggers, 7 m.
    JoshuaTree,
    /// A dragon's blood tree: an umbrella of blades on bare limbs, 9.5 m.
    DragonTree,
    /// Aloes with toothed fleshy leaves, 0.6 m.
    Aloe,
    /// Edelweiss, 0.2 m.
    Edelweiss,
    /// A narrow young juniper, 2.5 m.
    Juniper,
    /// Bilberry with its berries, 0.5 m.
    Bilberry,
    /// Purple saxifrage in mats, 0.1 m.
    Saxifrage,
    /// Heather in flower, 0.6 m.
    Heather,
    /// Crowberry: a dark mat with black berries, 0.2 m.
    Crowberry,
    /// Tall spotted gentians, 0.5 m.
    Gentian,
    /// Mountain avens: white flowers on a mat of small leaves, 0.15 m.
    MountainAvens,
}

impl WildPlant {
    /// In the order of `PLANTS` in `tools/plants/grow.mjs`.
    pub const ALL: [WildPlant; 51] = [
        WildPlant::Banana,
        WildPlant::Monstera,
        WildPlant::ElephantEar,
        WildPlant::HangingHeliconia,
        WildPlant::ClawHeliconia,
        WildPlant::TorchGinger,
        WildPlant::Bromeliad,
        WildPlant::Philodendron,
        WildPlant::TreeFern,
        WildPlant::ParrotHeliconia,
        WildPlant::FigTree,
        WildPlant::TussockSedge,
        WildPlant::Cattail,
        WildPlant::CottonGrass,
        WildPlant::Bogbean,
        WildPlant::Sundew,
        WildPlant::PitcherPlant,
        WildPlant::Mangrove,
        WildPlant::BogMoss,
        WildPlant::Bluebell,
        WildPlant::Foxglove,
        WildPlant::Bramble,
        WildPlant::FlyAgaric,
        WildPlant::Morel,
        WildPlant::HollowLog,
        WildPlant::Hazel,
        WildPlant::CushionMoss,
        WildPlant::Lavender,
        WildPlant::Poppy,
        WildPlant::Rockrose,
        WildPlant::Broom,
        WildPlant::FeatherGrass,
        WildPlant::Gorse,
        WildPlant::Dandelion,
        WildPlant::Thistle,
        WildPlant::PricklyPear,
        WildPlant::Agave,
        WildPlant::Spinifex,
        WildPlant::Sagebrush,
        WildPlant::BarrelCactus,
        WildPlant::JoshuaTree,
        WildPlant::DragonTree,
        WildPlant::Aloe,
        WildPlant::Edelweiss,
        WildPlant::Juniper,
        WildPlant::Bilberry,
        WildPlant::Saxifrage,
        WildPlant::Heather,
        WildPlant::Crowberry,
        WildPlant::Gentian,
        WildPlant::MountainAvens,
    ];
}

/// A wild plant: three detail levels, swaying in the wind, with light through
/// its leaves. Its `trunk_radius` is what stops a walker, of those with a
/// trunk or a stalk. Three variants of the jungle's plants, two of the others.
/// They stand by the thousand: end the small ones well before a tree
/// ([`TreeModel::lod_levels_at`], 14, 40 and 90 m for those under 2 m).
pub fn wild_plant_model(kind: WildPlant, variant: u32) -> EngineResult<TreeModel> {
    let grown = read(kind as u32, variant)?;
    let mesh = |[wood, leaves]: &[Part; 2]| {
        textured_mesh_with(
            wood,
            leaves,
            atlas::PLANT_SKIN,
            grown.translucency,
            None,
            grown.roughness,
        )
    };
    let [near, mid, far] = &grown.levels;
    Ok(TreeModel {
        near: mesh(near)?,
        mid: mesh(mid)?,
        far: mesh(far)?,
        distant: None,
        height: grown.height,
        trunk_radius: grown.stalk,
        crown_radius: grown.reach,
    })
}

struct Grown {
    height: f32,
    reach: f32,
    stalk: f32,
    translucency: f32,
    roughness: f32,
    /// The wood and the leaves of each level.
    levels: [[Part; 2]; 3],
}

/// The built-in file, unpacked once.
fn file() -> EngineResult<&'static [u8]> {
    static FILE: OnceLock<Result<Vec<u8>, String>> = OnceLock::new();
    FILE.get_or_init(|| {
        let mut out = Vec::new();
        flate2::read::ZlibDecoder::new(&include_bytes!("../../assets/plants/wild.bin")[..])
            .read_to_end(&mut out)
            .map_err(|e| e.to_string())?;
        Ok(out)
    })
    .as_deref()
    .map_err(|e| damaged(e))
}

fn damaged(why: &str) -> EngineError {
    EngineError::InvalidValue(format!("the built-in wild plants cannot be read: {why}"))
}

/// Walks the file from its start.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> EngineResult<&'a [u8]> {
        let (head, rest) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| damaged("it ends early"))?;
        self.0 = rest;
        Ok(head)
    }
    fn u32(&mut self) -> EngineResult<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn f32(&mut self) -> EngineResult<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn vec3(&mut self) -> EngineResult<Vec3> {
        Ok(Vec3::new(self.f32()?, self.f32()?, self.f32()?))
    }
    /// `n` rows of `W` numbers 0 to 1, stored as planes of one or two bytes.
    fn planes<const W: usize>(&mut self, n: usize, bytes: usize) -> EngineResult<Vec<[f32; W]>> {
        let b = self.take(n * W * bytes)?;
        Ok((0..n)
            .map(|i| {
                std::array::from_fn(|k| {
                    let at = |y: usize| b[(k * bytes + y) * n + i] as f32;
                    match bytes {
                        1 => at(0) / 255.0,
                        _ => (at(0) + at(1) * 256.0) / 65535.0,
                    }
                })
            })
            .collect())
    }
    /// One level: how `write` and `planes` in `tools/plants/grow.mjs` write it.
    fn level(&mut self) -> EngineResult<[Part; 2]> {
        let mut parts = [Part::default(), Part::default()];
        for _ in 0..self.u32()? {
            self.part(&mut parts)?;
        }
        Ok(parts)
    }
    /// What wears one cell or one bark, added to the `wood` or the `leaves`.
    fn part(&mut self, [wood, leaves]: &mut [Part; 2]) -> EngineResult<()> {
        let cell = self.u32()?;
        let (n, tris) = (self.u32()? as usize, self.u32()? as usize);
        let (lo, size) = (self.vec3()?, self.vec3()?);
        let (from, wide) = ([self.f32()?, self.f32()?], [self.f32()?, self.f32()?]);
        let places = self.planes::<3>(n, 2)?;
        let normals = self.planes::<3>(n, 1)?;
        let colors = self.planes::<3>(n, 1)?;
        let uvs = self.planes::<2>(n, 2)?;
        let live = self.planes::<3>(n, 1)?;
        let corners = self.planes::<1>(tris * 3, 2)?;
        let uv = |[u, v]: [f32; 2]| {
            let [u, v] = [from[0] + u * wide[0], from[1] + v * wide[1]];
            match cell.checked_sub(BARK) {
                Some(strip) => [strip as f32 * 16.0 + u, v],
                None => [
                    ((cell % 4) as f32 + u) / 4.0,
                    ((cell / 4) as f32 + v) / atlas::LEAF_ROWS as f32,
                ],
            }
        };
        let part = if cell >= BARK { wood } else { leaves };
        let first = part.verts.len() as u32;
        part.verts.extend((0..n).map(|i| VegVertex {
            p: lo + Vec3::from(places[i]) * size,
            n: (Vec3::from(normals[i]) * 2.0 - 1.0).normalize_or(Vec3::Y),
            uv: uv(uvs[i]),
            wind: live[i][0],
            tint: live[i][1],
            occ: live[i][2],
            color: colors[i].map(|c| c * c),
            autumn: [0.0; 3],
            kind: 0.0,
            deciduous: 0.0,
        }));
        let corner = |i: usize| first + (corners[i][0] * 65535.0).round() as u32;
        part.tris
            .extend((0..tris).map(|t| [corner(t * 3), corner(t * 3 + 1), corner(t * 3 + 2)]));
        Ok(())
    }
    /// Past one plant without reading it.
    fn skip(&mut self) -> EngineResult<()> {
        self.take(20)?;
        for _ in 0..LEVELS {
            for _ in 0..self.u32()? {
                self.u32()?;
                let (n, tris) = (self.u32()? as usize, self.u32()? as usize);
                self.take(40 + n * (6 + 3 + 3 + 4 + 3) + tris * 6)?;
            }
        }
        Ok(())
    }
}

fn read(kind: u32, variant: u32) -> EngineResult<Grown> {
    let mut r = Reader(file()?);
    if [r.u32()?, r.u32()?] != [WildPlant::ALL.len() as u32, LEVELS] {
        return Err(damaged("other plants than the program knows"));
    }
    for _ in 0..kind {
        for _ in 0..r.u32()? {
            r.skip()?;
        }
    }
    for _ in 0..variant % r.u32()?.max(1) {
        r.skip()?;
    }
    Ok(Grown {
        height: r.f32()?,
        reach: r.f32()?,
        stalk: r.f32()?,
        translucency: r.f32()?,
        roughness: r.f32()?,
        levels: [r.level()?, r.level()?, r.level()?],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn every_wild_plant_grows_from_the_ground_in_three_lighter_levels() {
        for kind in WildPlant::ALL {
            for variant in 0..3 {
                let m = wild_plant_model(kind, variant).unwrap();
                let tris = [&m.near, &m.mid, &m.far].map(|m| m.face_count());
                assert!(
                    tris[0] * 2 > 3 * tris[1] && tris[1] > tris[2],
                    "{kind:?}: {tris:?}"
                );
                assert!(tris[2] < 1200, "{kind:?} is heavy from afar: {tris:?}");
                for mesh in [&m.near, &m.mid, &m.far] {
                    let (lo, hi) = mesh.bounds().unwrap();
                    // Clear corners of pictured sprigs may reach into the ground; nothing hangs over it
                    // (a toadstool as high as a hand may, by a finger's breadth, which grass hides).
                    assert!(lo.y < 0.01 + 0.05 * m.height, "{kind:?} hangs at {}", lo.y);
                    assert!(lo.y > -0.9, "{kind:?} stands at {}", lo.y);
                    assert!(hi.y > 0.7 * m.height, "{kind:?}: a level lost its top");
                    let shells = crate::inside_out::find(&mesh.build());
                    assert!(
                        shells.is_empty(),
                        "{kind:?} is inside out at {:?}",
                        shells[0]
                    );
                }
                assert!((0.05..20.0).contains(&m.height), "{kind:?}: {} m", m.height);
            }
        }
    }
}
