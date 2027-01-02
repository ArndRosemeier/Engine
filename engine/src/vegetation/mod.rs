//! Procedural trees and shrubs with wind, ported from AssetGenerator's
//! vegetation package (which came from the "scale" game).
//!
//! [`tree_model`] grows one of [`TreeSpecies::ALL`] (and [`shrub_model`] a shrub),
//! deterministic per `(species, variant)`. Each model has three meshes for
//! [`crate::world::World::spawn_lod`]: full detail (bark tubes and
//! alpha-tested leaf cards carrying whole twig clusters), a mid level
//! (main limbs, half the leaf tufts, larger) and a far level of a few hundred
//! triangles (trunk, limbs, and crossed cards with whole masses of foliage). All three sway in the
//! wind ([`crate::world::World::set_wind`]), shadows included, and turn with
//! the season ([`crate::world::World::set_season`]).
//!
//! The leaves and bark are pictures with their own relief in one shared
//! atlas (`engine/assets/vegetation`), so one entity draws a whole tree.

mod atlas;
pub mod great_tree;
mod grow;
mod hedge;
mod ivy;
mod ledge;
mod plants;
pub(crate) mod rng;
mod species;

use crate::ease::smoothstep as smooth;
use crate::srgb::to_linear as linear;
pub use hedge::{hedge_model, Hedge, HedgeModel, HedgeStyle};
pub use ivy::{Ivy, IvyGrowth, IvyModel};
pub use ledge::{Ledge, LedgeGrowth, LedgeModel};
pub use plants::{wild_plant_model, WildPlant};
pub use species::TreeSpecies;

use crate::color::Color;
use crate::error::EngineResult;
use crate::lod::LodLevel;
use crate::mesh::{AlbedoMap, MaterialMaps, Mesh, SurfaceMaterial};
use grow::{Part, VegVertex};
use species::Kind;

/// Shader profile ids of the vegetation surfaces (`SurfaceMaterial::profile`).
pub(crate) const PROFILE_LEAF: f32 = 8.0;
pub(crate) const PROFILE_BARK: f32 = 9.0;
pub(crate) const PROFILE_FAR: f32 = 10.0;

/// A grown tree or shrub: three detail levels and its size.
#[derive(Clone, Debug)]
pub struct TreeModel {
    /// Bark and every leaf card.
    pub near: Mesh,
    /// Trunk and main limbs, every other leaf tuft (grown to keep the crown full).
    pub mid: Mesh,
    /// A few limbs and masses of foliage, for the distance.
    pub far: Mesh,
    /// Still simpler, for trees whose `far` keeps every thinned tuft and
    /// beard of moss ([`tree_model_decayed`]): the trunk under the few masses
    /// of foliage a healthy tree shows from afar. See
    /// [`Self::lod_levels_past`].
    pub distant: Option<Mesh>,
    /// Top of the crown above the root (m).
    pub height: f32,
    pub trunk_radius: f32,
    /// Crown radius (m), handy for spacing.
    pub crown_radius: f32,
}

impl TreeModel {
    /// Average crown for a distant stand. Sample once when preparing a
    /// model. Skip trunks, bare snags and deadwood. Includes custom blooms.
    pub fn far_foliage(&self) -> Option<crate::stream::FarFoliage> {
        let (c, deciduous) = crown_color(&self.far)?;
        Some(crate::stream::FarFoliage {
            color: Color::rgb01_unchecked(c.x, c.y, c.z),
            coverage: 1.,
            height: self.height,
            deciduous,
        })
    }

    /// What stops a walker at this tree placed at `place`: its trunk, up to
    /// the crown (see [`crate::solids`]). On a streamed tile:
    /// `tile.place(id, place); tile.add_solid(tree.trunk_solid(&place));`.
    /// The crown stays open: one walks under the branches.
    pub fn trunk_solid(&self, place: &crate::place::Place) -> crate::solids::Solid {
        crate::solids::Solid::trunk(place, self.trunk_radius, self.height * 0.6)
    }

    /// The place on the tree's bark nearest to `want`, in its own frame: where
    /// a lantern, a nest or a crystal has something to hold on to. A branch
    /// guessed from the tree's size is seldom there. Looks at every point of
    /// the near mesh: ask once when preparing the model.
    pub fn bark_near(&self, want: glam::Vec3) -> Option<glam::Vec3> {
        let places = self.near.point_places().iter();
        places
            .zip(self.near.surface_overrides().iter())
            .filter(|(_, s)| s.profile == PROFILE_BARK)
            .map(|(&p, _)| p)
            .min_by(|a, b| {
                let far = |p: &glam::Vec3| p.distance_squared(want);
                far(a).total_cmp(&far(b))
            })
    }

    /// LOD levels for [`crate::world::World::spawn_lod`], with distances
    /// scaled to the tree's height (a 15 m tree: 45 m, 120 m, 900 m; shrubs
    /// keep their detail to at least 18 m).
    pub fn lod_levels(&self) -> Vec<LodLevel> {
        let k = (self.height / 15.0).clamp(0.4, 1.5);
        self.lod_levels_at(45.0 * k, 120.0 * k, 900.0 * k.max(0.5))
    }

    /// LOD levels ending at the given distances (metres).
    pub fn lod_levels_at(&self, near_m: f32, mid_m: f32, far_m: f32) -> Vec<LodLevel> {
        vec![
            LodLevel::new(self.near.clone(), near_m),
            LodLevel::new(self.mid.clone(), mid_m),
            LodLevel::new(self.far.clone(), far_m),
        ]
    }

    /// [`Self::lod_levels_at`] with [`Self::distant`] from `far_m` to
    /// `distant_m`, or `far` all the way for a model without one. For a wood
    /// of mossed trees seen over kilometres: a fifth of the triangles or less.
    pub fn lod_levels_past(
        &self,
        near_m: f32,
        mid_m: f32,
        far_m: f32,
        distant_m: f32,
    ) -> Vec<LodLevel> {
        let Some(distant) = &self.distant else {
            return self.lod_levels_at(near_m, mid_m, distant_m);
        };
        let mut levels = self.lod_levels_at(near_m, mid_m, far_m);
        levels.push(LodLevel::new(distant.clone(), distant_m));
        levels
    }
}

/// What the leaves of a model average to, linear, and whether most of them
/// turn in autumn.
fn crown_color(crown: &Mesh) -> Option<(glam::Vec3, bool)> {
    let mut sum = glam::Vec3::ZERO;
    let mut count = 0;
    let mut turns = 0;
    // What the picture on each leaf averages to. A point's own colour only
    // tints it: that of a pictured twig is white, whatever grows on it.
    let mut worn = vec![[1.0f32; 3]; crown.point_colors().len()];
    let surfaces = crown.surface_overrides();
    for corners in crown.face_uvs() {
        if surfaces
            .get(corners[0].0)
            .is_none_or(|s| s.profile != PROFILE_LEAF)
        {
            continue;
        }
        let (lo, hi) = corners
            .iter()
            .fold(([f32::MAX; 2], [f32::MIN; 2]), |(lo, hi), (_, uv)| {
                (
                    [0, 1].map(|k| lo[k].min(uv[k])),
                    [0, 1].map(|k| hi[k].max(uv[k])),
                )
            });
        let mean = atlas::leaf_mean(lo, hi);
        corners.iter().for_each(|(p, _)| worn[*p] = mean);
    }
    for ((color, surface), picture) in crown.point_colors().iter().zip(surfaces.iter()).zip(worn) {
        let mut c = color.truncate();
        if surface.profile == PROFILE_LEAF {
            c *= glam::Vec3::from(picture);
            let worn = (surface.coverage_level - 2.0).max(0.0);
            c = c.lerp(glam::Vec3::from(surface.orientation) * 0.85, worn);
        } else if surface.profile != PROFILE_FAR || surface.noise_gain < 0.25 {
            // As in the far shader, 0 is bark, 0.5 palm fronds and 1 crown.
            continue;
        }
        sum += c;
        turns += (surface.coverage_level == 1.0) as usize;
        count += 1;
    }
    if count == 0 {
        return None;
    }
    Some((sum / count as f32, turns * 2 > count))
}

/// Grow `species`; `variant` picks one of 64 individuals.
pub fn tree_model(species: TreeSpecies, variant: u32) -> EngineResult<TreeModel> {
    model(
        Kind::Tree(species),
        variant % 64,
        species.is_conifer(),
        None,
    )
}

/// Grow a shrub (odd variants are evergreen boxwood).
pub fn shrub_model(variant: u32) -> EngineResult<TreeModel> {
    model(Kind::Shrub, variant % 64, false, None)
}

/// A crown in colour: blossom, or leaves that are not green at all.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bloom {
    /// The colour (sRGB, 0 to 1). The leaf's own light and dark stay, so
    /// the crown keeps its texture.
    pub color: [f32; 3],
    /// How much of the crown wears it: 1 all of it, 0.6 six tufts in ten
    /// with green between.
    pub share: f32,
}

impl Bloom {
    /// `color` as it is seen: `rgb(226, 164, 48)` is gold.
    pub fn new(color: Color, share: f32) -> Self {
        Self {
            color: [color.r, color.g, color.b].map(crate::srgb::from_linear),
            share,
        }
    }
}

/// [`tree_model`] with its crown in `bloom`: a cherry in pink, a jacaranda
/// in violet, a tree of another world in teal. The colour stays all year
/// (such a tree does not turn in autumn), near and far alike.
pub fn tree_model_in_bloom(
    species: TreeSpecies,
    variant: u32,
    bloom: Bloom,
) -> EngineResult<TreeModel> {
    model(
        Kind::Tree(species),
        variant % 64,
        species.is_conifer(),
        Some(bloom),
    )
}

/// An old, worn, unhealthy look for a tree or shrub: the opposite of
/// pristine. Fen and swamp oaks hung with moss, half-dead willows, dead
/// snags, mossy deadwood. All parts are 0..1; [`Decay::default`] changes
/// nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Decay {
    /// Hanging moss (old man's beard) in grey-green beards from the limbs.
    pub moss: f32,
    /// Moss and lichen on the bark: green on the tops of limbs and the
    /// trunk's foot, pale grey-green crusts in blotches elsewhere.
    pub lichen: f32,
    /// Share of the leaves gone, in ragged holes; 1 is a dead, bare snag.
    pub sparse: f32,
    /// Foliage turned sickly: yellow-olive and brown-tinged, not fresh green.
    pub sickly: f32,
    /// Optional crown colour as for [`tree_model_in_bloom`].
    pub bloom: Option<Bloom>,
    /// Fire scars: the bark charred black from the foot up to about this
    /// height in metres, with a ragged edge (a wood a fire swept through).
    /// 0 is none; from 6 the whole tree is burnt, in cracked charcoal.
    pub char_m: f32,
}

impl Decay {
    /// A fen tree: hung with moss, lichened, its crown thin and sickly.
    pub fn fen() -> Self {
        Self {
            moss: 0.8,
            lichen: 0.8,
            sparse: 0.75,
            sickly: 0.7,
            bloom: None,
            char_m: 0.0,
        }
    }

    /// A dead snag: no leaves, lichen-crusted, a few moss beards.
    pub fn dead() -> Self {
        Self {
            moss: 0.15,
            lichen: 1.0,
            sparse: 1.0,
            sickly: 0.0,
            bloom: None,
            char_m: 0.0,
        }
    }
}

/// [`tree_model`] worn by `decay`: moss, lichen, a thin and sickly crown,
/// or dead. The same tree as [`tree_model`] gives (same species and
/// variant), so a decayed wood and a healthy one share their shapes.
pub fn tree_model_decayed(
    species: TreeSpecies,
    variant: u32,
    decay: &Decay,
) -> EngineResult<TreeModel> {
    decayed(
        Kind::Tree(species),
        variant % 64,
        species.is_conifer(),
        decay,
    )
}

/// [`shrub_model`] worn by `decay`.
pub fn shrub_model_decayed(variant: u32, decay: &Decay) -> EngineResult<TreeModel> {
    decayed(Kind::Shrub, variant % 64, false, decay)
}

/// [`stump_model`] or [`log_model`] (`log`) green with moss and lichen
/// (`lichen` 0..1).
pub fn deadwood_model_mossy(
    species: TreeSpecies,
    variant: u32,
    log: bool,
    lichen: f32,
) -> EngineResult<TreeModel> {
    let ([mut near, mut mid, mut far], height, radius) =
        grow::grow_deadwood(Kind::Tree(species), variant % 64, log);
    for p in [&mut near, &mut mid, &mut far] {
        lichen_bark(p, lichen, variant, true);
    }
    let empty = grow::Part::default();
    let mesh = |p: &grow::Part| textured_mesh(p, &empty, 0, 0.0, None);
    Ok(TreeModel {
        near: mesh(&near)?,
        mid: mesh(&mid)?,
        far: mesh(&far)?,
        distant: None,
        height,
        trunk_radius: radius,
        crown_radius: radius,
    })
}

/// At or above this char depth (metres), deadwood switches to full-black
/// alligator-charred bark with no unburnt patches.
const FULL_CHAR_M: f32 = 2.5;

/// At or above this char depth (metres) a standing tree is burnt from foot
/// to top, in alligator-charred bark.
const BURNT_THROUGH_M: f32 = 6.0;

/// The colour of soot, linear. Real charcoal is about this light; a tree of
/// a tenth of it was a black hole in the picture under a grey sky.
const COAL: [f32; 3] = [0.030, 0.031, 0.032];

/// Low translucency for hanging moss beards so sunlight does not make them
/// glow neon yellow-green.
const MOSS_TRANSLUCENCY: f32 = 0.14;

/// Apply lichen and fire char to one deadwood part (a fallen log or stump).
fn apply_deadwood_char(part: &mut grow::Part, char_m: f32, lichen: f32, variant: u32, log: bool) {
    let full_char = char_m >= FULL_CHAR_M;
    if full_char {
        grow::retarget_bark_strip(part, grow::CHAR_BARK_STRIP);
    } else {
        lichen_bark(part, lichen * (1.0 - char_m / FULL_CHAR_M), variant, true);
    }
    char_bark(part, char_m, variant, log || full_char, Bark::Picture);
}

/// [`stump_model`] or [`log_model`] (`log`) burnt: a stump charred black
/// up to about `char_m` metres, a log blackened in long patches up to full
/// alligator-charred charcoal black at `char_m >= 2.5`. Lichen as for
/// [`deadwood_model_mossy`].
pub fn deadwood_model_charred(
    species: TreeSpecies,
    variant: u32,
    log: bool,
    char_m: f32,
    lichen: f32,
) -> EngineResult<TreeModel> {
    let char_m = if char_m.is_finite() {
        char_m.max(0.0)
    } else {
        0.0
    };
    let ([mut near, mut mid, mut far], height, radius) =
        grow::grow_deadwood(Kind::Tree(species), variant % 64, log);
    for p in [&mut near, &mut mid, &mut far] {
        apply_deadwood_char(p, char_m, lichen, variant, log);
    }
    let empty = grow::Part::default();
    let mesh = |p: &grow::Part| textured_mesh(p, &empty, 0, 0.0, None);
    Ok(TreeModel {
        near: mesh(&near)?,
        mid: mesh(&mid)?,
        far: mesh(&far)?,
        distant: None,
        height,
        trunk_radius: radius,
        crown_radius: radius,
    })
}

fn decayed(kind: Kind, variant: u32, conifer: bool, d: &Decay) -> EngineResult<TreeModel> {
    let unit = |v: f32| {
        if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let (moss, lichen, sparse, sickly) =
        (unit(d.moss), unit(d.lichen), unit(d.sparse), unit(d.sickly));
    let bloom = d
        .bloom
        .filter(|b| b.share.is_finite() && b.share > 0.0 && b.color.iter().all(|c| c.is_finite()))
        // Sickly: most tufts wear a dull yellow-olive all year, the rest
        // stay a darkened green (the leaf's light and dark are kept).
        .or_else(|| {
            (sickly > 0.0).then_some(Bloom {
                color: [0.42, 0.4, 0.22],
                share: 0.3 + 0.6 * sickly,
            })
        });
    let palm = kind == Kind::Tree(TreeSpecies::Palm);
    let mut g = grow::grow(kind, variant, if palm { 0.0 } else { moss }, sparse);
    let dead = sparse >= 0.97;
    // Bark: moss and lichen.
    let char_m = if d.char_m.is_finite() {
        d.char_m.max(0.0)
    } else {
        0.0
    };
    for p in [&mut g.near.wood, &mut g.mid_wood] {
        lichen_bark(p, lichen, variant, false);
        if char_m >= BURNT_THROUGH_M {
            grow::retarget_bark_strip(p, grow::CHAR_BARK_STRIP);
        }
        char_bark(p, char_m, variant, false, Bark::Picture);
    }
    if let Some((w, _)) = &mut g.far_curtains {
        lichen_bark(w, lichen, variant, false);
        if char_m >= BURNT_THROUGH_M {
            grow::retarget_bark_strip(w, grow::CHAR_BARK_STRIP);
        }
        char_bark(w, char_m, variant, false, Bark::Picture);
    }
    char_bark(&mut g.near.far, char_m, variant, false, Bark::Plain);
    // Crown: holes, sickly colour.
    if !palm {
        for p in [&mut g.near.leaves, &mut g.mid_leaves] {
            thin_cards(p, sparse, variant);
        }
        if let Some((_, l)) = &mut g.far_curtains {
            thin_cards(l, sparse, variant);
        }
    }
    let sick = |c: &mut [f32; 3], k: f32| {
        // Toward a dull olive-brown: darker, less green (the green of a
        // yellow leaf drops more than its red), its blue kept, so a bright
        // yellow-green greys rather than turning golden.
        let t = [0.84, 0.64, 0.8];
        for (v, m) in c.iter_mut().zip(t) {
            *v *= 1.0 + (m - 1.0) * k;
        }
    };
    for p in [&mut g.near.leaves, &mut g.mid_leaves] {
        for v in &mut p.verts {
            sick(&mut v.color, sickly * (0.75 + 0.5 * v.tint));
        }
    }
    if let Some((_, l)) = &mut g.far_curtains {
        for v in &mut l.verts {
            sick(&mut v.color, sickly * (0.75 + 0.5 * v.tint));
        }
    }
    // The far crown: sickly as the near tufts are, darker, and drawn in
    // toward the stem as the crown thins, so a sickly tree far off is no
    // round healthy ball.
    let crown = &mut g.near.far_crown.verts;
    let centre = crown.iter().map(|v| v.p).sum::<glam::Vec3>() / crown.len().max(1) as f32;
    for v in crown {
        if bloom.is_none() {
            sick(&mut v.color, sickly);
        }
        for c in &mut v.color {
            *c *= 1.0 - 0.3 * sparse;
        }
        let shrink = 1.0 - 0.35 * sparse;
        v.p.x = centre.x + (v.p.x - centre.x) * shrink;
        v.p.z = centre.z + (v.p.z - centre.z) * shrink;
        v.p.y = centre.y + (v.p.y - centre.y) * (1.0 - 0.15 * sparse);
    }
    let leaf_cell = match kind {
        Kind::Tree(TreeSpecies::Palm) => 12,
        _ => species::species_cfg(kind, variant).leaf_cell,
    };
    let translucency = if conifer { 0.35 } else { 0.85 };
    let (moss_near, moss_mid, moss_far) = match &g.moss {
        Some((n, m, f)) => (Some(n), Some(m), Some(f)),
        None => (None, None, None),
    };
    let mesh = |wood: &grow::Part, leaves: &grow::Part, moss: Option<&grow::Part>| {
        textured_mesh_core(
            wood,
            leaves,
            leaf_cell,
            translucency,
            bloom,
            0.78,
            None,
            moss,
        )
    };
    let near = mesh(&g.near.wood, &g.near.leaves, moss_near)?;
    let mid = mesh(&g.mid_wood, &g.mid_leaves, moss_mid)?;
    let far = if dead {
        // Bare: the trunk and main limbs, no crown.
        mesh(&g.mid_wood, &grow::Part::default(), None)?
    } else if let Some((wood, leaves)) = &g.far_curtains {
        // A few thinned, sickly cards on the limbs, and the moss beards.
        mesh(wood, leaves, moss_far)?
    } else {
        far_tree_mesh(&g.near, leaf_cell, translucency, bloom)?
    };
    let worn = !dead && g.far_curtains.is_some() && !g.near.far_crown.verts.is_empty();
    let mut distant = None;
    if worn {
        let look = |tree: &grow::Grown| far_tree_mesh(tree, leaf_cell, translucency, bloom);
        // In the colour of the level before it, or a tree greens in the
        // moment it gets far enough.
        let first = look(&g.near)?;
        if let (Some((want, _)), Some((is, _))) = (crown_color(&far), crown_color(&first)) {
            let more = want / is.max(glam::Vec3::splat(1e-3));
            for v in &mut g.near.far_crown.verts {
                v.color = (glam::Vec3::from(v.color) * more).into();
            }
        }
        distant = Some(look(&g.near)?);
    }
    Ok(TreeModel {
        near,
        mid,
        far,
        distant,
        height: g.near.height,
        trunk_radius: g.near.trunk_radius,
        crown_radius: g.near.crown_radius,
    })
}

/// Drop a `share` of the leaf cards (four corners each) in ragged holes:
/// clumped by a noise over the crown, so whole tufts go, not every other
/// leaf.
fn thin_cards(part: &mut grow::Part, share: f32, seed: u32) {
    if share <= 0.0 || !part.verts.len().is_multiple_of(4) || part.tris.len() != part.verts.len() {
        return;
    }
    // The tufts of a thin crown are small (`grow::grow`): more of them stay.
    let share = if share < 0.97 { share * 0.75 } else { share };
    let cards = part.verts.len() / 4;
    let mut keep = vec![false; cards];
    for (c, k) in keep.iter_mut().enumerate() {
        let p = part.verts[c * 4].p;
        let n = rng::noise3(seed ^ 0x5AE5, p * 0.45) * 0.5 + 0.5;
        let r = rng::noise3(seed ^ 0x5AE6, p * 3.1) * 0.5 + 0.5;
        *k = n * 0.7 + r * 0.3 >= share;
    }
    let mut out = grow::Part::default();
    let mut map = vec![u32::MAX; part.verts.len()];
    for (c, _) in keep.iter().enumerate().filter(|(_, k)| **k) {
        for (i, m) in map.iter_mut().enumerate().skip(c * 4).take(4) {
            *m = out.verts.len() as u32;
            out.verts.push(part.verts[i]);
        }
    }
    for t in &part.tris {
        if t.iter().all(|&i| map[i as usize] != u32::MAX) {
            out.tris.push(t.map(|i| map[i as usize]));
        }
    }
    *part = out;
}

/// How bright moss stands on this tree's bark (it multiplies the bark's own
/// colour, so pale bark needs less). Trees of dry land have none.
fn foot_moss_light(kind: Kind) -> Option<f32> {
    use TreeSpecies as T;
    let Kind::Tree(species) = kind else {
        return None;
    };
    match species {
        T::Birch => Some(0.3),
        T::Plane => Some(0.4),
        T::Fir => Some(0.7),
        T::Linden | T::Maple | T::Oak | T::Pine | T::Spruce | T::Chestnut | T::Willow => Some(1.0),
        _ => None,
    }
}

/// Moss creeping up from the ground over the roots of a living tree, in
/// tongues, a knee high at most.
fn moss_foot(wood: &mut grow::Part, seed: u32, light: f32) {
    for v in &mut wood.verts {
        let patch = rng::noise3(seed ^ 0x3057, v.p * glam::Vec3::new(2.4, 0.6, 2.4)) * 0.5 + 0.5;
        let m = 0.85 * smooth(0.25, 0.75, patch + 0.55 - v.p.y * 1.1);
        for (c, moss) in v.color.iter_mut().zip([0.95, 1.75, 0.5]) {
            *c *= 1.0 + (moss * light - 1.0) * m;
        }
    }
}

/// Tint bark with moss and lichen (`amount` 0..1): moss green on the tops
/// of limbs and round the foot, pale grey-green lichen crusts in blotches.
/// `lying`: a log or stump, mossed all over its top.
fn lichen_bark(part: &mut grow::Part, amount: f32, seed: u32, lying: bool) {
    if amount <= 0.0 {
        return;
    }
    // Moss lifts green out of brown bark (a plain dark green would only
    // blacken it).
    let moss = [0.85, 1.55, 0.5];
    // Vertex colours are f32: a pale crust may lighten the dark bark.
    let lichen = [1.55, 1.65, 1.35];
    for v in &mut part.verts {
        let up = v.n.y.max(0.0);
        let foot = (1.0 - v.p.y / 2.5).clamp(0.0, 1.0);
        let patch = rng::noise3(seed ^ 0x3055, v.p * 1.6) * 0.5 + 0.5;
        let fine = rng::noise3(seed ^ 0x3056, v.p * 5.0) * 0.5 + 0.5;
        let m = ((up * if lying { 1.3 } else { 0.9 } + foot * 0.6) * (0.5 + patch) - 0.35)
            .clamp(0.0, 1.0)
            * amount;
        let l = (smooth(0.45, 0.7, patch * 0.6 + fine * 0.4) * amount * (1.0 - m)).clamp(0.0, 1.0);
        for i in 0..3 {
            let c = 1.0 + (moss[i] - 1.0) * m;
            v.color[i] *= c * (1.0 + (lichen[i] - 1.0) * l);
        }
    }
}

/// Fire-blackened bark: standing wood up to about `char_m` (a ragged edge,
/// higher on one side, as a fire leans with the wind), lying wood in long
/// patches reaching full matte charcoal black by [`FULL_CHAR_M`] (2.5 m).
/// A burnt vertex gets the tint that brings its bark's picture to [`COAL`],
/// so white birch and dark pine burn to the same neutral soot.
fn char_bark(part: &mut grow::Part, char_m: f32, seed: u32, lying: bool, bark: Bark) {
    if char_m <= 0.0 {
        return;
    }
    let share = (char_m / FULL_CHAR_M).clamp(0.0, 1.0);
    for v in &mut part.verts {
        if v.kind > 0.5 {
            continue; // foliage
        }
        let (c, coal_mod) = if lying {
            let patch =
                rng::noise3(seed ^ 0xc4a8, v.p * glam::Vec3::new(0.6, 1.8, 1.8)) * 0.5 + 0.5;
            if char_m >= FULL_CHAR_M {
                // Full-char deadwood: 100% charred with subtle organic soot variation.
                (1.0, 0.88 + 0.24 * patch)
            } else {
                let lo = (1.0 - share) * 0.82 - 0.04;
                (smooth(lo, lo + 0.14, patch), 1.0)
            }
        } else if char_m >= BURNT_THROUGH_M {
            let patch = rng::noise3(seed ^ 0xc4a7, v.p * glam::Vec3::new(1.8, 0.6, 1.8));
            (1.0, 1.0 + 0.25 * patch)
        } else {
            let ragged = rng::noise3(seed ^ 0xc4a7, v.p * glam::Vec3::new(2.2, 0.8, 2.2));
            let side = (v.p.x * 0.8 + v.p.z * 0.6).clamp(-1.0, 1.0) * 0.25;
            let top = char_m * (1.0 + 0.35 * ragged + side);
            (1.0 - smooth(top - 0.25, top + 0.1, v.p.y), 1.0)
        };
        let under = bark.colour_under(v.uv);
        for ((x, coal), under) in v.color.iter_mut().zip(COAL).zip(under) {
            *x += (coal * coal_mod / under - *x) * c;
        }
    }
}

/// What a wood vertex's colour multiplies.
#[derive(Clone, Copy)]
enum Bark {
    /// Its strip of the bark atlas.
    Picture,
    /// Nothing: the colour is the wood's own (the far trunks).
    Plain,
}

impl Bark {
    fn colour_under(self, uv: [f32; 2]) -> [f32; 3] {
        match self {
            Self::Picture => atlas::strip_mean((uv[0] / 16.0).floor().max(0.0) as u32),
            Self::Plain => [1.0; 3],
        }
    }
}

/// Surface roughness for wood vertices: living bark at 0.92, rising to
/// dead-matte charcoal (0.98) where darkened by fire.
fn wood_roughness(color: [f32; 3]) -> f32 {
    let lum = (color[0] + color[1] + color[2]) / 3.0;
    0.92 + 0.06 * (1.0 - smooth(0.35, 0.6, lum))
}

/// A tree stump of `species`: its bark, flared at the foot, 0.35 to 0.9 m
/// high, cut a little aslant with the growth rings showing. `variant`
/// picks one of many. Place it on the ground like a tree; it is low enough
/// to step past but makes a fine solid ([`TreeModel::trunk_solid`]).
pub fn stump_model(species: TreeSpecies, variant: u32) -> EngineResult<TreeModel> {
    deadwood(species, variant, false)
}

/// A fallen log of `species`: 2.8 to 6.5 m along +x (centred on the
/// origin), lying on the ground, bowed a little, sawn ends showing their
/// rings. Turn it with the place's yaw.
pub fn log_model(species: TreeSpecies, variant: u32) -> EngineResult<TreeModel> {
    deadwood(species, variant, true)
}

/// A fern (bracken): a rosette of arching fronds about knee high, for
/// forest floors and shady banks; three detail levels like a shrub. Its
/// `height` is the frond tops, `crown_radius` how far the fronds reach.
pub fn fern_model(variant: u32) -> EngineResult<TreeModel> {
    let ([near, mid, far], height, reach) = grow::build_fern(variant % 64);
    let empty = grow::Part::default();
    Ok(TreeModel {
        near: textured_mesh(&empty, &near, atlas::FERN, 0.85, None)?,
        mid: textured_mesh(&empty, &mid, atlas::FERN, 0.85, None)?,
        far: textured_mesh(&empty, &far, atlas::FERN, 0.85, None)?,
        distant: None,
        height,
        trunk_radius: 0.0,
        crown_radius: reach,
    })
}

/// Reeds (bulrushes): a clump of tall blades and a few brown seed heads,
/// about 1 to 2 m, for the shallows and banks of still water; three detail
/// levels, swaying in the wind, plain coloured (no leaf texture). Stand
/// them where the water is 0 to 0.5 m deep. `height` is the tallest blade,
/// `crown_radius` how far the blades lean out.
pub fn reed_model(variant: u32) -> EngineResult<TreeModel> {
    let ([near, mid, far], height, reach) = grow::build_reeds(variant % 64);
    Ok(TreeModel {
        near: far_mesh(&near)?,
        mid: far_mesh(&mid)?,
        far: far_mesh(&far)?,
        distant: None,
        height,
        trunk_radius: 0.0,
        crown_radius: reach,
    })
}

fn deadwood(species: TreeSpecies, variant: u32, log: bool) -> EngineResult<TreeModel> {
    let ([near, mid, far], height, radius) =
        grow::grow_deadwood(Kind::Tree(species), variant % 64, log);
    let empty = grow::Part::default();
    let mesh = |p: &grow::Part| textured_mesh(p, &empty, 0, 0.0, None);
    Ok(TreeModel {
        near: mesh(&near)?,
        mid: mesh(&mid)?,
        far: mesh(&far)?,
        distant: None,
        height,
        trunk_radius: radius,
        crown_radius: radius,
    })
}

/// [`shrub_model`] in `bloom`: a flowering bush.
pub fn shrub_model_in_bloom(variant: u32, bloom: Bloom) -> EngineResult<TreeModel> {
    model(Kind::Shrub, variant % 64, false, Some(bloom))
}

fn model(kind: Kind, variant: u32, conifer: bool, bloom: Option<Bloom>) -> EngineResult<TreeModel> {
    let bloom = bloom
        .filter(|b| b.share.is_finite() && b.share > 0.0 && b.color.iter().all(|c| c.is_finite()))
        .map(|b| Bloom {
            color: b.color.map(|c| c.clamp(0.0, 1.0)),
            share: b.share.min(1.0),
        });
    let mut g = grow::grow(kind, variant, 0.0, 0.0);
    if let Some(light) = foot_moss_light(kind) {
        moss_foot(&mut g.near.wood, variant, light);
        moss_foot(&mut g.mid_wood, variant, light);
    }
    let leaf_cell = match kind {
        Kind::Tree(TreeSpecies::Palm) => 12,
        _ => species::species_cfg(kind, variant).leaf_cell,
    };
    let translucency = if conifer { 0.35 } else { 0.85 };
    let near = textured_mesh(&g.near.wood, &g.near.leaves, leaf_cell, translucency, bloom)?;
    let mid = textured_mesh(&g.mid_wood, &g.mid_leaves, leaf_cell, translucency, bloom)?;
    let far = match &g.far_curtains {
        Some((wood, leaves)) => textured_mesh(wood, leaves, leaf_cell, translucency, bloom)?,
        None => far_tree_mesh(&g.near, leaf_cell, translucency, bloom)?,
    };
    Ok(TreeModel {
        near,
        mid,
        far,
        distant: None,
        height: g.near.height,
        trunk_radius: g.near.trunk_radius,
        crown_radius: g.near.crown_radius,
    })
}

fn surface(
    profile: f32,
    v: &VegVertex,
    roughness: f32,
    extra: f32,
    autumn: [f32; 3],
    turns: f32,
) -> SurfaceMaterial {
    SurfaceMaterial {
        roughness,
        metallic: 0.0,
        emission: 0.0,
        detail_scale: extra,
        strata_strength: v.wind,
        seed: v.tint,
        warp_strength: v.occ,
        noise_gain: v.kind,
        orientation: autumn,
        profile,
        coverage_direction: [0.0; 3],
        coverage_level: turns,
        coverage_softness: 0.0,
        coverage_strength: 0.0,
        overlay_roughness: 0.0,
        overlay_metallic: 0.0,
        glow_channel: 0,
        own_color: false,
    }
}

fn push_part(
    mesh: &mut Mesh,
    surfaces: &mut Vec<SurfaceMaterial>,
    part: &Part,
    uv_of: impl Fn(&VegVertex) -> [f32; 2],
    surf_of: impl Fn(&VegVertex) -> SurfaceMaterial,
) -> EngineResult<()> {
    let mut ids = Vec::with_capacity(part.verts.len());
    for v in &part.verts {
        let id = mesh.add_point(v.p)?;
        ids.push(id);
        mesh.set_point_normal(id, v.n)?;
        mesh.set_point_uv(id, uv_of(v))?;
        mesh.set_point_color(
            id,
            Color {
                r: v.color[0],
                g: v.color[1],
                b: v.color[2],
                a: 1.0,
            },
        )?;
        surfaces.push(surf_of(v));
    }
    for t in &part.tris {
        mesh.add_triangle(ids[t[0] as usize], ids[t[1] as usize], ids[t[2] as usize])?;
    }
    Ok(())
}

fn textured_mesh(
    wood: &Part,
    leaves: &Part,
    leaf_cell: u32,
    translucency: f32,
    bloom: Option<Bloom>,
) -> EngineResult<Mesh> {
    textured_mesh_with(wood, leaves, leaf_cell, translucency, bloom, 0.78)
}

/// [`textured_mesh`] with the leaves' roughness (glossy ivy is lower).
fn textured_mesh_with(
    wood: &Part,
    leaves: &Part,
    leaf_cell: u32,
    translucency: f32,
    bloom: Option<Bloom>,
    leaf_roughness: f32,
) -> EngineResult<Mesh> {
    textured_mesh_core(
        wood,
        leaves,
        leaf_cell,
        translucency,
        bloom,
        leaf_roughness,
        None,
        None,
    )
}

/// [`textured_mesh_with`] and a solid `core` in plain colour.
#[allow(clippy::too_many_arguments)]
fn textured_mesh_core(
    wood: &Part,
    leaves: &Part,
    leaf_cell: u32,
    translucency: f32,
    bloom: Option<Bloom>,
    leaf_roughness: f32,
    core: Option<&Part>,
    moss: Option<&Part>,
) -> EngineResult<Mesh> {
    let mut mesh = Mesh::new();
    let mut surfaces = Vec::new();
    push_part(
        &mut mesh,
        &mut surfaces,
        wood,
        |v| v.uv,
        |v| surface(PROFILE_BARK, v, wood_roughness(v.color), 0.0, [0.0; 3], 0.0),
    )?;
    // In bloom: the colour rides where the autumn colour does, and "turns"
    // of 2 + share tells the shader it is worn all year by that share of
    // the tufts.
    let aut = match bloom {
        Some(b) => [b.color[0], b.color[1], b.color[2], 2.0 + b.share],
        None => atlas::AUTUMN[(leaf_cell % atlas::LEAF_CELLS) as usize],
    };
    let autumn = [linear(aut[0]), linear(aut[1]), linear(aut[2])];
    push_part(
        &mut mesh,
        &mut surfaces,
        leaves,
        |v| [v.uv[0], v.uv[1] * atlas::LEAF_V_SCALE],
        |v| {
            surface(
                PROFILE_LEAF,
                v,
                leaf_roughness,
                translucency,
                autumn,
                aut[3],
            )
        },
    )?;
    if let Some(moss) = moss {
        // Hanging moss: weathered grey-olive all year, low translucency so
        // sunlight does not make beards glow neon green.
        push_part(
            &mut mesh,
            &mut surfaces,
            moss,
            |v| [v.uv[0], v.uv[1] * atlas::LEAF_V_SCALE],
            |v| surface(PROFILE_LEAF, v, 0.94, MOSS_TRANSLUCENCY, [0.0; 3], 0.0),
        )?;
    }
    if let Some(core) = core {
        push_part(
            &mut mesh,
            &mut surfaces,
            core,
            |_| [0.0, 0.0],
            |v| surface(PROFILE_FAR, v, 0.9, 0.0, v.autumn, v.deciduous),
        )?;
    }
    mesh.set_surface_overrides(surfaces.into());
    let a = atlas::atlas();
    mesh.set_albedo_map(AlbedoMap {
        width: atlas::ATLAS_W,
        height: atlas::ATLAS_H,
        rgba: a.color.clone(),
    })?;
    mesh.set_material_maps(MaterialMaps {
        normal: Some(AlbedoMap {
            width: atlas::ATLAS_W,
            height: atlas::ATLAS_H,
            rgba: a.normal.clone(),
        }),
        normal_scale: 1.1,
        roughness: 0.9,
        ..MaterialMaps::default()
    })?;
    Ok(mesh)
}

/// A hedge's mesh: bark stems and leaf cards (textured) round a solid
/// core in plain colour.
fn hedge_mesh(wood: &Part, leaves: &Part, core: &Part, bloom: Option<Bloom>) -> EngineResult<Mesh> {
    textured_mesh_core(wood, leaves, 17, 0.7, bloom, 0.78, Some(core), None)
}

/// The level a tree stands in from about 120 m on: its trunk and limbs in
/// plain colour, its crown a few masses of foliage. A palm is all plain.
fn far_tree_mesh(
    tree: &grow::Grown,
    leaf_cell: u32,
    translucency: f32,
    bloom: Option<Bloom>,
) -> EngineResult<Mesh> {
    if tree.far_crown.verts.is_empty() {
        return far_mesh(&tree.far);
    }
    textured_mesh_core(
        &Part::default(),
        &tree.far_crown,
        leaf_cell,
        translucency,
        bloom,
        0.78,
        Some(&tree.far),
        None,
    )
}

fn far_mesh(far: &Part) -> EngineResult<Mesh> {
    let mut mesh = Mesh::new();
    let mut surfaces = Vec::new();
    push_part(
        &mut mesh,
        &mut surfaces,
        far,
        |_| [0.0, 0.0],
        |v| surface(PROFILE_FAR, v, 0.9, 0.0, v.autumn, v.deciduous),
    )?;
    mesh.set_surface_overrides(surfaces.into());
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The land carries thousands of bushes at once, nearly all of them far.
    #[test]
    #[ignore = "full"]
    fn a_far_bush_is_a_handful_of_leaves() {
        for k in 0..6 {
            let bush = shrub_model(k).unwrap();
            let far = bush.far.build().triangle_count();
            println!("bush {k}: {far} triangles");
            assert!((40..=250).contains(&far), "{k}: {far}");
        }
    }

    /// A wood of mossed chestnuts once cost ten times what one of healthy
    /// ones did from afar, and looked the same.
    #[test]
    #[ignore = "full"]
    fn moss_on_a_full_crown_costs_nothing_from_afar() {
        let moss = Decay {
            sparse: 0.08,
            sickly: 0.0,
            ..Decay::fen()
        };
        let far = |tree: TreeModel| tree.far.build().triangle_count();
        for k in 0..3 {
            let healthy = far(tree_model(TreeSpecies::Chestnut, k).unwrap());
            let mossed = far(tree_model_decayed(TreeSpecies::Chestnut, k, &moss).unwrap());
            assert_eq!(mossed, healthy);
            let worn = tree_model_decayed(TreeSpecies::Chestnut, k, &Decay::fen()).unwrap();
            let distant = worn.distant.as_ref().unwrap().build().triangle_count();
            let [far_look, look] =
                [&worn.far, worn.distant.as_ref().unwrap()].map(|m| crown_color(m).unwrap().0);
            println!("{k}: {distant} triangles, {far_look} then {look}");
            assert!(far_look.distance(look) < 0.15 * far_look.length());
            assert_eq!(distant, healthy);
            assert_eq!(worn.lod_levels_past(40., 120., 450., 900.).len(), 4);
            assert!(far(worn) > healthy);
        }
    }

    #[test]
    #[ignore = "full"]
    fn no_plant_is_drawn_inside_out() {
        let mut made: Vec<(String, Vec<LodLevel>)> = vec![];
        for species in TreeSpecies::ALL {
            for variant in 0..4 {
                let tree = tree_model(species, variant).unwrap();
                made.push((format!("{species:?} {variant}"), tree.lod_levels()));
            }
            let dead = tree_model_decayed(species, 3, &Decay::dead()).unwrap();
            made.push((format!("dead {species:?}"), dead.lod_levels()));
        }
        let mut small = |name: &str, model: TreeModel| {
            made.push((name.to_owned(), model.lod_levels()));
        };
        small("shrub", shrub_model(1).unwrap());
        small("fern", fern_model(1).unwrap());
        small("reed", reed_model(1).unwrap());
        small("stump", stump_model(TreeSpecies::Oak, 1).unwrap());
        small("log", log_model(TreeSpecies::Oak, 1).unwrap());
        for (name, hedge) in [
            ("clipped hedge", Hedge::trimmed()),
            ("wild hedge", Hedge::wild()),
            ("hedge on a bank", Hedge::wild().bank(0.6)),
        ] {
            made.push((name.into(), hedge_model(&hedge, 3).unwrap().lod_levels()));
        }
        let faults: Vec<String> = made
            .into_iter()
            .flat_map(|(name, levels)| {
                (levels.into_iter().enumerate()).flat_map(move |(k, level)| {
                    let found = crate::inside_out::find(&level.mesh.build());
                    let name = name.clone();
                    (found.into_iter()).map(move |s| format!("{name}, level {k}: {s:?}"))
                })
            })
            .collect();
        assert!(
            faults.is_empty(),
            "{} inside out, first {:#?}",
            faults.len(),
            &faults[..faults.len().min(12)]
        );
    }

    #[test]
    #[ignore = "full"]
    fn bark_near_finds_the_trunk_and_not_a_leaf() {
        let oak = tree_model(TreeSpecies::Oak, 3).unwrap();
        // Above the roots, which spread wider than the trunk.
        let trunk = oak.bark_near(glam::Vec3::new(1.5, 1.6, 0.0)).unwrap();
        assert!(trunk.x > 0.0 && trunk.x < oak.trunk_radius * 2.0, "{trunk}");
        let crown = glam::Vec3::new(oak.crown_radius * 0.6, oak.height * 0.6, 0.0);
        let limb = oak.bark_near(crown).unwrap();
        assert!(limb.distance(crown) < oak.crown_radius * 0.4, "{limb}");
    }

    #[test]
    #[ignore = "full"]
    fn roots_spread_at_the_foot_and_reach_under_a_slope() {
        let oak = tree_model(TreeSpecies::Oak, 3).unwrap();
        let reach = |lo: f32, hi: f32| {
            let bark = oak.near.point_places().iter();
            bark.zip(oak.near.surface_overrides().iter())
                .filter(|(p, s)| s.profile == PROFILE_BARK && p.y > lo && p.y < hi)
                .map(|(p, _)| glam::Vec2::new(p.x, p.z).length())
                .fold(0.0, f32::max)
        };
        assert!(reach(-0.2, 0.05) > reach(0.9, 1.7) * 1.4);
        // Nothing hangs over the ground that falls away on one side.
        assert!(oak.near.point_places().iter().any(|p| p.y < -0.4));
    }

    #[test]
    #[ignore = "full"]
    fn every_species_grows_three_levels() {
        for s in TreeSpecies::ALL {
            let m = tree_model(s, 1).expect("tree grows");
            let crown = m
                .far_foliage()
                .unwrap_or_else(|| panic!("{s:?} lacks a crown"));
            assert_eq!(crown.height, m.height);
            let (near, mid, far) = (m.near.face_count(), m.mid.face_count(), m.far.face_count());
            assert!(near > mid && mid > far, "{s:?}: {near} > {mid} > {far}");
            // Weeping leaves and Spanish moss stay curtains in the distance.
            // Other crowns are a few masses of foliage, a palm plain fronds.
            let curtains =
                species::species_cfg(Kind::Tree(s), 1).card_mode == species::CardMode::Hang;
            let max_far = if curtains { 1100 } else { 450 };
            assert!(far < max_far, "{s:?} has {far} faces far off");
            assert!((4.5..25.0).contains(&m.height), "{s:?} height {}", m.height);
            assert!(m.near.albedo().is_some());
            assert_eq!(m.far.albedo().is_some(), s != TreeSpecies::Palm, "{s:?}");
            let (lo, hi) = m.near.bounds().expect("bounds");
            assert!(lo.y < 0.0 && hi.y > 4.0, "{s:?} spans the ground up");
        }
        let shrub = shrub_model(0).expect("shrub grows");
        assert!(shrub.height < 3.0);
    }

    #[test]
    #[ignore = "full"]
    fn ferns_spread_low_and_wide() {
        for v in 0..3 {
            let f = fern_model(v).expect("fern");
            let (lo, hi) = f.near.bounds().expect("fern bounds");
            assert!(
                hi.y < 1.2 && lo.y > -0.1,
                "fern {v} stays knee high: {lo} {hi}"
            );
            assert!(
                hi.x - lo.x > 0.8 && hi.z - lo.z > 0.8,
                "fern {v} spreads: {lo} {hi}"
            );
            assert!(
                f.near.face_count() > f.mid.face_count() && f.mid.face_count() > f.far.face_count()
            );
            assert!(f.near.albedo().is_some(), "fronds wear the leaf texture");
        }
    }

    #[test]
    #[ignore = "full"]
    fn reeds_stand_tall_and_thin_out_with_distance() {
        for v in 0..3 {
            let r = reed_model(v).expect("reeds");
            let (lo, hi) = r.near.bounds().expect("reed bounds");
            assert!(
                hi.y > 1.0 && hi.y < 2.6 && lo.y > -0.2,
                "reeds {v}: {lo} {hi}"
            );
            assert!(
                r.crown_radius > 0.2 && r.crown_radius < 1.5,
                "reeds {v} spread {}",
                r.crown_radius
            );
            let (n, m, f) = (r.near.face_count(), r.mid.face_count(), r.far.face_count());
            assert!(n > m && m > f, "reeds {v}: {n} > {m} > {f}");
            // The seed heads stand on their stems at every distance.
            for level in [&r.near, &r.mid, &r.far] {
                let mut check = crate::floating::FloatCheck::new(|p| p.y <= 0.0);
                check.add("reeds", level, crate::prelude::Place::default());
                let hanging = check.run().hanging().count();
                assert_eq!(hanging, 0, "reeds {v}: heads off their stems");
            }
        }
    }

    #[test]
    #[ignore = "full"]
    fn deadwood_lies_still_on_the_ground_in_its_trees_bark() {
        for s in [TreeSpecies::Pine, TreeSpecies::Oak] {
            let stump = stump_model(s, 1).expect("stump");
            let log = log_model(s, 1).expect("log");
            let (lo, hi) = stump.near.bounds().expect("stump bounds");
            assert!(
                lo.y < 0.0 && (0.2..1.2).contains(&hi.y),
                "{s:?} stump {lo} {hi}"
            );
            let (lo, hi) = log.near.bounds().expect("log bounds");
            assert!(
                hi.x - lo.x > 2.0 && hi.y < 1.0,
                "{s:?} log lies along x: {lo} {hi}"
            );
            assert!(stump.near.face_count() > stump.far.face_count());
            assert!(log.near.albedo().is_some(), "the log wears bark");
        }
    }

    #[test]
    fn a_bloom_keeps_the_colour_it_was_given() {
        let gold = Bloom::new(Color::rgb(226, 164, 48), 1.0).color;
        for (c, want) in gold.iter().zip([226.0, 164.0, 48.0]) {
            assert!((c * 255.0 - want).abs() < 0.6, "{gold:?}");
        }
    }

    /// The stand-ins for distant plants and the far ground wear this colour:
    /// rockrose, broom and gorse stood about as white ghosts (0.635 to 0.652).
    #[test]
    #[ignore = "full"]
    fn a_plant_from_afar_wears_the_colour_of_its_picture() {
        let color = |kind| {
            wild_plant_model(kind, 0)
                .unwrap()
                .far_foliage()
                .expect("leaves")
                .color
        };
        for kind in WildPlant::ALL {
            let c = color(kind);
            println!("{kind:?}: {:.2} {:.2} {:.2}", c.r, c.g, c.b);
            let white = c.r.min(c.g).min(c.b) > 0.4;
            // Cotton grass is a field of white tufts.
            assert_eq!(white, kind == WildPlant::CottonGrass, "{kind:?}: {c:?}");
        }
        for kind in [WildPlant::Gorse, WildPlant::Broom] {
            let c = color(kind);
            assert!(
                c.r > c.b * 2.0 && c.g > c.b * 2.0,
                "{kind:?} is yellow: {c:?}"
            );
        }
    }

    #[test]
    #[ignore = "full"]
    fn a_tree_in_bloom_wears_its_colour_near_and_far() {
        let plain = tree_model(TreeSpecies::Acacia, 2).expect("acacia");
        let bloom = Bloom::new(Color::rgb(150, 90, 230), 1.0);
        let violet = tree_model_in_bloom(TreeSpecies::Acacia, 2, bloom).expect("in bloom");
        // The same tree: only its colour differs.
        assert_eq!(plain.near.face_count(), violet.near.face_count());
        assert_eq!(plain.far.bounds(), violet.far.bounds());
        // Seen from afar the canopy is violet (more blue than green), the
        // plain one green.
        let canopy = |t: &TreeModel| t.far_foliage().expect("a crown").color;
        let (p, v) = (canopy(&plain), canopy(&violet));
        assert!(p.g > p.b, "plain is green: {p:?}");
        assert!(v.b > v.g, "in bloom is violet: {v:?}");
        // Near: the leaves' surfaces say "in bloom" (2 + share).
        let in_bloom = violet
            .near
            .surface_overrides()
            .iter()
            .filter(|s| s.coverage_level == 3.0)
            .count();
        assert!(in_bloom > 1000, "{in_bloom} leaf vertices in bloom");
        // A bloom of nothing is the plain tree.
        let none = tree_model_in_bloom(
            TreeSpecies::Acacia,
            2,
            Bloom {
                share: 0.0,
                ..bloom
            },
        )
        .expect("no bloom");
        assert_eq!(canopy(&none), p);
    }

    #[test]
    #[ignore = "full"]
    fn growth_is_deterministic_and_variants_differ() {
        let a = tree_model(TreeSpecies::Oak, 3).expect("oak");
        let b = tree_model(TreeSpecies::Oak, 3).expect("oak");
        let c = tree_model(TreeSpecies::Oak, 4).expect("oak");
        assert_eq!(a.near.bounds(), b.near.bounds());
        assert_eq!(a.near.face_count(), b.near.face_count());
        assert_ne!(a.near.bounds(), c.near.bounds());
    }

    #[test]
    #[ignore = "full"]
    fn lod_distances_scale_with_height() {
        let tree = tree_model(TreeSpecies::Linden, 0).expect("linden");
        let shrub = shrub_model(0).expect("shrub");
        let (t, s) = (tree.lod_levels(), shrub.lod_levels());
        assert_eq!(t.len(), 3);
        assert!(s[0].max_distance < t[0].max_distance);
        assert!(crate::lod::LodSet::validate_levels(&t).is_ok());
    }

    #[test]
    #[ignore = "full"]
    fn a_fire_chars_the_foot_of_the_trunk_not_the_crown_height() {
        let mut p = grow::Part::default();
        for y in [0.1f32, 0.6, 1.0, 3.0, 6.0] {
            p.verts.push(VegVertex {
                p: glam::Vec3::new(0.05, y, 0.0),
                n: glam::Vec3::X,
                uv: [0.0; 2],
                wind: 0.0,
                tint: 0.0,
                occ: 0.0,
                color: [1.0; 3],
                autumn: [1.0; 3],
                kind: 0.0,
                deciduous: 0.0,
            });
        }
        char_bark(&mut p, 1.5, 7, false, Bark::Plain);
        let lum = |i: usize| p.verts[i].color.iter().sum::<f32>() / 3.0;
        assert!(
            lum(0) < 0.15 && lum(1) < 0.15,
            "foot charred: {} {}",
            lum(0),
            lum(1)
        );
        assert!(
            lum(3) > 0.99 && lum(4) > 0.99,
            "above the scorch: {}",
            lum(3)
        );
        // Nothing charred when there was no fire.
        let mut q = p.clone();
        for v in &mut q.verts {
            v.color = [1.0; 3];
        }
        char_bark(&mut q, 0.0, 7, false, Bark::Plain);
        assert!(q.verts.iter().all(|v| v.color == [1.0; 3]));
    }

    #[test]
    #[ignore = "full"]
    fn high_char_deadwood_is_deep_matte_charcoal_without_red_bleed() {
        for log in [true, false] {
            for char_m in [2.5f32, 3.0] {
                let ([mut near, _, _], _, _) =
                    grow::grow_deadwood(Kind::Tree(TreeSpecies::Pine), 3, log);
                apply_deadwood_char(&mut near, char_m, 0.6, 3, log);

                let mut char_strip_verts = 0usize;
                let mut end_grain_verts = 0usize;
                for v in &near.verts {
                    // What one sees is the tint on its bark's picture: soot,
                    // neither a black hole nor grey, and never reddish.
                    let under = Bark::Picture.colour_under(v.uv);
                    let seen: [f32; 3] = std::array::from_fn(|i| v.color[i] * under[i]);
                    assert!(
                        seen.iter().all(|s| (0.022..0.042).contains(s))
                            && seen[0] <= seen[1] + 1e-4
                            && seen[1] <= seen[2] + 1e-4,
                        "charred deadwood is seen as {seen:?}"
                    );
                    assert!(
                        wood_roughness(v.color) >= 0.97,
                        "charred deadwood should be matte (>=0.97), got {}",
                        wood_roughness(v.color)
                    );
                    let strip = (v.uv[0] / 16.0).floor() as u32;
                    if strip == grow::CHAR_BARK_STRIP {
                        char_strip_verts += 1;
                    } else if strip == grow::END_GRAIN_STRIP {
                        end_grain_verts += 1;
                    } else {
                        panic!("unexpected bark strip {strip} on full-char deadwood");
                    }
                }
                assert!(char_strip_verts > 20 && end_grain_verts > 5);
            }
        }
        // Standing burnt tree still graduates smoothly from charred foot to clean trunk.
        let mut standing = grow::Part::default();
        for y in [0.2f32, 1.0, 2.5, 5.0] {
            standing.verts.push(VegVertex {
                p: glam::Vec3::new(0.1, y, 0.0),
                n: glam::Vec3::X,
                uv: [0.0; 2],
                wind: 0.0,
                tint: 0.0,
                occ: 0.0,
                color: [1.0; 3],
                autumn: [1.0; 3],
                kind: 0.0,
                deciduous: 0.0,
            });
        }
        char_bark(&mut standing, 1.5, 7, false, Bark::Plain);
        let lum = |i: usize| standing.verts[i].color.iter().sum::<f32>() / 3.0;
        assert!(lum(0) < 0.1 && lum(3) > 0.99);
        const {
            assert!(MOSS_TRANSLUCENCY <= 0.16 && MOSS_TRANSLUCENCY >= 0.08);
        }
    }
}
