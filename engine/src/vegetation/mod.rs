//! Procedural trees and shrubs with wind, ported from AssetGenerator's
//! vegetation package (which came from the "scale" game).
//!
//! [`tree_model`] grows one of ten species (and [`shrub_model`] a shrub),
//! deterministic per `(species, variant)`. Each model has three meshes for
//! [`crate::world::World::spawn_lod`]: full detail (bark tubes and
//! alpha-tested leaf cards carrying whole twig clusters), a mid level
//! (main limbs, half the leaf tufts, larger) and a far canopy hull of about
//! 150 triangles whose rim dissolves in the shader. All three sway in the
//! wind ([`crate::world::World::set_wind`]), shadows included, and turn with
//! the season ([`crate::world::World::set_season`]).
//!
//! The leaves and bark share one procedural texture atlas, so one entity
//! draws a whole tree.

mod atlas;
mod grow;
mod hedge;
mod ivy;
mod ledge;
pub(crate) mod rng;
mod species;

pub use hedge::{hedge_model, Hedge, HedgeModel, HedgeStyle};
pub use ivy::{Ivy, IvyGrowth, IvyModel};
pub use ledge::{Ledge, LedgeGrowth, LedgeModel};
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
    /// Canopy hull and a few limbs, for the distance.
    pub far: Mesh,
    /// Top of the crown above the root (m).
    pub height: f32,
    pub trunk_radius: f32,
    /// Crown radius (m), handy for spacing.
    pub crown_radius: f32,
}

impl TreeModel {
    /// What stops a walker at this tree placed at `place`: its trunk, up to
    /// the crown (see [`crate::solids`]). On a streamed tile:
    /// `tile.place(id, place); tile.add_solid(tree.trunk_solid(&place));`.
    /// The crown stays open: one walks under the branches.
    pub fn trunk_solid(&self, place: &crate::place::Place) -> crate::solids::Solid {
        crate::solids::Solid::trunk(place, self.trunk_radius, self.height * 0.6)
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
    pub fn new(color: Color, share: f32) -> Self {
        Self {
            color: [color.r, color.g, color.b],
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
        near: textured_mesh(&empty, &near, 12, 0.85, None)?,
        mid: textured_mesh(&empty, &mid, 12, 0.85, None)?,
        far: far_mesh(&far)?,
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
    let mut g = grow::grow(kind, variant);
    if let Some(b) = bloom {
        // The far hull is plain vertex colour: paint its canopy (kind 1).
        let lum = |c: [f32; 3]| 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2];
        let paint = b.color.map(linear);
        let green = species::species_cfg(kind, variant).far_color.map(linear);
        let k = 0.85 * lum(green).max(1e-3).recip();
        for v in g.near.far.verts.iter_mut().filter(|v| v.kind > 0.5) {
            let light = (lum(v.color) * k).min(1.6);
            for (c, p) in v.color.iter_mut().zip(paint) {
                *c += (p * light - *c) * b.share;
            }
            v.deciduous = 0.0;
        }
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
        None => far_mesh(&g.near.far)?,
    };
    Ok(TreeModel {
        near,
        mid,
        far,
        height: g.near.height,
        trunk_radius: g.near.trunk_radius,
        crown_radius: g.near.crown_radius,
    })
}

fn linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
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
    )
}

/// [`textured_mesh_with`] and a solid `core` drawn like a far hull.
fn textured_mesh_core(
    wood: &Part,
    leaves: &Part,
    leaf_cell: u32,
    translucency: f32,
    bloom: Option<Bloom>,
    leaf_roughness: f32,
    core: Option<&Part>,
) -> EngineResult<Mesh> {
    let mut mesh = Mesh::new();
    let mut surfaces = Vec::new();
    push_part(
        &mut mesh,
        &mut surfaces,
        wood,
        |v| v.uv,
        |v| surface(PROFILE_BARK, v, 0.92, 0.0, [0.0; 3], 0.0),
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
    if let Some(core) = core {
        push_part(
            &mut mesh,
            &mut surfaces,
            core,
            |_| [0.0, 0.0],
            |v| surface(PROFILE_FAR, v, 0.9, 0.0, v.autumn, v.deciduous),
        )?;
    }
    mesh.set_surface_overrides(surfaces);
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
/// core in the far hull's plain shading.
fn hedge_mesh(wood: &Part, leaves: &Part, core: &Part, bloom: Option<Bloom>) -> EngineResult<Mesh> {
    textured_mesh_core(wood, leaves, 17, 0.7, bloom, 0.78, Some(core))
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
    mesh.set_surface_overrides(surfaces);
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn every_species_grows_three_levels() {
        for s in TreeSpecies::ALL {
            let m = tree_model(s, 1).expect("tree grows");
            let (near, mid, far) = (m.near.face_count(), m.mid.face_count(), m.far.face_count());
            assert!(near > mid && mid > far, "{s:?}: {near} > {mid} > {far}");
            // A willow's far level is a few curtain cards (it weeps far off too).
            let max_far = if s == TreeSpecies::Willow { 1100 } else { 700 };
            assert!(far < max_far, "{s:?} far hull has {far} faces");
            assert!((4.5..25.0).contains(&m.height), "{s:?} height {}", m.height);
            assert!(m.near.albedo().is_some());
            assert_eq!(m.far.albedo().is_none(), s != TreeSpecies::Willow, "{s:?}");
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
    #[ignore = "full"]
    fn a_tree_in_bloom_wears_its_colour_near_and_far() {
        let plain = tree_model(TreeSpecies::Acacia, 2).expect("acacia");
        let bloom = Bloom::new(Color::rgb(150, 90, 230), 1.0);
        let violet = tree_model_in_bloom(TreeSpecies::Acacia, 2, bloom).expect("in bloom");
        // The same tree: only its colour differs.
        assert_eq!(plain.near.face_count(), violet.near.face_count());
        assert_eq!(plain.far.bounds(), violet.far.bounds());
        // Far hull: the canopy is violet (more blue than green), the plain one green.
        let canopy = |m: &Mesh| {
            m.point_colors()
                .iter()
                .fold([0.0f32; 3], |s, c| [s[0] + c.x, s[1] + c.y, s[2] + c.z])
        };
        let (p, v) = (canopy(&plain.far), canopy(&violet.far));
        assert!(p[1] > p[2], "plain is green: {p:?}");
        assert!(v[2] > v[1], "in bloom is violet: {v:?}");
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
        assert_eq!(canopy(&none.far), p);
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
}
