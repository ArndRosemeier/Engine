//! Clothes that stay outside the skin: garments put on a skinned body so they
//! follow it, and a meter that says where anything still comes through.
//!
//! A garment fitted in the rest pose sits cleanly over the skin there, but it
//! is skinned with its own joint weights. Once the body moves, skin and cloth
//! that blend their joints differently drift apart, and skin (or an inner
//! garment) comes out through the cloth. [`AnimatedModel::dress`] puts on a
//! set of garments so that this cannot happen:
//!
//! - **Cloth follows the skin under it.** A garment vertex close to the skin
//!   takes the skin's own joint weights there, so the two move as one.
//! - **Loose cloth blends smoothly.** Where a garment hangs away from the
//!   body (a skirt between the legs, a wide sleeve) its weights are blended
//!   smoothly between the parts that touch the skin, so it neither tears nor
//!   sticks to one leg.
//! - **What is covered is not drawn.** Skin and inner garments that an outer
//!   garment covers in the rest pose (and that lie further than a margin from
//!   its openings: the hem, cuffs, collar) are left out, so a stride under a
//!   skirt cannot show the hose through it.
//!
//! [`clipping`] is the check: it poses the dressed model at given times of a
//! clip, on the CPU, and counts the inner vertices (skin or garments) that
//! the outer layers covered in the rest pose and that come out through them.
//! This and [`tears`] track raw cloth simulation targets for regression tests.
//! [`exposed_skin`] checks the opposite problem at the rendered seam positions,
//! finding areas of the uncut silhouette left open to the background.
//!
//! ```no_run
//! # use engine::prelude::*;
//! # use engine::dress::{clipping, DressStyle};
//! # fn f() -> EngineResult<()> {
//! let mut hero = AnimatedModel::load("hero.glb")?;
//! let tunic = AnimatedModel::load("tunic.glb")?;
//! let hose = AnimatedModel::load("hose.glb")?;
//! let style = DressStyle::skin(&["skin_body", "head"]);
//! let layers = hero.dress(&[(&hose, 2.15), (&tunic, 2.6)], &style)?;
//! let check = clipping(&hero, &layers, "walk", &[0.2, 0.5, 0.8])?;
//! assert_eq!(check.total(), 0, "{check}");
//! # Ok(()) }
//! ```

use crate::anim::{sample_joint_matrices, AnimatedModel, Collider, SkinMesh};
use crate::error::{EngineError, EngineResult};
use crate::fast_map::HashMap;
use glam::{Mat4, Vec3};
use std::fmt;
use std::sync::Arc;

mod grid;
mod lead;
mod rim;
mod strap;
mod tuck;
mod wrap;

use grid::{shell, CubeGrid};
pub use rim::even_rims;

/// How [`AnimatedModel::dress`] puts garments on.
#[derive(Clone, Debug)]
pub struct DressStyle {
    /// Material name prefixes of the body's skin meshes (what garments follow
    /// and what they cover).
    pub skin: Vec<String>,
    /// A garment vertex this close to the skin (metres) takes the skin's
    /// weights as they are; further out they are blended smoothly.
    pub follow_within: f32,
    /// How far out (metres) an outer garment still covers what is under it.
    pub cover_reach: f32,
    /// Covered skin and cloth this close (metres) to an outer garment's
    /// openings (hem, cuffs, collar, slits) stays drawn: one sees in there.
    pub opening_margin: f32,
    /// Smoothing steps for the loose parts' weights.
    pub smoothing_steps: usize,
    /// Clips of the body to check while dressing, each at this many even
    /// times. Trim actual crossings, but keep the surrounding ring
    /// where a garment ends. Empty skips this check.
    pub check_clips: Vec<(String, usize)>,
    /// Pull inner cloth in where it comes through in the checked clips
    /// ([`DressStyle::tucked`]).
    pub tuck: bool,
    /// Only that: pull inner cloth in ([`DressStyle::drawn_in`]).
    pub draw_in: bool,
}

impl DressStyle {
    /// The usual style for a body whose skin meshes' materials start with
    /// these names.
    pub fn skin(materials: &[&str]) -> Self {
        DressStyle {
            skin: materials.iter().map(|s| s.to_string()).collect(),
            follow_within: 0.015,
            cover_reach: 0.12,
            opening_margin: 0.08,
            smoothing_steps: 200,
            check_clips: vec![],
            tuck: false,
            draw_in: false,
        }
    }

    /// Also leaves out what still comes through in these clips of the body,
    /// checked at `steps` even times of each (see [`DressStyle::check_clips`]).
    pub fn checked_in(mut self, clips: &[&str], steps: usize) -> Self {
        self.check_clips = clips.iter().map(|c| (c.to_string(), steps)).collect();
        self
    }

    /// Also lays inner cloth closer to the body where it comes through an outer
    /// garment in the checked clips but cannot be left out, because another of
    /// them shows it (hose under a stiff skirt), and ties the cloth under a belt
    /// ([`Garment::strap`]) to the belt's joint, so a deep crouch does not bulge
    /// over it. Skin that is bare in one checked pose is never left out (at an arm
    /// hole). For bodies whose skirts do not swing as cloth and that bend far;
    /// takes about as long again as the check itself.
    pub fn tucked(mut self) -> Self {
        self.tuck = true;
        self
    }

    /// Lays inner cloth closer to the body where it comes through an outer
    /// garment in the checked clips, as [`Self::tucked`] does, and nothing
    /// else: a belt ties no cloth, and skin is left out as usual. For bodies
    /// whose skirts swing.
    pub fn drawn_in(mut self) -> Self {
        self.draw_in = true;
        self
    }

    fn is_skin(&self, material: &str) -> bool {
        self.skin.iter().any(|s| material.starts_with(s.as_str()))
    }
}

/// One mesh of a dressed model and its layer: skin is 0, garments their
/// own layer (higher is further out).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layered {
    /// Index into [`AnimatedModel::meshes`].
    pub mesh: usize,
    /// 0 for skin, the garment's layer otherwise.
    pub layer: f32,
    /// Which of the garments given to [`AnimatedModel::dress`] it came from
    /// (`None` for skin).
    pub garment: Option<usize>,
}

impl AnimatedModel {
    /// Puts `garments` (each with its layer, higher further out; every layer
    /// above 0) on this body so that they follow its skin and cover what is
    /// under them (see the [module docs](crate::dress)). Returns the skin and
    /// garment meshes with their layers, for [`clipping`]. The garments must
    /// be skinned in this body's rest pose ([`AnimatedModel::attach_meshes`]).
    /// Dressing the same body again and again (outfit changes, many people of
    /// one base) is faster with a [`Dresser`], which keeps what it worked out.
    pub fn dress(
        &mut self,
        garments: &[(&AnimatedModel, f32)],
        style: &DressStyle,
    ) -> EngineResult<Vec<Layered>> {
        let mut dresser = Dresser::new(std::sync::Arc::new(self.clone()), style.clone())?;
        let named: Vec<(String, &AnimatedModel, f32)> = garments
            .iter()
            .enumerate()
            .map(|(i, (g, l))| (format!("#{i}"), *g, *l))
            .collect();
        let list: Vec<(&str, &AnimatedModel, f32)> =
            named.iter().map(|(k, g, l)| (k.as_str(), *g, *l)).collect();
        let (model, layers) = dresser.dress(&list)?;
        *self = model;
        Ok(layers)
    }
}

/// One vertex's four joints and weights.
type Influences = ([u16; 4], [f32; 4]);

/// An inner layer under an outer one: (outer, inner, watched vertices with their rest gap).
type Watch = (usize, usize, Vec<(u32, f32)>);

/// One garment to dress onto a body via [`Dresser::dress_garments`].
///
/// By default (`cloth` unset), loose fabric is detected automatically from
/// clearance over the underlying dressed surface (bare skin + inner fitted
/// layers). Use [`.rigid()`](Self::rigid) or [`.cloth(false)`](Self::cloth)
/// for plate armour, pauldrons, belts, and helmets that must stay bone-skinned
/// without cloth simulation.
#[derive(Clone, Copy, Debug)]
pub struct Garment<'a> {
    /// Stable garment id used by [`Dresser`] to cache skin-following weights.
    pub key: &'a str,
    /// Garment model skinned in the body's rest pose.
    pub model: &'a AnimatedModel,
    /// Layer order above 0 (higher is further out).
    pub layer: f32,
    /// Explicit cloth override: `None` auto-detects loose fabric, `Some(false)`
    /// forces rigid/fitted bone skinning, `Some(true)` enables cloth on any
    /// vertices with positive clearance over the underlying surface.
    pub simulate_cloth: Option<bool>,
    /// Whether what lies under it is left out ([`Self::strap`]: it is not).
    pub covers: bool,
}

impl<'a> Garment<'a> {
    /// A garment with automatic loose-cloth detection.
    pub fn new(key: &'a str, model: &'a AnimatedModel, layer: f32) -> Self {
        Self {
            key,
            model,
            layer,
            simulate_cloth: None,
            covers: true,
        }
    }

    /// Mark this garment as rigid (armour plate, pauldrons, belts, helmets):
    /// it follows the skeleton cleanly without cloth simulation.
    pub fn rigid(mut self) -> Self {
        self.simulate_cloth = Some(false);
        self
    }

    /// Explicitly enable (`true`) or disable (`false`) cloth simulation for
    /// this garment. Enabled, the points hanging off the body swing, and so
    /// do those lying on swinging cloth of the layers under it (a jerkin's
    /// skirt on a tunic's skirt), as loose as that cloth.
    pub fn cloth(mut self, enabled: bool) -> Self {
        self.simulate_cloth = Some(enabled);
        self
    }

    /// Mark this garment as something slung over the others (a belt with a
    /// loose end and a pouch, a baldric): it lies on them, but what is under
    /// it stays drawn. One sees beside and behind a strap, and cloth left
    /// out there would be a hole. It is lifted over the layers worn under it.
    pub fn strap(mut self) -> Self {
        self.covers = false;
        self
    }
}

impl<'a> From<(&'a str, &'a AnimatedModel, f32)> for Garment<'a> {
    fn from((key, model, layer): (&'a str, &'a AnimatedModel, f32)) -> Self {
        Self::new(key, model, layer)
    }
}

/// Dresses one body in outfit after outfit, keeping what it worked out per
/// garment (how it follows the skin) and per pair of layers (what the outer
/// one covers, what comes through it in the checked clips), so a new outfit
/// of known garments is quick. Garments are named by a key of the caller's
/// (a garment id): the same key must always be the same garment.
pub struct Dresser {
    body: std::sync::Arc<AnimatedModel>,
    style: DressStyle,
    skin_meshes: Vec<usize>,
    field: SkinField,
    /// The skin as triangles with smoothed normals: fitted garments are
    /// wrapped on it in strict layer order ([`wrap`]).
    surface: wrap::SkinSurface,
    /// Tapered capsules round the body's limbs and torso that push loose cloth out.
    colliders: Vec<Collider>,
    /// Per garment key: raw skin-followed weights per mesh (before untearing).
    followed: HashMap<String, Vec<Vec<Influences>>>,
    /// Per garment key: untorn weights per mesh, lazily cached when fitted/rigid.
    untorn: HashMap<String, Vec<Vec<Influences>>>,
    /// Per garment key: whether each mesh is held by a single rigid joint.
    rigid_joints: HashMap<String, Vec<bool>>,
    /// Per (inner key, outer key; "" is the skin): what to leave out of the inner layer.
    pairs: HashMap<(String, String, u64), PairCut>,
}

/// Keep skin cuts per garment and per face. Garments layered under other
/// garments still need the wider trim to avoid stretched slivers in motion.
#[derive(Clone, Debug)]
enum PairCut {
    /// Per mesh the faces to leave out, and whether each lies deep inside the
    /// garment (else it goes because it, or one beside it, comes through).
    Skin(Vec<Vec<(usize, bool)>>),
    Cloth {
        covered: Vec<Vec<u32>>,
        through: Vec<Vec<u32>>,
    },
}

/// The marked faces of `m` and every face that shares a point with one.
fn with_neighbours(m: &SkinMesh, marked: &[bool]) -> Vec<bool> {
    let mut near = vec![false; m.positions.len()];
    let faces = || m.indices.chunks_exact(3);
    for (tri, _) in faces().zip(marked).filter(|(_, &marked)| marked) {
        for &v in tri {
            near[v as usize] = true;
        }
    }
    faces()
        .map(|tri| tri.iter().any(|&v| near[v as usize]))
        .collect()
}

fn covered_triangles(
    indices: &[u32],
    interior: &[bool],
    supported: &[bool],
    crossing: &[bool],
) -> Vec<(usize, bool)> {
    // A vertex that actually crosses would still be drawn if even one
    // incident triangle survived. Only expand into the adjacent ring when
    // the same layer covers the entire triangle.
    let mut rim = vec![false; interior.len()];
    for tri in indices.chunks_exact(3) {
        if tri.iter().any(|&v| crossing[v as usize]) {
            for &v in tri {
                rim[v as usize] = supported[v as usize];
            }
        }
    }
    indices
        .chunks_exact(3)
        .enumerate()
        .filter_map(|(face, tri)| {
            let any = |mask: &[bool]| tri.iter().any(|&v| mask[v as usize]);
            let deep = tri.iter().all(|&v| interior[v as usize]);
            let guarded = any(&rim)
                && tri
                    .iter()
                    .all(|&v| interior[v as usize] || supported[v as usize]);
            (deep || any(crossing) || guarded).then_some((face, deep))
        })
        .collect()
}

impl Dresser {
    /// A dresser for `body`, whose skin meshes `style` names (the skin whole:
    /// hide skin of your own after dressing).
    pub fn new(body: std::sync::Arc<AnimatedModel>, style: DressStyle) -> EngineResult<Self> {
        let skin_meshes: Vec<usize> = body
            .meshes
            .iter()
            .enumerate()
            .filter(|(_, m)| style.is_skin(&m.material))
            .map(|(i, _)| i)
            .collect();
        if skin_meshes.is_empty() {
            return Err(EngineError::InvalidValue(format!(
                "dress: no skin mesh (materials starting with {:?})",
                style.skin
            )));
        }
        for (clip, _) in &style.check_clips {
            if body.find_clip(clip).is_none() {
                return Err(EngineError::InvalidValue(format!(
                    "dress: the body has no clip `{clip}` to check"
                )));
            }
        }
        let field = SkinField::new(&body.meshes, &skin_meshes, body.skeleton.joint_names.len());
        let colliders = fit_colliders(&body, &skin_meshes);
        let surface = wrap::SkinSurface::new(&body.meshes, &skin_meshes, &body.skeleton);
        Ok(Dresser {
            body,
            style,
            skin_meshes,
            field,
            surface,
            colliders,
            followed: HashMap::default(),
            untorn: HashMap::default(),
            rigid_joints: HashMap::default(),
            pairs: HashMap::default(),
        })
    }

    /// The body dressed in `garments` (key, garment, layer above 0; higher
    /// further out), and its skin and garment meshes with their layers.
    pub fn dress(
        &mut self,
        garments: &[(&str, &AnimatedModel, f32)],
    ) -> EngineResult<(AnimatedModel, Vec<Layered>)> {
        let items: Vec<Garment<'_>> = garments.iter().copied().map(Garment::from).collect();
        self.dress_garments(&items)
    }

    /// The body dressed in [`Garment`] entries (supporting explicit `.rigid()`
    /// / `.cloth(bool)` control), returning the dressed model and its layers.
    pub fn dress_garments(
        &mut self,
        garments: &[Garment<'_>],
    ) -> EngineResult<(AnimatedModel, Vec<Layered>)> {
        let mut model = (*self.body).clone();
        model.colliders = self.colliders.clone();
        let mut layers: Vec<Layered> = self
            .skin_meshes
            .iter()
            .map(|&i| Layered {
                mesh: i,
                layer: 0.0,
                garment: None,
            })
            .collect();
        let mut order: Vec<usize> = (0..garments.len()).collect();
        order.sort_by(|a, b| garments[*a].layer.total_cmp(&garments[*b].layer));
        // Each garment on, following the skin; which meshes are whose.
        let mut groups: Vec<(String, f32, Vec<usize>)> =
            vec![(String::new(), 0.0, self.skin_meshes.clone())];
        // The meshes that hide nothing under them ([`Garment::strap`]).
        let mut straps: Vec<usize> = vec![];
        // Lazily sampled check poses, only needed when untearing an uncached fitted garment.
        let mut poses: Option<Vec<Vec<Mat4>>> = None;
        // How high the layers dressed so far stand over each skin point: the
        // next layer is wrapped above them.
        let mut worn = wrap::Worn::new(&self.surface);
        let rest_caps: Vec<crate::anim::PosedCollider> = self
            .colliders
            .iter()
            .map(|c| crate::anim::PosedCollider {
                a: c.a,
                b: c.b,
                r_a: c.radius_a,
                r_b: c.radius_b,
            })
            .collect();
        // Untearing measures the cloth as skinned (the cloth simulation
        // keeps loose cloth out of the limbs).
        for g in order {
            let item = garments[g];
            let (key, part, layer) = (item.key, item.model, item.layer);
            if layer <= 0.0 || !layer.is_finite() {
                return Err(EngineError::InvalidValue(format!(
                    "dress: garment `{key}` has layer {layer}; layers of garments are above 0"
                )));
            }
            let first = model.meshes.len();
            model.attach_meshes(part)?;
            let count = model.meshes.len() - first;
            if !self.followed.contains_key(key) {
                let mut weights = Vec::with_capacity(count);
                let mut rigids = Vec::with_capacity(count);
                for orig in &model.meshes[first..] {
                    let is_rigid = rigid_joint(orig).is_some();
                    rigids.push(is_rigid);
                    let mut m = orig.clone();
                    if !is_rigid {
                        follow_skin(&mut m, &self.field, &self.style).map_err(|e| {
                            EngineError::InvalidValue(format!(
                                "dress: garment `{key}` (`{}`): {e}",
                                m.material
                            ))
                        })?;
                    }
                    weights.push(
                        m.joints
                            .iter()
                            .copied()
                            .zip(m.weights.iter().copied())
                            .collect(),
                    );
                }
                self.followed.insert(key.to_string(), weights);
                self.rigid_joints.insert(key.to_string(), rigids);
            }
            if self.followed[key].len() != count {
                return Err(EngineError::InvalidValue(format!(
                    "dress: garment `{key}` is not the garment dressed under that key before"
                )));
            }
            for (k, i) in (first..model.meshes.len()).enumerate() {
                if self.followed[key][k].len() != model.meshes[i].positions.len() {
                    return Err(EngineError::InvalidValue(format!(
                        "dress: garment `{key}` is not the garment dressed under that key before"
                    )));
                }
            }
            // Decide per mesh whether it is rigid/fitted or loose cloth by
            // measuring clearance against bare skin + inner fitted layers.
            let mut mesh_pushes: Vec<Vec<[f32; 2]>> = Vec::with_capacity(count);
            // Where each point of each mesh lies on the body (see `wrap`).
            let mut mesh_spots: Vec<Vec<Option<wrap::Spot>>> = vec![vec![]; count];
            let mut needs_untorn = false;
            for (k, i) in (first..model.meshes.len()).enumerate() {
                let is_rigid_joint = self.rigid_joints[key][k];
                let push = if is_rigid_joint || item.simulate_cloth == Some(false) {
                    if !is_rigid_joint {
                        needs_untorn = true;
                    }
                    Vec::new()
                } else {
                    let sp = wrap::spots(&self.surface, &worn, &model.meshes[i].positions);
                    let p = wrap::give_way(
                        &self.surface,
                        &worn,
                        &sp,
                        GIVE_WAY_STEP * layer,
                        &model.meshes[i].positions,
                        item.simulate_cloth == Some(true),
                    );
                    mesh_spots[k] = sp;
                    let is_loose = match item.simulate_cloth {
                        Some(true) => p.iter().any(|v| v[0] > 0.0),
                        Some(false) => false,
                        None => {
                            let off = p.iter().filter(|v| v[0] >= 0.99).count();
                            (off as f32) >= LOOSE_SHARE * model.meshes[i].positions.len() as f32
                        }
                    };
                    if is_loose {
                        p
                    } else {
                        needs_untorn = true;
                        Vec::new()
                    }
                };
                mesh_pushes.push(push);
            }
            if needs_untorn && !self.untorn.contains_key(key) {
                let sampled = poses.get_or_insert_with(|| {
                    let mut out = vec![];
                    for (clip, steps) in &self.style.check_clips {
                        if let Some(c) = self.body.clips.iter().position(|c| c.name == *clip) {
                            let len = self.body.clips[c].duration;
                            let n = (*steps).max(1);
                            for k in 0..n {
                                out.push(sample_joint_matrices(
                                    &self.body,
                                    c,
                                    len * k as f32 / n as f32,
                                ));
                            }
                        }
                    }
                    out
                });
                let mut untorn_weights = Vec::with_capacity(count);
                for (k, i) in (first..model.meshes.len()).enumerate() {
                    if self.rigid_joints[key][k] || sampled.is_empty() {
                        untorn_weights.push(self.followed[key][k].clone());
                        continue;
                    }
                    let mut m = model.meshes[i].clone();
                    for (v, (j, w)) in self.followed[key][k].iter().enumerate() {
                        m.joints[v] = *j;
                        m.weights[v] = *w;
                    }
                    untear(
                        &mut m,
                        &model.meshes[i],
                        sampled,
                        &self.field,
                        self.style.follow_within,
                    );
                    untorn_weights.push(
                        m.joints
                            .iter()
                            .copied()
                            .zip(m.weights.iter().copied())
                            .collect(),
                    );
                }
                self.untorn.insert(key.to_string(), untorn_weights);
            }
            for (k, i) in (first..model.meshes.len()).enumerate() {
                let m = &mut model.meshes[i];
                let mut push = std::mem::take(&mut mesh_pushes[k]);
                let weights = if push.is_empty() && !self.rigid_joints[key][k] {
                    self.untorn
                        .get(key)
                        .map(|u| &u[k])
                        .unwrap_or(&self.followed[key][k])
                } else {
                    &self.followed[key][k]
                };
                for (v, (j, w)) in weights.iter().enumerate() {
                    m.joints[v] = *j;
                    m.weights[v] = *w;
                }
                // Wrap what lies on the body (all of a fitted mesh, the held
                // part of loose cloth) on the skin, above the layers under it.
                if !self.rigid_joints[key][k] {
                    let sp = &mesh_spots[k];
                    if sp.is_empty() {
                        // Not measured above (a rigid garment): measured here.
                        mesh_spots[k] = wrap::spots(&self.surface, &worn, &m.positions);
                    }
                    let sp = &mesh_spots[k];
                    wrap::wrap_mesh(m, &self.surface, &worn, sp, |v| {
                        push.get(v).is_none_or(|x| x[0] < 1.0)
                    });
                    // Loose cloth keeps out beyond the layers under it, not
                    // only beyond the limbs (a skirt over hose).
                    for (v, x) in push.iter_mut().enumerate() {
                        if x[0] > 0.0 {
                            if let Some(f) =
                                wrap::floor_beyond(&self.surface, &worn, &rest_caps, sp[v])
                            {
                                x[1] = x[1].max(f + wrap::LAYER_GAP);
                            }
                        }
                    }
                } else if !item.covers {
                    strap::lift(m, &self.surface, &worn);
                }
                m.push = push.into();
                layers.push(Layered {
                    mesh: i,
                    layer,
                    garment: Some(g),
                });
            }
            let garment: Vec<&SkinMesh> = (0..count)
                .filter(|&k| !self.rigid_joints[key][k])
                .map(|k| &model.meshes[first + k])
                .collect();
            wrap::raise_floors(&self.surface, &mut worn, &garment);
            if !item.covers {
                straps.extend(first..model.meshes.len());
            }
            groups.push((
                key.to_string(),
                layer,
                (first..model.meshes.len()).collect(),
            ));
        }
        hold_between(&mut model, &layers);
        let times = self.check_times(&model);
        let list: Vec<_> = times.iter().map(|(c, t)| (*c, t.as_slice())).collect();
        lead::round_limbs(&mut model, &layers, &list)?;
        strap::lift_out(&mut model, &layers, &straps);
        if self.style.tuck {
            strap::hold_under(&mut model, &layers, &straps);
        }
        if self.style.tuck || self.style.draw_in {
            let reach = self.style.cover_reach;
            let on_top = !self.style.tuck;
            tuck::pull_in(&mut model, &layers, &straps, &list, reach, on_top)?;
        }
        // Every pair of layers: what the outer one takes out of the inner one.
        let mut covered: HashMap<usize, crate::fast_map::HashSet<u32>> = HashMap::default();
        let mut through: HashMap<usize, crate::fast_map::HashSet<u32>> = HashMap::default();
        let mut removed: HashMap<usize, Vec<bool>> = HashMap::default();
        let mut deep: HashMap<usize, Vec<bool>> = HashMap::default();
        for (o, (okey, olayer, omeshes)) in groups.iter().enumerate() {
            if omeshes.iter().any(|m| straps.contains(m)) {
                continue;
            }
            // With what else lies on its layer: a coat's skirt sewn to its top.
            let mut around = omeshes.clone();
            for (_, _, meshes) in groups
                .iter()
                .enumerate()
                .filter(|(k, g)| *k != o && g.1 == *olayer)
                .map(|(_, g)| g)
            {
                around.extend(meshes);
            }
            for (ikey, ilayer, imeshes) in groups[..o].iter() {
                if ilayer >= olayer {
                    continue;
                }
                // (What of them is cloth depends on the other garments worn.)
                let pk = (
                    ikey.clone(),
                    okey.clone(),
                    push_key(&model, imeshes, &around),
                );
                if !self.pairs.contains_key(&pk) {
                    let sewn = &around[omeshes.len()..];
                    let cut = self.pair_cut(&model, imeshes, *ilayer, omeshes, *olayer, sewn)?;
                    self.pairs.insert(pk.clone(), cut);
                }
                let cut = &self.pairs[&pk];
                match cut {
                    PairCut::Skin(triangles) => {
                        for (k, &mi) in imeshes.iter().enumerate() {
                            if triangles[k].is_empty() {
                                continue;
                            }
                            let none = || vec![false; model.meshes[mi].indices.len() / 3];
                            let faces = removed.entry(mi).or_insert_with(none);
                            let inside = deep.entry(mi).or_insert_with(none);
                            for &(face, is_deep) in &triangles[k] {
                                faces[face] = true;
                                inside[face] |= is_deep;
                            }
                        }
                    }
                    PairCut::Cloth {
                        covered: inside,
                        through: crossing,
                    } => {
                        for (k, &mi) in imeshes.iter().enumerate() {
                            covered
                                .entry(mi)
                                .or_default()
                                .extend(inside[k].iter().copied());
                            through
                                .entry(mi)
                                .or_default()
                                .extend(crossing[k].iter().copied());
                        }
                    }
                }
            }
        }
        // The cloth, whole: what is left out under other layers below is not
        // drawn, but still holds the cloth together (a tunic's skirt hangs
        // from its body under a jerkin).
        let rig = crate::cloth::ClothRig::of(&model, &layers);
        // What would be left out of each inner garment, and of that what is
        // out in the open in some pose (where a leg strides out of a skirt or
        // bends out of a greave's top): that stays, or one sees through the leg.
        let mut cut: HashMap<usize, Vec<bool>> = HashMap::default();
        for (&mi, c) in &covered {
            let t = through.get(&mi);
            let faces = model.meshes[mi]
                .indices
                .chunks_exact(3)
                .map(|tri| {
                    tri.iter().all(|v| c.contains(v))
                        || t.is_some_and(|t| tri.iter().any(|v| t.contains(v)))
                })
                .collect();
            cut.insert(mi, faces);
        }
        for (&mi, t) in &through {
            cut.entry(mi).or_insert_with(|| {
                model.meshes[mi]
                    .indices
                    .chunks_exact(3)
                    .map(|tri| tri.iter().any(|v| t.contains(v)))
                    .collect()
            });
        }
        model.cloth = (!rig.is_empty()).then(|| std::sync::Arc::new(rig));
        let mut ask = cut.clone();
        if self.style.tuck {
            // Skin that goes only because it comes through somewhere, and what
            // borders on it.
            for (&mi, faces) in &removed {
                let edge: Vec<bool> = faces
                    .iter()
                    .zip(&deep[&mi])
                    .map(|(&cut, &deep)| cut && !deep)
                    .collect();
                ask.insert(mi, with_neighbours(&model.meshes[mi], &edge));
            }
        }
        let (open, crossed, gaping) = self.open_in_poses(&model, &layers, &straps, &ask)?;
        if self.style.tuck {
            // Bare in another pose, or next to what is, it stays: at an arm
            // hole one would see through the arm.
            for (&mi, faces) in &mut removed {
                let m = &model.meshes[mi];
                let bare: Vec<bool> = (m.indices.chunks_exact(3).zip(&gaping[&mi]))
                    .map(|(tri, &gaping)| gaping || tri.iter().any(|&v| open[&mi][v as usize]))
                    .collect();
                let bare = with_neighbours(m, &bare);
                for ((cut, deep), bare) in faces.iter_mut().zip(&deep[&mi]).zip(bare) {
                    *cut &= *deep || !bare;
                }
            }
        }
        // A face that comes through an outer layer in one pose and is out in
        // the open in another: left in, it pokes through; left out, one sees
        // through the leg. It goes, and the layer under it stays there.
        let mut conflicts: Vec<(usize, u32, f32, Vec3)> = vec![];
        for (&mi, faces) in &cut {
            let (open, crossed, t) = (&open[&mi], &crossed[&mi], through.get(&mi));
            let Some(layer) = layers.iter().find(|l| l.mesh == mi).map(|l| l.layer) else {
                continue;
            };
            let m = &model.meshes[mi];
            for (tri, &c) in m.indices.chunks_exact(3).zip(faces) {
                let conflict = c
                    && !swinging(m, tri)
                    && tri.iter().any(|&v| open[v as usize])
                    && (tri.iter().any(|&v| crossed[v as usize])
                        || t.is_some_and(|t| tri.iter().any(|v| t.contains(v))));
                if conflict {
                    conflicts.extend(
                        tri.iter()
                            .filter(|&&v| open[v as usize])
                            .map(|&v| (mi, v, layer, m.positions[v as usize])),
                    );
                }
            }
        }
        let (backing, backed) = backing(&model, &layers, &conflicts);
        for (mi, faces) in cut {
            let (open, crossed, t) = (&open[&mi], &crossed[&mi], through.get(&mi));
            let keep = backing.get(&mi);
            let m = &mut model.meshes[mi];
            // Kept for a gap hardly seen, though it comes through elsewhere.
            let mut filler = vec![false; faces.len()];
            let kept: Vec<bool> = m
                .indices
                .chunks_exact(3)
                .zip(faces)
                .enumerate()
                .map(|(f, (tri, cut))| {
                    let (swung, gaping) = (swinging(m, tri), gaping[&mi][f]);
                    let any = |f: &dyn Fn(u32) -> bool| tri.iter().any(|&v| f(v));
                    let is_open = gaping || any(&|v| open[v as usize]);
                    let came_through = any(&|v| crossed[v as usize])
                        || t.is_some_and(|t| any(&|v| t.contains(&v)));
                    let backs = keep.is_some_and(|k| any(&|v| k[v as usize]));
                    // Left out only where every corner has cloth under it.
                    let bare = tri
                        .iter()
                        .any(|&v| (gaping || open[v as usize]) && !backed.contains(&(mi, v)));
                    let [a, b, c] = [tri[0], tri[1], tri[2]].map(|v| m.positions[v as usize]);
                    let small = (b - a).cross(c - a).length() * 0.5 < SHRED;
                    filler[f] = cut && came_through && !swung && (!gaping || small);
                    // Backing that would come through itself is not kept.
                    // Swinging cloth out in the open in some pose stays: left
                    // out, one sees a band of what is under it.
                    !cut || (backs && !came_through)
                        || (is_open && (!came_through || bare || swung))
                })
                .collect();
            let kept = without_shreds(&m.positions, &m.indices, kept, &filler);
            m.indices = m
                .indices
                .chunks_exact(3)
                .zip(kept)
                .filter(|(_, kept)| *kept)
                .flat_map(|(tri, _)| tri.iter().copied())
                .collect();
        }
        for (mi, removed) in removed {
            let m = &mut model.meshes[mi];
            m.indices = m
                .indices
                .chunks_exact(3)
                .zip(removed)
                .filter(|(_, cut)| !cut)
                .flat_map(|(tri, _)| tri.iter().copied())
                .collect();
        }
        Ok((model, layers))
    }

    /// The checked clips `model` has, and the times to look at.
    fn check_times(&self, model: &AnimatedModel) -> Vec<(&str, Vec<f32>)> {
        let clips = self.style.check_clips.iter();
        clips
            .filter_map(|(clip, steps)| {
                let c = model.find_clip(clip)?;
                let n = (*steps).max(1);
                let at = |k: usize| c.duration * k as f32 / n as f32;
                Some((clip.as_str(), (0..n).map(at).collect()))
            })
            .collect()
    }

    /// Per mesh in `cut` (faces to leave out of an inner garment), which of
    /// those faces' vertices are out in the open in a checked pose: neither
    /// under a mesh of a layer further out (a face within the cover reach
    /// straight out) nor just through one (its face behind, within
    /// [`THROUGH_REACH`]). Left out there, they would leave a hole. Last, per
    /// face, whether its middle is: a face as long as the gap between two
    /// outer pieces (a sleeve between shoulder plate and bracer) has every
    /// corner under one of them and still fills the gap.
    fn open_in_poses(
        &self,
        model: &AnimatedModel,
        layers: &[Layered],
        straps: &[usize],
        cut: &HashMap<usize, Vec<bool>>,
    ) -> EngineResult<(FaceFlags, FaceFlags, FaceFlags)> {
        let mut open: HashMap<usize, Vec<bool>> = cut
            .keys()
            .map(|&mi| (mi, vec![false; model.meshes[mi].positions.len()]))
            .collect();
        let mut gaping: HashMap<usize, Vec<bool>> = cut
            .iter()
            .map(|(&mi, faces)| (mi, vec![false; faces.len()]))
            .collect();
        // (mesh, its layer, the vertices to look at, the faces).
        let mut look: Vec<(usize, f32, Vec<u32>, Vec<u32>)> = vec![];
        for (&mi, faces) in cut {
            let Some(l) = layers.iter().find(|l| l.mesh == mi) else {
                continue;
            };
            let mut want = vec![false; model.meshes[mi].positions.len()];
            for (tri, &c) in model.meshes[mi].indices.chunks_exact(3).zip(faces) {
                if c {
                    for &v in tri {
                        want[v as usize] = true;
                    }
                }
            }
            let list: Vec<u32> = (0..want.len() as u32)
                .filter(|&v| want[v as usize])
                .collect();
            if !list.is_empty() {
                let faces = (0..faces.len() as u32)
                    .filter(|&f| faces[f as usize])
                    .collect();
                look.push((mi, l.layer, list, faces));
            }
        }
        let Some(lowest) = look.iter().map(|l| l.1).min_by(|a, b| a.total_cmp(b)) else {
            let crossed = open.clone();
            return Ok((open, crossed, gaping));
        };
        let outers: Vec<(usize, f32)> = layers
            .iter()
            .filter(|l| l.layer > lowest && !straps.contains(&l.mesh))
            .map(|l| (l.mesh, l.layer))
            .collect();
        let checks = self.check_times(model);
        let list: Vec<(&str, &[f32])> = checks.iter().map(|(c, t)| (*c, t.as_slice())).collect();
        // As drawn: loose cloth where the cloth simulation puts it.
        let times = shown_poses(model, &list, "dress", true)?;
        let reach = self.style.cover_reach;
        let measure = |(mats, cloth): &(Vec<Mat4>, ClothAt)| -> Vec<(usize, u32, Seen)> {
            let posed: Vec<(f32, Posed, TriGrid, usize)> = outers
                .iter()
                .map(|&(mi, layer)| {
                    let p = Posed::skinned(&model.meshes[mi], mats, cloth.get(&mi));
                    let g = TriGrid::new(&p, THROUGH_REACH);
                    (layer, p, g, mi)
                })
                .collect();
            let mut found = vec![];
            for (mi, layer, list, faces) in &look {
                let m = &model.meshes[*mi];
                // Straight out of the posed surface: a vertex normal may be
                // off where a seam folds (a crotch).
                let here = Posed::skinned(m, mats, cloth.get(mi));
                let mut out = vec![Vec3::ZERO; here.p.len()];
                for t in &here.tris {
                    let [a, b, c] = t.map(|v| here.p[v as usize]);
                    let f = (b - a).cross(c - a);
                    for &v in t {
                        out[v as usize] += f;
                    }
                }
                let outer = || posed.iter().filter(|o| o.0 > *layer);
                // Swinging cloth hides only what lies close under it:
                // further off, one sees under it from the side.
                let hidden = |p: Vec3, n: Vec3| {
                    outer().any(|(_, o, g, om)| {
                        let near = |gap| gap <= SWING_COVER;
                        g.hit_until(o, p - n * 1e-4, n, reach, |_| true, near)
                            .is_some_and(|(gap, f)| {
                                near(gap) || !moves(&model.meshes[*om], &o.tris[f])
                            })
                            || g.hits_any(o, p + n * 1e-4, -n, WATCH_REACH, |_| true)
                    })
                };
                for &f in faces {
                    let middle = here.tris[f as usize]
                        .map(|v| here.p[v as usize])
                        .iter()
                        .sum::<Vec3>()
                        / 3.0;
                    if !hidden(middle, here.face_normal(f as usize)) {
                        found.push((*mi, f, Seen::Middle));
                    }
                }
                for &v in list {
                    let p = here.p[v as usize];
                    let n = out[v as usize]
                        .try_normalize()
                        .unwrap_or(here.n[v as usize]);
                    if !hidden(p, n) {
                        found.push((*mi, v, Seen::Open));
                    } else if outer().any(|(_, o, g, _)| {
                        g.hits_any(o, p, -n, THROUGH_REACH, |f| o.face_normal(f).dot(n) > 0.2)
                    }) {
                        found.push((*mi, v, Seen::Crossed));
                    }
                }
            }
            found
        };
        let threads = crate::platform::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .clamp(1, 8)
            .min((times.len() / 4).max(1));
        let chunk = times.len().div_ceil(threads).max(1);
        let found: Vec<(usize, u32, Seen)> = crate::platform::thread::scope(|s| {
            let handles: Vec<_> = times
                .chunks(chunk)
                .map(|part| s.spawn(|| part.iter().flat_map(measure).collect::<Vec<_>>()))
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("an exposure thread panicked"))
                .collect()
        });
        let mut crossed = open.clone();
        for (mi, v, seen) in found {
            let map = match seen {
                Seen::Open => &mut open,
                Seen::Crossed => &mut crossed,
                Seen::Middle => &mut gaping,
            };
            if let Some(o) = map.get_mut(&mi) {
                o[v as usize] = true;
            }
        }
        Ok((open, crossed, gaping))
    }

    /// Works out one pair on a model of just these meshes. `sewn`: what else
    /// lies on the outer one's layer, where its rim is no opening.
    fn pair_cut(
        &self,
        model: &AnimatedModel,
        inner: &[usize],
        inner_layer: f32,
        outer: &[usize],
        outer_layer: f32,
        sewn: &[usize],
    ) -> EngineResult<PairCut> {
        let mut meshes: Vec<SkinMesh> = inner.iter().map(|&i| model.meshes[i].clone()).collect();
        meshes.extend(outer.iter().map(|&i| model.meshes[i].clone()));
        let layers: Vec<Layered> = (0..meshes.len())
            .map(|k| Layered {
                mesh: k,
                layer: if k < inner.len() {
                    inner_layer
                } else {
                    outer_layer
                },
                garment: None,
            })
            .collect();
        // Covered in the rest pose (away from the outer one's openings).
        let sewn: Vec<Posed> = sewn
            .iter()
            .map(|&i| Posed::rest(&model.meshes[i]))
            .collect();
        let hidden = cover_sets(&meshes, &layers, &sewn, &self.style);
        hide(&mut meshes, &layers, &hidden);
        let light = AnimatedModel {
            skeleton: model.skeleton.clone(),
            meshes,
            clips: model
                .clips
                .iter()
                .filter(|c| self.style.check_clips.iter().any(|(n, _)| *n == c.name))
                .cloned()
                .collect(),
            bind_local: model.bind_local.clone(),
            morph_targets: vec![],
            colliders: model.colliders.clone(),
            cloth: None,
        };
        let mut checks: Vec<(&str, Vec<f32>)> = vec![];
        for (clip, steps) in &self.style.check_clips {
            let len = light.find_clip(clip).map_or(0.0, |c| c.duration);
            let steps = (*steps).max(1);
            checks.push((
                clip,
                (0..steps).map(|i| len * i as f32 / steps as f32).collect(),
            ));
        }
        let list: Vec<(&str, &[f32])> = checks.iter().map(|(c, t)| (*c, t.as_slice())).collect();
        // Watched out to the cover reach: a leg striding through a flared skirt
        // starts further in than the meter watches.
        let found = if list.is_empty() {
            Clipping::default()
        } else {
            clipping_within(
                &light,
                &layers,
                &list,
                self.style.cover_reach,
                CLOSE_CALL,
                true,
            )?
        };
        if inner_layer > 0.0 {
            let covered = hidden
                .iter()
                .take(inner.len())
                .map(|mask| {
                    mask.iter()
                        .enumerate()
                        .filter_map(|(v, &inside)| inside.then_some(v as u32))
                        .collect()
                })
                .collect();
            let mut through = vec![vec![]; inner.len()];
            for (k, set) in spread(&light.meshes, &found.spots, &found.watched) {
                if k < inner.len() {
                    through[k] = set.into_iter().collect();
                }
            }
            return Ok(PairCut::Cloth { covered, through });
        }
        let mut triangles = Vec::with_capacity(inner.len());
        for (k, &mi) in inner.iter().enumerate() {
            let mask = |points: &[(usize, u32)]| {
                let mut flags = vec![false; hidden[k].len()];
                for &(mi, v) in points {
                    if mi == k {
                        flags[v as usize] = true;
                    }
                }
                flags
            };
            triangles.push(covered_triangles(
                &model.meshes[mi].indices,
                &hidden[k],
                &mask(&found.watched),
                &mask(&found.spots),
            ));
        }
        Ok(PairCut::Skin(triangles))
    }
}

/// The most (square metres) a face covers whose place in a gap nobody misses.
/// A larger one stays: a knee that comes out between two plates shows more.
const SHRED: f32 = 2e-4;

/// `kept` without the shreds: `filler` faces that hang on by one edge or by
/// none, one after the other. A row of single faces along a crease of the
/// outer layer closes no gap, and comes out through it.
fn without_shreds(
    points: &[Vec3],
    faces: &[u32],
    mut kept: Vec<bool>,
    filler: &[bool],
) -> Vec<bool> {
    let mut place = vec![0u32; points.len()];
    let mut ids: HashMap<(i32, i32, i32), u32> = HashMap::default();
    for (at, &p) in place.iter_mut().zip(points) {
        let next = ids.len() as u32;
        *at = *ids.entry(key(p, 1e-4)).or_insert(next);
    }
    let sides = |f: usize| {
        let t = [0, 1, 2].map(|k| place[faces[f * 3 + k] as usize]);
        [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])].map(|(a, b)| (a.min(b), a.max(b)))
    };
    let mut along: HashMap<(u32, u32), Vec<usize>> = HashMap::default();
    for f in (0..kept.len()).filter(|&f| kept[f]) {
        for side in sides(f) {
            along.entry(side).or_default().push(f);
        }
    }
    let mut look: Vec<usize> = (0..kept.len()).filter(|&f| filler[f]).collect();
    while let Some(f) = look.pop() {
        if !kept[f] {
            continue;
        }
        let beside: Vec<usize> = (sides(f).iter().flat_map(|s| &along[s]).copied())
            .filter(|&g| g != f && kept[g])
            .collect();
        if beside.len() < 2 {
            kept[f] = false;
            look.extend(beside.into_iter().filter(|&g| filler[g]));
        }
    }
    kept
}

/// What a checked pose shows of a face that would be left out.
#[derive(Clone, Copy)]
enum Seen {
    /// A vertex out in the open.
    Open,
    /// A vertex just through an outer layer.
    Crossed,
    /// The middle of a face out in the open.
    Middle,
}

/// What [`clipping`] found.
#[derive(Clone, Debug, Default)]
pub struct Clipping {
    /// `(inner mesh, outer mesh, vertices through)`, over all times, for
    /// every pair with any.
    pub pairs: Vec<(usize, usize, usize)>,
    /// The deepest crossing (metres).
    pub deepest: f32,
    /// Every inner vertex that came through: (mesh index, vertex), once each.
    pub spots: Vec<(usize, u32)>,
    /// Mesh material names, for the report.
    names: Vec<String>,
    /// Vertices covered at rest and checked for crossings when dressing.
    watched: Vec<(usize, u32)>,
}

impl Clipping {
    /// All vertices through, summed over pairs and times.
    pub fn total(&self) -> usize {
        self.pairs.iter().map(|p| p.2).sum()
    }

    /// Adds another measurement of the same model (another clip).
    pub fn merge(&mut self, other: Clipping) {
        for (i, o, n) in other.pairs {
            match self.pairs.iter_mut().find(|p| p.0 == i && p.1 == o) {
                Some(p) => p.2 += n,
                None => self.pairs.push((i, o, n)),
            }
        }
        self.pairs.sort();
        self.deepest = self.deepest.max(other.deepest);
        self.spots.extend(other.spots);
        self.spots.sort_unstable();
        self.spots.dedup();
        if self.names.is_empty() {
            self.names = other.names;
        }
    }
}

impl fmt::Display for Clipping {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.pairs.is_empty() {
            return write!(f, "nothing comes through");
        }
        write!(
            f,
            "{} vertices through (deepest {:.1} mm):",
            self.total(),
            self.deepest * 1000.0
        )?;
        for (i, o, n) in &self.pairs {
            let name = |k: usize| self.names.get(k).map_or("?", |s| s.as_str());
            write!(f, " {} through {}: {n};", name(*i), name(*o))?;
        }
        Ok(())
    }
}

/// How close (metres) an outer layer must be over an inner vertex in the rest
/// pose for [`clipping`] to watch that vertex.
pub const WATCH_REACH: f32 = 0.04;
/// How far out (metres) [`clipping`] looks for an inner vertex that came
/// through.
pub const THROUGH_REACH: f32 = 0.03;
/// The same two for an outer garment that hangs loose (a skirt): it stands
/// further off the leg, and a knee that is through it stands far out of it.
const LOOSE_WATCH: f32 = 0.30;
const LOOSE_THROUGH: f32 = 0.15;

/// Whether any of `m` is loose cloth.
fn swings_free(m: &SkinMesh) -> bool {
    m.push.iter().any(|p| p[0] > 0.0)
}

/// How far [`clipping`] watches under garment `m`, and how far out it looks.
fn meter_reach(m: &SkinMesh, watch: f32) -> (f32, f32) {
    if swings_free(m) {
        (LOOSE_WATCH, LOOSE_THROUGH)
    } else {
        (watch, THROUGH_REACH)
    }
}

/// Poses `model` at each of `times` (seconds) of `clip` and counts the drawn
/// vertices of inner layers (skin, inner garments) that an outer layer
/// covered in the rest pose (within [`WATCH_REACH`]) and that are now
/// outside it (by up to [`THROUGH_REACH`]). `layers` comes from
/// [`AnimatedModel::dress`]. Morph targets are left at 0.
pub fn clipping(
    model: &AnimatedModel,
    layers: &[Layered],
    clip: &str,
    times: &[f32],
) -> EngineResult<Clipping> {
    clipping_in(model, layers, &[(clip, times)])
}

/// [`clipping`] over several clips at once, `(clip, times)` each; the poses
/// are measured on several threads.
pub fn clipping_in(
    model: &AnimatedModel,
    layers: &[Layered],
    clips: &[(&str, &[f32])],
) -> EngineResult<Clipping> {
    clipping_within(model, layers, clips, WATCH_REACH, 0.0, false)
}

/// Worst uncovered area in a sampled pose. A ray through the original skin
/// met neither retained skin nor a garment. Separate from protrusion counts.
#[derive(Debug, Default)]
pub struct Exposure {
    /// Index in the supplied clip/time samples, in order.
    pub sample: usize,
    /// Orthographic camera yaw about Y in degrees.
    pub yaw: i32,
    /// Projected area in square metres.
    pub area: f32,
}

/// Offline silhouette check for holes after dressing. Supply the original
/// triangle list of the skin mesh. Rasterise both the uncut skin and all
/// drawn layers at the same pose, including simulated cloth and seam blends.
/// Counts background visible through a cut, from the front, side and both
/// diagonals. Assumes opaque, two-sided surfaces. A gap backed by another
/// surface or smaller than a sample can escape this check.
pub fn exposed_skin(
    model: &AnimatedModel,
    layers: &[Layered],
    skin: usize,
    original: &[u32],
    clips: &[(&str, &[f32])],
) -> EngineResult<Exposure> {
    let invalid = || {
        EngineError::InvalidValue(
            "exposed_skin: expected the original skin indices and layers of the dressed model"
                .into(),
        )
    };
    let body = model.meshes.get(skin).ok_or_else(invalid)?;
    if !original.len().is_multiple_of(3)
        || original.iter().any(|&v| v as usize >= body.positions.len())
        || !layers.iter().any(|l| l.mesh == skin && l.layer == 0.0)
        || layers.iter().any(|l| l.mesh >= model.meshes.len())
    {
        return Err(invalid());
    }
    const SIZE: usize = 1024;
    let mut image = vec![false; SIZE * SIZE];
    let mut peak = Exposure::default();
    for (sample, (mats, cloth)) in shown_poses(model, clips, "exposed_skin", true)?
        .into_iter()
        .enumerate()
    {
        let posed: Vec<_> = layers
            .iter()
            .map(|l| {
                let m = &model.meshes[l.mesh];
                let placed = cloth.get(&l.mesh);
                let points: Vec<_> = (0..m.positions.len())
                    .map(|v| shown_vertex(m, v, &mats, placed))
                    .collect();
                (l.mesh, points)
            })
            .collect();
        let points = &posed
            .iter()
            .find(|(mi, _)| *mi == skin)
            .expect("skin layer checked")
            .1;
        let lo = points
            .iter()
            .copied()
            .fold(Vec3::splat(f32::INFINITY), Vec3::min);
        let hi = points
            .iter()
            .copied()
            .fold(Vec3::splat(f32::NEG_INFINITY), Vec3::max);
        let centre = (hi + lo) * 0.5;
        let size = (hi - lo).length();
        if !size.is_finite() || size <= 0.0 {
            continue;
        }
        let metres = size / (SIZE - 2) as f32;
        // A two-sided silhouette is unchanged from the opposite direction.
        for yaw in [0_i32, -45, 45, 90] {
            let (s, c) = (yaw as f32).to_radians().sin_cos();
            let project = |p: &Vec3| {
                let v = (*p - centre) / metres;
                glam::Vec2::new(v.x * c - v.z * s, v.y) + (SIZE / 2) as f32
            };
            image.fill(false);
            let skin_points: Vec<_> = points.iter().map(project).collect();
            silhouette(&mut image, SIZE, &skin_points, original, true);
            for (mi, vertices) in &posed {
                let indices = &model.meshes[*mi].indices;
                if *mi == skin {
                    silhouette(&mut image, SIZE, &skin_points, indices, false);
                } else {
                    let projected: Vec<_> = vertices.iter().map(project).collect();
                    silhouette(&mut image, SIZE, &projected, indices, false);
                }
            }
            let area = image.iter().filter(|&&b| b).count() as f32 * metres * metres;
            if area > peak.area {
                peak = Exposure { sample, yaw, area };
            }
        }
    }
    Ok(peak)
}

fn silhouette(image: &mut [bool], size: usize, points: &[glam::Vec2], indices: &[u32], ink: bool) {
    for tri in indices.chunks_exact(3) {
        let [a, b, c] = [tri[0], tri[1], tri[2]].map(|v| points[v as usize]);
        let ab = b - a;
        let ac = c - a;
        let det = ab.perp_dot(ac);
        if det.abs() < 1e-6 {
            continue;
        }
        let lo = a.min(b).min(c);
        let hi = a.max(b).max(c);
        for y in (lo.y as usize)..=(hi.y as usize).min(size - 1) {
            for x in (lo.x as usize)..=(hi.x as usize).min(size - 1) {
                let p = glam::Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - a;
                let u = p.perp_dot(ac) / det;
                let v = ab.perp_dot(p) / det;
                if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
                    image[y * size + x] = ink;
                }
            }
        }
    }
}

/// How far a garment's cloth stretches in poses: what [`clipping`] cannot see
/// (a hem torn into a spike where one vertex follows the leg and its
/// neighbours do not).
#[derive(Debug, Clone, Default)]
pub struct Stretch {
    /// The largest posed / rest length of any garment edge.
    pub worst: f32,
    /// Garment edges that stretched past [`Stretch::LIMIT`] at some time,
    /// per mesh index.
    pub torn: Vec<(usize, usize)>,
    /// Where the worst one is (mesh, vertex, vertex).
    pub at: Option<(usize, u32, u32)>,
}

impl Stretch {
    /// Posed / rest edge length past which cloth reads as torn.
    pub const LIMIT: f32 = 1.6;

    /// Edges past the limit, over all meshes.
    pub fn total(&self) -> usize {
        self.torn.iter().map(|t| t.1).sum()
    }
}

/// Measures [`Stretch`] of every garment layer (layer above 0) in `clips` at
/// the given times. Edges shorter than 2 mm at rest are left out.
pub fn stretch(
    model: &AnimatedModel,
    layers: &[Layered],
    clips: &[(&str, &[f32])],
) -> EngineResult<Stretch> {
    let mut out = Stretch::default();
    let edges: Vec<(usize, Vec<Edge>)> = layers
        .iter()
        .filter(|l| l.layer > 0.0)
        .map(|l| (l.mesh, garment_edges(&model.meshes[l.mesh])))
        .collect();
    let mut torn = vec![0usize; edges.len()];
    for (clip, times) in clips {
        let c = model
            .clips
            .iter()
            .position(|c| c.name == *clip)
            .ok_or_else(|| EngineError::InvalidValue(format!("stretch: no clip `{clip}`")))?;
        for (mats, cloth) in simulated(model, c, times, false) {
            for (k, (mi, list)) in edges.iter().enumerate() {
                let m = &model.meshes[*mi];
                let placed = cloth.get(mi);
                let mut cache: HashMap<u32, Vec3> = HashMap::default();
                let mut pos = |v: u32| {
                    *cache
                        .entry(v)
                        .or_insert_with(|| shown_vertex(m, v as usize, &mats, placed))
                };
                let mut bad = 0;
                for &(a, b, rest) in list {
                    let r = pos(a).distance(pos(b)) / rest;
                    if r > Stretch::LIMIT {
                        bad += 1;
                    }
                    if r > out.worst {
                        out.worst = r;
                        out.at = Some((*mi, a, b));
                    }
                }
                torn[k] = torn[k].max(bad);
            }
        }
    }
    out.torn = edges
        .iter()
        .zip(torn)
        .filter(|(_, n)| *n > 0)
        .map(|((m, _), n)| (*m, n))
        .collect();
    Ok(out)
}

/// How far (metres) an edge must stretch beyond its length before a tear
/// can show (a spike or a hole); less is a stretched weave, not a tear.
const TEAR_MIN: f32 = 0.02;

/// How far (metres) a seam may open in a pose before it reads as torn.
const SEAM_GAP: f32 = 0.003;

/// Garment edges `dressed` tears in `clips` at the given times, as drawn
/// (loose cloth simulated, see [`crate::cloth`]): edges that stretch by more
/// than a centimetre and past [`Stretch::LIMIT`] (cloth on the skin: also
/// past 1.25 times what they stretch in `plain`, the same meshes in the same
/// order with the weights the garments came with), and seams that open.
/// [`Stretch::worst`] is the largest such ratio, dressed over allowed.
pub fn tears(
    dressed: &AnimatedModel,
    plain: &AnimatedModel,
    layers: &[Layered],
    clips: &[(&str, &[f32])],
) -> EngineResult<Stretch> {
    let shown = shown_poses(dressed, clips, "tears", false)?;
    let (poses, caps): (Vec<Vec<Mat4>>, Vec<ClothAt>) = shown.into_iter().unzip();
    let skin_meshes: Vec<usize> = layers
        .iter()
        .filter(|l| l.layer <= 0.0)
        .map(|l| l.mesh)
        .collect();
    let skin = SkinField::with(
        &plain.meshes,
        &skin_meshes,
        plain.skeleton.joint_names.len(),
        true,
    );
    let on_skin = DressStyle::skin(&[]).follow_within;
    let mut out = Stretch::default();
    for l in layers.iter().filter(|l| l.layer > 0.0) {
        let (d, p) = (&dressed.meshes[l.mesh], plain.meshes.get(l.mesh));
        let Some(p) = p.filter(|p| p.positions.len() == d.positions.len()) else {
            return Err(EngineError::InvalidValue(format!(
                "tears: mesh {} (`{}`) differs between the dressed and the plain model",
                l.mesh, d.material
            )));
        };
        let edges = garment_edges(d);
        let mut allowed = allowed_stretch(p, &edges, &poses, &skin, on_skin);
        // Loose cloth is simulated: as far as it is free of the skin, its
        // edges get no allowance from the garment's own weights or the skin,
        // only cloth's own limit.
        let free = |v: u32| d.push.get(v as usize).map_or(0.0, |p| p[0].clamp(0.0, 1.0));
        for (e, &(a, b, _)) in edges.iter().enumerate() {
            let f = free(a).max(free(b));
            allowed[e] += (Stretch::LIMIT - allowed[e]) * f;
        }
        let mut dw = vec![0.0f32; edges.len()];
        for (mats, caps) in poses.iter().zip(&caps) {
            let placed = caps.get(&l.mesh);
            let mut cache: HashMap<u32, Vec3> = HashMap::default();
            for (e, &(a, b, rest)) in edges.iter().enumerate() {
                let pa = *cache
                    .entry(a)
                    .or_insert_with(|| shown_vertex(d, a as usize, mats, placed));
                let pb = *cache
                    .entry(b)
                    .or_insert_with(|| shown_vertex(d, b as usize, mats, placed));
                let len = pa.distance(pb);
                // A tiny edge stretched by a few millimetres shows nothing.
                if len - rest > TEAR_MIN {
                    dw[e] = dw[e].max(len / rest);
                }
            }
        }
        // Seams (vertices on one point) that come apart more than the
        // garment's own weights part them.
        let mut n = 0;
        for g in twins(d) {
            let (mut dg, mut pg) = (0.0f32, 0.0f32);
            for (mats, caps) in poses.iter().zip(&caps) {
                let placed = caps.get(&l.mesh);
                let first = shown_vertex(d, g[0] as usize, mats, placed);
                let pfirst = skin_vertex(p, g[0] as usize, mats).0;
                for &v in &g[1..] {
                    dg = dg.max(shown_vertex(d, v as usize, mats, placed).distance(first));
                    pg = pg.max(skin_vertex(p, v as usize, mats).0.distance(pfirst));
                }
            }
            let allow = (pg * 1.25).max(SEAM_GAP);
            if dg > allow {
                n += 1;
                if dg / allow > out.worst {
                    out.worst = dg / allow;
                    out.at = Some((l.mesh, g[0], g[1]));
                }
            }
        }
        for e in 0..edges.len() {
            if dw[e] > allowed[e] {
                n += 1;
                if dw[e] / allowed[e] > out.worst {
                    out.worst = dw[e] / allowed[e];
                    out.at = Some((l.mesh, edges[e].0, edges[e].1));
                }
            }
        }
        if n > 0 {
            out.torn.push((l.mesh, n));
        }
    }
    Ok(out)
}

/// [`clipping_in`], watching inner vertices covered within `watch_reach`
/// metres; with `near` above 0 a vertex that comes within `near` of the
/// outer layer counts too (a close call at one sampled time is a crossing a
/// moment later).
fn clipping_within(
    model: &AnimatedModel,
    layers: &[Layered],
    clips: &[(&str, &[f32])],
    watch_reach: f32,
    near: f32,
    any_face: bool,
) -> EngineResult<Clipping> {
    let poses = shown_poses(model, clips, "clipping", false)?;
    let rest: Vec<Posed> = layers
        .iter()
        .map(|l| Posed::rest(&model.meshes[l.mesh]))
        .collect();
    // Cloth that hangs still is asked from close by, as ever.
    let in_reach = |o: usize, face: usize, d: f32, reach: f32| {
        d <= reach || moves(&model.meshes[layers[o].mesh], &rest[o].tris[face])
    };
    // From far off a sleeve sees the outside of the sash beside it: it lies
    // beside that cloth, not under it.
    let from_inside = |o: usize, face: usize, n: Vec3, d: f32, reach: f32| {
        d <= reach || rest[o].face_normal(face).dot(n) > 0.2
    };
    // The pairs to watch: each inner layer's drawn vertices covered by an outer one.
    let mut watch: Vec<Watch> = vec![];
    for (o, outer) in layers.iter().enumerate() {
        if outer.layer <= 0.0 {
            continue;
        }
        // Dressing asks what to leave out: only what lies close under it.
        let near_reach = watch_reach;
        let watch_reach = match any_face {
            true => watch_reach,
            false => meter_reach(&model.meshes[outer.mesh], watch_reach).0,
        };
        let grid = TriGrid::new(&rest[o], watch_reach);
        for (i, inner) in layers.iter().enumerate() {
            if inner.layer >= outer.layer {
                continue;
            }
            let covered: Vec<(u32, f32)> = rest[i]
                .drawn
                .iter()
                .filter_map(|&v| {
                    let (p, n) = (rest[i].p[v as usize], rest[i].n[v as usize]);
                    grid.hit(&rest[o], p - n * 1e-4, n, watch_reach)
                        .filter(|&(gap, f)| {
                            any_face
                                || in_reach(o, f, gap, near_reach)
                                    && from_inside(o, f, n, gap, near_reach)
                        })
                        .or_else(|| poking(&grid, &rest[o], p, n))
                        // Under cloth that swings off it (see `cloth`) nothing
                        // is left out: that cloth moves on its own.
                        .filter(|&(gap, f)| {
                            !any_face
                                || !swings(&model.meshes, outer.mesh, inner.mesh, &rest[o], f, gap)
                        })
                        .map(|(gap, _)| (v, gap))
                })
                .collect();
            if !covered.is_empty() {
                watch.push((i, o, covered));
            }
        }
    }
    let outers: Vec<usize> = {
        let mut o: Vec<usize> = watch.iter().map(|w| w.1).collect();
        o.sort_unstable();
        o.dedup();
        o
    };
    let through = |o: usize| match any_face {
        true => THROUGH_REACH,
        false => meter_reach(&model.meshes[layers[o].mesh], watch_reach).1,
    };
    // One pose: (pair index, vertex, depth) of each crossing.
    // Each inner layer's watched vertices, skinned once per pose.
    let mut slots: HashMap<usize, (Vec<u32>, HashMap<u32, usize>)> = HashMap::default();
    for (i, _, verts) in &watch {
        let (list, at) = slots.entry(*i).or_default();
        for &(v, _) in verts {
            at.entry(v).or_insert_with(|| {
                list.push(v);
                list.len() - 1
            });
        }
    }
    let measure = |(mats, cloth): &(Vec<Mat4>, ClothAt)| -> Vec<(usize, u32, f32)> {
        let mut found = vec![];
        let posed: HashMap<usize, (Posed, TriGrid)> = outers
            .iter()
            .map(|&o| {
                let mi = layers[o].mesh;
                let p = Posed::skinned(&model.meshes[mi], mats, cloth.get(&mi));
                let g = TriGrid::new(&p, through(o));
                (o, (p, g))
            })
            .collect();
        let inner: HashMap<usize, Vec<(Vec3, Vec3)>> = slots
            .iter()
            .map(|(i, (list, _))| {
                let mi = layers[*i].mesh;
                let (m, placed) = (&model.meshes[mi], cloth.get(&mi));
                (
                    *i,
                    list.iter()
                        .map(|v| {
                            let (p, n) = skin_vertex(m, *v as usize, mats);
                            (placed.and_then(|c| c.get(v)).copied().unwrap_or(p), n)
                        })
                        .collect(),
                )
            })
            .collect();
        for (k, (i, o, verts)) in watch.iter().enumerate() {
            let (outer, grid) = &posed[o];
            let (skinned, at) = (&inner[i], &slots[i].1);
            for &(v, gap) in verts {
                let (p, n) = skinned[at[&v]];
                // Outside: the outer surface behind it faces the same way. The
                // meter looks at the nearest face behind; dressing looks at every
                // face in reach, so a fold in between hides nothing from it.
                let same_way = |f: usize| outer.face_normal(f).dot(n) > 0.2;
                let behind = if any_face {
                    grid.hit_where(outer, p, -n, THROUGH_REACH, same_way)
                } else {
                    grid.hit(outer, p, -n, through(*o))
                        .filter(|&(d, f)| same_way(f) && in_reach(*o, f, d, THROUGH_REACH))
                        // From far off it may be the other side of a fold: what
                        // still has the cloth before it is covered.
                        .filter(|&(d, _)| {
                            d <= THROUGH_REACH || grid.hit(outer, p, n, through(*o)).is_none()
                        })
                };
                if let Some((d, _)) = behind {
                    found.push((k, v, d));
                    continue;
                }
                // A close call: still under it, but within `near` of coming out.
                // (Cloth that always lies that close is not a close call.)
                if near > 0.0
                    && grid
                        .hit(outer, p - n * 1e-4, n, near)
                        .is_some_and(|(d, _)| d < gap * 0.5)
                {
                    found.push((k, v, 0.0));
                }
            }
        }
        found
    };
    let threads = crate::platform::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .clamp(1, 8)
        // A thread is worth it from about four poses on.
        .min((poses.len() / 4).max(1));
    let results: Vec<Vec<(usize, u32, f32)>> = if threads <= 1 {
        poses.iter().map(measure).collect()
    } else {
        let chunk = poses.len().div_ceil(threads);
        crate::platform::thread::scope(|s| {
            let handles: Vec<_> = poses
                .chunks(chunk)
                .map(|part| s.spawn(|| part.iter().flat_map(measure).collect::<Vec<_>>()))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("a clipping thread panicked"))
                .collect()
        })
    };
    let mut counts: HashMap<(usize, usize), usize> = HashMap::default();
    let mut deepest = 0.0f32;
    let mut spots: Vec<(usize, u32)> = vec![];
    for (k, v, d) in results.into_iter().flatten() {
        let (i, o, _) = &watch[k];
        *counts.entry((*i, *o)).or_default() += 1;
        deepest = deepest.max(d);
        spots.push((layers[*i].mesh, v));
    }
    let mut pairs: Vec<(usize, usize, usize)> = counts
        .into_iter()
        .map(|((i, o), n)| (layers[i].mesh, layers[o].mesh, n))
        .collect();
    pairs.sort();
    spots.sort_unstable();
    spots.dedup();
    let mut watched: Vec<(usize, u32)> = watch
        .iter()
        .flat_map(|(i, _, vs)| vs.iter().map(|(v, _)| (layers[*i].mesh, *v)))
        .collect();
    watched.sort_unstable();
    watched.dedup();
    Ok(Clipping {
        pairs,
        deepest,
        spots,
        names: model.meshes.iter().map(|m| m.material.clone()).collect(),
        watched,
    })
}

/// Where a model's loose cloth is in one pose: per mesh, per vertex the
/// cloth moves (model space).
type ClothAt = HashMap<usize, HashMap<u32, Vec3>>;

/// A vertex where it is drawn: where the cloth put it (`placed`, its mesh's
/// entry of a [`ClothAt`]), or else skinned.
fn shown_vertex(
    m: &SkinMesh,
    k: usize,
    mats: &[Mat4],
    placed: Option<&HashMap<u32, Vec3>>,
) -> Vec3 {
    placed
        .and_then(|c| c.get(&(k as u32)))
        .copied()
        .unwrap_or_else(|| skin_vertex(m, k, mats).0)
}

/// How many cloth steps a second the meters simulate (as a game at 60 fps).
const METER_STEPS: f32 = 60.0;

/// Clip `c` of `model` at `times`, each pose with where the model's loose
/// cloth is then ([`crate::cloth`]): the cloth plays the clip through once to
/// settle (it loops), then on to each time, as a game draws it. Times are
/// rounded to the step.
fn simulated(
    model: &AnimatedModel,
    c: usize,
    times: &[f32],
    render_blend: bool,
) -> Vec<(Vec<Mat4>, ClothAt)> {
    let d = model.clips[c].duration;
    let Some(rig) = model.cloth.as_ref().filter(|_| d > 0.0) else {
        return times
            .iter()
            .map(|&t| (sample_joint_matrices(model, c, t), ClothAt::default()))
            .collect();
    };
    let dt = 1.0 / METER_STEPS;
    let mut order: Vec<usize> = (0..times.len()).collect();
    order.sort_by(|a, b| times[*a].total_cmp(&times[*b]));
    let mut out: Vec<Option<(Vec<Mat4>, ClothAt)>> = vec![None; times.len()];
    let mut cloth = crate::cloth::Cloth::new(Arc::clone(rig), crate::cloth::ClothStyle::default());
    cloth.step(model, &sample_joint_matrices(model, c, 0.0), dt);
    let mut k = 0usize;
    for &i in &order {
        let want = d + times[i].max(0.0);
        let mut mats = sample_joint_matrices(model, c, (k as f32 * dt).rem_euclid(d));
        while (k as f32) * dt < want - 1e-4 {
            k += 1;
            mats = sample_joint_matrices(model, c, (k as f32 * dt).rem_euclid(d));
            cloth.step(model, &mats, dt);
        }
        // The original solver meters track raw simulation targets. A
        // silhouette instead needs the positions displayed at blended seams.
        let positions = if render_blend {
            cloth.shown_positions(model, &mats, 1.0)
        } else {
            cloth.positions()
        };
        let at: ClothAt = positions
            .into_iter()
            .map(|(mi, list)| (mi, list.into_iter().collect()))
            .collect();
        out[i] = Some((mats, at));
    }
    out.into_iter()
        .map(|p| p.expect("every time is reached"))
        .collect()
}

/// [`simulated`] for each named clip, in order (one thread per clip).
fn shown_poses(
    model: &AnimatedModel,
    clips: &[(&str, &[f32])],
    meter: &str,
    render_blend: bool,
) -> EngineResult<Vec<(Vec<Mat4>, ClothAt)>> {
    let mut found = vec![];
    for (clip, times) in clips {
        let c = model
            .clips
            .iter()
            .position(|c| c.name == *clip)
            .ok_or_else(|| EngineError::InvalidValue(format!("{meter}: no clip `{clip}`")))?;
        found.push((c, *times));
    }
    Ok(crate::platform::thread::scope(|s| {
        let handles: Vec<_> = found
            .iter()
            .map(|&(c, times)| s.spawn(move || simulated(model, c, times, render_blend)))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("a cloth meter thread panicked"))
            .collect()
    }))
}

pub(crate) fn skin_vertex(m: &SkinMesh, k: usize, mats: &[Mat4]) -> (Vec3, Vec3) {
    let (j, w) = (m.joints[k], m.weights[k]);
    let mut s = Mat4::ZERO;
    let mut sum = 0.0;
    for c in 0..4 {
        if w[c] > 0.0 {
            s += mats.get(j[c] as usize).copied().unwrap_or(Mat4::IDENTITY) * w[c];
            sum += w[c];
        }
    }
    if sum <= 0.0 {
        s = Mat4::IDENTITY;
    } else {
        s *= 1.0 / sum;
    }
    (
        s.transform_point3(m.positions[k]),
        s.transform_vector3(m.normals[k]).normalize_or_zero(),
    )
}

/// A skin point of a [`SkinField`] in a pose.
fn skin_point(f: &SkinField, i: u32, mats: &[Mat4]) -> Vec3 {
    let mut s = Mat4::ZERO;
    let mut sum = 0.0;
    for &(j, w) in &f.w[i as usize] {
        if w > 0.0 {
            s += mats.get(j as usize).copied().unwrap_or(Mat4::IDENTITY) * w;
            sum += w;
        }
    }
    if sum <= 0.0 {
        return f.p[i as usize];
    }
    (s * (1.0 / sum)).transform_point3(f.p[i as usize])
}

/// An edge: its two vertices and its length at rest.
type Edge = (u32, u32, f32);

/// A garment's edges longer than 2 mm at rest.
fn garment_edges(m: &SkinMesh) -> Vec<Edge> {
    let mut set = std::collections::BTreeSet::new();
    for t in m.indices.chunks_exact(3) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if a != b {
                set.insert((a.min(b), a.max(b)));
            }
        }
    }
    set.into_iter()
        .filter_map(|(a, b)| {
            let d = m.positions[a as usize].distance(m.positions[b as usize]);
            (d > 0.002).then_some((a, b, d))
        })
        .collect()
}

/// How far each edge of a garment may stretch in `poses` before it reads as
/// torn: 1.25 times what the garment's own weights (`own`) stretch it, or
/// what the skin under it stretches where both ends lie on the skin (within
/// `on_skin`), and at least [`Stretch::LIMIT`].
fn allowed_stretch(
    own: &SkinMesh,
    edges: &[(u32, u32, f32)],
    poses: &[Vec<Mat4>],
    skin: &SkinField,
    on_skin: f32,
) -> Vec<f32> {
    let mut near = vec![];
    let mut under: HashMap<u32, Option<u32>> = HashMap::default();
    let mut at = |v: u32| -> Option<u32> {
        *under.entry(v).or_insert_with(|| {
            skin.nearest(own.positions[v as usize], 1, on_skin, &mut near);
            near.first().filter(|x| x.0 <= on_skin).map(|x| x.1)
        })
    };
    let pairs: Vec<Option<(u32, u32, f32)>> = edges
        .iter()
        .map(|&(a, b, _)| {
            let (sa, sb) = (at(a)?, at(b)?);
            let d = skin.p[sa as usize].distance(skin.p[sb as usize]);
            (d > 1e-4).then_some((sa, sb, d))
        })
        .collect();
    let mut out = vec![0.0f32; edges.len()];
    for mats in poses {
        let mut cache: HashMap<u32, Vec3> = HashMap::default();
        for (e, &(a, b, rest)) in edges.iter().enumerate() {
            let pa = *cache
                .entry(a)
                .or_insert_with(|| skin_vertex(own, a as usize, mats).0);
            let pb = *cache
                .entry(b)
                .or_insert_with(|| skin_vertex(own, b as usize, mats).0);
            let mut r = pa.distance(pb) / rest;
            if let Some((sa, sb, d)) = pairs[e] {
                r = r.max(skin_point(skin, sa, mats).distance(skin_point(skin, sb, mats)) / d);
            }
            out[e] = out[e].max(r);
        }
    }
    out.into_iter()
        .map(|r| (r * 1.25).max(Stretch::LIMIT))
        .collect()
}

/// A mesh's vertices in one pose and the triangles drawn.
struct Posed {
    p: Vec<Vec3>,
    n: Vec<Vec3>,
    tris: Vec<[u32; 3]>,
    drawn: Vec<u32>,
}

impl Posed {
    fn rest(m: &SkinMesh) -> Self {
        Self::with(m, m.positions.to_vec(), m.normals.to_vec())
    }

    fn skinned(m: &SkinMesh, mats: &[Mat4], placed: Option<&HashMap<u32, Vec3>>) -> Self {
        let (p, n) = (0..m.positions.len())
            .map(|k| {
                let (p, n) = skin_vertex(m, k, mats);
                (
                    placed
                        .and_then(|c| c.get(&(k as u32)))
                        .copied()
                        .unwrap_or(p),
                    n,
                )
            })
            .unzip();
        Self::with(m, p, n)
    }

    fn with(m: &SkinMesh, p: Vec<Vec3>, n: Vec<Vec3>) -> Self {
        let tris: Vec<[u32; 3]> = m
            .indices
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        let mut used = vec![false; p.len()];
        for t in &tris {
            for &v in t {
                used[v as usize] = true;
            }
        }
        let drawn = (0..p.len() as u32).filter(|&v| used[v as usize]).collect();
        Posed { p, n, tris, drawn }
    }

    fn face_normal(&self, f: usize) -> Vec3 {
        let [a, b, c] = self.tris[f];
        let (a, b, c) = (self.p[a as usize], self.p[b as usize], self.p[c as usize]);
        (b - a).cross(c - a).normalize_or_zero()
    }
}

/// Triangles binned in cubes, for short rays.
struct TriGrid(CubeGrid);

impl TriGrid {
    fn new(mesh: &Posed, ray: f32) -> Self {
        TriGrid(CubeGrid::new(ray.clamp(0.01, 0.03), mesh.tris.len(), |f| {
            let [a, b, c] = mesh.tris[f].map(|v| mesh.p[v as usize]);
            (a.min(b).min(c), a.max(b).max(c))
        }))
    }

    /// Nearest hit of the ray from `o` along unit `d` within `max`: distance and face.
    fn hit(&self, mesh: &Posed, o: Vec3, d: Vec3, max: f32) -> Option<(f32, usize)> {
        self.hit_where(mesh, o, d, max, |_| true)
    }

    /// The nearest hit on a face that `keep` accepts.
    fn hit_where(
        &self,
        mesh: &Posed,
        o: Vec3,
        d: Vec3,
        max: f32,
        keep: impl Fn(usize) -> bool,
    ) -> Option<(f32, usize)> {
        self.hit_until(mesh, o, d, max, keep, |_| false)
    }

    /// Whether the ray hits a face that `keep` accepts at all.
    fn hits_any(
        &self,
        mesh: &Posed,
        o: Vec3,
        d: Vec3,
        max: f32,
        keep: impl Fn(usize) -> bool,
    ) -> bool {
        self.hit_until(mesh, o, d, max, keep, |_| true).is_some()
    }

    /// The nearest hit on a face that `keep` accepts, or the first one found
    /// whose distance is `enough`.
    fn hit_until(
        &self,
        mesh: &Posed,
        o: Vec3,
        d: Vec3,
        max: f32,
        keep: impl Fn(usize) -> bool,
        enough: impl Fn(f32) -> bool,
    ) -> Option<(f32, usize)> {
        let mut best: Option<(f32, usize)> = None;
        self.0.along(o, d, max, |faces| {
            for &f in faces {
                let [a, b, c] = mesh.tris[f as usize].map(|v| mesh.p[v as usize]);
                if let Some(t) = ray_triangle(o, d, a, b, c) {
                    if t <= max && best.is_none_or(|(b, _)| t < b) && keep(f as usize) {
                        best = Some((t, f as usize));
                        if enough(t) {
                            return -1.0;
                        }
                    }
                }
            }
            best.map_or(max, |(t, _)| t)
        });
        best
    }
}

pub(crate) fn key(p: Vec3, cell: f32) -> (i32, i32, i32) {
    let k = (p / cell).floor();
    (k.x as i32, k.y as i32, k.z as i32)
}

/// Möller–Trumbore, either side; the distance along `d` if it hits ahead.
fn ray_triangle(o: Vec3, d: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Option<f32> {
    let (e1, e2) = (b - a, c - a);
    let p = d.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let tv = o - a;
    let u = tv.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = tv.cross(e1);
    let v = d.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv;
    (t > 1e-5).then_some(t)
}

/// The skin's vertices (rest pose) with their normals and weights, binned for
/// nearest-point queries.
struct SkinField {
    p: Vec<Vec3>,
    n: Vec<Vec3>,
    w: Vec<[(u16, f32); 4]>,
    grid: CubeGrid,
}

impl SkinField {
    fn new(meshes: &[SkinMesh], skin: &[usize], joints: usize) -> Self {
        Self::with(meshes, skin, joints, false)
    }

    /// `every`: all vertices, also those no triangle draws (skin a cover cut away).
    fn with(meshes: &[SkinMesh], skin: &[usize], joints: usize, every: bool) -> Self {
        let (mut ps, mut ns, mut ws) = (vec![], vec![], vec![]);
        for &mi in skin {
            let m = &meshes[mi];
            let mut used = vec![every; m.positions.len()];
            for &i in &m.indices {
                used[i as usize] = true;
            }
            for (v, &u) in used.iter().enumerate() {
                if !u {
                    continue;
                }
                let mut w = [(0u16, 0.0f32); 4];
                let sum: f32 = m.weights[v].iter().sum();
                for (c, slot) in w.iter_mut().enumerate() {
                    let j = m.joints[v][c];
                    if (j as usize) < joints && sum > 0.0 {
                        *slot = (j, m.weights[v][c] / sum);
                    }
                }
                ps.push(m.positions[v]);
                ns.push(m.normals[v]);
                ws.push(w);
            }
        }
        SkinField {
            grid: CubeGrid::of_points(0.02, &ps),
            p: ps,
            n: ns,
            w: ws,
        }
    }

    /// Up to `k` skin points nearest `p`, nearest first, searched out to `max`.
    fn nearest(&self, p: Vec3, k: usize, max: f32, out: &mut Vec<(f32, u32)>) {
        out.clear();
        let c = self.grid.cube(p);
        let mut ring: i32 = 0;
        loop {
            // Points within `ring` cells are certainly all those nearer than ring*cell.
            for (x, y, z) in shell(ring) {
                for &i in self.grid.items((c.0 + x, c.1 + y, c.2 + z)) {
                    out.push(((self.p[i as usize] - p).length(), i));
                }
            }
            let sure = ring as f32 * self.grid.cell();
            let enough = out.iter().filter(|(d, _)| *d <= sure).count() >= k;
            if enough || sure > max {
                break;
            }
            ring += 1;
        }
        keep_nearest(out, k);
    }
}

/// The `k` smallest of `near` in order, equal ones as they stood. (There are
/// a few hundred for the handful wanted: sorting them all took longer than
/// finding them.)
fn keep_nearest(near: &mut Vec<(f32, u32)>, k: usize) {
    let mut kept = 0;
    for i in 0..near.len() {
        let new = near[i];
        if kept == k && (k == 0 || near[k - 1].0.total_cmp(&new.0).is_le()) {
            continue;
        }
        let mut at = kept.min(k - 1);
        while at > 0 && near[at - 1].0.total_cmp(&new.0).is_gt() {
            near[at] = near[at - 1];
            at -= 1;
        }
        near[at] = new;
        kept = (kept + 1).min(k);
    }
    near.truncate(kept);
}

/// How close (metres) inner cloth or skin may come to an outer layer in the
/// poses [`AnimatedModel::dress`] checks before it is left out.
const CLOSE_CALL: f32 = 0.008;

/// How far (metres) a garment vertex may lie from the skin.
const MAX_REACH: f32 = 0.5;

/// Gives a garment mesh the skin's weights: copied where it lies on the skin,
/// blended smoothly between those parts where it hangs loose.
/// Cloth that follows the skin can tear where neighbours follow different
/// bones (a hem between the legs, mail where the arms hang by the waist).
/// Every edge that, in `poses`, stretches past [`Stretch::LIMIT`] and more
/// than the garment's own weights (`own`) stretch it, has its two ends'
/// weights blended with their neighbours', ring by ring, until it holds.
fn untear(
    mesh: &mut SkinMesh,
    own: &SkinMesh,
    poses: &[Vec<Mat4>],
    skin: &SkinField,
    on_skin: f32,
) {
    let nv = mesh.positions.len();
    if nv == 0 || poses.is_empty() {
        return;
    }
    let edges = garment_edges(mesh);
    let groups = twins(mesh);
    let nbrs = neighbours(mesh, &groups);
    let mut group_of: HashMap<u32, usize> = HashMap::default();
    for (k, g) in groups.iter().enumerate() {
        for &v in g {
            group_of.insert(v, k);
        }
    }
    // A list of vertices with every seam twin of each, sorted.
    let with_twins = |list: &[u32]| -> Vec<u32> {
        let mut out = list.to_vec();
        for v in list {
            if let Some(&k) = group_of.get(v) {
                out.extend(groups[k].iter().copied());
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    };
    join_twins(mesh, &groups);
    // The most each edge stretches with given weights, over the poses.
    let worst = |m: &SkinMesh, only: Option<&[usize]>| -> Vec<f32> {
        let list: Vec<usize> = only.map_or_else(|| (0..edges.len()).collect(), |o| o.to_vec());
        let mut out = vec![0.0f32; edges.len()];
        for mats in poses {
            let mut cache: HashMap<u32, Vec3> = HashMap::default();
            for &e in &list {
                let (a, b, rest) = edges[e];
                let pa = *cache
                    .entry(a)
                    .or_insert_with(|| skin_vertex(m, a as usize, mats).0);
                let pb = *cache
                    .entry(b)
                    .or_insert_with(|| skin_vertex(m, b as usize, mats).0);
                out[e] = out[e].max(pa.distance(pb) / rest);
            }
        }
        out
    };
    // A margin under what the meter allows: the poses here are samples.
    let allowed: Vec<f32> = allowed_stretch(own, &edges, poses, skin, on_skin)
        .into_iter()
        .map(|r| r * 0.85)
        .collect();
    let mut now = worst(mesh, None);
    for round in 0..60 {
        let bad: Vec<usize> = (0..edges.len()).filter(|&e| now[e] > allowed[e]).collect();
        if bad.is_empty() {
            break;
        }
        let mut touch: Vec<u32> = bad.iter().flat_map(|&e| [edges[e].0, edges[e].1]).collect();
        touch.sort_unstable();
        touch.dedup();
        // Later rounds: what blending did not hold goes back to the garment's
        // own weights (which tear no more than allowed), spot and ring.
        if round >= 10 {
            let mut grow = touch.clone();
            for &v in &touch {
                grow.extend(nbrs[v as usize].iter().copied());
            }
            let grow = with_twins(&grow);
            for &v in &grow {
                mesh.joints[v as usize] = own.joints[v as usize];
                mesh.weights[v as usize] = own.weights[v as usize];
            }
            join_twins(mesh, &groups);
            let near: Vec<usize> = (0..edges.len())
                .filter(|&e| {
                    grow.binary_search(&edges[e].0).is_ok()
                        || grow.binary_search(&edges[e].1).is_ok()
                })
                .collect();
            let again = worst(mesh, Some(&near));
            for e in near {
                now[e] = again[e];
            }
            continue;
        }
        // Each end takes the mean of itself and its neighbours (as they are now).
        let blended: Vec<(u32, [u16; 4], [f32; 4])> = touch
            .iter()
            .map(|&v| {
                let mut w: HashMap<u16, f32> = HashMap::default();
                let ring = std::iter::once(v).chain(nbrs[v as usize].iter().copied());
                let mut n = 0.0;
                for u in ring {
                    for c in 0..4 {
                        let x = mesh.weights[u as usize][c];
                        if x > 0.0 {
                            *w.entry(mesh.joints[u as usize][c]).or_default() += x;
                        }
                    }
                    n += 1.0;
                }
                let mut best: Vec<(f32, u16)> = w.into_iter().map(|(j, x)| (x / n, j)).collect();
                best.sort_by(|a, b| b.0.total_cmp(&a.0));
                best.truncate(4);
                let sum: f32 = best.iter().map(|b| b.0).sum::<f32>().max(1e-6);
                let mut j = [0u16; 4];
                let mut x = [0.0f32; 4];
                for (c, (bw, bj)) in best.iter().enumerate() {
                    j[c] = *bj;
                    x[c] = bw / sum;
                }
                (v, j, x)
            })
            .collect();
        for (v, j, x) in blended {
            mesh.joints[v as usize] = j;
            mesh.weights[v as usize] = x;
        }
        join_twins(mesh, &groups);
        let touch = with_twins(&touch);
        // Edges near what changed, measured again.
        let mut near: Vec<usize> = (0..edges.len())
            .filter(|&e| {
                touch.binary_search(&edges[e].0).is_ok() || touch.binary_search(&edges[e].1).is_ok()
            })
            .collect();
        near.sort_unstable();
        let again = worst(mesh, Some(&near));
        for e in near {
            now[e] = again[e];
        }
    }
}

/// Vertices of a mesh that share one place (a seam: same point, other uv),
/// in groups of two or more.
fn twins(m: &SkinMesh) -> Vec<Vec<u32>> {
    let mut at: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::default();
    for (v, p) in m.positions.iter().enumerate() {
        let k = (
            (p.x * 1e4).round() as i64,
            (p.y * 1e4).round() as i64,
            (p.z * 1e4).round() as i64,
        );
        at.entry(k).or_default().push(v as u32);
    }
    let mut out: Vec<Vec<u32>> = at.into_values().filter(|g| g.len() > 1).collect();
    out.sort_unstable();
    out
}

/// Gives the vertices of each seam group the same weights (their mean), so
/// a seam never opens.
fn join_twins(mesh: &mut SkinMesh, groups: &[Vec<u32>]) {
    for g in groups {
        let mut acc: HashMap<u16, f32> = HashMap::default();
        for &v in g {
            for c in 0..4 {
                let x = mesh.weights[v as usize][c];
                if x > 0.0 {
                    *acc.entry(mesh.joints[v as usize][c]).or_default() += x;
                }
            }
        }
        let mut best: Vec<(f32, u16)> = acc.into_iter().map(|(j, x)| (x, j)).collect();
        best.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        best.truncate(4);
        let sum: f32 = best.iter().map(|b| b.0).sum::<f32>().max(1e-6);
        let (mut j, mut w) = ([0u16; 4], [0.0f32; 4]);
        for (c, (x, jj)) in best.iter().enumerate() {
            j[c] = *jj;
            w[c] = x / sum;
        }
        for &v in g {
            mesh.joints[v as usize] = j;
            mesh.weights[v as usize] = w;
        }
    }
}

/// Each vertex's neighbours along the mesh's edges, across seams.
fn neighbours(mesh: &SkinMesh, groups: &[Vec<u32>]) -> Vec<Vec<u32>> {
    let nv = mesh.positions.len();
    let mut nbrs: Vec<Vec<u32>> = vec![vec![]; nv];
    for t in mesh.indices.chunks_exact(3) {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            nbrs[a as usize].push(b);
            nbrs[b as usize].push(a);
        }
    }
    for g in groups {
        let mut all: Vec<u32> = g.iter().flat_map(|&v| nbrs[v as usize].clone()).collect();
        all.extend(g.iter().copied());
        for &v in g {
            nbrs[v as usize].extend(all.iter().copied().filter(|&u| u != v));
        }
    }
    for l in &mut nbrs {
        l.sort_unstable();
        l.dedup();
    }
    nbrs
}

/// A garment with less than this share of its vertices off the skin is
/// fitted (hose, sleeves): it follows the skin and does not move as cloth.
pub const LOOSE_SHARE: f32 = 0.1;

/// How far (metres) beyond the limb's capsule loose cloth keeps, per unit
/// of its layer.
const GIVE_WAY_STEP: f32 = 0.003;

/// Target cap on auto-fitted tapered capsules per humanoid skeleton
/// (pelvis, chest, L/R thigh, L/R calf, optional upper arms/head).
const FIT_COLLIDER_CAP: usize = 10;

/// Eccentricity-safe radius for one end of a bone segment: circular limbs use
/// the 95th percentile directly, while elliptical torso sections are clamped
/// near the median so capsules never bulge in front of the chest or belly.
fn fit_end_radius(rs: &mut [f32]) -> f32 {
    rs.sort_by(f32::total_cmp);
    let r95 = rs[(rs.len() - 1) * 95 / 100];
    let r50 = rs[rs.len() / 2];
    r95.min(r50 * 1.15)
}

/// Tapered capsules round the body's limbs and torso, from the skeleton: each
/// bone from a joint to its furthest child (pelvis, chest, thigh to knee, knee
/// to ankle, shoulder to elbow) gets one smooth tapered capsule (`radius_a` at
/// its proximal end, `radius_b` at its distal end) instead of overlapping
/// uniform cylinder pairs, eliminating mid-bone seam pinching.
fn fit_colliders(body: &AnimatedModel, skin: &[usize]) -> Vec<Collider> {
    let sk = &body.skeleton;
    let n = sk.joint_names.len();
    let at: Vec<Vec3> = (0..n)
        .map(|j| sk.inverse_bind[j].inverse().w_axis.truncate())
        .collect();
    let mut children: Vec<Vec<usize>> = vec![vec![]; n];
    for (j, p) in sk.parents.iter().enumerate() {
        if let Some(p) = p {
            children[*p].push(j);
        }
    }
    // Each joint's bone: to the child furthest away.
    let main: Vec<Option<usize>> = (0..n)
        .map(|j| {
            children[j]
                .iter()
                .copied()
                .max_by(|a, b| at[j].distance(at[*a]).total_cmp(&at[j].distance(at[*b])))
        })
        .collect();
    // Which bone each joint's skin belongs to: its own, or for a leaf joint
    // beside a bone (a twist joint) its parent's.
    let owner: Vec<usize> = (0..n)
        .map(|j| match sk.parents[j] {
            Some(p) if children[j].is_empty() && main[p] != Some(j) => p,
            _ => j,
        })
        .collect();
    let mut by_bone: HashMap<usize, Vec<Vec3>> = HashMap::default();
    for &mi in skin {
        let m = &body.meshes[mi];
        let mut used = vec![false; m.positions.len()];
        for &i in &m.indices {
            used[i as usize] = true;
        }
        for (v, &u) in used.iter().enumerate() {
            if !u {
                continue;
            }
            let (j, w) = (m.joints[v], m.weights[v]);
            let sum: f32 = w.iter().sum();
            for c in 0..4 {
                if sum > 0.0 && w[c] / sum > 0.5 && (j[c] as usize) < n {
                    by_bone
                        .entry(owner[j[c] as usize])
                        .or_default()
                        .push(m.positions[v]);
                }
            }
        }
    }
    let mut out: Vec<(f32, Collider)> = vec![];
    let mut bones: Vec<usize> = by_bone.keys().copied().collect();
    bones.sort_unstable();
    for j in bones {
        let (start, end) = match (main[j], sk.parents[j]) {
            (Some(c), _) => (at[j], at[c]),
            // A last bone (no joint after it): on from its parent's bone as
            // far as its skin reaches.
            (None, Some(p)) if at[j].distance(at[p]) > 1e-4 => {
                let axis = (at[j] - at[p]).normalize();
                let mut along: Vec<f32> = by_bone[&j]
                    .iter()
                    .map(|q| (*q - at[j]).dot(axis))
                    .filter(|t| *t > 0.0)
                    .collect();
                if along.len() < 20 {
                    continue;
                }
                along.sort_by(f32::total_cmp);
                (at[j], at[j] + axis * along[(along.len() - 1) * 95 / 100])
            }
            _ => continue,
        };
        let length = start.distance(end);
        if length < 0.10 {
            continue;
        }
        let axis = (end - start) / length;
        let pts = &by_bone[&j];
        let half = length * 0.5;
        let mut r_prox: Vec<f32> = Vec::new();
        let mut r_dist: Vec<f32> = Vec::new();
        for &p in pts {
            let d = p - start;
            let s = d.dot(axis);
            if s < 0.0 || s > length {
                continue;
            }
            let rad = (d - axis * s).length();
            if s <= half {
                r_prox.push(rad);
            } else {
                r_dist.push(rad);
            }
        }
        if r_prox.len() + r_dist.len() < 20 {
            continue;
        }
        let (r_a, r_b) = match (r_prox.len() >= 5, r_dist.len() >= 5) {
            (true, true) => (fit_end_radius(&mut r_prox), fit_end_radius(&mut r_dist)),
            (true, false) => {
                let r = fit_end_radius(&mut r_prox);
                (r, r)
            }
            (false, true) => {
                let r = fit_end_radius(&mut r_dist);
                (r, r)
            }
            (false, false) => {
                r_prox.extend_from_slice(&r_dist);
                let r = fit_end_radius(&mut r_prox);
                (r, r)
            }
        };
        let max_r = r_a.max(r_b);
        if max_r < 0.015 || max_r > 1.2 * length {
            continue;
        }
        // Keep taper well-defined (neither end sphere completely engulfs the other).
        let (r_a, r_b) = if (r_a - r_b).abs() >= length * 0.9 {
            let mid = (r_a + r_b) * 0.5;
            (mid, mid)
        } else {
            (r_a, r_b)
        };
        let area_score = length * (r_a + r_b);
        out.push((
            area_score,
            Collider::tapered(j as u16, start, r_a, end, r_b),
        ));
    }
    out.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.joint.cmp(&y.1.joint)));
    out.truncate(FIT_COLLIDER_CAP.min(crate::anim::MAX_COLLIDERS));
    out.into_iter().map(|(_, c)| c).collect()
}

fn follow_skin(mesh: &mut SkinMesh, skin: &SkinField, style: &DressStyle) -> Result<(), String> {
    let nv = mesh.positions.len();
    if nv == 0 {
        return Ok(());
    }
    // 1. Each vertex: the nearest skin points that face its way.
    let mut near = Vec::new();
    let mut weights: Vec<HashMap<u16, f32>> = Vec::with_capacity(nv);
    let mut dist = Vec::with_capacity(nv);
    for v in 0..nv {
        let (p, n) = (mesh.positions[v], mesh.normals[v]);
        skin.nearest(p, 16, MAX_REACH, &mut near);
        dist.push(near.first().map_or(f32::INFINITY, |x| x.0));
        // Skin facing away (the other side of a thin part) only when nothing else is near.
        let mut scored: Vec<(f32, f32, u32)> = near
            .iter()
            .map(|&(d, i)| {
                let away = if skin.n[i as usize].dot(n) > 0.0 {
                    0.0
                } else {
                    1.0
                };
                (d + away, d, i)
            })
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut w: HashMap<u16, f32> = HashMap::default();
        let mut total = 0.0;
        for &(_, d, i) in scored.iter().take(4) {
            let k = 1.0 / d.max(1e-4).powi(2);
            for &(j, x) in &skin.w[i as usize] {
                if x > 0.0 {
                    *w.entry(j).or_default() += x * k;
                }
            }
            total += k;
        }
        if total > 0.0 {
            for x in w.values_mut() {
                *x /= total;
            }
        }
        weights.push(w);
    }
    if let Some(v) = dist.iter().position(|d| !d.is_finite()) {
        return Err(format!(
            "vertex {v} at {:?} has no skin within {MAX_REACH} m: is it this body's garment, and is the skin it covers still in the mesh?",
            mesh.positions[v]
        ));
    }
    // 2. Weld seams (same place, other uv) so the smoothing crosses them.
    let mut ids: HashMap<(i64, i64, i64), usize> = HashMap::default();
    let mut weld = Vec::with_capacity(nv);
    for p in &mesh.positions {
        let k = (
            (p.x * 1e4).round() as i64,
            (p.y * 1e4).round() as i64,
            (p.z * 1e4).round() as i64,
        );
        let next = ids.len();
        weld.push(*ids.entry(k).or_insert(next));
    }
    let nw = ids.len();
    // Columns: the joints this garment uses.
    let mut cols: Vec<u16> = weights.iter().flat_map(|w| w.keys().copied()).collect();
    cols.sort_unstable();
    cols.dedup();
    let col: HashMap<u16, usize> = cols.iter().enumerate().map(|(i, j)| (*j, i)).collect();
    let nc = cols.len();
    let mut x = vec![0.0f32; nw * nc];
    let mut count = vec![0u32; nw];
    let mut wd = vec![f32::INFINITY; nw];
    for v in 0..nv {
        let r = weld[v];
        count[r] += 1;
        wd[r] = wd[r].min(dist[v]);
        for (j, w) in &weights[v] {
            x[r * nc + col[j]] += w;
        }
    }
    for r in 0..nw {
        let c = count[r].max(1) as f32;
        for k in 0..nc {
            x[r * nc + k] /= c;
        }
    }
    let mut nbrs: Vec<Vec<usize>> = vec![vec![]; nw];
    for t in mesh.indices.chunks_exact(3) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (a, b) = (weld[a as usize], weld[b as usize]);
            if a != b {
                nbrs[a].push(b);
                nbrs[b].push(a);
            }
        }
    }
    for n in &mut nbrs {
        n.sort_unstable();
        n.dedup();
    }
    let fixed: Vec<bool> = wd.iter().map(|d| *d <= style.follow_within).collect();
    // A loose part with no vertex on the skin (a helmet's brim held off the
    // head, a ring of mail) keeps the garment's own weights: there is nothing
    // to blend between, and the nearest skin of each vertex on its own would
    // pull neighbours to different bones (a hip and a hand) and tear it.
    let mut grounded = vec![false; nw];
    let mut stack: Vec<usize> = (0..nw).filter(|r| fixed[*r]).collect();
    for r in &stack {
        grounded[*r] = true;
    }
    while let Some(r) = stack.pop() {
        for &b in &nbrs[r] {
            if !grounded[b] {
                grounded[b] = true;
                stack.push(b);
            }
        }
    }
    // 3. Loose parts: Gauss–Seidel steps toward the average of their neighbours.
    let free: Vec<usize> = (0..nw)
        .filter(|r| !fixed[*r] && grounded[*r] && !nbrs[*r].is_empty())
        .collect();
    let mut acc = vec![0.0f32; nc];
    for _ in 0..style.smoothing_steps {
        for &r in &free {
            acc.iter_mut().for_each(|a| *a = 0.0);
            for &b in &nbrs[r] {
                for k in 0..nc {
                    acc[k] += x[b * nc + k];
                }
            }
            let inv = 1.0 / nbrs[r].len() as f32;
            for k in 0..nc {
                x[r * nc + k] = acc[k] * inv;
            }
        }
    }
    // 4. The four strongest joints of each vertex.
    for v in 0..nv {
        if !grounded[weld[v]] {
            continue;
        }
        let row = &x[weld[v] * nc..weld[v] * nc + nc];
        let mut best: Vec<(f32, u16)> = row
            .iter()
            .enumerate()
            .filter(|(_, w)| **w > 0.0)
            .map(|(k, w)| (*w, cols[k]))
            .collect();
        best.sort_by(|a, b| b.0.total_cmp(&a.0));
        best.truncate(4);
        let sum: f32 = best.iter().map(|b| b.0).sum();
        if sum <= 0.0 {
            continue;
        }
        let mut j = [0u16; 4];
        let mut w = [0.0f32; 4];
        for (c, (bw, bj)) in best.iter().enumerate() {
            j[c] = *bj;
            w[c] = bw / sum;
        }
        mesh.joints[v] = j;
        mesh.weights[v] = w;
    }
    Ok(())
}

/// The one joint every vertex of `m` follows (a rigid piece), if there is.
fn rigid_joint(m: &SkinMesh) -> Option<u16> {
    let mut one = None;
    for (j, w) in m.joints.iter().zip(&m.weights) {
        let sum: f32 = w.iter().sum();
        let (k, top) = w
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(k, t)| (k, *t))?;
        if sum <= 0.0 || top / sum < 0.99 {
            return None;
        }
        match one {
            None => one = Some(j[k]),
            Some(o) if o != j[k] => return None,
            _ => {}
        }
    }
    one
}

/// Whether a face (its corners) is swinging cloth ([`SkinMesh::push`] above
/// [`HELD`] at every corner).
fn swinging(m: &SkinMesh, tri: &[u32]) -> bool {
    tri.iter()
        .all(|&v| m.push.get(v as usize).is_some_and(|p| p[0] > HELD))
}

/// Whether any corner of a face moves with the cloth at all.
fn moves(m: &SkinMesh, tri: &[u32]) -> bool {
    tri.iter()
        .any(|&v| m.push.get(v as usize).is_some_and(|p| p[0] > 0.1))
}

/// How far (metres) over a point cloth that moves may be and still hide it in
/// a pose (further off, it is seen from the side, under the cloth).
const SWING_COVER: f32 = 0.04;

/// How far (metres) from its openings swinging cloth covers what is under it
/// in every pose, so that it may be left out.
const UNDER_SWINGING: f32 = 0.3;

/// How loose ([`SkinMesh::push`]) cloth may be and still count as held: it
/// moves (nearly) as skinned, so what it covers may be left out.
const HELD: f32 = 0.5;

/// Whether a face of a garment has loose cloth ([`SkinMesh::push`] above
/// [`HELD`]): cloth the cloth simulation moves away from what it covers.
fn loose_face(m: &SkinMesh, posed: &Posed, f: usize) -> bool {
    posed.tris[f]
        .iter()
        .all(|&v| m.push.get(v as usize).is_some_and(|p| p[0] > HELD))
}

/// Whether face `f` of garment `outer`, `gap` over a point of garment
/// `inner`, swings off it as cloth: loose ([`loose_face`]), unless it lies on
/// loose cloth, which carries it along (see [`crate::cloth`]).
fn swings(
    meshes: &[SkinMesh],
    outer: usize,
    inner: usize,
    posed: &Posed,
    f: usize,
    gap: f32,
) -> bool {
    let carried =
        gap <= 2.0 * crate::cloth::ON_LAYER && meshes[inner].push.iter().any(|p| p[0] > 0.0);
    loose_face(&meshes[outer], posed, f) && !carried
}

/// How far (metres) a point of an inner layer may already stick out through
/// an outer one where it was made and still count as under it (a boot's shaft
/// made a little inside the hose at the ankle).
const POKE: f32 = 0.015;

/// The face of `outer` that the point `p` (normal `n`) sticks out through
/// where it was made, by at most [`POKE`]: as covered by it as the points
/// under it (gap 0).
fn poking(grid: &TriGrid, outer: &Posed, p: Vec3, n: Vec3) -> Option<(f32, usize)> {
    grid.hit_where(outer, p + n * 1e-4, -n, POKE, |f| {
        outer.face_normal(f).dot(n) > 0.0
    })
    .map(|(_, f)| (0.0, f))
}

/// A key for what of `inner` and `outer` is loose cloth, and how they lie and move.
fn push_key(model: &AnimatedModel, inner: &[usize], outer: &[usize]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for &i in inner.iter().chain(outer) {
        for p in &model.meshes[i].push {
            (p[0] > 0.0).hash(&mut h);
            p[0].to_bits().hash(&mut h);
        }
        // Wrapping places a garment by what is worn under it.
        for p in &model.meshes[i].positions {
            p.to_array().map(f32::to_bits).hash(&mut h);
        }
        // A strap ties the cloth under it to itself.
        for (j, w) in model.meshes[i].joints.iter().zip(&model.meshes[i].weights) {
            (j, w.map(f32::to_bits)).hash(&mut h);
        }
    }
    h.finish()
}

/// Cloth caught between two fitted layers at rest (a mail sleeve between a
/// gauntlet's cuff and a vambrace) moves with them: it is held, not loose.
fn hold_between(model: &mut AnimatedModel, layers: &[Layered]) {
    let reach = 2.0 * crate::cloth::ON_LAYER;
    let key = |p: Vec3| {
        (
            (p.x / reach).floor() as i32,
            (p.y / reach).floor() as i32,
            (p.z / reach).floor() as i32,
        )
    };
    // Every point of every layer: (layer, place, normal, fitted).
    let mut points: Vec<(f32, Vec3, Vec3, bool)> = vec![];
    let mut cells: HashMap<(i32, i32, i32), Vec<u32>> = HashMap::default();
    for l in layers {
        let m = &model.meshes[l.mesh];
        let fitted = m.push.iter().all(|p| p[0] <= 0.0);
        for (p, n) in m.positions.iter().zip(&m.normals) {
            cells.entry(key(*p)).or_default().push(points.len() as u32);
            points.push((l.layer, *p, *n, fitted));
        }
    }
    for l in layers {
        let m = &mut model.meshes[l.mesh];
        if m.push.iter().all(|p| p[0] <= 0.0) {
            continue;
        }
        for v in 0..m.positions.len() {
            if m.push[v][0] <= 0.0 {
                continue;
            }
            let p = m.positions[v];
            let (cx, cy, cz) = key(p);
            let (mut on, mut under) = (false, false);
            for x in cx - 1..=cx + 1 {
                for y in cy - 1..=cy + 1 {
                    for z in cz - 1..=cz + 1 {
                        for &k in cells.get(&(x, y, z)).map_or(&[][..], |c| c.as_slice()) {
                            let (layer, q, n, fitted) = points[k as usize];
                            if p.distance(q) >= reach {
                                continue;
                            }
                            let h = (p - q).dot(n);
                            if layer < l.layer && h > -0.002 {
                                on = true;
                            } else if layer > l.layer && fitted && h < 0.002 {
                                under = true;
                            }
                        }
                    }
                }
            }
            if on && under {
                m.push[v][0] = 0.0;
            }
        }
    }
}

/// Which vertices of each layer (skin, inner garments) an outer garment
/// covers in the rest pose, away from its openings. `sewn`: more pieces on
/// the outer garment's layer; where the two meet is no opening.
fn cover_sets(
    meshes: &[SkinMesh],
    layers: &[Layered],
    sewn: &[Posed],
    style: &DressStyle,
) -> Vec<Vec<bool>> {
    let rest: Vec<Posed> = layers
        .iter()
        .map(|l| Posed::rest(&meshes[l.mesh]))
        .collect();
    let mut hidden: Vec<Vec<bool>> = rest.iter().map(|r| vec![false; r.p.len()]).collect();
    for (o, outer) in layers.iter().enumerate() {
        if outer.layer <= 0.0 || rest[o].tris.is_empty() {
            continue;
        }
        let grid = TriGrid::new(&rest[o], style.cover_reach);
        let openings = Openings::new(&rest[o], sewn);
        for (i, inner) in layers.iter().enumerate() {
            if inner.layer >= outer.layer {
                continue;
            }
            for &v in &rest[i].drawn {
                let (p, n) = (rest[i].p[v as usize], rest[i].n[v as usize]);
                let ahead = grid.hit(&rest[o], p - n * 1e-4, n, style.cover_reach);
                // Made sticking out through it: shown wherever it is, so
                // left out also near the openings.
                let pokes = ahead.is_none();
                let Some((gap, face)) = ahead.or_else(|| poking(&grid, &rest[o], p, n)) else {
                    continue;
                };
                // Under it (its inside faces us) and away from where one sees
                // in. Never under cloth that swings off it: that rides up and
                // shows what is under it (the cloth keeps out of it, see
                // `cloth`).
                let under = rest[o].face_normal(face).dot(n) > 0.0;
                // Deep under swinging cloth (a robe's hips over hose) it
                // never rides up that far.
                let margin = if swings(meshes, outer.mesh, inner.mesh, &rest[o], face, gap) {
                    if pokes {
                        continue;
                    }
                    UNDER_SWINGING
                } else {
                    style.opening_margin
                };
                if under && (pokes || openings.further_than(p, margin)) {
                    hidden[i][v as usize] = true;
                }
            }
        }
    }
    hidden
}

/// How close (metres, at rest) the layer under a face left out where it
/// sometimes shows ([`Dresser::dress_garments`]) must be to back it.
const BACKING: f32 = 0.1;

/// How far (metres) to one side of a face left out the layer backing it
/// may lie.
const BACKING_SIDE: f32 = 0.03;

/// A flag per vertex (or face) of each mesh, by mesh index.
type FaceFlags = HashMap<usize, Vec<bool>>;

/// Per mesh, the vertices that back `conflicts` ((mesh, vertex, layer, rest
/// point) of faces left out where they sometimes show): those of the nearest
/// garment layer under each point, within [`BACKING`]; they stay drawn. And
/// which conflict points have such a layer (skin never backs: it is under
/// everything and comes through what it is left in under).
fn backing(
    model: &AnimatedModel,
    layers: &[Layered],
    conflicts: &[(usize, u32, f32, Vec3)],
) -> (FaceFlags, crate::fast_map::HashSet<(usize, u32)>) {
    let mut keep: HashMap<usize, Vec<bool>> = HashMap::default();
    let mut backed = crate::fast_map::HashSet::default();
    if conflicts.is_empty() {
        return (keep, backed);
    }
    // (mesh, layer, vertex) of the garment points in each grid cell.
    type Cell = Vec<(usize, f32, u32)>;
    let mut cells: HashMap<(i32, i32, i32), Cell> = HashMap::default();
    for l in layers.iter().filter(|l| l.layer > 0.0) {
        let m = &model.meshes[l.mesh];
        for (v, p) in m.positions.iter().enumerate() {
            cells
                .entry(key(*p, BACKING))
                .or_default()
                .push((l.mesh, l.layer, v as u32));
        }
    }
    for &(cm, cv, layer, p) in conflicts {
        let n = model.meshes[cm].normals[cv as usize].normalize_or_zero();
        // Beneath it: inward along its normal, not off to one side (briefs
        // a hand's width up the thigh do not back the hose there).
        let beneath = |q: Vec3| {
            let d = q - p;
            let depth = -d.dot(n);
            depth > -0.005 && (d + n * depth).length() <= BACKING_SIDE
        };
        let (cx, cy, cz) = key(p, BACKING);
        let mut near: Vec<(usize, f32, u32)> = vec![];
        for x in cx - 1..=cx + 1 {
            for y in cy - 1..=cy + 1 {
                for z in cz - 1..=cz + 1 {
                    for &(mi, l, v) in cells.get(&(x, y, z)).map_or(&[][..], |c| c.as_slice()) {
                        let q = model.meshes[mi].positions[v as usize];
                        if l < layer && q.distance(p) <= BACKING && beneath(q) {
                            near.push((mi, l, v));
                        }
                    }
                }
            }
        }
        let Some(top) = near.iter().map(|n| n.1).max_by(|a, b| a.total_cmp(b)) else {
            continue;
        };
        backed.insert((cm, cv));
        for (mi, l, v) in near {
            if l == top {
                keep.entry(mi)
                    .or_insert_with(|| vec![false; model.meshes[mi].positions.len()])
                    [v as usize] = true;
            }
        }
    }
    (keep, backed)
}

/// Leaves out the triangles all of whose vertices are `hidden` (per layer).
fn hide(meshes: &mut [SkinMesh], layers: &[Layered], hidden: &[Vec<bool>]) {
    for (l, hid) in layers.iter().zip(hidden) {
        if !hid.iter().any(|h| *h) {
            continue;
        }
        let m = &mut meshes[l.mesh];
        let kept: Vec<u32> = m
            .indices
            .chunks_exact(3)
            .filter(|t| !t.iter().all(|v| hid[*v as usize]))
            .flatten()
            .copied()
            .collect();
        m.indices = kept.into();
    }
}

/// The vertices to leave out around crossings, per mesh: each one that came
/// through (`spots`, (mesh, vertex) pairs) and its covered (`watched`)
/// neighbours; a crossing seen at one sampled time spreads a little before
/// and after it. A triangle with any of them goes, so what goes reaches at
/// most one triangle past what the outer layer covers.
fn spread(
    meshes: &[SkinMesh],
    spots: &[(usize, u32)],
    watched: &[(usize, u32)],
) -> HashMap<usize, crate::fast_map::HashSet<u32>> {
    let mut by_mesh: HashMap<usize, crate::fast_map::HashSet<u32>> = HashMap::default();
    for (m, v) in spots {
        by_mesh.entry(*m).or_default().insert(*v);
    }
    for (m, vs) in by_mesh.iter_mut() {
        let ring: Vec<u32> = meshes[*m]
            .indices
            .chunks_exact(3)
            .filter(|t| t.iter().any(|v| vs.contains(v)))
            .flatten()
            .copied()
            .filter(|v| watched.binary_search(&(*m, *v)).is_ok())
            .collect();
        vs.extend(ring);
    }
    by_mesh
}

/// How near (metres) two pieces of one garment run along each other where they
/// are sewn together (a coat's skirt under the edge of its top).
const SEAM: f32 = 0.03;

/// Points along a mesh's rims (edges with one face), at most 1 cm apart, each
/// with the way out over the rim, away from the cloth.
fn rim_points(mesh: &Posed) -> Vec<(Vec3, Vec3)> {
    let mut ids: HashMap<(i64, i64, i64), u32> = HashMap::default();
    let mut weld = Vec::with_capacity(mesh.p.len());
    let mut at = vec![];
    for p in &mesh.p {
        let k = (
            (p.x * 1e4).round() as i64,
            (p.y * 1e4).round() as i64,
            (p.z * 1e4).round() as i64,
        );
        let next = ids.len() as u32;
        let id = *ids.entry(k).or_insert_with(|| {
            at.push(*p);
            next
        });
        weld.push(id);
    }
    // How many faces meet at each edge, and the corner across from it.
    let mut edges: HashMap<(u32, u32), (u32, u32)> = HashMap::default();
    for t in &mesh.tris {
        for (a, b, c) in [(t[0], t[1], t[2]), (t[1], t[2], t[0]), (t[2], t[0], t[1])] {
            let (a, b) = (weld[a as usize], weld[b as usize]);
            if a != b {
                let e = edges.entry((a.min(b), a.max(b))).or_default();
                *e = (e.0 + 1, c);
            }
        }
    }
    let mut points = vec![];
    for ((a, b), (n, c)) in edges {
        if n == 1 {
            let (pa, pb) = (at[a as usize], at[b as usize]);
            let away = pa - mesh.p[c as usize];
            let out = away
                .reject_from_normalized((pb - pa).normalize())
                .normalize_or_zero();
            // Points along the edge, at most 1 cm apart.
            let steps = ((pa - pb).length() / 0.01).ceil().max(1.0) as usize;
            for s in 0..=steps {
                points.push((pa.lerp(pb, s as f32 / steps as f32), out));
            }
        }
    }
    points
}

/// A point of a rim, and the way out of the cloth there.
type RimPoint = (Vec3, Vec3);

fn grid_of(rim: &[RimPoint]) -> CubeGrid {
    CubeGrid::of_points(SEAM, &rim.iter().map(|r| r.0).collect::<Vec<_>>())
}

/// The points of `rim` in the cubes round `p`: all within [`SEAM`], and more.
fn around<'a>(
    grid: &'a CubeGrid,
    rim: &'a [RimPoint],
    p: Vec3,
) -> impl Iterator<Item = &'a RimPoint> {
    let c = grid.cube(p);
    (0..2).flat_map(shell).flat_map(move |(x, y, z)| {
        let list = grid.items((c.0 + x, c.1 + y, c.2 + z));
        list.iter().map(|&i| &rim[i as usize])
    })
}

/// `rim` with the way it faces as a whole at each point, over [`SEAM`] round
/// it: the edge of a mesh cut from a model runs in a zigzag, and its single
/// edges face every way.
fn facing_together(rim: Vec<RimPoint>) -> Vec<RimPoint> {
    let grid = grid_of(&rim);
    rim.iter()
        .map(|&(p, _)| {
            let near = around(&grid, &rim, p).filter(|(q, _)| q.distance(p) <= SEAM);
            (p, near.map(|r| r.1).sum::<Vec3>().normalize_or_zero())
        })
        .collect()
}

/// The open edges of a garment (hem, cuffs, collar, slits): edges of one
/// triangle once seams are welded.
struct Openings {
    cell: f32,
    cells: HashMap<(i32, i32, i32), Vec<Vec3>>,
}

impl Openings {
    /// The openings of `mesh`: its rims, but for where a rim of another piece
    /// of the garment (`sewn`) runs along them, facing the other way.
    fn new(mesh: &Posed, sewn: &[Posed]) -> Self {
        let mut points = facing_together(rim_points(mesh));
        let other = facing_together(sewn.iter().flat_map(rim_points).collect());
        let grid = grid_of(&other);
        points.retain(|(p, out)| {
            let sewn =
                |&(q, facing): &(Vec3, Vec3)| q.distance(*p) <= SEAM && facing.dot(*out) < 0.0;
            !around(&grid, &other, *p).any(sewn)
        });
        let cell = 0.04;
        let mut cells: HashMap<(i32, i32, i32), Vec<Vec3>> = HashMap::default();
        for (q, _) in points {
            cells.entry(key(q, cell)).or_default().push(q);
        }
        Openings { cell, cells }
    }

    fn further_than(&self, p: Vec3, margin: f32) -> bool {
        let m2 = margin * margin;
        let r = (margin / self.cell).ceil() as i32;
        let c = key(p, self.cell);
        for x in -r..=r {
            for y in -r..=r {
                for z in -r..=r {
                    if let Some(list) = self.cells.get(&(c.0 + x, c.1 + y, c.2 + z)) {
                        if list.iter().any(|q| (*q - p).length_squared() <= m2) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anim::{AnimationClip, JointChannels, QuatTrack, Skeleton};
    use crate::mesh::MaterialMaps;
    use glam::{Quat, Vec4};

    #[test]
    fn a_ray_finds_the_nearest_face_and_whether_there_is_any() {
        let mut rng = crate::rng::SplitMix64::new(3);
        let mut place = |around: Vec3, r: f32| {
            around + Vec3::new(rng.range(-r, r), rng.range(-r, r), rng.range(-r, r))
        };
        let p: Vec<Vec3> = (0..80)
            .flat_map(|_| {
                let middle = place(Vec3::ZERO, 0.1);
                [(); 3].map(|()| place(middle, 0.04))
            })
            .collect();
        let tris: Vec<[u32; 3]> = (0..80).map(|t| [t * 3, t * 3 + 1, t * 3 + 2]).collect();
        let mesh = Posed {
            n: p.clone(),
            drawn: vec![],
            p,
            tris,
        };
        let grid = TriGrid::new(&mesh, 0.03);
        let mut hits = 0;
        for _ in 0..200 {
            let (o, to) = (place(Vec3::ZERO, 0.12), place(Vec3::ZERO, 0.12));
            let (d, max) = ((to - o).normalize(), 0.15);
            let odd = |f: usize| f % 2 == 1;
            let far = |f: usize| {
                let [a, b, c] = mesh.tris[f].map(|v| mesh.p[v as usize]);
                ray_triangle(o, d, a, b, c).filter(|t| *t <= max)
            };
            let want = (0..80)
                .filter(|f| odd(*f))
                .filter_map(far)
                .min_by(f32::total_cmp);
            let found = grid.hit_where(&mesh, o, d, max, odd).map(|h| h.0);
            assert_eq!(found, want);
            assert_eq!(grid.hits_any(&mesh, o, d, max, odd), want.is_some());
            hits += usize::from(want.is_some());
        }
        assert!((20..180).contains(&hits), "{hits}");
    }

    #[test]
    fn the_nearest_are_kept_as_a_stable_sort_would() {
        let mut rng = crate::rng::SplitMix64::new(7);
        for n in [0usize, 1, 5, 16, 17, 300] {
            // (Few different distances, so many are equal.)
            let all: Vec<(f32, u32)> = (0..n as u32)
                .map(|i| ((rng.next_u64() % 40) as f32 * 0.01, i))
                .collect();
            for k in [0, 1, 16] {
                let mut sorted = all.clone();
                sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
                sorted.truncate(k);
                let mut kept = all.clone();
                keep_nearest(&mut kept, k);
                assert_eq!(kept, sorted, "{k} of {n}");
            }
        }
    }

    #[test]
    fn crossing_at_a_cuff_does_not_spread_beyond_the_cover() {
        let indices = [0, 1, 2, 1, 2, 3];
        let inside = [false; 4];
        let crossing = [true, false, false, false];
        assert_eq!(
            covered_triangles(&indices, &inside, &[true, true, true, false], &crossing),
            [(0, false)]
        );
        assert_eq!(
            covered_triangles(&indices, &inside, &[true; 4], &crossing),
            [(0, false), (1, false)]
        );
        // A second piece covering the last corner cannot bridge a gap.
        assert!(
            covered_triangles(&indices, &[false, false, false, true], &inside, &inside).is_empty()
        );
    }

    #[test]
    #[ignore = "full"]
    fn missing_skin_is_reported_only_where_the_cover_ends() {
        let mut skin = tube(0.10, 0.0, 0.8, |_| [1., 0.], "skin");
        let original = skin.indices.clone();
        skin.indices.drain(..12 * 6 * 10);
        let sleeve = tube(0.11, 0.0, 0.48, |_| [1., 0.], "sleeve");
        let mut model = arm(vec![skin, sleeve]);
        let layers = [
            Layered {
                mesh: 0,
                layer: 0.,
                garment: None,
            },
            Layered {
                mesh: 1,
                layer: 1.,
                garment: Some(0),
            },
        ];
        let check = |m: &AnimatedModel| {
            exposed_skin(m, &layers, 0, &original, &[("bend", &[0.0])]).unwrap()
        };
        assert_eq!(check(&model).area, 0.0);
        model.meshes[1].indices.clear();
        assert!(check(&model).area > 0.06);
    }

    /// A tube of `rings` x `sides` around the Y axis from y0 to y1.
    pub(super) fn tube(
        radius: f32,
        y0: f32,
        y1: f32,
        joint_of: impl Fn(f32) -> [f32; 2],
        material: &str,
    ) -> SkinMesh {
        // Rings about as close as a real mesh's (dressing reads the skin by
        // its points).
        let rings = (((y1 - y0) / 0.04).ceil() as usize).max(8);
        tube_of(rings, 12, radius, [y0, y1], joint_of, material)
    }

    pub(super) fn tube_of(
        rings: usize,
        sides: usize,
        radius: f32,
        [y0, y1]: [f32; 2],
        joint_of: impl Fn(f32) -> [f32; 2],
        material: &str,
    ) -> SkinMesh {
        let mut m = SkinMesh {
            positions: vec![].into(),
            normals: vec![].into(),
            colors: vec![].into(),
            uvs: vec![].into(),
            joints: vec![].into(),
            weights: vec![].into(),
            indices: vec![].into(),
            double_sided: true,
            albedo: None,
            maps: MaterialMaps::default(),
            morphs: vec![],
            material: material.into(),
            push: Default::default(),
        };
        for r in 0..=rings {
            let y = y0 + (y1 - y0) * r as f32 / rings as f32;
            for s in 0..sides {
                let a = s as f32 / sides as f32 * std::f32::consts::TAU;
                let n = Vec3::new(a.cos(), 0.0, a.sin());
                m.positions.push(n * radius + Vec3::Y * y);
                m.normals.push(n);
                m.colors.push(Vec4::ONE);
                m.uvs.push([0.0, 0.0]);
                let w = joint_of(y);
                m.joints.push([0, 1, 0, 0]);
                m.weights.push([w[0], w[1], 0.0, 0.0]);
            }
        }
        for r in 0..rings {
            for s in 0..sides {
                let a = (r * sides + s) as u32;
                let b = (r * sides + (s + 1) % sides) as u32;
                let (c, d) = (a + sides as u32, b + sides as u32);
                m.indices.extend([a, c, b, b, c, d]);
            }
        }
        m
    }

    /// Two joints: a root and a "knee" at y = 1 that bends 60° in the clip.
    pub(super) fn arm(meshes: Vec<SkinMesh>) -> AnimatedModel {
        let bend = Quat::from_rotation_z(60f32.to_radians());
        let mut channels = vec![JointChannels::default(), JointChannels::default()];
        channels[1].rotation = Some(QuatTrack {
            times: vec![0.0, 1.0].into(),
            values: vec![Quat::IDENTITY, bend].into(),
        });
        AnimatedModel {
            skeleton: Skeleton {
                joint_names: vec!["root".into(), "knee".into()],
                parents: vec![None, Some(0)],
                inverse_bind: vec![Mat4::IDENTITY, Mat4::from_translation(-Vec3::Y)],
                joint_node_indices: vec![0, 1],
                root_transforms: vec![Mat4::IDENTITY, Mat4::IDENTITY],
            },
            meshes,
            clips: vec![AnimationClip {
                name: "bend".into(),
                duration: 1.0,
                channels: channels.into(),
            }],
            bind_local: vec![
                (Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
                (Vec3::Y, Quat::IDENTITY, Vec3::ONE),
            ],
            morph_targets: vec![],
            colliders: vec![],
            cloth: None,
        }
    }

    // The skin blends over the knee from 0.8 to 1.2; the sleeve's own weights
    // switch sharply at 1.0: bent, the skin comes through on the inside.
    pub(super) fn skin_w(y: f32) -> [f32; 2] {
        let t = ((y - 0.8) / 0.4).clamp(0.0, 1.0);
        [1.0 - t, t]
    }
    fn sleeve_w(y: f32) -> [f32; 2] {
        if y < 1.0 {
            [1.0, 0.0]
        } else {
            [0.0, 1.0]
        }
    }

    // Over budget: skinning a sleeve over several poses and casting rays is the smallest proof that dressed garments never let the skin through.
    #[test]
    fn a_sleeve_with_other_weights_lets_the_skin_through_until_dressed() {
        let body = || arm(vec![tube(0.05, 0.0, 2.0, skin_w, "skin")]);
        let sleeve = arm(vec![tube(0.058, 0.3, 1.7, sleeve_w, "sleeve")]);
        let style = DressStyle::skin(&["skin"]);

        // Attached as it is: the clipping meter sees skin come through.
        let mut plain = body();
        plain.attach_meshes(&sleeve).unwrap();
        let layers = [
            Layered {
                mesh: 0,
                layer: 0.0,
                garment: None,
            },
            Layered {
                mesh: 1,
                layer: 1.0,
                garment: Some(0),
            },
        ];
        let before = clipping(&plain, &layers, "bend", &[1.0]).unwrap();
        assert!(before.total() > 0, "the plain sleeve should clip: {before}");

        // Dressed: it follows the skin, and nothing comes through.
        let mut dressed = body();
        let layers = dressed.dress(&[(&sleeve, 1.0)], &style).unwrap();
        let after = clipping(&dressed, &layers, "bend", &[0.0, 0.5, 1.0]).unwrap();
        assert_eq!(after.total(), 0, "{after}");
        // And the skin deep under the sleeve is left out; near its cuffs it stays.
        let skin_tris = dressed.meshes[0].indices.len() / 3;
        let whole = body().meshes[0].indices.len() / 3;
        assert!(
            skin_tris < whole,
            "covered skin is cut: {skin_tris} of {whole}"
        );
        assert!(skin_tris > 0);
    }

    // Over budget: dressing two layers and posing them over a bend is the smallest proof that layers keep their order in motion.
    #[test]
    fn two_sleeves_keep_their_order_when_the_limb_bends() {
        // Two thin sleeves 3 mm apart, each weighted its own way: posed, the
        // inner one comes through the outer one at the bend.
        let inner_w = |y: f32| {
            let t = ((y - 0.9) / 0.1).clamp(0.0, 1.0);
            [1.0 - t, t]
        };
        let outer_w = |y: f32| {
            let t = ((y - 1.0) / 0.3).clamp(0.0, 1.0);
            [1.0 - t, t]
        };
        let inner = arm(vec![tube(0.053, 0.3, 1.7, inner_w, "shirt")]);
        let outer = arm(vec![tube(0.056, 0.4, 1.6, outer_w, "coat")]);
        let mut body = arm(vec![tube(0.05, 0.0, 2.0, skin_w, "skin")]);
        let layers = body
            .dress(
                &[(&inner, 1.0), (&outer, 2.0)],
                &DressStyle::skin(&["skin"]),
            )
            .unwrap();
        // Draw every layer whole (dressing leaves out what is covered) and
        // measure: nothing comes through anything in the bend.
        body.meshes[1].indices = inner.meshes[0].indices.clone();
        body.meshes[2].indices = outer.meshes[0].indices.clone();
        let through = clipping(&body, &layers, "bend", &[0.0, 0.5, 1.0]).unwrap();
        assert_eq!(through.total(), 0, "{through}");
    }

    #[test]
    #[ignore = "full"]
    fn a_gown_may_hang_far_from_the_legs() {
        let body = || arm(vec![tube(0.05, 0.0, 2.0, skin_w, "skin")]);
        let gown = |hem: f32| {
            let mut gown = tube(1.0, 0.9, 1.9, sleeve_w, "gown");
            for p in &mut gown.positions {
                let r = 0.056 + (1.9 - p.y) * (hem - 0.056);
                *p = Vec3::new(p.x * r, p.y, p.z * r);
            }
            arm(vec![gown])
        };
        let style = DressStyle::skin(&["skin"]);
        let mut dressed = body();
        dressed.dress(&[(&gown(0.45), 1.0)], &style).unwrap();
        assert!(dressed.cloth.is_some(), "a gown swings");
        // Farther off, it is not this body's garment.
        assert!(body().dress(&[(&gown(0.8), 1.0)], &style).is_err());
    }

    #[test]
    #[ignore = "full"]
    fn a_loose_skirt_is_cloth_that_stays_outside_a_bending_limb() {
        // Few points move one by one, many on a coarser net.
        swinging_skirt(tube(0.09, 0.9, 1.9, sleeve_w, "skirt"));
        swinging_skirt(tube_of(50, 24, 0.09, [0.9, 1.9], skin_w, "skirt"));
    }

    /// A limb in a wide, loose skirt that does not follow its bend.
    pub(super) fn limb_in_a_skirt() -> (AnimatedModel, [Layered; 2]) {
        let limb = tube(0.05, 0.6, 1.8, skin_w, "skin");
        let mut skirt = tube(0.09, 0.6, 1.8, |_| [1.0, 0.0], "skirt");
        skirt.push = vec![[1.0, 0.003]; skirt.positions.len()].into();
        let layer = |mesh, layer, garment| Layered {
            mesh,
            layer,
            garment,
        };
        let layers = [layer(0, 0.0, None), layer(1, 1.0, Some(0))];
        (arm(vec![limb, skirt]), layers)
    }

    #[test]
    fn a_limb_far_out_of_a_loose_skirt_is_counted() {
        let (model, layers) = limb_in_a_skirt();
        let bent = clipping(&model, &layers, "bend", &[0.4]).unwrap();
        assert!(bent.deepest > THROUGH_REACH * 1.5, "{bent}");
        // What the cloth still covers is not through, whatever lies behind it.
        let straight = clipping(&model, &layers, "bend", &[0.0]).unwrap();
        assert_eq!(straight.total(), 0, "{straight}");
    }

    /// A wide tube hanging round the limb, held only at its top.
    fn swinging_skirt(mut skirt: SkinMesh) {
        for (p, n) in skirt.positions.iter_mut().zip(&mut skirt.normals) {
            if p.y > 1.8 {
                // The waistband lies on the skin.
                let r = Vec3::new(p.x, 0.0, p.z).normalize() * 0.056;
                *p = Vec3::new(r.x, p.y, r.z);
                *n = r.normalize();
            }
        }
        let skirt = arm(vec![skirt]);
        let mut dressed = arm(vec![tube(0.05, 0.0, 2.0, skin_w, "skin")]);
        // The limb bends and swings back: a snap would leap through the cloth.
        let clip = &mut dressed.clips[0];
        clip.duration = 2.0;
        let mut both = clip.channels.to_vec();
        if let Some(turn) = &mut both[1].rotation {
            let bent = turn.values[1];
            turn.times = vec![0.0, 1.0, 2.0].into();
            turn.values = vec![Quat::IDENTITY, bent, Quat::IDENTITY].into();
        }
        clip.channels = both.into();
        let layers = dressed
            .dress(&[(&skirt, 1.0)], &DressStyle::skin(&["skin"]))
            .unwrap();
        let rig = dressed.cloth.clone().expect("the skirt is loose cloth");
        assert!(rig.particles() > 0);
        // Simulated through the bend, nothing of the limb comes through.
        let after = clipping(&dressed, &layers, "bend", &[0.0, 0.5, 1.0, 1.5]).unwrap();
        assert_eq!(after.total(), 0, "{after}");
        // Far away it only rides on the skin, and swings on from there.
        let bent = sample_joint_matrices(&dressed, 0, 1.0);
        let mut cloth = crate::cloth::Cloth::new(rig, crate::cloth::ClothStyle::default());
        cloth.follow(&dressed, &bent);
        for (_, list) in cloth.offsets(&dressed, &bent) {
            // On a net the points wrap onto its skinned faces, within a few
            // millimetres in a bent pose.
            let max_d = list.iter().map(|(_, d)| d.length()).fold(0.0f32, f32::max);
            assert!(max_d < 5e-3, "follow() offset too large: {max_d:.5} m");
        }
        cloth.step(&dressed, &bent, 1.0 / 60.0);
        let mut places = vec![];
        cloth.write_positions(&mut places);
        assert!(places.iter().flatten().all(|x| x.is_finite()));
    }

    #[test]
    #[ignore = "full"]
    fn cloth_lying_on_a_swinging_skirt_swings_with_it() {
        // Two skirts, one on the other, held at the waist. The outer one lies
        // on the inner one (no room of its own): marked cloth, it swings
        // where the skirt under it swings, rather than standing stiff on the limb.
        let body = Arc::new(arm(vec![tube(0.05, 0.0, 2.0, skin_w, "skin")]));
        let skirt = |r: f32, name: &str| {
            let mut m = tube(r, 0.9, 1.9, sleeve_w, name);
            for (p, n) in m.positions.iter_mut().zip(&mut m.normals) {
                if p.y > 1.8 {
                    let w = Vec3::new(p.x, 0.0, p.z).normalize() * (r - 0.034);
                    *p = Vec3::new(w.x, p.y, w.z);
                    *n = w.normalize();
                }
            }
            arm(vec![m])
        };
        let (inner, outer) = (skirt(0.09, "tunic"), skirt(0.096, "jerkin"));
        let mut dresser = Dresser::new(body, DressStyle::skin(&["skin"])).unwrap();
        let free = |m: &SkinMesh| m.push.iter().filter(|p| p[0] > HELD).count();
        let (dressed, _) = dresser
            .dress_garments(&[
                Garment::new("tunic", &inner, 1.0).cloth(true),
                Garment::new("jerkin", &outer, 2.0).cloth(true),
            ])
            .unwrap();
        let (under, over) = (free(&dressed.meshes[1]), free(&dressed.meshes[2]));
        assert!(under > 0, "the inner skirt swings");
        assert!(
            over * 2 >= under,
            "the outer skirt swings with it: {over} free points over {under}"
        );
    }

    #[test]
    #[ignore = "full"]
    fn hose_beside_a_greave_stays_where_the_leg_bends_out_of_it() {
        // Hose over the whole limb, a stiff greave from just below the bend up.
        // Bent, the hose comes through the greave at its rim; it may be left
        // out under the greave, never past its rim, where nothing covers it.
        let body = Arc::new(arm(vec![tube(0.05, 0.0, 2.0, skin_w, "skin")]));
        let hose = arm(vec![tube(0.056, 0.2, 1.8, sleeve_w, "hose")]);
        let greave = arm(vec![tube(0.060, 0.95, 1.6, |_| [0.0, 1.0], "greave")]);
        let style = DressStyle::skin(&["skin"]).checked_in(&["bend"], 12);
        let mut dresser = Dresser::new(body, style).unwrap();
        let (dressed, _) = dresser
            .dress_garments(&[
                Garment::new("hose", &hose, 1.0),
                Garment::new("greave", &greave, 2.0).rigid(),
            ])
            .unwrap();
        let m = &dressed.meshes[1];
        let whole = &hose.meshes[0];
        let below = |tri: &[u32]| tri.iter().any(|&v| whole.positions[v as usize].y < 0.94);
        let want = whole.indices.chunks_exact(3).filter(|t| below(t)).count();
        let kept = m.indices.chunks_exact(3).filter(|t| below(t)).count();
        assert_eq!(kept, want, "hose left out past the greave's rim");
    }

    #[test]
    #[ignore = "full"]
    fn hose_that_fills_a_gap_between_two_plates_stays_there() {
        // Two plates a little inside the hose where they were made, so all of
        // it goes that they cover. Between them are 3 cm, less than the hose's
        // faces are long: every corner lies under a plate, the middle does not.
        let body = Arc::new(arm(vec![tube(0.05, 0.0, 2.0, skin_w, "skin")]));
        let hose = arm(vec![tube(0.062, 0.2, 1.8, sleeve_w, "hose")]);
        let lower = arm(vec![tube(0.057, 1.1, 1.365, skin_w, "lower")]);
        let upper = arm(vec![tube(0.057, 1.395, 1.7, skin_w, "upper")]);
        let style = DressStyle::skin(&["skin"]).checked_in(&["bend"], 12);
        let (dressed, _) = Dresser::new(body, style)
            .unwrap()
            .dress_garments(&[
                Garment::new("hose", &hose, 1.0),
                Garment::new("lower", &lower, 2.0).rigid(),
                Garment::new("upper", &upper, 2.1).rigid(),
            ])
            .unwrap();
        let whole = &hose.meshes[0];
        let across = |tri: &&[u32]| {
            let y = |v: u32| whole.positions[v as usize].y;
            tri.iter().any(|&v| y(v) < 1.365) && tri.iter().any(|&v| y(v) > 1.395)
        };
        let count = |list: &[u32]| list.chunks_exact(3).filter(across).count();
        assert_eq!(count(&dressed.meshes[1].indices), count(&whole.indices));
    }

    #[test]
    fn a_row_of_single_faces_is_no_filling() {
        // Four faces round a point, and a row of three hanging on to them.
        let points = [
            (0.0, 0.0),
            (1.0, 0.0),
            (0.0, 1.0),
            (-1.0, 0.0),
            (0.0, -1.0),
            (1.0, 1.0),
            (1.0, 2.0),
            (2.0, 2.0),
        ]
        .map(|(x, y)| Vec3::new(x, y, 0.0));
        let faces = [
            0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1, 1, 5, 2, 2, 5, 6, 6, 5, 7,
        ];
        let left = |filler: [bool; 7]| {
            let kept = without_shreds(&points, &faces, vec![true; 7], &filler);
            kept.iter().filter(|k| **k).count()
        };
        assert_eq!(left([true; 7]), 4, "the round piece alone");
        assert_eq!(left([false; 7]), 7, "what never comes through stays");
    }

    #[test]
    fn a_ragged_edge_is_sewn_on_too() {
        // Two strips, one over the other. The upper one's edge runs in teeth
        // that lean over, so its single edges face every way.
        let strip = |low: &dyn Fn(usize) -> Vec3, high: &dyn Fn(usize) -> Vec3| Posed {
            p: (0..=50).flat_map(|i| [low(i), high(i)]).collect(),
            n: vec![Vec3::Z; 102],
            drawn: vec![],
            tris: (0..50)
                .flat_map(|i| {
                    [
                        [2 * i, 2 * i + 2, 2 * i + 1],
                        [2 * i + 1, 2 * i + 2, 2 * i + 3],
                    ]
                })
                .collect(),
        };
        let at = |i: usize, y: f32| Vec3::new(i as f32 * 0.01, y, 0.0);
        let tooth = |i: usize| match i % 2 {
            0 => at(i, 0.0) + Vec3::X * 0.008,
            _ => at(i, 0.012),
        };
        let upper = strip(&tooth, &|i| at(i, 0.2));
        let lower = strip(&|i| at(i, -0.2), &|i| at(i, 0.005));
        let middle = Vec3::new(0.25, 0.0, 0.0);
        assert!(!Openings::new(&upper, &[]).further_than(middle, 0.05));
        let sewn = Openings::new(&upper, &[lower]);
        assert!(sewn.further_than(middle, 0.05), "the seam is an opening");
        assert!(!sewn.further_than(Vec3::new(0.25, 0.2, 0.0), 0.05));
    }

    #[test]
    #[ignore = "full"]
    fn the_seam_of_a_coat_and_its_skirt_is_no_opening() {
        // A shirt under a coat whose skirt is a piece of its own, sewn on
        // under the top's edge: nobody sees in there. A hand's width apart,
        // the two leave a gap that shows the shirt.
        let body = Arc::new(arm(vec![tube(0.05, 0.0, 2.0, skin_w, "skin")]));
        let shirt = arm(vec![tube(0.056, 0.4, 1.8, sleeve_w, "shirt")]);
        let top = arm(vec![tube(0.064, 1.0, 1.7, sleeve_w, "top")]);
        let left_beside = |hem: f32| {
            let skirt = arm(vec![tube(0.062, 0.5, hem, sleeve_w, "skirt")]);
            let (dressed, _) = Dresser::new(body.clone(), DressStyle::skin(&["skin"]))
                .unwrap()
                .dress_garments(&[
                    Garment::new("shirt", &shirt, 1.0),
                    Garment::new("top", &top, 2.0),
                    Garment::new("skirt", &skirt, 2.0),
                ])
                .unwrap();
            let m = &dressed.meshes[1];
            let near = |t: &&[u32]| {
                t.iter()
                    .all(|&v| (0.85..1.15).contains(&m.positions[v as usize].y))
            };
            m.indices.chunks_exact(3).filter(near).count()
        };
        assert_eq!(left_beside(1.01), 0, "the shirt is drawn at the seam");
        assert!(left_beside(0.9) > 0, "the shirt is gone from the gap");
    }

    #[test]
    #[ignore = "full"]
    fn cloth_drawn_in_stays_over_the_skin() {
        // Hose that comes through a stiff greave where the limb bends lies
        // closer to the limb afterwards, but never in it.
        let body = Arc::new(arm(vec![tube(0.05, 0.0, 2.0, skin_w, "skin")]));
        let hose = arm(vec![tube(0.058, 0.2, 1.8, sleeve_w, "hose")]);
        let greave = arm(vec![tube(0.060, 0.95, 1.6, |_| [0.0, 1.0], "greave")]);
        let nearest = |style: DressStyle| {
            let (dressed, _) = Dresser::new(body.clone(), style.checked_in(&["bend"], 12))
                .unwrap()
                .dress_garments(&[
                    Garment::new("hose", &hose, 1.0),
                    Garment::new("greave", &greave, 2.0).rigid(),
                ])
                .unwrap();
            let points = dressed.meshes[1].positions.iter();
            points.map(|p| p.x.hypot(p.z)).fold(f32::MAX, f32::min)
        };
        let style = || DressStyle::skin(&["skin"]);
        let (plain, drawn, tucked) = (
            nearest(style()),
            nearest(style().drawn_in()),
            nearest(style().tucked()),
        );
        assert!(
            drawn < plain - 2e-3,
            "{drawn} over {plain}: it was not drawn in"
        );
        assert!(drawn > 0.0505, "{drawn}: it lies in the skin");
        assert!(
            tucked < drawn,
            "a crowd's goes in as far as it came through: {tucked}"
        );
    }

    #[test]
    #[ignore = "full"]
    fn nothing_is_left_out_under_a_strap() {
        let body = Arc::new(arm(vec![tube(0.05, 0.0, 2.0, skin_w, "skin")]));
        let coat = arm(vec![tube(0.056, 0.4, 1.6, sleeve_w, "coat")]);
        let belt = arm(vec![tube(0.062, 1.1, 1.5, sleeve_w, "belt")]);
        let style = DressStyle::skin(&["skin"]).checked_in(&["bend"], 12);
        let mut dresser = Dresser::new(body, style).unwrap();
        let mut coat_with = |belt: Garment<'_>| {
            let coat = Garment::new("coat", &coat, 1.0);
            let (dressed, _) = dresser.dress_garments(&[coat, belt]).unwrap();
            dressed.meshes[1].indices.len()
        };
        let whole = coat.meshes[0].indices.len();
        assert!(coat_with(Garment::new("belt", &belt, 2.0)) < whole);
        assert_eq!(coat_with(Garment::new("belt", &belt, 2.0).strap()), whole);
    }

    #[test]
    #[ignore = "full"]
    fn a_belt_holds_the_cloth_under_it() {
        let body = Arc::new(arm(vec![tube(0.05, 0.0, 2.0, skin_w, "skin")]));
        let coat = arm(vec![tube(0.056, 0.4, 1.6, sleeve_w, "coat")]);
        let belt = arm(vec![tube(0.062, 1.0, 1.1, |_| [1.0, 0.0], "belt")]);
        let mut dresser = Dresser::new(body, DressStyle::skin(&["skin"]).tucked()).unwrap();
        let mut held = |belt: Garment<'_>| {
            let coat = Garment::new("coat", &coat, 1.0);
            let (dressed, _) = dresser.dress_garments(&[coat, belt]).unwrap();
            let m = &dressed.meshes[1];
            let on_joint = |v: usize| -> f32 {
                (0..4)
                    .filter(|&k| m.joints[v][k] == 0)
                    .map(|k| m.weights[v][k])
                    .sum()
            };
            let least = |lo: f32, hi: f32| {
                (0..m.positions.len())
                    .filter(|&v| (lo..=hi).contains(&m.positions[v].y))
                    .map(on_joint)
                    .fold(1.0, f32::min)
            };
            (least(1.0, 1.1), least(1.3, 1.6))
        };
        let (loose, away) = held(Garment::new("belt", &belt, 2.0));
        let (tied, still) = held(Garment::new("belt", &belt, 2.0).strap());
        assert!(loose < 0.9 && tied > 0.99, "{loose} {tied}");
        assert_eq!(away, still, "far from the belt nothing changes");
    }

    #[test]
    fn dressing_needs_skin() {
        let mut body = arm(vec![tube(0.05, 0.0, 2.0, skin_w, "cloth")]);
        let err = body.dress(&[], &DressStyle::skin(&["skin"])).unwrap_err();
        assert!(err.to_string().contains("no skin mesh"), "{err}");
    }

    // Over budget: end-to-end Dresser check proving outer armour over inner layers and Garment::rigid() never simulate as cloth.
    #[test]
    fn outer_armour_over_inner_layer_and_explicit_rigid_are_not_cloth() {
        // Bare skin tube at r = 0.050 spanning both joints around knee y = 1.0.
        let body = Arc::new(arm(vec![tube(0.050, 0.7, 1.3, skin_w, "skin")]));
        // Inner fitted tunic at r = 0.064 (14 mm from skin -> fitted, not cloth).
        let tunic = arm(vec![tube(0.064, 0.85, 1.15, sleeve_w, "tunic")]);
        // Outer cuirass/belt at r = 0.081 (17 mm from tunic, 31 mm from bare skin!).
        // Against bare skin alone, 31 mm > 30 mm would misclassify 100% as free cloth.
        // Against the underlying dressed surface, 17 mm gives push[0] ~= 0.05 < 0.99 -> NOT cloth!
        let cuirass = arm(vec![tube(0.081, 0.9, 1.1, sleeve_w, "cuirass")]);

        let mut style = DressStyle::skin(&["skin"]);
        style.smoothing_steps = 1;
        style.cover_reach = 0.001;
        let mut dresser = Dresser::new(Arc::clone(&body), style).unwrap();
        // Verify 1 tapered capsule per bone segment (root->knee and knee->end = 2, not 4).
        assert_eq!(dresser.colliders.len(), 2);

        let (dressed, _) = dresser
            .dress(&[("tunic", &tunic, 1.0), ("cuirass", &cuirass, 2.0)])
            .unwrap();
        assert!(
            dressed.cloth.is_none(),
            "outer armour sitting tightly over inner layers must not simulate as cloth"
        );

        // Even a very wide garment (r = 0.10, 50 mm from bare skin) marked `.rigid()`
        // must never simulate as cloth.
        let wide_plate = arm(vec![tube(0.10, 0.9, 1.1, sleeve_w, "plate")]);
        let (rigid_dressed, _) = dresser
            .dress_garments(&[Garment::new("plate", &wide_plate, 2.0).rigid()])
            .unwrap();
        assert!(
            rigid_dressed.cloth.is_none(),
            "Garment::rigid() must opt out of cloth simulation"
        );
    }
}
