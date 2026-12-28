//! Skinned glTF models and clip playback.

use crate::anim_change::{Change, AHEAD};
use crate::error::{EngineError, EngineResult};
use crate::fast_map::{Entry, HashMap};
use crate::limits::EngineLimits;
use crate::mesh::{AlbedoMap, MaterialMaps};
use crate::model::{apply_alpha_mode, image_to_albedo, material_maps, morph_deltas};
use crate::shared::Shared;
use glam::{Mat4, Quat, Vec3, Vec4};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Maximum joints uploaded to the GPU joint palette.
pub const MAX_JOINTS: usize = 128;

/// Maximum morph targets of one [`AnimatedModel`] (see [`AnimatedModel::morph_targets`]).
pub const MAX_MORPH_TARGETS: usize = 64;

#[derive(Clone, Debug, engine_shelf::Keep)]
pub struct Skeleton {
    pub joint_names: Vec<String>,
    /// Parent joint index, or `None` for roots.
    pub parents: Vec<Option<usize>>,
    pub inverse_bind: Vec<Mat4>,
    /// glTF node index for each joint (for animation channel targeting).
    pub joint_node_indices: Vec<usize>,
    /// Transform of the non-joint nodes above each root joint (an armature
    /// node turning a Z-up rig upright, say); identity for other joints.
    pub root_transforms: Vec<Mat4>,
}

impl Skeleton {
    /// Index of the joint called `name`. Exact names first, then a forgiving
    /// match that ignores case, `_`, `.`, `-` and spaces (`"hand_r"` finds
    /// `"Hand.R"` and `"mixamorig:RightHand"` finds itself).
    pub fn joint_index(&self, name: &str) -> Option<usize> {
        if let Some(i) = self.joint_names.iter().position(|n| n == name) {
            return Some(i);
        }
        let squash = |s: &str| {
            s.chars()
                .filter(|c| !matches!(c, '_' | '.' | '-' | ' '))
                .flat_map(char::to_lowercase)
                .collect::<String>()
        };
        let want = squash(name);
        self.joint_names.iter().position(|n| squash(n) == want)
    }
}

#[derive(Clone, Debug, engine_shelf::Keep)]
pub struct SkinMesh {
    pub positions: Shared<Vec3>,
    pub normals: Shared<Vec3>,
    pub colors: Shared<Vec4>,
    pub uvs: Shared<[f32; 2]>,
    pub joints: Shared<[u16; 4]>,
    pub weights: Shared<[f32; 4]>,
    pub indices: Shared<u32>,
    /// From glTF material `doubleSided`.
    pub double_sided: bool,
    /// Per-primitive `baseColorTexture`, if the glTF has one.
    pub albedo: Option<AlbedoMap>,
    /// Normal, ORM and emissive maps plus the material's roughness and
    /// metallic factors.
    pub maps: MaterialMaps,
    /// How the model's morph targets move this mesh (a face's expressions,
    /// blinks); empty for most meshes.
    pub morphs: Vec<MeshMorph>,
    /// The glTF material's name (empty if it has none), for
    /// [`AnimatedModel::set_look`].
    pub material: String,
    /// How each vertex moves as loose cloth ([`crate::cloth`]): how free
    /// (0 held to its skinned place, 1 fully free) and how far (metres) it
    /// stays beyond the limbs and the layers under it (outer layers
    /// further). Empty for a mesh that is not loose cloth. Set by dressing
    /// ([`crate::dress`]).
    pub push: Shared<[f32; 2]>,
}

impl SkinMesh {
    /// Limit all four maps to at most this many pixels on the longest side.
    /// Uses whole mip steps with linear-light colour filtering and normalized
    /// normals. Use while loading an asset, before sharing it with the world.
    pub fn limit_texture_size(&mut self, max_side: u32) {
        crate::render::material::limit_maps(&mut self.albedo, &mut self.maps, max_side);
        crate::mesh::pack_maps(&mut self.albedo, Some(&mut self.maps));
    }

    /// The mesh's normals with the unusable ones repaired: a vertex whose
    /// normal is zero or not a number gets the average normal of the faces
    /// it belongs to (straight up when it belongs to none). A zero normal
    /// cannot be lit: the shader's `normalize` of it is not a number, and
    /// such a pixel spreads through reflections. Borrowed when every normal
    /// is sound, which is the usual case.
    pub fn sound_normals(&self) -> std::borrow::Cow<'_, [Vec3]> {
        let bad = |n: &Vec3| !(n.is_finite() && n.length_squared() > 1e-12);
        let count = self.positions.len();
        if self.normals.len() == count && !self.normals.iter().any(bad) {
            return std::borrow::Cow::Borrowed(&self.normals);
        }
        let mut out = self.normals.to_vec();
        out.resize(count, Vec3::ZERO);
        let mut face = vec![Vec3::ZERO; count];
        for tri in self.indices.chunks_exact(3) {
            let [a, b, c] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            if a >= count || b >= count || c >= count {
                continue;
            }
            // Area-weighted: the cross product's length is twice the area.
            let n = (self.positions[b] - self.positions[a])
                .cross(self.positions[c] - self.positions[a]);
            if n.is_finite() {
                face[a] += n;
                face[b] += n;
                face[c] += n;
            }
        }
        for (n, f) in out.iter_mut().zip(face) {
            if bad(n) {
                *n = if bad(&f) { Vec3::Y } else { f.normalize() };
            }
        }
        std::borrow::Cow::Owned(out)
    }

    /// How many normals [`Self::sound_normals`] has to repair.
    pub fn unusable_normals(&self) -> usize {
        self.normals
            .iter()
            .filter(|n| !(n.is_finite() && n.length_squared() > 1e-12))
            .count()
    }
}

/// What one morph target of the model does to one mesh: offsets of the
/// vertices it moves, in the mesh's bind pose (added before skinning). The
/// GPU keeps them as half floats, so offsets of a few metres at most.
#[derive(Clone, Debug, Default, engine_shelf::Keep)]
pub struct MeshMorph {
    /// Index into [`AnimatedModel::morph_targets`].
    pub target: usize,
    /// The vertices it moves (indices into the mesh's vertex arrays).
    pub vertices: Shared<u32>,
    /// Position offset of each of those vertices.
    pub positions: Shared<Vec3>,
    /// Normal offset of each (empty: normals stay).
    pub normals: Shared<Vec3>,
}

impl MeshMorph {
    /// Puts its lists in a temporary file until somebody needs them
    /// ([`Shared::put_away`]): a face's shapes are tens of megabytes, read
    /// when its model goes to the card and never again.
    pub fn put_away(&mut self) {
        self.vertices.put_away();
        self.positions.put_away();
        self.normals.put_away();
    }
}

#[derive(Clone, Debug, engine_shelf::Keep)]
pub struct Vec3Track {
    pub times: Shared<f32>,
    pub values: Shared<Vec3>,
}

#[derive(Clone, Debug, engine_shelf::Keep)]
pub struct QuatTrack {
    pub times: Shared<f32>,
    pub values: Shared<Quat>,
}

#[derive(Clone, Debug, Default, engine_shelf::Keep)]
pub struct JointChannels {
    pub translation: Option<Vec3Track>,
    pub rotation: Option<QuatTrack>,
    pub scale: Option<Vec3Track>,
}

#[derive(Clone, Debug, engine_shelf::Keep)]
pub struct AnimationClip {
    pub name: String,
    pub duration: f32,
    /// Per skeleton joint index.
    pub channels: Shared<JointChannels>,
}

#[derive(Clone, Debug, engine_shelf::Keep)]
pub struct AnimatedModel {
    pub skeleton: Skeleton,
    pub meshes: Vec<SkinMesh>,
    pub clips: Vec<AnimationClip>,
    /// Bind-pose local TRS per skeleton joint (from the glTF rest pose).
    pub bind_local: Vec<(Vec3, Quat, Vec3)>,
    /// Names of the morph targets (at most [`MAX_MORPH_TARGETS`]) that
    /// [`SkinMesh::morphs`] refer to. Their weights are set per entity with
    /// `World::set_morph_weight`; all start at 0.
    pub morph_targets: Vec<String>,
    /// Capsules round the limbs that loose cloth (vertices with
    /// [`SkinMesh::push`]) stays out of; at most [`MAX_COLLIDERS`]. Empty
    /// for most models; dressing sets them.
    pub colliders: Vec<Collider>,
    /// The model's loose cloth, simulated per character as it is drawn
    /// ([`crate::cloth`]). None for most models; dressing sets it.
    pub cloth: Option<std::sync::Arc<crate::cloth::ClothRig>>,
}

/// How many [`Collider`]s a model may have.
pub const MAX_COLLIDERS: usize = 16;

/// A tapered capsule that moves with one joint (a thigh, a shin, a torso) and
/// pushes loose cloth out: the segment `a`..`b` in the model's bind pose and
/// its radii `radius_a` at `a` and `radius_b` at `b`, in metres.
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct Collider {
    pub joint: u16,
    pub a: Vec3,
    pub b: Vec3,
    pub radius_a: f32,
    pub radius_b: f32,
}

impl Collider {
    /// A uniform capsule (same radius at both ends).
    pub fn capsule(joint: u16, a: Vec3, b: Vec3, radius: f32) -> Self {
        Self {
            joint,
            a,
            b,
            radius_a: radius,
            radius_b: radius,
        }
    }

    /// A tapered capsule with radius `radius_a` at `a` and `radius_b` at `b`.
    pub fn tapered(joint: u16, a: Vec3, radius_a: f32, b: Vec3, radius_b: f32) -> Self {
        Self {
            joint,
            a,
            b,
            radius_a,
            radius_b,
        }
    }

    /// The larger of the two end radii.
    pub fn max_radius(&self) -> f32 {
        self.radius_a.max(self.radius_b)
    }
}

/// A posed tapered capsule in model space: endpoints `a`..`b` and end radii
/// `r_a` at `a`, `r_b` at `b`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PosedCollider {
    pub a: Vec3,
    pub b: Vec3,
    pub r_a: f32,
    pub r_b: f32,
}

/// Writes the model's colliders in pose `mats` ([`sample_joint_matrices`])
/// into `out` without reallocating when `out` already has capacity.
pub fn posed_colliders_into(colliders: &[Collider], mats: &[Mat4], out: &mut Vec<PosedCollider>) {
    out.clear();
    for c in colliders.iter().take(MAX_COLLIDERS) {
        let m = mats
            .get(c.joint as usize)
            .copied()
            .unwrap_or(Mat4::IDENTITY);
        out.push(PosedCollider {
            a: m.transform_point3(c.a),
            b: m.transform_point3(c.b),
            r_a: c.radius_a,
            r_b: c.radius_b,
        });
    }
}

/// The model's colliders in a pose (`mats` from [`sample_joint_matrices`]):
/// each segment's ends where its joint puts them, and its end radii.
pub fn posed_colliders(colliders: &[Collider], mats: &[Mat4]) -> Vec<PosedCollider> {
    let mut out = Vec::with_capacity(colliders.len().min(MAX_COLLIDERS));
    posed_colliders_into(colliders, mats, &mut out);
    out
}

impl AnimatedModel {
    /// Gives every mesh whose material name starts with `material` the
    /// surface `look` (skin, hair, cloth: see [`SurfaceLook`](crate::mesh::SurfaceLook)); returns how
    /// many meshes it changed. For models whose files don't say it with the
    /// glTF extensions [`SurfaceLook`](crate::mesh::SurfaceLook) reads. Set it before spawning.
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # fn f() -> EngineResult<()> {
    /// let mut hero = AnimatedModel::load("hero.glb")?;
    /// hero.set_look("skin", SurfaceLook::skin());
    /// hero.set_look("hair", SurfaceLook::hair());
    /// hero.set_look("shirt", SurfaceLook::cloth([0.2, 0.2, 0.2]));
    /// # Ok(()) }
    /// ```
    pub fn set_look(&mut self, material: &str, look: crate::mesh::SurfaceLook) -> usize {
        let mut changed = 0;
        for mesh in &mut self.meshes {
            if mesh.material.starts_with(material) {
                mesh.maps.look = look;
                changed += 1;
            }
        }
        changed
    }

    pub fn load(path: impl AsRef<Path>) -> EngineResult<Self> {
        Self::load_with(path, PathBuf::from("."), &EngineLimits::default())
    }

    pub fn load_with(
        path: impl AsRef<Path>,
        base_dir: impl AsRef<Path>,
        limits: &EngineLimits,
    ) -> EngineResult<Self> {
        let _watch = crate::cpu_trace::load_watch("animated model", path.as_ref());
        let (document, buffers, images) =
            crate::model::import_limited(path.as_ref(), base_dir.as_ref(), limits)?;
        let model = load_animated_document(&document, &buffers, &images, limits)?;
        model.prepare();
        Ok(model)
    }

    /// Load a self-contained skinned glTF/GLB buffer from memory.
    ///
    /// Embedded GLB chunks and `data:` URIs are supported; external file URIs
    /// are rejected.
    pub fn load_bytes(bytes: &[u8]) -> EngineResult<Self> {
        Self::load_bytes_with(bytes, &EngineLimits::default())
    }

    /// Load a self-contained skinned glTF/GLB buffer from memory with explicit
    /// [`EngineLimits`].
    pub fn load_bytes_with(bytes: &[u8], limits: &EngineLimits) -> EngineResult<Self> {
        let _watch = crate::cpu_trace::load_watch("animated model", Path::new("<memory>"));
        let (document, buffers, images) = crate::model::import_bytes_limited(bytes, limits)?;
        let model = load_animated_document(&document, &buffers, &images, limits)?;
        model.prepare();
        Ok(model)
    }

    /// Does now what the first drawing of this model would otherwise do on
    /// the main thread: reads through its maps for the hashes the renderer
    /// shares textures by (megabytes per map). Loading a file does it; call
    /// it on the thread that builds a model in code or gives it new maps (a
    /// baked skin, a tinted garment), before the model goes to the world.
    pub fn prepare(&self) {
        for mesh in &self.meshes {
            let maps = [
                &mesh.albedo,
                &mesh.maps.normal,
                &mesh.maps.orm,
                &mesh.maps.emissive,
            ];
            for map in maps.into_iter().flatten() {
                map.rgba.content_hash();
            }
        }
    }

    /// Keeps what is only read when the model goes to the card out of the
    /// way: its maps compressed (see [`crate::mesh::MapBytes::pack`]), its
    /// colours, texture coordinates and morphs put away. Call it, off the main thread, on a finished
    /// model with new maps (a baked skin, a tinted garment) or changed
    /// morphs. Loading a model and `limit_texture_size` do their part too.
    pub fn pack(&mut self) {
        for mesh in &mut self.meshes {
            crate::mesh::pack_maps(&mut mesh.albedo, Some(&mut mesh.maps));
            mesh.colors.put_away();
            mesh.uvs.put_away();
            for morph in &mut mesh.morphs {
                morph.put_away();
            }
        }
    }

    /// Adds the skinned meshes of `part` (a garment, a piece of armour, a
    /// cloak made for this skeleton) to this model, bound to this model's
    /// joints by name; returns how many meshes it added. `part` must be
    /// skinned in the same rest pose (its inverse bind matrices match this
    /// model's within a millimetre) or it is refused, naming the joint. Its
    /// morph targets join this model's by name. Then spawn the model, or
    /// give a character the new one with `World::set_animated_model` (an
    /// outfit change).
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # fn f() -> EngineResult<()> {
    /// let mut hero = AnimatedModel::load("hero.glb")?;
    /// hero.attach_meshes(&AnimatedModel::load("garments/tunic.glb")?)?;
    /// # Ok(()) }
    /// ```
    pub fn attach_meshes(&mut self, part: &AnimatedModel) -> EngineResult<usize> {
        let mut map = Vec::with_capacity(part.skeleton.joint_names.len());
        for (j, name) in part.skeleton.joint_names.iter().enumerate() {
            map.push(self.skeleton.joint_index(name));
            let Some(mine) = map[j] else { continue };
            let (a, b) = (
                self.skeleton.inverse_bind.get(mine).copied(),
                part.skeleton.inverse_bind.get(j).copied(),
            );
            if let (Some(a), Some(b)) = (a, b) {
                // Compare where each puts a point 1 m around the joint.
                let off = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z]
                    .iter()
                    .map(|p| {
                        let at = a.inverse().transform_point3(*p);
                        (b.transform_point3(at) - *p).length()
                    })
                    .fold(0.0f32, f32::max);
                if off > 1e-3 {
                    return Err(EngineError::Model(format!(
                        "joint `{name}` rests {:.1} mm away from this model's: the part is skinned in another rest pose",
                        off * 1000.0
                    )));
                }
            }
        }
        let mut targets = Vec::with_capacity(part.morph_targets.len());
        for t in &part.morph_targets {
            let i = match self.morph_targets.iter().position(|m| m == t) {
                Some(i) => i,
                None => {
                    self.morph_targets.push(t.clone());
                    self.morph_targets.len() - 1
                }
            };
            targets.push(i);
        }
        if self.morph_targets.len() > MAX_MORPH_TARGETS {
            return Err(EngineError::Model(format!(
                "{} morph targets with the part (the engine takes {MAX_MORPH_TARGETS})",
                self.morph_targets.len()
            )));
        }
        let mut added = 0;
        for mesh in &part.meshes {
            let mut m = mesh.clone();
            let mut joints = mesh.joints.to_vec();
            for (js, ws) in joints.iter_mut().zip(&mesh.weights) {
                for k in 0..4 {
                    if ws[k] <= 0.0 {
                        js[k] = 0;
                        continue;
                    }
                    let j = js[k] as usize;
                    match map.get(j).copied().flatten() {
                        Some(mine) => js[k] = mine as u16,
                        None => {
                            return Err(EngineError::Model(format!(
                                "the part is skinned to joint `{}`, which this model does not have",
                                part.skeleton.joint_names.get(j).map_or("?", |s| s.as_str())
                            )))
                        }
                    }
                }
            }
            // (A part on its own skeleton keeps its list: every wearer shares it.)
            if mesh.joints != joints {
                m.joints = joints.into();
            }
            for morph in &mut m.morphs {
                morph.target = targets.get(morph.target).copied().unwrap_or(morph.target);
            }
            self.meshes.push(m);
            added += 1;
        }
        Ok(added)
    }

    pub fn clip_names(&self) -> impl Iterator<Item = &str> {
        self.clips.iter().map(|c| c.name.as_str())
    }

    pub fn find_clip(&self, name: &str) -> Option<&AnimationClip> {
        self.clips.iter().find(|c| c.name == name)
    }
}

/// Persistent movement intent reported by a consumer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Locomotion {
    Idle,
    Moving { speed_mps: f32 },
}

/// Semantic one-shot action clips. The model profile maps these to authored names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnimationAction {
    Attack,
    Cast,
    Hit,
    Death,
}

/// Validated semantic animation mapping for one model.
#[derive(Clone, Debug, Default)]
pub struct AnimationProfile {
    idle: Option<String>,
    walk: Option<String>,
    run: Option<String>,
    attack: Option<String>,
    cast: Option<String>,
    hit: Option<String>,
    death: Option<String>,
    /// How fast the walk and run clips move (m/s), for matching playback to
    /// the real speed so feet don't slide.
    walk_mps: Option<f32>,
    run_mps: Option<f32>,
}

impl AnimationProfile {
    /// How fast the walk clip moves the character, in m/s (about 1.4 for a
    /// stroll). Playback then follows the real speed: no sliding feet.
    pub fn walk_speed(mut self, mps: f32) -> Self {
        self.walk_mps = (mps.is_finite() && mps > 0.0).then_some(mps);
        self
    }
    /// How fast the run clip moves the character, in m/s (about 3.5 to 5).
    pub fn run_speed(mut self, mps: f32) -> Self {
        self.run_mps = (mps.is_finite() && mps > 0.0).then_some(mps);
        self
    }
    pub fn new() -> Self {
        Self::default()
    }
    pub fn idle(mut self, clip: impl Into<String>) -> Self {
        self.idle = Some(clip.into());
        self
    }
    pub fn walk(mut self, clip: impl Into<String>) -> Self {
        self.walk = Some(clip.into());
        self
    }
    pub fn run(mut self, clip: impl Into<String>) -> Self {
        self.run = Some(clip.into());
        self
    }
    pub fn attack(mut self, clip: impl Into<String>) -> Self {
        self.attack = Some(clip.into());
        self
    }
    pub fn cast(mut self, clip: impl Into<String>) -> Self {
        self.cast = Some(clip.into());
        self
    }
    pub fn hit(mut self, clip: impl Into<String>) -> Self {
        self.hit = Some(clip.into());
        self
    }
    pub fn death(mut self, clip: impl Into<String>) -> Self {
        self.death = Some(clip.into());
        self
    }
}

/// Playback state for one [`AnimatedModel`]. Consumers use semantic transitions;
/// clip indices, clocks, looping, and action resumption remain engine-owned.
#[derive(Clone, Debug)]
pub struct Animator {
    model: Arc<AnimatedModel>,
    clip_index: usize,
    time: f32,
    speed: f32,
    looping: bool,
    profile: Option<AnimationProfile>,
    locomotion: Locomotion,
    action_resume: Option<Locomotion>,
    /// Playback rate from locomotion speed matching (1 without speeds).
    locomotion_rate: f32,
    /// Seconds to cross-fade from one clip to the next.
    blend_time: f32,
    /// What is left of what the body did before this clip.
    fade: Option<Change>,
    /// The same for a layer that takes over at once (`LayerPlay::carried`).
    pub(crate) layer_change: Option<Change>,
    /// Clips blended with this one at its phase (a blend space, see
    /// [`crate::anim_graph::BlendSpace`]).
    partners: Partners,
    /// Feet on uneven ground; see [`FootIk`].
    pub(crate) ik: Option<IkState>,
    /// Any other body on uneven ground ([`crate::anim_footing`]).
    pub(crate) footing: Option<crate::anim_footing::Footing>,
    /// A pose laid over the clips (a ragdoll, getting up), see [`PoseOverride`].
    pub(crate) pose_override: Option<PoseOverride>,
    /// Weight of each of the model's morph targets.
    morph_weights: Vec<f32>,
    /// Clips played over the base on some joints (see [`crate::anim_layers`]).
    pub(crate) layers: Vec<crate::anim_layers::ActiveLayer>,
    pub(crate) layer_serial: u64,
    /// Look-at, aim and hand IK (see [`crate::anim_ik`]).
    pub(crate) upper: Option<Box<crate::anim_ik::UpperIk>>,
    /// Blinks, darts and gaze (see [`crate::anim_eyes`]).
    pub(crate) eyes: Option<Box<crate::anim_eyes::EyeState>>,
    /// Weight, breath and follow-through over the clips (see [`crate::anim_life`]).
    pub(crate) life: Option<Box<crate::anim_life::LifeState>>,
    /// Bumped whenever FK inputs (clips, fade, partners, layers, model, pose_override) change.
    fk_rev: u64,
    /// Bumped whenever any pose input (FK or foot/upper/eye IK) changes.
    pose_rev: u64,
    /// Per-frame cached pose so foot IK, hierarchy, lamps and render sync share one evaluation.
    cache: CachedPose,
}

#[derive(Clone, Debug, Default)]
struct CachedPose {
    /// `fk_rev` at which `locals`/`globals` hold the unmodified FK pose (0 = invalid).
    fk_rev: u64,
    /// `pose_rev` at which `globals`/`skin_matrices` hold the final pose (0 = invalid).
    final_rev: u64,
    locals: Vec<(Vec3, Quat, Vec3)>,
    globals: Vec<Mat4>,
    /// A part shared with the frame's lists: the renderer reads a pose by
    /// this reference, so a new pose is written in place only while nobody
    /// else holds the old one (see `finalize_pose`).
    skin_matrices: Arc<Vec<Mat4>>,
}

/// Joint locals that replace the clips' by `weight` (0 = clips only,
/// 1 = this pose only). Foot IK is off while one is set.
#[derive(Clone, Debug, Default)]
pub(crate) struct PoseOverride {
    pub locals: Vec<(Vec3, Quat, Vec3)>,
    pub weight: f32,
}

/// Most clips blended with the one playing (a blend space's other samples).
pub(crate) const MAX_PARTNERS: usize = 8;

/// Clips blended with the playing clip at its phase: `(clip index,
/// weight)`; weight 0 marks an unused slot. The playing clip gets the rest.
pub(crate) type Partners = [(usize, f32); MAX_PARTNERS];

/// Feet that find the ground: each sole stands on what is drawn under it
/// (any mesh's upward faces, the terrain, physics bodies; see
/// [`crate::world::World::ground_below`]) instead of floating or sinking.
/// On slopes and steps the legs bend; where the character's origin is a
/// little off the ground (a game server's simpler floor) or a clip has its
/// soles under its own floor, the feet and hips are set right; the hips
/// drop when one foot needs to reach lower. Feet keep the clip's turn, so
/// toes and heels stay out of the ground. Turn on with
/// [`crate::world::World::set_foot_ik`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootIk {
    /// Most a foot is moved up or down, in metres.
    pub max_step: f32,
    /// How quickly feet follow changes in the ground (per second; higher is
    /// snappier, lower is smoother).
    pub response: f32,
    /// Move the hips with the lower foot: down so it can reach, up when
    /// both feet stand higher than the origin.
    pub drop_hips: bool,
}

impl Default for FootIk {
    fn default() -> Self {
        Self {
            max_step: 0.5,
            response: 14.0,
            drop_hips: true,
        }
    }
}

/// One leg: hip, knee and ankle joints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Leg {
    pub thigh: usize,
    pub calf: usize,
    pub foot: usize,
    /// The point of the last joint that reaches for the ground.
    pub tip: Vec3,
    /// Which way the knee bends ([`hinge_of`]).
    pub hinge: Vec3,
}

#[derive(Clone, Debug)]
pub(crate) struct IkState {
    pub settings: FootIk,
    pub legs: [Leg; 2],
    /// Joint lowered with the hips (parent of both thighs).
    pub hips: Option<usize>,
    /// Model-space offsets each foot is moved by, and the hips' drop.
    pub feet: [Vec3; 2],
    pub drop: Vec3,
    /// Heel and toe of each sole, in its foot joint's space (see
    /// [`AnimatedModel::sole_points`]).
    pub soles: [[Vec3; 2]; 2],
    /// How far the ground under each foot, and under the lower one, lies
    /// above the character's origin (world metres), eased over time.
    pub ground: [f32; 2],
    pub ground_drop: f32,
    /// Cached ground patch around `(origin, ground_world_rev)` with padded radius
    /// so foot IK avoids rescanning world geometry and inverting matrices each frame.
    pub patch_cache: Option<(Vec3, u64, crate::ground_probe::GroundPatch)>,
}

impl Skeleton {
    /// Find both legs by common bone names (UE `thigh_l/calf_l/foot_l`,
    /// Mixamo `LeftUpLeg/LeftLeg/LeftFoot`, Blender `thigh.L/shin.L/foot.L`
    /// ...): the foot by name, then knee and hip as its parents.
    pub(crate) fn find_legs(&self) -> Option<[Leg; 2]> {
        let leg = |names: &[&str]| -> Option<Leg> {
            let foot = names.iter().find_map(|n| self.joint_index(n))?;
            let calf = self.parents[foot]?;
            let thigh = self.parents[calf]?;
            Some(Leg {
                thigh,
                calf,
                foot,
                tip: Vec3::ZERO,
                hinge: Vec3::ZERO,
            })
        };
        let left = leg(&[
            "foot_l",
            "foot.l",
            "leftfoot",
            "mixamorig:leftfoot",
            "l_foot",
            "foot_left",
            "lfoot",
            "ankle_l",
            "leftankle",
        ])?;
        let right = leg(&[
            "foot_r",
            "foot.r",
            "rightfoot",
            "mixamorig:rightfoot",
            "r_foot",
            "foot_right",
            "rfoot",
            "ankle_r",
            "rightankle",
        ])?;
        (left.foot != right.foot).then_some([left, right])
    }
}

impl AnimatedModel {
    /// How fast `clip` carries the character over the ground, in m/s (model
    /// units): the speed at which its planted foot moves back under the
    /// hips. Play a walk or run at `real speed / ground_speed` and the feet
    /// stay put on the ground instead of skating. Measured from the clip
    /// itself, so it fits each body (short legs take shorter steps).
    /// `None` for an unknown clip or a model without two legs.
    pub fn ground_speed(&self, clip: &str) -> Option<f32> {
        let ci = self.clips.iter().position(|c| c.name == clip)?;
        let duration = self.clips[ci].duration;
        if duration.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        let legs = self.skeleton.find_legs()?;
        const N: usize = 240;
        let dt = duration / N as f32;
        let (mut locals, mut global) = (Vec::new(), Vec::new());
        // Each foot's place relative to the hips (the middle of the thighs).
        let mut feet = [Vec::with_capacity(N), Vec::with_capacity(N)];
        for i in 0..N {
            sample_locals(self, ci, i as f32 * dt, &mut locals);
            globals_from_locals(&self.skeleton, &locals, &mut global);
            let at = |j: usize| global[j].w_axis.truncate();
            let hips = (at(legs[0].thigh) + at(legs[1].thigh)) * 0.5;
            for (k, leg) in legs.iter().enumerate() {
                feet[k].push(at(leg.foot) - hips);
            }
        }
        // A planted foot moves steadily backwards under the hips (models
        // face +z): its longest stretch of backward motion is the stance,
        // and the ground it covers there over the time it takes is the
        // speed. (Its height cannot tell: a runner lands on the toes,
        // higher than the swinging foot reaches before it lands.)
        let mut speeds = Vec::new();
        for foot in &feet {
            let back: Vec<f32> = (0..N)
                .map(|i| -(foot[(i + 1) % N].z - foot[(i + N - 1) % N].z) / (2.0 * dt))
                .collect();
            let most = back.iter().copied().fold(0.0f32, f32::max);
            if most <= 1e-3 {
                continue;
            }
            let moving = |i: usize| back[i % N] > most * 0.3;
            // The longest run of backward steps, around the loop.
            let (mut best, mut best_start) = (0, 0);
            for start in (0..N).filter(|&i| moving(i) && !moving(i + N - 1)) {
                let len = (0..N).take_while(|&k| moving(start + k)).count();
                if len > best {
                    (best, best_start) = (len, start);
                }
            }
            if best == 0 {
                // Backward all the way round: no stance to find.
                continue;
            }
            let travel = foot[best_start].z - foot[(best_start + best) % N].z;
            speeds.push(travel / (best as f32 * dt));
        }
        if speeds.is_empty() {
            return None;
        }
        Some(speeds.iter().sum::<f32>() / speeds.len() as f32)
    }

    /// When each foot comes down in `clip`, in seconds from its start,
    /// sorted: the moment a foot stops swinging forward and starts its
    /// steady stance (planted, it moves under the hips against the way the
    /// body travels) and is down. Put footstep sounds or dust here, not at fixed
    /// points of the loop: a walk or run then sounds where the heel or toe
    /// really meets the ground. Works for walks, runs, strafes and walking
    /// backwards (the swing is told from the stance by height: the planted
    /// foot is the lower). Empty for an unknown clip, a model without two
    /// legs or a clip whose feet do not step (an idle).
    pub fn footfalls(&self, clip: &str) -> Vec<f32> {
        let Some(ci) = self.clips.iter().position(|c| c.name == clip) else {
            return Vec::new();
        };
        let duration = self.clips[ci].duration;
        let Some(legs) = self.skeleton.find_legs() else {
            return Vec::new();
        };
        if duration.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return Vec::new();
        }
        const N: usize = 240;
        let dt = duration / N as f32;
        let (mut locals, mut global) = (Vec::new(), Vec::new());
        // Each foot's place relative to the hips (the middle of the thighs).
        let mut feet = [Vec::with_capacity(N), Vec::with_capacity(N)];
        for i in 0..N {
            sample_locals(self, ci, i as f32 * dt, &mut locals);
            globals_from_locals(&self.skeleton, &locals, &mut global);
            let at = |j: usize| global[j].w_axis.truncate();
            let hips = (at(legs[0].thigh) + at(legs[1].thigh)) * 0.5;
            for (k, leg) in legs.iter().enumerate() {
                feet[k].push(at(leg.foot) - hips);
            }
        }
        let leg_len = (feet[0].iter().chain(&feet[1]))
            .map(|p| -p.y)
            .fold(0.0f32, f32::max);
        let mut out = Vec::new();
        for foot in &feet {
            // The line the foot swings along: the main axis of its path
            // over the ground (forward for a walk, sideways for a strafe).
            let mean = foot.iter().fold(Vec3::ZERO, |a, p| a + *p) / N as f32;
            let (mut xx, mut xz, mut zz) = (0.0f32, 0.0f32, 0.0f32);
            for p in foot {
                let d = *p - mean;
                xx += d.x * d.x;
                xz += d.x * d.z;
                zz += d.z * d.z;
            }
            let angle = 0.5 * (2.0 * xz).atan2(xx - zz);
            let axis = Vec3::new(angle.cos(), 0.0, angle.sin());
            let s: Vec<f32> = foot.iter().map(|p| p.dot(axis)).collect();
            let reach = s.iter().copied().fold(f32::MIN, f32::max)
                - s.iter().copied().fold(f32::MAX, f32::min);
            // A foot that hardly moves is not stepping (an idle sway).
            if reach < leg_len * 0.08 {
                continue;
            }
            let v: Vec<f32> = (0..N)
                .map(|i| (s[(i + 1) % N] - s[(i + N - 1) % N]) / (2.0 * dt))
                .collect();
            // Which way along the line is the stance: the way the foot
            // moves while it is lower.
            let (mut lo_pos, mut n_pos, mut lo_neg, mut n_neg) = (0.0f32, 0, 0.0f32, 0);
            for (p, vi) in foot.iter().zip(&v) {
                if *vi > 0.0 {
                    lo_pos += p.y;
                    n_pos += 1;
                } else {
                    lo_neg += p.y;
                    n_neg += 1;
                }
            }
            if n_pos == 0 || n_neg == 0 {
                continue;
            }
            let sign = if lo_pos / n_pos as f32 <= lo_neg / n_neg as f32 {
                1.0
            } else {
                -1.0
            };
            let back: Vec<f32> = v.iter().map(|x| x * sign).collect();
            let most = back.iter().copied().fold(0.0f32, f32::max);
            if most <= 1e-3 {
                continue;
            }
            let moving = |i: usize| back[i % N] > most * 0.3;
            // A stance with a short wobble in it is still one stance: a
            // pause of under a twelfth of the loop is bridged (a swing takes
            // far longer).
            let mut planted: Vec<bool> = (0..N).map(moving).collect();
            if let Some(first) = (0..N).find(|&i| planted[i] && !planted[(i + N - 1) % N]) {
                let mut i = first;
                while i < first + N {
                    if planted[i % N] {
                        i += 1;
                        continue;
                    }
                    let pause = (0..N).take_while(|&k| !planted[(i + k) % N]).count();
                    if pause < N / 12 {
                        for k in 0..pause {
                            planted[(i + k) % N] = true;
                        }
                    }
                    i += pause.max(1);
                }
            }
            let planted = |i: usize| planted[i % N];
            // The foot lands where it is down: near where it rests in this
            // stance, or stopped low right after a fall (a heel strike, the
            // toes of a runner). That can be a little before or after it
            // starts back under the hips; a foot that hardly lifts (mocap
            // that shuffles) shows no such moment and lands at the start.
            let lift = foot.iter().map(|p| p.y).fold(f32::MIN, f32::max)
                - foot.iter().map(|p| p.y).fold(f32::MAX, f32::min);
            let vy: Vec<f32> = (0..N)
                .map(|i| (foot[(i + 1) % N].y - foot[(i + N - 1) % N].y) / (2.0 * dt))
                .collect();
            let drop = vy.iter().map(|v| -v).fold(0.0f32, f32::max);
            // Each stance long enough to carry weight starts a footfall.
            for start in (0..N).filter(|&i| planted(i) && !planted(i + N - 1)) {
                let len = (0..N).take_while(|&k| planted(start + k)).count();
                if len >= N / 10 {
                    let rest = (0..len)
                        .map(|k| foot[(start + k) % N].y)
                        .fold(f32::MAX, f32::min);
                    // Down: near where it rests, or stopped low right after
                    // a fall (a heel or toes meeting the floor).
                    let fell = |i: usize| (1..=N / 10).any(|k| vy[(i + N - k) % N] < -drop * 0.5);
                    let down = |i: usize| {
                        foot[i].y <= rest + lift * 0.25
                            || (foot[i].y <= rest + lift * 0.5 && vy[i] >= -drop * 0.2 && fell(i))
                    };
                    let land = (0..N / 10 + (N / 12).min(len / 2))
                        .map(|k| (start + N * 2 - N / 10 + k) % N)
                        .find(|&i| down(i))
                        .unwrap_or(start);
                    out.push(land as f32 * dt);
                }
            }
        }
        out.sort_by(f32::total_cmp);
        out
    }

    /// The heel and toe of a foot's sole, in the foot joint's space: the
    /// lowest skin of the foot (and the toes below it) in the bind pose, at
    /// its back and front. A foot without skin weights gets the point
    /// straight under its ankle at the model's floor.
    pub(crate) fn sole_points(&self, foot: usize) -> [Vec3; 2] {
        let sk = &self.skeleton;
        let below_foot = |mut j: usize| loop {
            if j == foot {
                return true;
            }
            match sk.parents.get(j).copied().flatten() {
                Some(p) => j = p,
                None => return false,
            }
        };
        // The rest pose in the model's own space (y up): a mesh's vertices
        // may sit in another frame (round the hips, say).
        let mut rest = Vec::new();
        globals_from_locals(sk, &self.bind_local, &mut rest);
        let skin: Vec<Mat4> = rest
            .iter()
            .zip(&sk.inverse_bind)
            .map(|(g, ib)| *g * *ib)
            .collect();
        let mut pts: Vec<Vec3> = Vec::new();
        for m in &self.meshes {
            for (k, p) in m.positions.iter().enumerate() {
                let (Some(js), Some(ws)) = (m.joints.get(k), m.weights.get(k)) else {
                    continue;
                };
                let w: f32 = (0..4)
                    .filter(|&i| below_foot(js[i] as usize))
                    .map(|i| ws[i])
                    .sum();
                if w <= 0.5 {
                    continue;
                }
                let mut q = Vec3::ZERO;
                for i in 0..4 {
                    if let Some(s) = skin.get(js[i] as usize) {
                        q += s.transform_point3(*p) * ws[i];
                    }
                }
                pts.push(q);
            }
        }
        let rest_foot = rest.get(foot).copied().unwrap_or(Mat4::IDENTITY);
        let to_local = rest_foot.inverse();
        let Some(low) = pts.iter().map(|p| p.y).min_by(|a, b| a.total_cmp(b)) else {
            let ankle = rest_foot.w_axis.truncate();
            let p = to_local.transform_point3(Vec3::new(ankle.x, 0.0, ankle.z));
            return [p, p];
        };
        // The flat of the sole: within a centimetre of the lowest point.
        let flat: Vec<Vec3> = pts.into_iter().filter(|p| p.y <= low + 0.01).collect();
        let back = flat
            .iter()
            .copied()
            .min_by(|a, b| a.z.total_cmp(&b.z))
            .unwrap_or(Vec3::ZERO);
        let front = flat
            .iter()
            .copied()
            .max_by(|a, b| a.z.total_cmp(&b.z))
            .unwrap_or(Vec3::ZERO);
        [
            to_local.transform_point3(back),
            to_local.transform_point3(front),
        ]
    }
}

impl Animator {
    pub fn new(model: Arc<AnimatedModel>) -> EngineResult<Self> {
        validate_morphs(&model)?;
        Ok(Self {
            morph_weights: vec![0.0; model.morph_targets.len()],
            model,
            clip_index: 0,
            time: 0.0,
            speed: 1.0,
            looping: true,
            profile: None,
            locomotion: Locomotion::Idle,
            action_resume: None,
            locomotion_rate: 1.0,
            blend_time: 0.2,
            fade: None,
            layer_change: None,
            partners: [(0, 0.0); MAX_PARTNERS],
            ik: None,
            footing: None,
            pose_override: None,
            layers: Vec::new(),
            layer_serial: 0,
            upper: None,
            eyes: None,
            life: None,
            fk_rev: 1,
            pose_rev: 1,
            cache: CachedPose::default(),
        })
    }

    /// Invalidate cached FK and final poses (clips, fade, partners, layers, model, override).
    pub(crate) fn invalidate_fk(&mut self) {
        self.fk_rev = self.fk_rev.wrapping_add(1).max(1);
        self.pose_rev = self.pose_rev.wrapping_add(1).max(1);
    }

    /// Invalidate cached final pose while keeping cached FK valid (foot IK, upper IK, eyes).
    pub(crate) fn invalidate_ik(&mut self) {
        self.pose_rev = self.pose_rev.wrapping_add(1).max(1);
    }

    /// Weight of each of the model's morph targets (see
    /// [`AnimatedModel::morph_targets`]).
    pub fn morph_weights(&self) -> &[f32] {
        &self.morph_weights
    }

    /// The morph weights drawn: [`Self::morph_weights`] with the eyes'
    /// blink laid over (the larger of the two closes the lids).
    pub(crate) fn shown_morph_weights(&self) -> std::borrow::Cow<'_, [f32]> {
        match self
            .eyes
            .as_ref()
            .filter(|e| e.lids > 0.0 && !e.blink_morphs.is_empty())
        {
            Some(e) => {
                let mut w = self.morph_weights.clone();
                for &i in &e.blink_morphs {
                    if let Some(x) = w.get_mut(i) {
                        *x = x.max(e.lids);
                    }
                }
                std::borrow::Cow::Owned(w)
            }
            None => std::borrow::Cow::Borrowed(&self.morph_weights),
        }
    }

    /// Sets the weight of morph target `index` (usually 0..1; non-finite
    /// weights count as 0).
    pub fn set_morph_weight(&mut self, index: usize, weight: f32) -> EngineResult<()> {
        let n = self.morph_weights.len();
        let w = self.morph_weights.get_mut(index).ok_or_else(|| {
            EngineError::InvalidValue(format!("morph target {index} out of range (model has {n})"))
        })?;
        *w = if weight.is_finite() { weight } else { 0.0 };
        Ok(())
    }

    /// Seconds to cross-fade between clips (0 switches at once). Default 0.2.
    pub fn set_blend_time(&mut self, seconds: f32) {
        if seconds.is_finite() {
            self.blend_time = seconds.max(0.0);
        }
    }

    pub fn blend_time(&self) -> f32 {
        self.blend_time
    }

    pub fn play(&mut self, clip_name: &str) -> EngineResult<()> {
        self.play_clip(clip_name, true)
    }

    pub fn configure_profile(&mut self, profile: AnimationProfile) -> EngineResult<()> {
        let idle = profile
            .idle
            .as_deref()
            .ok_or_else(|| EngineError::Model("animation profile requires idle clip".into()))?;
        self.require_clip(idle)?;
        for clip in [
            &profile.walk,
            &profile.run,
            &profile.attack,
            &profile.cast,
            &profile.hit,
            &profile.death,
        ] {
            if let Some(name) = clip.as_deref() {
                self.require_clip(name)?;
            }
        }
        self.profile = Some(profile);
        self.set_locomotion(Locomotion::Idle)
    }

    pub(crate) fn locomotion(&self) -> Locomotion {
        self.locomotion
    }

    pub fn set_locomotion(&mut self, state: Locomotion) -> EngineResult<()> {
        if let Locomotion::Moving { speed_mps } = state {
            if !speed_mps.is_finite() || speed_mps < 0.0 {
                return Err(EngineError::InvalidValue(format!(
                    "locomotion speed must be finite and non-negative, got {speed_mps}"
                )));
            }
        }
        self.locomotion = state;
        if !self.looping {
            // Preserve the latest intent while a one-shot action finishes.
            // Death has no resume state, so it remains terminal.
            if self.action_resume.is_some() {
                self.action_resume = Some(state);
            }
            return Ok(());
        }
        let (same_clip, target_idx, rate, phase) = {
            let profile = self
                .profile
                .as_ref()
                .ok_or_else(|| EngineError::Model("animation profile is not configured".into()))?;
            let clip_name: &str = match state {
                Locomotion::Idle => profile.idle.as_deref().expect("validated idle clip"),
                Locomotion::Moving { speed_mps } if speed_mps.is_finite() && speed_mps >= 1.5 => {
                    profile
                        .run
                        .as_deref()
                        .or(profile.walk.as_deref())
                        .expect("validated locomotion clip")
                }
                Locomotion::Moving { speed_mps } if speed_mps.is_finite() && speed_mps >= 0.0 => {
                    profile
                        .walk
                        .as_deref()
                        .or(profile.run.as_deref())
                        .expect("validated locomotion clip")
                }
                Locomotion::Moving { speed_mps } => {
                    return Err(EngineError::InvalidValue(format!(
                        "locomotion speed must be finite and non-negative, got {speed_mps}"
                    )))
                }
            };
            let rate = self.rate_for(state, clip_name);
            let cur_name = self.clip_name();
            if cur_name == clip_name {
                (true, self.clip_index, rate, None)
            } else {
                let idx = self
                    .model
                    .clips
                    .iter()
                    .position(|c| c.name == clip_name)
                    .ok_or_else(|| {
                        EngineError::Model(format!("unknown animation clip '{clip_name}'"))
                    })?;
                // Walk to run and back: keep the step phase so feet don't skip.
                let walking = |name: &str| {
                    profile.walk.as_deref() == Some(name) || profile.run.as_deref() == Some(name)
                };
                let phase = (walking(cur_name) && walking(clip_name))
                    .then(|| {
                        self.clip_duration()
                            .filter(|d| *d > 0.0)
                            .map(|d| self.time / d)
                    })
                    .flatten();
                (false, idx, rate, phase)
            }
        };
        self.action_resume = None;
        self.locomotion_rate = rate;
        if same_clip {
            return Ok(());
        }
        self.play_clip_index(target_idx, true);
        if let (Some(phase), Some(d)) = (phase, self.clip_duration()) {
            self.time = phase * d;
        }
        Ok(())
    }

    /// Playback rate that makes `clip` move at the locomotion speed.
    fn rate_for(&self, state: Locomotion, clip: &str) -> f32 {
        let (Locomotion::Moving { speed_mps }, Some(p)) = (state, self.profile.as_ref()) else {
            return 1.0;
        };
        let authored = if p.run.as_deref() == Some(clip) {
            p.run_mps
        } else if p.walk.as_deref() == Some(clip) {
            p.walk_mps
        } else {
            None
        };
        authored.map_or(1.0, |a| (speed_mps / a).clamp(0.5, 2.0))
    }

    pub fn play_action(&mut self, action: AnimationAction) -> EngineResult<()> {
        let idx = {
            let profile = self
                .profile
                .as_ref()
                .ok_or_else(|| EngineError::Model("animation profile is not configured".into()))?;
            let clip_name = match action {
                AnimationAction::Attack => profile.attack.as_deref(),
                AnimationAction::Cast => profile.cast.as_deref(),
                AnimationAction::Hit => profile.hit.as_deref(),
                AnimationAction::Death => profile.death.as_deref(),
            }
            .ok_or_else(|| {
                EngineError::Model(format!("animation action {action:?} is not configured"))
            })?;
            self.model
                .clips
                .iter()
                .position(|c| c.name == clip_name)
                .ok_or_else(|| {
                    EngineError::Model(format!("unknown animation clip '{clip_name}'"))
                })?
        };
        self.action_resume = (action != AnimationAction::Death).then_some(self.locomotion);
        self.play_clip_index(idx, false);
        Ok(())
    }

    pub(crate) fn set_speed(&mut self, speed: f32) {
        self.speed = speed;
    }

    pub(crate) fn model(&self) -> &Arc<AnimatedModel> {
        &self.model
    }

    /// Plays on with `model` in place of the current one (an outfit change):
    /// same joints and clips, so the clip, its time, fades, layers, foot IK
    /// and graph go on. Morph weights carry over by target name.
    pub(crate) fn set_model(&mut self, model: Arc<AnimatedModel>) -> EngineResult<()> {
        validate_morphs(&model)?;
        let (old, new) = (&self.model, &model);
        if old.skeleton.joint_names != new.skeleton.joint_names {
            return Err(EngineError::Model(
                "the new model has other joints than the character's".into(),
            ));
        }
        if !old
            .clips
            .iter()
            .map(|c| &c.name)
            .eq(new.clips.iter().map(|c| &c.name))
        {
            return Err(EngineError::Model(
                "the new model has other clips than the character's".into(),
            ));
        }
        let weights = new
            .morph_targets
            .iter()
            .map(|t| {
                old.morph_targets
                    .iter()
                    .position(|o| o == t)
                    .and_then(|i| self.morph_weights.get(i).copied())
                    .unwrap_or(0.0)
            })
            .collect();
        self.morph_weights = weights;
        self.model = model;
        if let Some(eyes) = self.eyes.as_mut() {
            eyes.rebind_morphs(&self.model);
        }
        self.invalidate_fk();
        Ok(())
    }
    /// Jump to `time` seconds into the current clip (for loading saves).
    pub fn seek(&mut self, time: f32) {
        if time.is_finite() {
            self.time = match self.clip_duration() {
                Some(d) if d > 0.0 && self.looping => time.rem_euclid(d),
                Some(d) if d > 0.0 => time.clamp(0.0, d),
                _ => time.max(0.0),
            };
            self.invalidate_fk();
        }
    }

    /// Drop any cross-fade and continue the current clip from `time`, so a
    /// character can pick up exactly where a stand-in left off.
    pub(crate) fn snap_to(&mut self, time: f32) {
        self.fade = None;
        self.seek(time);
        self.invalidate_fk();
    }

    /// Whether the playing clip goes round, or is held as it ends.
    pub(crate) fn go_round(&mut self, round: bool) {
        self.looping = round;
    }

    pub fn time(&self) -> f32 {
        self.time
    }

    fn require_clip(&self, name: &str) -> EngineResult<()> {
        if self.model.find_clip(name).is_some() {
            Ok(())
        } else {
            Err(EngineError::Model(format!(
                "animation profile references unknown clip '{name}'"
            )))
        }
    }

    /// Play a clip once and hold the last frame when it ends.
    pub fn play_once(&mut self, clip_name: &str) -> EngineResult<()> {
        self.play_clip(clip_name, false)
    }

    fn play_clip(&mut self, clip_name: &str, looping: bool) -> EngineResult<()> {
        let idx = self
            .model
            .clips
            .iter()
            .position(|c| c.name == clip_name)
            .ok_or_else(|| EngineError::Model(format!("unknown animation clip '{clip_name}'")))?;
        self.play_clip_index(idx, looping);
        Ok(())
    }

    fn play_clip_index(&mut self, idx: usize, looping: bool) {
        if self.blend_time > 0.0 {
            let (mut now, mut next) = (PoseScratch::default(), PoseScratch::default());
            self.clip_locals(0.0, &mut now);
            self.clip_locals(AHEAD, &mut next);
            self.fade = Some(Change::new(now.locals, next.locals, self.blend_time));
        } else {
            self.fade = None;
        }
        self.clip_index = idx;
        self.time = 0.0;
        self.looping = looping;
        self.partners = [(0, 0.0); MAX_PARTNERS];
        if !looping {
            self.locomotion_rate = 1.0;
        }
        self.invalidate_fk();
    }

    /// Blend other clips with the playing one, each at the playing clip's
    /// phase (so gaits of different lengths keep step): `(clip index,
    /// weight)`, the playing clip taking `1 - sum`. Indices must be valid.
    pub(crate) fn set_partners(&mut self, partners: &[(usize, f32)]) {
        let mut next = [(0, 0.0); MAX_PARTNERS];
        for (slot, &(clip, w)) in next.iter_mut().zip(partners) {
            *slot = (clip, w.clamp(0.0, 1.0));
        }
        if next != self.partners {
            self.partners = next;
            self.invalidate_fk();
        }
    }

    fn rate(&self) -> f32 {
        self.speed * self.locomotion_rate * self.partner_sync()
    }

    /// With partners the cycle lasts the weighted mean of the clips'
    /// lengths: a walk-jog mix steps at a cadence between the two.
    fn partner_sync(&self) -> f32 {
        let total: f32 = self.partners.iter().map(|p| p.1).sum();
        if total <= 0.0 {
            return 1.0;
        }
        let d = |i: usize| self.model.clips.get(i).map_or(0.0, |c| c.duration);
        let main = d(self.clip_index);
        let mixed = main * (1.0 - total).max(0.0)
            + self.partners.iter().map(|&(c, w)| d(c) * w).sum::<f32>();
        let norm = (1.0 - total).max(0.0) + total;
        if main > 0.0 && mixed > 0.0 {
            main / (mixed / norm)
        } else {
            1.0
        }
    }

    pub fn is_looping(&self) -> bool {
        self.looping
    }

    pub fn clip_duration(&self) -> Option<f32> {
        self.model
            .clips
            .get(self.clip_index)
            .map(|clip| clip.duration)
    }

    pub fn clip_name(&self) -> &str {
        self.model
            .clips
            .get(self.clip_index)
            .map(|c| c.name.as_str())
            .unwrap_or("")
    }

    pub fn tick(&mut self, dt: f32) {
        self.tick_scaled(dt, 1.0);
    }

    /// The same for a body drawn at `scale`: a bigger one has farther to go
    /// from one clip to the next, and takes longer.
    pub(crate) fn tick_scaled(&mut self, dt: f32, scale: f32) {
        self.tick_layer_change(dt, scale);
        self.tick_layers(dt);
        let was_action = !self.looping;
        let Some(duration) = self.model.clips.get(self.clip_index).map(|c| c.duration) else {
            return;
        };
        if duration <= 0.0 {
            return;
        }
        let had_fade = self.fade.is_some();
        if let Some(mut f) = self.fade.take() {
            let mut now = PoseScratch::default();
            self.clip_locals(0.0, &mut now);
            f.follow(&now.locals);
            if f.is_new() {
                let mut next = PoseScratch::default();
                self.clip_locals(AHEAD, &mut next);
                let legs = self.legs();
                f.meet(
                    &self.model.skeleton,
                    &legs,
                    scale,
                    &now.locals,
                    &next.locals,
                );
            }
            self.fade = f.tick(dt).then_some(f);
        }
        let prev_time = self.time;
        self.time += dt * self.rate();
        if self.looping {
            self.time = self.time.rem_euclid(duration);
        } else {
            self.time = self.time.clamp(0.0, duration);
        }
        if had_fade || self.time != prev_time {
            self.invalidate_fk();
        }
        if was_action && !self.looping && self.time >= duration {
            if let Some(state) = self.action_resume.take() {
                self.looping = true;
                self.set_locomotion(state)
                    .expect("validated animation resume state");
            }
        }
    }

    /// Evaluate and cache the FK pose (before foot/upper/eye IK) into `self.cache`.
    pub(crate) fn prepare_fk(&mut self, scratch: &mut PoseScratch) {
        if self.cache.fk_rev == self.fk_rev {
            return;
        }
        self.blend_locals(scratch);
        self.pose_from(&scratch.locals);
        self.cache.fk_rev = self.fk_rev;
        self.cache.final_rev = 0;
    }

    /// The clips' `locals`, with life in them, as the cache's FK pose.
    fn pose_from(&mut self, locals: &[(Vec3, Quat, Vec3)]) {
        let skeleton = &self.model.skeleton;
        self.cache.locals.clear();
        self.cache.locals.extend_from_slice(locals);
        globals_from_locals(skeleton, &self.cache.locals, &mut self.cache.globals);
        if let Some(life) = self.life.as_ref().filter(|_| self.pose_override.is_none()) {
            life.apply(skeleton, &mut self.cache.locals, &mut self.cache.globals);
        }
    }

    /// Moves the body's life on by `dt` (see [`crate::anim_life`]) and
    /// caches the FK pose with it.
    pub(crate) fn tick_life(
        &mut self,
        dt: f32,
        to_world: Mat4,
        mood: crate::anim_life::Mood,
        scratch: &mut PoseScratch,
    ) {
        let Some(mut life) = self.life.take() else {
            return;
        };
        self.blend_locals(scratch);
        life.step(dt, to_world, &self.model.skeleton, &scratch.locals, mood);
        self.life = Some(life);
        self.invalidate_fk();
        self.pose_from(&scratch.locals);
        self.cache.fk_rev = self.fk_rev;
        self.cache.final_rev = 0;
    }

    /// Cached FK joint globals from [`Self::prepare_fk`], if current.
    pub(crate) fn cached_fk_globals(&self) -> Option<&[Mat4]> {
        (self.cache.fk_rev == self.fk_rev).then_some(self.cache.globals.as_slice())
    }

    /// Evaluate and cache the full pose (globals and skinning matrices) into `self.cache`,
    /// reusing the cached FK pose when already prepared by foot IK.
    pub(crate) fn finalize_pose(&mut self, scratch: &mut PoseScratch) {
        if self.cache.final_rev == self.pose_rev {
            return;
        }
        if self.cache.fk_rev != self.fk_rev {
            self.blend_locals(scratch);
            self.pose_from(&scratch.locals);
        }
        let skeleton = &self.model.skeleton;
        let mut mutated_fk = false;
        if let Some(ik) = self.ik.as_ref().filter(|_| self.pose_override.is_none()) {
            apply_foot_ik(
                skeleton,
                ik,
                &mut self.cache.locals,
                &mut self.cache.globals,
            );
            mutated_fk = true;
        }
        if let Some(footing) = (self.footing.as_ref()).filter(|_| self.pose_override.is_none()) {
            footing.apply(skeleton, &mut self.cache.locals, &mut self.cache.globals);
            mutated_fk = true;
        }
        if let Some(upper) = self.upper.as_mut().filter(|_| self.pose_override.is_none()) {
            upper.follow_and_apply(skeleton, &mut self.cache.locals, &mut self.cache.globals);
            mutated_fk = true;
        }
        if let Some(eyes) = self.eyes.as_ref().filter(|_| self.pose_override.is_none()) {
            eyes.apply(skeleton, &mut self.cache.locals, &mut self.cache.globals);
            mutated_fk = true;
        }
        // Whoever still holds the last pose keeps it whole: then this one
        // goes into a part of its own.
        if Arc::get_mut(&mut self.cache.skin_matrices).is_none() {
            self.cache.skin_matrices = Arc::new(Vec::with_capacity(self.cache.globals.len()));
        }
        let skin = Arc::get_mut(&mut self.cache.skin_matrices).expect("held by the cache alone");
        skin.clear();
        skin.extend(
            self.cache
                .globals
                .iter()
                .zip(&skeleton.inverse_bind)
                .map(|(g, ib)| *g * *ib),
        );
        self.cache.fk_rev = if mutated_fk { 0 } else { self.fk_rev };
        self.cache.final_rev = self.pose_rev;
    }

    /// Monotonic revision bumped whenever any pose input (FK or IK) changes.
    pub(crate) fn pose_rev(&self) -> u64 {
        self.pose_rev
    }

    /// Whether [`Self::finalize_pose`] has cached the current final pose.
    pub(crate) fn is_pose_cached(&self) -> bool {
        self.cache.final_rev == self.pose_rev
    }

    /// Cached final model-space joint globals in O(1), if current.
    pub(crate) fn cached_globals(&self) -> Option<&[Mat4]> {
        (self.cache.final_rev == self.pose_rev).then_some(self.cache.globals.as_slice())
    }

    /// Cached final skinning matrices (`global * inverse_bind`) in O(1), if current.
    pub(crate) fn cached_skin_matrices(&self) -> Option<&[Mat4]> {
        (self.cache.final_rev == self.pose_rev).then_some(self.cache.skin_matrices.as_slice())
    }

    /// [`Self::cached_skin_matrices`] as the shared part itself, for the
    /// frame's lists: a reference, no copy.
    pub(crate) fn shared_skin_matrices(&self) -> Option<Arc<Vec<Mat4>>> {
        (self.cache.final_rev == self.pose_rev).then(|| self.cache.skin_matrices.clone())
    }

    /// Where each joint is in model space this frame (for holding things in
    /// a hand, say). Index with [`Skeleton::joint_index`].
    pub fn joint_globals(&self) -> Vec<Mat4> {
        if let Some(g) = self.cached_globals() {
            return g.to_vec();
        }
        let mut scratch = PoseScratch::default();
        let mut out = Vec::new();
        self.compute_pose_uncached(&mut scratch, &mut out);
        scratch.global
    }

    /// The legs it is known to stand on, and which way their knees bend.
    fn legs(&self) -> Vec<Leg> {
        if let Some(life) = &self.life {
            return life.legs().collect();
        }
        self.ik.as_ref().map_or_else(Vec::new, |ik| ik.legs.into())
    }

    /// The playing clip with its partners, `ahead` seconds from now, under what
    /// is left of what came before.
    fn clip_locals(&self, ahead: f32, s: &mut PoseScratch) {
        let mut time = self.time + ahead * self.rate();
        let duration = self.clip_duration().unwrap_or(0.0);
        if ahead > 0.0 && duration > 0.0 {
            time = if self.looping {
                time.rem_euclid(duration)
            } else {
                time.clamp(0.0, duration)
            };
        }
        sample_mix(
            &self.model,
            self.clip_index,
            time,
            &self.partners,
            &mut s.locals,
            &mut s.mix,
            &mut s.rot,
        );
        if let Some(f) = &self.fade {
            f.show(ahead, &mut s.locals);
        }
    }

    /// The clips and the layers over them, `ahead` seconds from now, without
    /// what is left of the pose before a carried layer.
    fn layer_locals(&self, ahead: f32, s: &mut PoseScratch) {
        self.clip_locals(ahead, s);
        if !self.layers.is_empty() {
            self.apply_layers(ahead, &mut s.locals, &mut s.other);
        }
    }

    /// The same as the body shows it.
    pub(crate) fn layered_locals(&self, ahead: f32) -> Vec<(Vec3, Quat, Vec3)> {
        let mut s = PoseScratch::default();
        self.layer_locals(ahead, &mut s);
        if let Some(c) = &self.layer_change {
            c.show(ahead, &mut s.locals);
        }
        s.locals
    }

    fn tick_layer_change(&mut self, dt: f32, scale: f32) {
        let Some(mut c) = self.layer_change.take() else {
            return;
        };
        let mut now = PoseScratch::default();
        self.layer_locals(0.0, &mut now);
        c.follow(&now.locals);
        if c.is_new() {
            let mut next = PoseScratch::default();
            self.layer_locals(AHEAD, &mut next);
            let legs = self.legs();
            c.meet(
                &self.model.skeleton,
                &legs,
                scale,
                &now.locals,
                &next.locals,
            );
        }
        self.layer_change = c.tick(dt).then_some(c);
        self.invalidate_fk();
    }

    fn blend_locals(&self, s: &mut PoseScratch) {
        self.layer_locals(0.0, s);
        if let Some(c) = &self.layer_change {
            c.show(0.0, &mut s.locals);
        }
        if let Some(o) = self.pose_override.as_ref() {
            let w = o.weight.clamp(0.0, 1.0);
            if w > 0.0 && o.locals.len() == s.locals.len() {
                for (cur, over) in s.locals.iter_mut().zip(&o.locals) {
                    if w >= 1.0 {
                        *cur = *over;
                    } else {
                        cur.0 = cur.0.lerp(over.0, w);
                        cur.1 = cur.1.slerp(over.1, w);
                        cur.2 = cur.2.lerp(over.2, w);
                    }
                }
            }
        }
    }

    /// The pose as drawn: every joint's local TRS and model-space global.
    pub(crate) fn pose_now(&self) -> (Vec<(Vec3, Quat, Vec3)>, Vec<Mat4>) {
        if self.cache.final_rev == self.pose_rev {
            return (self.cache.locals.clone(), self.cache.globals.clone());
        }
        let mut scratch = PoseScratch::default();
        let mut out = Vec::new();
        self.compute_pose_uncached(&mut scratch, &mut out);
        (scratch.locals, scratch.global)
    }

    /// Uncached pose evaluation (used as fallback when cache is stale and for parity tests).
    pub(crate) fn compute_pose_uncached(&self, scratch: &mut PoseScratch, out: &mut Vec<Mat4>) {
        self.blend_locals(scratch);
        let skeleton = &self.model.skeleton;
        globals_from_locals(skeleton, &scratch.locals, &mut scratch.global);
        if let Some(life) = self.life.as_ref().filter(|_| self.pose_override.is_none()) {
            life.apply(skeleton, &mut scratch.locals, &mut scratch.global);
        }
        if let Some(ik) = self.ik.as_ref().filter(|_| self.pose_override.is_none()) {
            apply_foot_ik(skeleton, ik, &mut scratch.locals, &mut scratch.global);
        }
        if let Some(footing) = (self.footing.as_ref()).filter(|_| self.pose_override.is_none()) {
            footing.apply(skeleton, &mut scratch.locals, &mut scratch.global);
        }
        if let Some(upper) = self.upper.as_ref().filter(|_| self.pose_override.is_none()) {
            upper.apply(skeleton, &mut scratch.locals, &mut scratch.global);
        }
        if let Some(eyes) = self.eyes.as_ref().filter(|_| self.pose_override.is_none()) {
            eyes.apply(skeleton, &mut scratch.locals, &mut scratch.global);
        }
        out.clear();
        out.extend(
            scratch
                .global
                .iter()
                .zip(&skeleton.inverse_bind)
                .map(|(g, ib)| *g * *ib),
        );
    }

    /// The final pose: clips cross-faded, then feet put on the ground.
    /// `out` gets skinning matrices; `scratch.global` the joint places.
    pub fn write_pose(&self, scratch: &mut PoseScratch, out: &mut Vec<Mat4>) {
        if self.cache.final_rev == self.pose_rev {
            scratch.global.clear();
            scratch.global.extend_from_slice(&self.cache.globals);
            out.clear();
            out.extend_from_slice(&self.cache.skin_matrices);
            return;
        }
        self.compute_pose_uncached(scratch, out);
    }

    /// Skinning matrices: `global * inverse_bind` per joint.
    pub fn joint_matrices(&self) -> Vec<Mat4> {
        if let Some(m) = self.cached_skin_matrices() {
            return m.to_vec();
        }
        let mut out = Vec::new();
        self.compute_pose_uncached(&mut PoseScratch::default(), &mut out);
        out
    }
}

pub fn sample_joint_matrices(model: &AnimatedModel, clip_index: usize, time: f32) -> Vec<Mat4> {
    let mut out = Vec::new();
    let mut locals = Vec::new();
    let mut global = Vec::new();
    write_joint_matrices(model, clip_index, time, &mut locals, &mut global, &mut out);
    out
}

/// Reusable buffers for [`Animator::write_pose`].
#[derive(Default, Debug)]
pub struct PoseScratch {
    locals: Vec<(Vec3, Quat, Vec3)>,
    other: Vec<(Vec3, Quat, Vec3)>,
    mix: Vec<(Vec3, Quat, Vec3)>,
    rot: Vec<Vec4>,
    pub global: Vec<Mat4>,
}

/// One clip at `time` blended with its partners, each sampled at the same
/// phase of its own length (normalised: rotations summed on one side of the
/// sphere, then made unit again).
fn sample_mix(
    model: &AnimatedModel,
    clip_index: usize,
    time: f32,
    partners: &Partners,
    locals: &mut Vec<(Vec3, Quat, Vec3)>,
    tmp: &mut Vec<(Vec3, Quat, Vec3)>,
    rot: &mut Vec<Vec4>,
) {
    sample_locals(model, clip_index, time, locals);
    let used = partners.iter().filter(|p| p.1 > 0.0);
    let total: f32 = used.clone().map(|p| p.1).sum();
    if total <= 0.0 {
        return;
    }
    let duration = |i: usize| model.clips.get(i).map_or(0.0, |c| c.duration);
    let main_d = duration(clip_index);
    let phase = if main_d > 0.0 { time / main_d } else { 0.0 };
    let w_main = (1.0 - total).max(0.0);
    rot.clear();
    rot.extend(locals.iter_mut().map(|l| {
        l.0 *= w_main;
        l.2 *= w_main;
        glam::Vec4::from(l.1) * w_main
    }));
    for &(clip, w) in used {
        sample_locals(model, clip, phase * duration(clip), tmp);
        for ((acc, r), p) in locals.iter_mut().zip(rot.iter_mut()).zip(tmp.iter()) {
            acc.0 += p.0 * w;
            acc.2 += p.2 * w;
            let q = glam::Vec4::from(p.1);
            *r += if r.dot(q) < 0.0 { -q } else { q } * w;
        }
    }
    let norm = w_main + total;
    for (acc, &r) in locals.iter_mut().zip(rot.iter()) {
        acc.0 /= norm;
        acc.2 /= norm;
        acc.1 = Quat::from_vec4(r).normalize();
    }
}

/// Local TRS of every joint for one clip at `time` (bind pose where the clip
/// has no channel).
pub(crate) fn sample_locals(
    model: &AnimatedModel,
    clip_index: usize,
    time: f32,
    locals: &mut Vec<(Vec3, Quat, Vec3)>,
) {
    let n = model.skeleton.joint_names.len();
    locals.clear();
    locals.extend_from_slice(&model.bind_local);
    if let Some(clip) = model.clips.get(clip_index) {
        for (channels, local) in clip.channels.iter().zip(locals).take(n) {
            sample_channels(channels, time, local);
        }
    }
}

/// Writes what one joint does at `time` over its `local`.
fn sample_channels(channels: &JointChannels, time: f32, local: &mut (Vec3, Quat, Vec3)) {
    if let Some(track) = &channels.translation {
        local.0 = sample_vec3(track, time);
    }
    if let Some(track) = &channels.rotation {
        local.1 = sample_quat(track, time);
    }
    if let Some(track) = &channels.scale {
        local.2 = sample_vec3(track, time);
    }
}

pub(crate) fn globals_from_locals(
    skeleton: &Skeleton,
    locals: &[(Vec3, Quat, Vec3)],
    global: &mut Vec<Mat4>,
) {
    let n = skeleton.joint_names.len();
    global.clear();
    global.resize(n, Mat4::IDENTITY);
    for i in 0..n {
        let (t, r, s) = locals[i];
        let local = Mat4::from_scale_rotation_translation(s, r, t);
        global[i] = match skeleton.parents[i] {
            Some(p) => global[p] * local,
            None => {
                skeleton
                    .root_transforms
                    .get(i)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY)
                    * local
            }
        };
    }
}

/// Recompute the globals of `joint` and everything below it.
pub(crate) fn refresh_below(
    skeleton: &Skeleton,
    locals: &[(Vec3, Quat, Vec3)],
    global: &mut [Mat4],
    joint: usize,
) {
    // Joints are stored parents first, so one pass from `joint` on suffices.
    let n = global.len();
    if joint >= n {
        return;
    }
    if n <= 256 {
        let mut inside = [0u64; 4];
        inside[joint >> 6] |= 1u64 << (joint & 63);
        for i in joint..n {
            if i != joint {
                let Some(p) = skeleton.parents[i] else {
                    continue;
                };
                if (inside[p >> 6] & (1u64 << (p & 63))) == 0 {
                    continue;
                }
            }
            inside[i >> 6] |= 1u64 << (i & 63);
            let (t, r, s) = locals[i];
            let local = Mat4::from_scale_rotation_translation(s, r, t);
            global[i] = match skeleton.parents[i] {
                Some(p) => global[p] * local,
                None => {
                    skeleton
                        .root_transforms
                        .get(i)
                        .copied()
                        .unwrap_or(Mat4::IDENTITY)
                        * local
                }
            };
        }
        return;
    }
    let mut inside = vec![false; n];
    inside[joint] = true;
    for i in joint..n {
        if i != joint && !skeleton.parents[i].is_some_and(|p| inside[p]) {
            continue;
        }
        inside[i] = true;
        let (t, r, s) = locals[i];
        let local = Mat4::from_scale_rotation_translation(s, r, t);
        global[i] = match skeleton.parents[i] {
            Some(p) => global[p] * local,
            None => {
                skeleton
                    .root_transforms
                    .get(i)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY)
                    * local
            }
        };
    }
}

pub(crate) fn rotation_of(m: Mat4) -> Quat {
    m.to_scale_rotation_translation().1.normalize()
}

/// The way the knee of a leg bends (`upper` to `lower` to the point `tip` of
/// `end`) as the model's own clips bend it: an axis in the upper joint's space,
/// longer the more they do. Zero for a leg that is straight in all of them.
pub(crate) fn hinge_of(
    model: &AnimatedModel,
    upper: usize,
    lower: usize,
    end: usize,
    tip: Vec3,
) -> Vec3 {
    let mut path = vec![end];
    while let Some(p) = model.skeleton.parents[*path.last().expect("starts with one")] {
        if p == upper {
            break;
        }
        path.push(p);
    }
    let bent = |clip: Option<&AnimationClip>, time: f32| {
        let mut at = Mat4::IDENTITY;
        let mut knee = Vec3::ZERO;
        for &j in path.iter().rev() {
            let mut local = model.bind_local[j];
            if let Some(channels) = clip.and_then(|c| c.channels.get(j)) {
                sample_channels(channels, time, &mut local);
            }
            let (t, r, s) = local;
            at *= Mat4::from_scale_rotation_translation(s, r, t);
            if j == lower {
                knee = at.w_axis.truncate();
            }
        }
        let shin = at.transform_point3(tip) - knee;
        let bent = knee.normalize_or_zero().cross(shin.normalize_or_zero());
        // A stiff leg may stand a little through its knee: strong bends count.
        bent * bent.length_squared()
    };
    let mut sum = bent(None, 0.0);
    for clip in model.clips.iter().take(24) {
        for i in 0..4 {
            sum += bent(Some(clip), clip.duration * i as f32 / 4.0);
        }
    }
    sum.normalize_or_zero()
}

/// Turns joint `j` by `turn` (in model space) about where it is.
fn turn_joint(
    sk: &Skeleton,
    j: usize,
    turn: Quat,
    locals: &mut [(Vec3, Quat, Vec3)],
    global: &mut [Mat4],
) {
    let above = sk.parents[j].map_or_else(
        || crate::anim_life_rig::root_turn(sk, j),
        |p| rotation_of(global[p]),
    );
    locals[j].1 = (above.inverse() * turn * above * locals[j].1).normalize();
    refresh_below(sk, locals, global, j);
}

/// Straightens a knee that went through to the wrong side. A pose made of two
/// (what is left of the last move over the next one) can ask for that, as
/// thigh and shin are turned on their own.
pub(crate) fn right_knee(
    skeleton: &Skeleton,
    leg: Leg,
    locals: &mut [(Vec3, Quat, Vec3)],
    global: &mut [Mat4],
) {
    let b = global[leg.calf].w_axis.truncate();
    let thigh = b - global[leg.thigh].w_axis.truncate();
    let shin = global[leg.foot].transform_point3(leg.tip) - b;
    let Some(hinge) = (rotation_of(global[leg.thigh]) * leg.hinge)
        .reject_from(thigh.normalize_or(Vec3::Y))
        .try_normalize()
    else {
        return;
    };
    let (across, along) = (thigh.cross(shin).dot(hinge), thigh.dot(shin));
    let wrong = -across.atan2(along);
    if wrong > 0.0 {
        // A leg folded all the way, or lying out to its side, comes near the
        // other side too, and has nothing to put right.
        use crate::ease::smoothstep;
        let folded = smoothstep(1.2, 2.4, wrong);
        let clear = across.hypot(along) / (thigh.length() * shin.length()).max(1e-9);
        let share = (1.0 - folded) * smoothstep(0.2, 0.6, clear);
        let back = Quat::from_axis_angle(hinge, wrong * share);
        turn_joint(skeleton, leg.calf, back, locals, global);
    }
}

/// Two-bone IK (hip, knee, ankle) reaching for `target`. The leg bends in the
/// plane it bends in already; the straighter it is, the more its hinge says
/// which way, or a knee that is straight for a moment would go through to the
/// wrong side. All positions in model space.
pub(crate) fn two_bone_ik(
    skeleton: &Skeleton,
    leg: Leg,
    target: Vec3,
    locals: &mut [(Vec3, Quat, Vec3)],
    global: &mut [Mat4],
) {
    right_knee(skeleton, leg, locals, global);
    bend_to(skeleton, leg, target, locals, global);
}

/// [`two_bone_ik`] for a leg whose knee is right as it is: a clip may hold
/// one a little past straight, and to put that right on a slope alone would
/// make it snap.
pub(crate) fn bend_to(
    skeleton: &Skeleton,
    leg: Leg,
    target: Vec3,
    locals: &mut [(Vec3, Quat, Vec3)],
    global: &mut [Mat4],
) {
    let a = global[leg.thigh].w_axis.truncate();
    let b = global[leg.calf].w_axis.truncate();
    let c = global[leg.foot].transform_point3(leg.tip);
    let (lab, lcb) = ((b - a).length(), (c - b).length());
    if lab < 1e-5 || lcb < 1e-5 {
        return;
    }
    let (thigh, shin) = ((b - a) / lab, (c - b) / lcb);
    // How far a knee bends for a foot `far` from the hip. Near the leg's full
    // length the least step nearer asks for a big bend, and one farther for
    // none: there it gives way softly instead.
    let bend_for = |far: f32| {
        let long = lab + lcb;
        let soft = long * 0.025;
        let over = far - (long - soft);
        let far = if over > 0.0 {
            long - soft * (-over / soft).exp()
        } else {
            far.max((lab - lcb).abs() + 1e-3 * long)
        };
        ((far * far - lab * lab - lcb * lcb) / (2.0 * lab * lcb))
            .clamp(-1.0, 1.0)
            .acos()
    };
    let now = thigh.dot(shin).clamp(-1.0, 1.0).acos();
    let (is, to) = ((c - a).length(), (target - a).length());
    // A leg stretched farther than that keeps its stretch while its foot stays
    // where it is, and gives it up as the foot has to move.
    let kept = 1.0 - crate::ease::smoothstep(0.0, (lab + lcb) * 0.05, (to - is).abs());
    let more = bend_for(to) + (now - bend_for(is)) * kept - now;
    let more = more.clamp(-now, std::f32::consts::PI - now);
    let bent = thigh.cross(shin);
    let hinge = (rotation_of(global[leg.thigh]) * leg.hinge)
        .reject_from_normalized(thigh)
        .normalize_or_zero();
    let unsure = 0.5 * (1.0 - crate::ease::smoothstep(0.3, 0.7, bent.length()));
    // A grazing foreleg can bend against its hinge. Where the two axes
    // cancel, ease the correction through zero instead of flipping the knee
    // from a full bend one way to a full bend the other within one frame.
    let axis = bent + hinge * unsure;
    // A foot that is where it should be leaves the leg as it is.
    let knee = if bent.dot(hinge) < 0. && axis.length_squared() < 0.35 * 0.35 {
        Quat::from_scaled_axis(axis * (more / 0.35))
    } else {
        let axis = axis
            .try_normalize()
            .unwrap_or_else(|| thigh.any_orthonormal_vector());
        Quat::from_axis_angle(axis, more)
    };
    let to = knee * shin;
    turn_joint(skeleton, leg.calf, knee, locals, global);
    let foot = (b + to * lcb - a).normalize_or(thigh);
    let hip = Quat::from_rotation_arc(foot, (target - a).normalize_or(foot));
    turn_joint(skeleton, leg.thigh, hip, locals, global);
}

fn apply_foot_ik(
    skeleton: &Skeleton,
    ik: &IkState,
    locals: &mut [(Vec3, Quat, Vec3)],
    global: &mut [Mat4],
) {
    let feet: [Vec3; 2] = [0, 1].map(|i| global[ik.legs[i].foot].w_axis.truncate() + ik.feet[i]);
    let turned: [Quat; 2] =
        [0, 1].map(|i| global[ik.legs[i].foot].to_scale_rotation_translation().1);
    if let Some(hips) = ik.hips.filter(|_| ik.drop.length_squared() > 1e-10) {
        // Move the hips in their parent's frame.
        let parent = skeleton.parents[hips].map_or_else(
            || {
                skeleton
                    .root_transforms
                    .get(hips)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY)
            },
            |p| global[p],
        );
        locals[hips].0 += parent.inverse().transform_vector3(ik.drop);
        refresh_below(skeleton, locals, global, hips);
    }
    for (leg, (target, keep)) in ik.legs.iter().zip(feet.into_iter().zip(turned)) {
        two_bone_ik(skeleton, *leg, target, locals, global);
        // The foot keeps the clip's turn in the world: bending the knee
        // must not tip the toes or heel into the ground.
        let (_, calf, _) = global[leg.calf].to_scale_rotation_translation();
        locals[leg.foot].1 = (calf.inverse() * keep).normalize();
        refresh_below(skeleton, locals, global, leg.foot);
    }
}

/// Fill `out` without allocating when the scratches already have capacity.
pub fn write_joint_matrices(
    model: &AnimatedModel,
    clip_index: usize,
    time: f32,
    locals: &mut Vec<(Vec3, Quat, Vec3)>,
    global: &mut Vec<Mat4>,
    out: &mut Vec<Mat4>,
) {
    sample_locals(model, clip_index, time, locals);
    globals_from_locals(&model.skeleton, locals, global);
    out.clear();
    out.extend(
        global
            .iter()
            .zip(&model.skeleton.inverse_bind)
            .map(|(g, ib)| *g * *ib),
    );
}

/// Smallest keyframe index `i < times.len() - 1` with `times[i + 1] >= time`
/// (requires `times.len() >= 2` and `times[0] < time < times[last]`).
/// O(1) for uniform-step tracks via direct index estimate, O(log n) fallback.
#[inline]
fn find_keyframe(times: &[f32], time: f32) -> usize {
    let last = times.len() - 1;
    let t0 = times[0];
    let span = times[last] - t0;
    if span > 0.0 {
        let idx = ((((time - t0) / span) * (last as f32)) as usize).min(last - 1);
        if (idx == 0 || times[idx] < time) && times[idx + 1] >= time {
            return idx;
        }
        if idx + 1 < last && times[idx + 1] < time && times[idx + 2] >= time {
            return idx + 1;
        }
        if idx > 0 && (idx - 1 == 0 || times[idx - 1] < time) && times[idx] >= time {
            return idx - 1;
        }
    }
    times
        .partition_point(|&t| t < time)
        .saturating_sub(1)
        .min(last - 1)
}

pub(crate) fn sample_vec3(track: &Vec3Track, time: f32) -> Vec3 {
    if track.times.is_empty() {
        return Vec3::ZERO;
    }
    if track.times.len() == 1 || time <= track.times[0] {
        return track.values[0];
    }
    let last = track.times.len() - 1;
    if time >= track.times[last] {
        return track.values[last];
    }
    let i = find_keyframe(&track.times, time);
    let t0 = track.times[i];
    let t1 = track.times[i + 1];
    let u = if t1 > t0 {
        ((time - t0) / (t1 - t0)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    track.values[i].lerp(track.values[i + 1], u)
}

pub(crate) fn sample_quat(track: &QuatTrack, time: f32) -> Quat {
    if track.times.is_empty() {
        return Quat::IDENTITY;
    }
    if track.times.len() == 1 || time <= track.times[0] {
        return track.values[0].normalize();
    }
    let last = track.times.len() - 1;
    if time >= track.times[last] {
        return track.values[last].normalize();
    }
    let i = find_keyframe(&track.times, time);
    let t0 = track.times[i];
    let t1 = track.times[i + 1];
    let u = if t1 > t0 {
        ((time - t0) / (t1 - t0)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    track.values[i].slerp(track.values[i + 1], u).normalize()
}

fn nearest_joint(
    mut node: usize,
    node_parent: &HashMap<usize, usize>,
    node_to_joint: &HashMap<usize, usize>,
) -> Option<usize> {
    loop {
        if let Some(&ji) = node_to_joint.get(&node) {
            return Some(ji);
        }
        node = *node_parent.get(&node)?;
    }
}

fn node_global_matrix(
    document: &gltf::Document,
    node_index: usize,
    node_parent: &HashMap<usize, usize>,
) -> Mat4 {
    let mut chain = Vec::new();
    let mut cur = Some(node_index);
    while let Some(i) = cur {
        chain.push(i);
        cur = node_parent.get(&i).copied();
    }
    chain.reverse();
    let mut m = Mat4::IDENTITY;
    for i in chain {
        let node = document
            .nodes()
            .nth(i)
            .expect("node index from the same glTF parent map");
        let (t, r, s) = node_local_trs(&node);
        m *= Mat4::from_scale_rotation_translation(s, r, t);
    }
    m
}

fn node_local_trs(node: &gltf::Node<'_>) -> (Vec3, Quat, Vec3) {
    match node.transform() {
        gltf::scene::Transform::Matrix { matrix } => {
            let m = Mat4::from_cols_array_2d(&matrix);
            let (s, r, t) = m.to_scale_rotation_translation();
            (t, r, s)
        }
        gltf::scene::Transform::Decomposed {
            translation,
            rotation,
            scale,
        } => (
            Vec3::from(translation),
            Quat::from_xyzw(rotation[0], rotation[1], rotation[2], rotation[3]),
            Vec3::from(scale),
        ),
    }
}

/// The named morph targets of a primitive as live ones (weight 0, set per entity
/// with `World::set_morph_weight`): names from the mesh's `extras.targetNames`, the
/// convention of Blender, three.js and Actors. A model keeps at most
/// [`MAX_MORPH_TARGETS`] names; further targets stay unused. A mesh's own default
/// weights (`mesh.weights`) are still baked into the shape, so a live weight adds on
/// top of them. Targets without names are not loaded live.
fn live_morphs<'a, 's, F>(
    mesh: &gltf::Mesh<'_>,
    reader: &gltf::mesh::Reader<'a, 's, F>,
    vertex_count: usize,
    names: &mut Vec<String>,
) -> Vec<MeshMorph>
where
    F: Clone + Fn(gltf::Buffer<'a>) -> Option<&'s [u8]>,
{
    let Some(extras) = mesh.extras() else {
        return Vec::new();
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(extras.get()) else {
        return Vec::new();
    };
    let Some(target_names) = value.get("targetNames").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (name, (pos, nrm, _)) in target_names.iter().zip(reader.read_morph_targets()) {
        let Some(name) = name.as_str() else { continue };
        let target = match names.iter().position(|n| n == name) {
            Some(i) => i,
            None if names.len() < MAX_MORPH_TARGETS => {
                names.push(name.to_string());
                names.len() - 1
            }
            None => continue,
        };
        let dp: Vec<Vec3> = pos.map_or_else(Vec::new, |p| p.map(Vec3::from).collect());
        let dn: Vec<Vec3> = nrm.map_or_else(Vec::new, |n| n.map(Vec3::from).collect());
        let mut m = MeshMorph {
            target,
            ..Default::default()
        };
        for v in 0..vertex_count {
            let p = dp.get(v).copied().unwrap_or(Vec3::ZERO);
            let n = dn.get(v).copied().unwrap_or(Vec3::ZERO);
            if p.length_squared() > 1e-14 || n.length_squared() > 1e-14 {
                m.vertices.push(v as u32);
                m.positions.push(p);
                if !dn.is_empty() {
                    m.normals.push(n);
                }
            }
        }
        if !m.vertices.is_empty() {
            out.push(m);
        }
    }
    out
}

fn load_animated_document(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    images: &[gltf::image::Data],
    limits: &EngineLimits,
) -> EngineResult<AnimatedModel> {
    let skin = document
        .skins()
        .next()
        .ok_or_else(|| EngineError::Model("glTF has no skins (not a skinned model)".into()))?;

    let joint_nodes: Vec<gltf::Node<'_>> = skin.joints().collect();
    if joint_nodes.is_empty() {
        return Err(EngineError::Model("skin has no joints".into()));
    }
    if joint_nodes.len() > limits.max_joints as usize {
        return Err(EngineError::ResourceLimit(format!(
            "skin has {} joints (limit {})",
            joint_nodes.len(),
            limits.max_joints
        )));
    }
    if joint_nodes.len() > MAX_JOINTS {
        return Err(EngineError::ResourceLimit(format!(
            "skin has {} joints (GPU palette max {})",
            joint_nodes.len(),
            MAX_JOINTS
        )));
    }

    let joint_node_indices: Vec<usize> = joint_nodes.iter().map(|n| n.index()).collect();
    let node_to_joint: HashMap<usize, usize> = joint_node_indices
        .iter()
        .enumerate()
        .map(|(ji, &ni)| (ni, ji))
        .collect();

    let mut node_parent: HashMap<usize, usize> = HashMap::default();
    for node in document.nodes() {
        for child in node.children() {
            node_parent.insert(child.index(), node.index());
        }
    }
    let parents: Vec<Option<usize>> = joint_node_indices
        .iter()
        .map(|&ni| {
            let mut cur = node_parent.get(&ni).copied();
            while let Some(p) = cur {
                if let Some(&ji) = node_to_joint.get(&p) {
                    return Some(ji);
                }
                cur = node_parent.get(&p).copied();
            }
            None
        })
        .collect();

    let reader = skin.reader(|buffer| Some(buffers[buffer.index()].0.as_slice()));
    let inverse_bind: Vec<Mat4> = if let Some(iter) = reader.read_inverse_bind_matrices() {
        iter.map(|m| Mat4::from_cols_array_2d(&m)).collect()
    } else {
        vec![Mat4::IDENTITY; joint_nodes.len()]
    };
    if inverse_bind.len() != joint_nodes.len() {
        return Err(EngineError::Model(format!(
            "inverse bind count {} != joint count {}",
            inverse_bind.len(),
            joint_nodes.len()
        )));
    }

    let joint_names: Vec<String> = joint_nodes
        .iter()
        .map(|n| n.name().unwrap_or("joint").to_string())
        .collect();
    let bind_local: Vec<(Vec3, Quat, Vec3)> =
        joint_nodes.iter().map(|n| node_local_trs(n)).collect();

    let root_transforms: Vec<Mat4> = joint_node_indices
        .iter()
        .zip(&parents)
        .map(|(&ni, parent)| match (parent, node_parent.get(&ni)) {
            (None, Some(&above)) => node_global_matrix(document, above, &node_parent),
            _ => Mat4::IDENTITY,
        })
        .collect();
    let skeleton = Skeleton {
        joint_names,
        parents,
        inverse_bind,
        joint_node_indices: joint_node_indices.clone(),
        root_transforms,
    };

    let mut meshes = Vec::new();
    let mut total_tris = 0u64;
    let mut morph_targets: Vec<String> = Vec::new();

    for node in document.nodes() {
        let Some(mesh) = node.mesh() else {
            continue;
        };

        for primitive in mesh.primitives() {
            if primitive.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let reader = primitive.reader(|buffer| Some(buffers[buffer.index()].0.as_slice()));
            let mut positions: Vec<[f32; 3]> = reader
                .read_positions()
                .ok_or_else(|| EngineError::Model("skinned mesh missing POSITION".into()))?
                .collect();
            if positions.is_empty() {
                continue;
            }
            let morph = morph_deltas(&mesh, &reader, positions.len());
            let mut morphs = live_morphs(&mesh, &reader, positions.len(), &mut morph_targets);
            if let Some((dp, _)) = &morph {
                for (p, d) in positions.iter_mut().zip(dp) {
                    *p = (Vec3::from(*p) + *d).to_array();
                }
            }

            let (joints, extra_weights) = match reader.read_joints(0) {
                Some(joints_iter) => {
                    let joints: Vec<[u16; 4]> = match joints_iter {
                        gltf::mesh::util::ReadJoints::U8(i) => i
                            .map(|j| [j[0] as u16, j[1] as u16, j[2] as u16, j[3] as u16])
                            .collect(),
                        gltf::mesh::util::ReadJoints::U16(i) => i.collect(),
                    };
                    (joints, None)
                }
                None => {
                    let joint_i = nearest_joint(node.index(), &node_parent, &node_to_joint)
                        .ok_or_else(|| {
                            EngineError::Model(format!(
                                "mesh '{}' has no JOINTS_0 and is not parented to a joint",
                                node.name().unwrap_or("unnamed")
                            ))
                        })?;
                    let n = positions.len();
                    (
                        vec![[joint_i as u16, 0, 0, 0]; n],
                        Some(vec![[1.0, 0.0, 0.0, 0.0]; n]),
                    )
                }
            };
            let bake_to_joint = extra_weights.is_some();
            let mut weights: Vec<[f32; 4]> = if let Some(w) = extra_weights {
                let xform = node_global_matrix(document, node.index(), &node_parent);
                for p in &mut positions {
                    *p = xform.transform_point3(Vec3::from(*p)).to_array();
                }
                w
            } else {
                let weights_iter = reader
                    .read_weights(0)
                    .ok_or_else(|| EngineError::Model("skinned mesh missing WEIGHTS_0".into()))?;
                match weights_iter {
                    gltf::mesh::util::ReadWeights::U8(i) => i
                        .map(|w| {
                            [
                                w[0] as f32 / 255.0,
                                w[1] as f32 / 255.0,
                                w[2] as f32 / 255.0,
                                w[3] as f32 / 255.0,
                            ]
                        })
                        .collect(),
                    gltf::mesh::util::ReadWeights::U16(i) => i
                        .map(|w| {
                            [
                                w[0] as f32 / 65535.0,
                                w[1] as f32 / 65535.0,
                                w[2] as f32 / 65535.0,
                                w[3] as f32 / 65535.0,
                            ]
                        })
                        .collect(),
                    gltf::mesh::util::ReadWeights::F32(i) => i.collect(),
                }
            };

            if joints.len() != positions.len() || weights.len() != positions.len() {
                return Err(EngineError::Model(
                    "JOINTS/WEIGHTS length mismatch with POSITION".into(),
                ));
            }
            for w in &mut weights {
                let sum = w[0] + w[1] + w[2] + w[3];
                if sum > 1e-6 {
                    w[0] /= sum;
                    w[1] /= sum;
                    w[2] /= sum;
                    w[3] /= sum;
                } else {
                    *w = [1.0, 0.0, 0.0, 0.0];
                }
            }

            let mut normals: Vec<[f32; 3]> = if let Some(iter) = reader.read_normals() {
                iter.collect()
            } else {
                vec![[0.0, 1.0, 0.0]; positions.len()]
            };
            if let Some((_, dn)) = &morph {
                for (n, d) in normals.iter_mut().zip(dn) {
                    *n = (Vec3::from(*n) + *d).normalize_or_zero().to_array();
                }
            }
            if bake_to_joint {
                let xform = node_global_matrix(document, node.index(), &node_parent);
                for m in &mut morphs {
                    for d in m.positions.iter_mut().chain(m.normals.iter_mut()) {
                        *d = xform.transform_vector3(*d);
                    }
                }
                for n in &mut normals {
                    *n = xform
                        .transform_vector3(Vec3::from(*n))
                        .normalize_or_zero()
                        .to_array();
                }
            }

            // glTF: final color = COLOR_0 * baseColorFactor (* texture if present).
            // Quaternius animals ship white COLOR_0 and put the look in material factors.
            let base_color = primitive
                .material()
                .pbr_metallic_roughness()
                .base_color_factor();
            let mut colors: Vec<[f32; 4]> = if let Some(iter) = reader.read_colors(0) {
                match iter {
                    gltf::mesh::util::ReadColors::RgbU8(i) => i
                        .map(|c| {
                            [
                                c[0] as f32 / 255.0,
                                c[1] as f32 / 255.0,
                                c[2] as f32 / 255.0,
                                1.0,
                            ]
                        })
                        .collect(),
                    gltf::mesh::util::ReadColors::RgbaU8(i) => i
                        .map(|c| {
                            [
                                c[0] as f32 / 255.0,
                                c[1] as f32 / 255.0,
                                c[2] as f32 / 255.0,
                                c[3] as f32 / 255.0,
                            ]
                        })
                        .collect(),
                    gltf::mesh::util::ReadColors::RgbU16(i) => i
                        .map(|c| {
                            [
                                c[0] as f32 / 65535.0,
                                c[1] as f32 / 65535.0,
                                c[2] as f32 / 65535.0,
                                1.0,
                            ]
                        })
                        .collect(),
                    gltf::mesh::util::ReadColors::RgbaU16(i) => i
                        .map(|c| {
                            [
                                c[0] as f32 / 65535.0,
                                c[1] as f32 / 65535.0,
                                c[2] as f32 / 65535.0,
                                c[3] as f32 / 65535.0,
                            ]
                        })
                        .collect(),
                    gltf::mesh::util::ReadColors::RgbF32(i) => {
                        i.map(|c| [c[0], c[1], c[2], 1.0]).collect()
                    }
                    gltf::mesh::util::ReadColors::RgbaF32(i) => i.collect(),
                }
            } else {
                vec![[1.0, 1.0, 1.0, 1.0]; positions.len()]
            };
            for c in &mut colors {
                c[0] *= base_color[0];
                c[1] *= base_color[1];
                c[2] *= base_color[2];
                c[3] *= base_color[3];
            }

            let indices: Vec<u32> = if let Some(iter) = reader.read_indices() {
                iter.into_u32().collect()
            } else {
                (0..positions.len() as u32).collect()
            };
            total_tris += (indices.len() / 3) as u64;
            if total_tris > limits.max_model_triangles {
                return Err(EngineError::ResourceLimit(format!(
                    "model exceeds {} triangles",
                    limits.max_model_triangles
                )));
            }

            let out_pos: Vec<Vec3> = positions.into_iter().map(Vec3::from).collect();
            let out_nrm: Vec<Vec3> = normals
                .into_iter()
                .map(|n| {
                    let v = Vec3::from(n);
                    if v.length_squared() > 0.0 {
                        v.normalize()
                    } else {
                        Vec3::Y
                    }
                })
                .collect();
            let out_col: Vec<Vec4> = colors.into_iter().map(Vec4::from).collect();
            let tex_set = primitive
                .material()
                .pbr_metallic_roughness()
                .base_color_texture()
                .map(|info| info.tex_coord())
                .unwrap_or(0);
            let uvs: Vec<[f32; 2]> = if let Some(iter) = reader.read_tex_coords(tex_set) {
                match iter {
                    gltf::mesh::util::ReadTexCoords::U8(i) => i
                        .map(|t| [t[0] as f32 / 255.0, t[1] as f32 / 255.0])
                        .collect(),
                    gltf::mesh::util::ReadTexCoords::U16(i) => i
                        .map(|t| [t[0] as f32 / 65535.0, t[1] as f32 / 65535.0])
                        .collect(),
                    gltf::mesh::util::ReadTexCoords::F32(i) => i.collect(),
                }
            } else {
                vec![[0.0, 0.0]; out_pos.len()]
            };
            if uvs.len() != out_pos.len() {
                return Err(EngineError::Model(
                    "TEXCOORD length mismatch with POSITION".into(),
                ));
            }
            let mut albedo = if let Some(info) = primitive
                .material()
                .pbr_metallic_roughness()
                .base_color_texture()
            {
                let index = info.texture().source().index();
                let Some(image) = images.get(index) else {
                    return Err(EngineError::Model(format!(
                        "glTF baseColorTexture index {index} is missing"
                    )));
                };
                Some(image_to_albedo(image)?)
            } else {
                None
            };
            apply_alpha_mode(&primitive.material(), &mut albedo);

            // Primitives that share one vertex buffer (three.js writes a character so: body,
            // face, hair as primitives over all its vertices) keep only the vertices their own
            // triangles use, in file order, so each uploads its own and none the whole body.
            let mut indices = indices;
            let (mut out_pos, mut out_nrm, mut out_col, mut uvs, mut joints, mut weights) =
                (out_pos, out_nrm, out_col, uvs, joints, weights);
            if let Some(kept) = used_vertices(&mut indices, out_pos.len()) {
                fn pick<T: Copy>(v: &[T], kept: &[u32]) -> Vec<T> {
                    kept.iter().map(|&i| v[i as usize]).collect()
                }
                // Where each kept vertex goes, for the morphs.
                let mut new_index = vec![u32::MAX; out_pos.len()];
                for (new, &old) in kept.iter().enumerate() {
                    new_index[old as usize] = new as u32;
                }
                out_pos = pick(&out_pos, &kept);
                out_nrm = pick(&out_nrm, &kept);
                out_col = pick(&out_col, &kept);
                uvs = pick(&uvs, &kept);
                joints = pick(&joints, &kept);
                weights = pick(&weights, &kept);
                for m in &mut morphs {
                    let keep: Vec<usize> = (0..m.vertices.len())
                        .filter(|&i| new_index[m.vertices[i] as usize] != u32::MAX)
                        .collect();
                    m.vertices = keep
                        .iter()
                        .map(|&i| new_index[m.vertices[i] as usize])
                        .collect();
                    m.positions = keep.iter().map(|&i| m.positions[i]).collect();
                    if !m.normals.is_empty() {
                        m.normals = keep.iter().map(|&i| m.normals[i]).collect();
                    }
                }
                morphs.retain(|m| !m.vertices.is_empty());
            }

            for m in &mut morphs {
                m.put_away();
            }
            meshes.push(SkinMesh {
                positions: out_pos.into(),
                normals: out_nrm.into(),
                colors: out_col.into(),
                uvs: uvs.into(),
                joints: joints.into(),
                weights: weights.into(),
                indices: indices.into(),
                double_sided: primitive.material().double_sided(),
                albedo,
                maps: material_maps(&primitive.material(), images)?,
                morphs,
                // The material's name, else the mesh node's (MakeHuman's
                // materials have none: "eyes", "body").
                material: primitive
                    .material()
                    .name()
                    .or(node.name())
                    .or(mesh.name())
                    .unwrap_or_default()
                    .to_string(),
                push: Default::default(),
            });
        }
    }

    if meshes.is_empty() {
        return Err(EngineError::Model(
            "skinned glTF contained no triangle mesh primitives".into(),
        ));
    }

    let mut clips = Vec::new();
    let mut times: HashMap<usize, Shared<f32>> = HashMap::default();
    for animation in document.animations() {
        let name = animation
            .name()
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("clip_{}", clips.len()));
        let mut channels = vec![JointChannels::default(); skeleton.joint_names.len()];
        let mut duration = 0.0_f32;

        for channel in animation.channels() {
            let node_index = channel.target().node().index();
            let Some(&joint_i) = node_to_joint.get(&node_index) else {
                continue;
            };
            let reader = channel.reader(|buffer| Some(buffers[buffer.index()].0.as_slice()));
            // The joints of a clip mostly name one list of key times: it is
            // read once and shared.
            let inputs = match times.entry(channel.sampler().input().index()) {
                Entry::Occupied(had) => had.get().clone(),
                Entry::Vacant(new) => {
                    let read = reader.read_inputs().ok_or_else(|| {
                        EngineError::Model(format!("clip '{name}' missing sampler inputs"))
                    })?;
                    new.insert(read.collect()).clone()
                }
            };
            if let Some(&t) = inputs.last() {
                duration = duration.max(t);
            }

            match channel.target().property() {
                gltf::animation::Property::Translation => {
                    let outputs: Vec<Vec3> = match reader.read_outputs().ok_or_else(|| {
                        EngineError::Model(format!("clip '{name}' missing translation outputs"))
                    })? {
                        gltf::animation::util::ReadOutputs::Translations(i) => {
                            i.map(Vec3::from).collect()
                        }
                        _ => {
                            return Err(EngineError::Model(format!(
                                "clip '{name}' translation channel has wrong output type"
                            )));
                        }
                    };
                    if outputs.len() != inputs.len() {
                        return Err(EngineError::Model(format!(
                            "clip '{name}' translation key count mismatch"
                        )));
                    }
                    channels[joint_i].translation = Some(Vec3Track {
                        times: inputs,
                        values: outputs.into(),
                    });
                }
                gltf::animation::Property::Rotation => {
                    let outputs: Vec<Quat> = match reader.read_outputs().ok_or_else(|| {
                        EngineError::Model(format!("clip '{name}' missing rotation outputs"))
                    })? {
                        gltf::animation::util::ReadOutputs::Rotations(i) => match i {
                            gltf::animation::util::Rotations::F32(iter) => iter
                                .map(|r| Quat::from_xyzw(r[0], r[1], r[2], r[3]).normalize())
                                .collect(),
                            gltf::animation::util::Rotations::I8(iter) => iter
                                .map(|r| {
                                    Quat::from_xyzw(
                                        r[0] as f32 / 127.0,
                                        r[1] as f32 / 127.0,
                                        r[2] as f32 / 127.0,
                                        r[3] as f32 / 127.0,
                                    )
                                    .normalize()
                                })
                                .collect(),
                            gltf::animation::util::Rotations::U8(iter) => iter
                                .map(|r| {
                                    Quat::from_xyzw(
                                        r[0] as f32 / 255.0,
                                        r[1] as f32 / 255.0,
                                        r[2] as f32 / 255.0,
                                        r[3] as f32 / 255.0,
                                    )
                                    .normalize()
                                })
                                .collect(),
                            gltf::animation::util::Rotations::I16(iter) => iter
                                .map(|r| {
                                    Quat::from_xyzw(
                                        r[0] as f32 / 32767.0,
                                        r[1] as f32 / 32767.0,
                                        r[2] as f32 / 32767.0,
                                        r[3] as f32 / 32767.0,
                                    )
                                    .normalize()
                                })
                                .collect(),
                            gltf::animation::util::Rotations::U16(iter) => iter
                                .map(|r| {
                                    Quat::from_xyzw(
                                        r[0] as f32 / 65535.0,
                                        r[1] as f32 / 65535.0,
                                        r[2] as f32 / 65535.0,
                                        r[3] as f32 / 65535.0,
                                    )
                                    .normalize()
                                })
                                .collect(),
                        },
                        _ => {
                            return Err(EngineError::Model(format!(
                                "clip '{name}' rotation channel has wrong output type"
                            )));
                        }
                    };
                    if outputs.len() != inputs.len() {
                        return Err(EngineError::Model(format!(
                            "clip '{name}' rotation key count mismatch"
                        )));
                    }
                    channels[joint_i].rotation = Some(QuatTrack {
                        times: inputs,
                        values: outputs.into(),
                    });
                }
                gltf::animation::Property::Scale => {
                    let outputs: Vec<Vec3> = match reader.read_outputs().ok_or_else(|| {
                        EngineError::Model(format!("clip '{name}' missing scale outputs"))
                    })? {
                        gltf::animation::util::ReadOutputs::Scales(i) => {
                            i.map(Vec3::from).collect()
                        }
                        _ => {
                            return Err(EngineError::Model(format!(
                                "clip '{name}' scale channel has wrong output type"
                            )));
                        }
                    };
                    if outputs.len() != inputs.len() {
                        return Err(EngineError::Model(format!(
                            "clip '{name}' scale key count mismatch"
                        )));
                    }
                    channels[joint_i].scale = Some(Vec3Track {
                        times: inputs,
                        values: outputs.into(),
                    });
                }
                gltf::animation::Property::MorphTargetWeights => {}
            }
        }

        clips.push(AnimationClip {
            name,
            duration: duration.max(0.001),
            channels: channels.into(),
        });
    }

    Ok(AnimatedModel {
        skeleton,
        meshes,
        clips,
        bind_local,
        morph_targets,
        colliders: vec![],
        cloth: None,
    })
}

/// Morph data must fit the GPU tables: at most [`MAX_MORPH_TARGETS`] targets,
/// and each mesh morph naming a target and vertices that exist.
/// When `indices` use fewer than all `n` vertices: renumbers them to the used ones (kept in
/// file order) and returns those, else `None`. Indices past `n` are left for validation.
fn used_vertices(indices: &mut [u32], n: usize) -> Option<Vec<u32>> {
    let mut used = vec![false; n];
    for &i in indices.iter() {
        *used.get_mut(i as usize)? = true;
    }
    let count = used.iter().filter(|u| **u).count();
    if count == n {
        return None;
    }
    let mut new_index = vec![u32::MAX; n];
    let mut kept = Vec::with_capacity(count);
    for (i, u) in used.iter().enumerate() {
        if *u {
            new_index[i] = kept.len() as u32;
            kept.push(i as u32);
        }
    }
    for i in indices.iter_mut() {
        *i = new_index[*i as usize];
    }
    Some(kept)
}

fn validate_morphs(model: &AnimatedModel) -> EngineResult<()> {
    let targets = model.morph_targets.len();
    if targets > MAX_MORPH_TARGETS {
        return Err(EngineError::Model(format!(
            "{targets} morph targets (the engine takes {MAX_MORPH_TARGETS})"
        )));
    }
    for (i, mesh) in model.meshes.iter().enumerate() {
        for m in &mesh.morphs {
            let bad = |what: &str| {
                Err(EngineError::Model(format!(
                    "mesh {i} morph {}: {what}",
                    m.target
                )))
            };
            if m.target >= targets {
                return bad("names a morph target the model doesn't have");
            }
            if m.positions.len() != m.vertices.len()
                || !(m.normals.is_empty() || m.normals.len() == m.vertices.len())
            {
                return bad("needs one position (and normal) offset per vertex");
            }
            if m.vertices
                .read()
                .iter()
                .any(|&v| v as usize >= mesh.positions.len())
            {
                return bad("moves a vertex the mesh doesn't have");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    #[ignore = "full"]
    fn deer_asset_loads_with_clips() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        // Demo asset lives next to examples; fall back if missing during crate-only checks.
        let path = root.join("../examples/animated_animal/assets/deer.gltf");
        if !path.exists() {
            return;
        }
        let model = AnimatedModel::load_with(&path, root.join(".."), &EngineLimits::default())
            .expect("load deer");
        assert!(!model.meshes.is_empty());
        assert!(!model.skeleton.joint_names.is_empty());
        assert!(model.skeleton.joint_names.len() <= MAX_JOINTS);
        assert!(model.find_clip("Idle").is_some());
        assert!(model.find_clip("Walk").is_some());
        let mats = sample_joint_matrices(&model, 0, 0.0);
        assert_eq!(mats.len(), model.skeleton.joint_names.len());
        assert!(mats.iter().all(|m| m.is_finite()));
        // Quaternius colors live in baseColorFactor; must not stay clay-white.
        let has_tinted = model.meshes.iter().any(|m| {
            m.colors
                .iter()
                .any(|c| c.x < 0.95 || c.y < 0.95 || c.z < 0.95)
        });
        assert!(
            has_tinted,
            "expected material baseColorFactor applied to vertices"
        );
        assert!(
            model
                .meshes
                .iter()
                .all(|m| m.uvs.len() == m.positions.len()),
            "skinned mesh UV length must match POSITION"
        );
    }

    #[test]
    #[ignore = "full"]
    fn semantic_action_resumes_latest_locomotion_intent() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let path = root.join("../examples/animated_animal/assets/deer.gltf");
        if !path.exists() {
            return;
        }
        let model = AnimatedModel::load_with(&path, root.join(".."), &EngineLimits::default())
            .expect("load deer");
        let mut animator = Animator::new(std::sync::Arc::new(model)).expect("animator");
        animator
            .configure_profile(
                AnimationProfile::new()
                    .idle("Idle")
                    .walk("Walk")
                    .attack("Walk"),
            )
            .expect("configure profile");
        animator
            .set_locomotion(Locomotion::Moving { speed_mps: 1.0 })
            .expect("set moving");
        animator
            .play_action(AnimationAction::Attack)
            .expect("attack");
        animator
            .set_locomotion(Locomotion::Idle)
            .expect("queue idle");
        let duration = animator.clip_duration().expect("action duration");
        animator.tick(duration + 0.01);
        assert_eq!(animator.clip_name(), "Idle");
        assert!(animator.is_looping());
    }

    #[test]
    #[ignore = "full"]
    fn invalid_locomotion_speed_is_rejected() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let path = root.join("../examples/animated_animal/assets/deer.gltf");
        if !path.exists() {
            return;
        }
        let model = AnimatedModel::load_with(&path, root.join(".."), &EngineLimits::default())
            .expect("load deer");
        let mut animator = Animator::new(std::sync::Arc::new(model)).expect("animator");
        animator
            .configure_profile(AnimationProfile::new().idle("Idle").walk("Walk"))
            .expect("configure profile");
        let err = animator
            .set_locomotion(Locomotion::Moving { speed_mps: -1.0 })
            .expect_err("negative speed must fail");
        assert!(err.to_string().contains("non-negative"));
    }

    #[test]
    #[ignore = "full"]
    fn play_once_holds_last_frame() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let path = root.join("../examples/animated_animal/assets/deer.gltf");
        if !path.exists() {
            return;
        }
        let model = AnimatedModel::load_with(&path, root.join(".."), &EngineLimits::default())
            .expect("load deer");
        let mut animator = Animator::new(std::sync::Arc::new(model)).expect("animator");
        animator.play_once("Idle").expect("play once");
        assert!(!animator.looping, "play_once must set looping=false");
        let duration = animator.model.clips[animator.clip_index].duration;
        animator.tick(duration + 1.0);
        assert!(
            (animator.time - duration).abs() < 1e-5,
            "play-once must hold last frame, time={} duration={}",
            animator.time,
            duration
        );
        animator.play("Idle").expect("loop play");
        assert!(animator.looping, "play must restore looping=true");
        animator.tick(duration + 0.05);
        assert!(
            animator.time < duration,
            "looping play must wrap, time={} duration={}",
            animator.time,
            duration
        );
    }

    #[test]
    fn bin_space_fourcc_is_unknown_chunk_type() {
        let dir =
            std::env::temp_dir().join(format!("engine-anim-bin-space-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bin_space.glb");
        std::fs::write(&path, crate::model::test_glb_with_bin_space_fourcc()).unwrap();
        let err = AnimatedModel::load_with(&path, &dir, &EngineLimits::default()).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.to_ascii_lowercase().contains("unknown chunk type"),
            "expected gltf crate unknown chunk type, got {msg}"
        );
    }

    #[test]
    fn blend_or_mask_without_real_alpha_loads_opaque() {
        for mode in ["BLEND", "MASK"] {
            let dir =
                std::env::temp_dir().join(format!("engine-anim-{mode}-rgb-{}", std::process::id()));
            crate::model::write_minimal_skinned_gltf(&dir, mode, true);
            let model =
                AnimatedModel::load_with(dir.join("model.gltf"), &dir, &EngineLimits::default())
                    .unwrap();
            let albedo = model.meshes[0].albedo.as_ref().unwrap();
            assert!(albedo.rgba.chunks_exact(4).all(|px| px[3] == 255), "{mode}");
        }
    }

    #[test]
    fn nodes_above_the_root_joint_move_the_skeleton() {
        // An armature node above the rig (here the mesh node, moved up 5 m)
        // belongs to every joint's transform, as glTF specifies.
        let dir = std::env::temp_dir().join(format!("engine-anim-armature-{}", std::process::id()));
        crate::model::write_minimal_skinned_gltf(&dir, "OPAQUE", false);
        let path = dir.join("model.gltf");
        let json = std::fs::read_to_string(&path).unwrap().replace(
            r#"{"mesh":0,"skin":0,"children":[1]}"#,
            r#"{"mesh":0,"skin":0,"children":[1],"translation":[0,5,0]}"#,
        );
        std::fs::write(&path, json).unwrap();
        let model = AnimatedModel::load_with(&path, &dir, &EngineLimits::default()).unwrap();
        let joints = sample_joint_matrices(&model, 0, 0.0);
        let moved = joints[0].transform_point3(Vec3::ZERO);
        assert!(
            (moved - Vec3::new(0.0, 5.0, 0.0)).length() < 1e-5,
            "{moved:?}"
        );
        let mesh = &model.meshes[0];
        assert!(mesh.maps.normal.is_none() && mesh.maps.is_neutral());
    }

    #[test]
    fn unusable_normals_are_repaired_from_the_faces() {
        let mut model = morph_model(Vec::new(), &[]);
        let mesh = &mut model.meshes[0];
        assert!(matches!(
            mesh.sound_normals(),
            std::borrow::Cow::Borrowed(_)
        ));
        // A fourth vertex in no face, and two in the face without a normal.
        mesh.positions.push(Vec3::ONE);
        mesh.normals = vec![Vec3::ZERO, Vec3::splat(f32::NAN), Vec3::X, Vec3::ZERO].into();
        assert_eq!(mesh.unusable_normals(), 3);
        let sound = mesh.sound_normals();
        assert_eq!(sound.len(), 4);
        assert!((sound[0] - Vec3::Z).length() < 1e-6, "{:?}", sound[0]);
        assert!((sound[1] - Vec3::Z).length() < 1e-6, "{:?}", sound[1]);
        assert_eq!(sound[2], Vec3::X);
        assert_eq!(sound[3], Vec3::Y);
    }

    /// One triangle on one joint with morph targets.
    pub(crate) fn morph_model(morphs: Vec<MeshMorph>, targets: &[&str]) -> AnimatedModel {
        AnimatedModel {
            skeleton: Skeleton {
                joint_names: vec!["root".into()],
                parents: vec![None],
                inverse_bind: vec![Mat4::IDENTITY],
                joint_node_indices: vec![0],
                root_transforms: vec![Mat4::IDENTITY],
            },
            meshes: vec![SkinMesh {
                positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y].into(),
                normals: vec![Vec3::Z; 3].into(),
                colors: vec![Vec4::ONE; 3].into(),
                uvs: vec![[0.0, 0.0]; 3].into(),
                joints: vec![[0; 4]; 3].into(),
                weights: vec![[1.0, 0.0, 0.0, 0.0]; 3].into(),
                indices: vec![0, 1, 2].into(),
                double_sided: false,
                albedo: None,
                maps: Default::default(),
                morphs,
                material: String::new(),
                push: Default::default(),
            }],
            clips: Vec::new(),
            bind_local: vec![(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE)],
            morph_targets: targets.iter().map(|t| t.to_string()).collect(),
            colliders: vec![],
            cloth: None,
        }
    }

    #[test]
    fn morph_weights_start_at_zero_and_are_validated() {
        let blink = MeshMorph {
            target: 1,
            vertices: vec![2].into(),
            positions: vec![Vec3::new(0.0, -0.01, 0.0)].into(),
            normals: vec![].into(),
        };
        let mut a = Animator::new(Arc::new(morph_model(
            vec![blink.clone()],
            &["smile", "blink"],
        )))
        .unwrap();
        assert_eq!(a.morph_weights(), &[0.0, 0.0]);
        a.set_morph_weight(1, 0.7).unwrap();
        a.set_morph_weight(0, f32::NAN).unwrap();
        assert_eq!(a.morph_weights(), &[0.0, 0.7]);
        assert!(a.set_morph_weight(2, 1.0).is_err());
        // A morph naming a missing target, or a missing vertex, is refused.
        assert!(Animator::new(Arc::new(morph_model(vec![blink.clone()], &["smile"]))).is_err());
        let far = MeshMorph {
            vertices: vec![3].into(),
            ..blink.clone()
        };
        assert!(Animator::new(Arc::new(morph_model(vec![far], &["smile", "blink"]))).is_err());
        let names: Vec<String> = (0..=MAX_MORPH_TARGETS).map(|i| format!("t{i}")).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        assert!(Animator::new(Arc::new(morph_model(Vec::new(), &refs))).is_err());
    }

    /// A body on joints `root` and `arm` (the arm 1 m up), and a garment
    /// skinned to the same joints listed the other way round.
    fn body_and_garment(garment_arm_y: f32) -> (AnimatedModel, AnimatedModel) {
        let mut body = morph_model(Vec::new(), &["blink"]);
        body.skeleton.joint_names.push("arm".into());
        body.skeleton.parents.push(Some(0));
        body.skeleton
            .inverse_bind
            .push(Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)));
        body.skeleton.joint_node_indices.push(1);
        body.skeleton.root_transforms.push(Mat4::IDENTITY);
        body.bind_local.push((Vec3::Y, Quat::IDENTITY, Vec3::ONE));
        body.clips.push(AnimationClip {
            name: "idle".into(),
            duration: 2.0,
            channels: vec![JointChannels::default(), JointChannels::default()].into(),
        });
        let mut garment = morph_model(Vec::new(), &[]);
        garment.skeleton.joint_names = vec!["arm".into(), "root".into()];
        garment.skeleton.parents = vec![Some(1), None];
        garment.skeleton.inverse_bind = vec![
            Mat4::from_translation(Vec3::new(0.0, -garment_arm_y, 0.0)),
            Mat4::IDENTITY,
        ];
        garment.skeleton.joint_node_indices = vec![0, 1];
        garment.skeleton.root_transforms = vec![Mat4::IDENTITY; 2];
        // Vertex 0 on the garment's joint 0 (its `arm`), the rest on `root`.
        garment.meshes[0].joints = vec![[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]].into();
        (body, garment)
    }

    #[test]
    fn garments_bind_to_the_body_by_joint_name() {
        let (mut body, garment) = body_and_garment(1.0);
        assert_eq!(body.attach_meshes(&garment).unwrap(), 1);
        assert_eq!(body.meshes.len(), 2);
        // The garment's `arm` (its joint 0) is the body's joint 1.
        assert_eq!(body.meshes[1].joints[0][0], 1);
        assert_eq!(body.meshes[1].joints[1][0], 0);
        // Skinned in another rest pose (the arm 5 cm lower): refused, named.
        let (mut body2, shifted) = body_and_garment(0.95);
        let e = body2.attach_meshes(&shifted).unwrap_err().to_string();
        assert!(e.contains("`arm`"), "{e}");
        // A joint the body lacks: refused.
        let (mut body3, mut odd) = body_and_garment(1.0);
        odd.skeleton.joint_names[0] = "tail".into();
        assert!(body3.attach_meshes(&odd).is_err());
    }

    #[test]
    fn an_outfit_change_keeps_the_animation_going() {
        let (body, garment) = body_and_garment(1.0);
        let body = Arc::new(body);
        let mut a = Animator::new(body.clone()).unwrap();
        a.set_morph_weight(0, 0.5).unwrap();
        a.tick(0.7);
        let mut dressed = (*body).clone();
        dressed.attach_meshes(&garment).unwrap();
        a.set_model(Arc::new(dressed)).unwrap();
        assert_eq!(a.model().meshes.len(), 2);
        assert!((a.time() - 0.7).abs() < 1e-5, "time {}", a.time());
        assert_eq!(a.morph_weights(), &[0.5]);
        // Another skeleton is refused.
        let (mut other, _) = body_and_garment(1.0);
        other.skeleton.joint_names[1] = "wing".into();
        assert!(a.set_model(Arc::new(other)).is_err());
    }

    #[test]
    fn primitives_sharing_vertices_keep_only_their_own() {
        // Two triangles over six vertices; this primitive uses vertices 3..6 only.
        let mut idx = vec![3, 4, 5];
        assert_eq!(used_vertices(&mut idx, 6), Some(vec![3, 4, 5]));
        assert_eq!(idx, vec![0, 1, 2]);
        // A prefix keeps its numbers (a body first in a shared buffer).
        let mut body = vec![0, 2, 1];
        assert_eq!(used_vertices(&mut body, 6), Some(vec![0, 1, 2]));
        assert_eq!(body, vec![0, 2, 1]);
        let mut all = vec![0, 1, 2];
        assert_eq!(used_vertices(&mut all, 3), None);
    }

    /// A GLB with one joint, two primitives sharing six vertices and a named
    /// morph target moving vertices 1 and 4.
    fn morph_glb() -> Vec<u8> {
        let mut bin: Vec<u8> = Vec::new();
        let f = |b: &mut Vec<u8>, v: f32| b.extend_from_slice(&v.to_le_bytes());
        for i in 0..6 {
            for v in [i as f32, 0.0, 0.0] {
                f(&mut bin, v);
            }
        }
        bin.extend_from_slice(&[0u8; 24]); // joints: all on joint 0
        for _ in 0..6 {
            for v in [1.0, 0.0, 0.0, 0.0] {
                f(&mut bin, v);
            }
        }
        for i in 0..6 {
            let up = if i == 1 || i == 4 { 0.5 } else { 0.0 };
            for v in [0.0, up, 0.0] {
                f(&mut bin, v);
            }
        }
        for i in [0u16, 1, 2, 3, 4, 5] {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        for v in Mat4::IDENTITY.to_cols_array() {
            f(&mut bin, v);
        }
        assert_eq!(bin.len(), 340);
        let json = r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,1]}],
"nodes":[{"name":"root"},{"mesh":0,"skin":0}],
"skins":[{"joints":[0],"inverseBindMatrices":6}],
"meshes":[{"extras":{"targetNames":["blink"]},"primitives":[
 {"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2},"indices":4,"targets":[{"POSITION":3}]},
 {"attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2},"indices":5,"targets":[{"POSITION":3}]}]}],
"buffers":[{"byteLength":340}],
"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":72},{"buffer":0,"byteOffset":72,"byteLength":24},
 {"buffer":0,"byteOffset":96,"byteLength":96},{"buffer":0,"byteOffset":192,"byteLength":72},
 {"buffer":0,"byteOffset":264,"byteLength":6},{"buffer":0,"byteOffset":270,"byteLength":6},
 {"buffer":0,"byteOffset":276,"byteLength":64}],
"accessors":[{"bufferView":0,"componentType":5126,"count":6,"type":"VEC3","min":[0,0,0],"max":[5,0,0]},
 {"bufferView":1,"componentType":5121,"count":6,"type":"VEC4"},
 {"bufferView":2,"componentType":5126,"count":6,"type":"VEC4"},
 {"bufferView":3,"componentType":5126,"count":6,"type":"VEC3","min":[0,0,0],"max":[0,0.5,0]},
 {"bufferView":4,"componentType":5123,"count":3,"type":"SCALAR"},
 {"bufferView":5,"componentType":5123,"count":3,"type":"SCALAR"},
 {"bufferView":6,"componentType":5126,"count":1,"type":"MAT4"}]}"#;
        let mut json = json.as_bytes().to_vec();
        while !json.len().is_multiple_of(4) {
            json.push(b' ');
        }
        let total = 12 + 8 + json.len() + 8 + bin.len();
        let mut glb = Vec::new();
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(json.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&json);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"BIN\0");
        glb.extend_from_slice(&bin);
        glb
    }

    #[test]
    #[ignore = "full"]
    fn named_morph_targets_load_live_and_follow_compaction() {
        let (doc, buffers, images) = gltf::import_slice(morph_glb()).unwrap();
        let model =
            load_animated_document(&doc, &buffers, &images, &EngineLimits::default()).unwrap();
        assert_eq!(model.morph_targets, vec!["blink".to_string()]);
        assert_eq!(model.meshes.len(), 2);
        // First primitive: vertices 0..3, the target moves vertex 1.
        let a = &model.meshes[0].morphs;
        assert_eq!(a.len(), 1);
        assert_eq!((a[0].target, a[0].vertices.to_vec()), (0, vec![1]));
        assert_eq!(a[0].positions, vec![Vec3::new(0.0, 0.5, 0.0)]);
        // Second primitive keeps vertices 3..6 as 0..3: old vertex 4 is now 1.
        let b = &model.meshes[1].morphs;
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].vertices, vec![1]);
        // The shape itself is not moved (live weights start at 0).
        assert_eq!(model.meshes[1].positions[1], Vec3::new(4.0, 0.0, 0.0));
        validate_morphs(&model).unwrap();
    }

    fn minimal_skinned_glb() -> Vec<u8> {
        let mut bin = crate::model::triangle_bin(true); // 104 bytes (4-byte aligned)
        let png = crate::model::rgb_png_bytes();
        let png_offset = bin.len();
        bin.extend_from_slice(&png);
        let json = format!(
            r#"{{
  "asset":{{"version":"2.0"}},
  "scene":0,
  "scenes":[{{"nodes":[0]}}],
  "nodes":[{{"mesh":0,"skin":0,"children":[1]}},{{"name":"joint"}}],
  "skins":[{{"joints":[1]}}],
  "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"JOINTS_0":2,"WEIGHTS_0":3}},"indices":1,"material":0}}]}}],
  "materials":[{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}}}}}}],
  "textures":[{{"source":0}}],
  "images":[{{"bufferView":4,"mimeType":"image/png"}}],
  "accessors":[
    {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","max":[1,1,0],"min":[0,0,0]}},
    {{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}},
    {{"bufferView":2,"componentType":5121,"count":3,"type":"VEC4"}},
    {{"bufferView":3,"componentType":5126,"count":3,"type":"VEC4"}}
  ],
  "bufferViews":[
    {{"buffer":0,"byteOffset":0,"byteLength":36}},
    {{"buffer":0,"byteOffset":36,"byteLength":6}},
    {{"buffer":0,"byteOffset":44,"byteLength":12}},
    {{"buffer":0,"byteOffset":56,"byteLength":48}},
    {{"buffer":0,"byteOffset":{png_offset},"byteLength":{}}}
  ],
  "buffers":[{{"byteLength":{}}}]
}}"#,
            png.len(),
            bin.len()
        );
        crate::model::pack_glb(&json, &bin)
    }

    #[test]
    fn load_bytes_matches_file_for_skinned_glb() {
        let glb = minimal_skinned_glb();
        let dir = std::env::temp_dir().join(format!("engine-anim-bytes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("model.glb");
        std::fs::write(&path, &glb).expect("write glb");

        let from_file =
            AnimatedModel::load_with(&path, &dir, &EngineLimits::default()).expect("load file");
        let from_bytes = AnimatedModel::load_bytes(&glb).expect("load bytes");

        assert_eq!(
            from_bytes.skeleton.joint_names,
            from_file.skeleton.joint_names
        );
        assert_eq!(from_bytes.skeleton.parents, from_file.skeleton.parents);
        assert_eq!(from_bytes.bind_local, from_file.bind_local);
        assert_eq!(from_bytes.meshes.len(), from_file.meshes.len());
        assert_eq!(
            from_bytes.meshes[0].positions,
            from_file.meshes[0].positions
        );
        assert_eq!(from_bytes.meshes[0].joints, from_file.meshes[0].joints);
        assert_eq!(from_bytes.meshes[0].weights, from_file.meshes[0].weights);
        assert_eq!(from_bytes.meshes[0].indices, from_file.meshes[0].indices);
        assert_eq!(
            from_bytes.meshes[0]
                .albedo
                .as_ref()
                .map(|a| (a.width, a.height, a.rgba.as_ref())),
            from_file.meshes[0]
                .albedo
                .as_ref()
                .map(|a| (a.width, a.height, a.rgba.as_ref()))
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_bytes_enforces_limits_and_rejects_bad_input() {
        assert!(matches!(
            AnimatedModel::load_bytes(b"not a glb"),
            Err(EngineError::Model(_))
        ));

        let glb = minimal_skinned_glb();
        let tiny_buf = EngineLimits {
            max_gltf_buffer_bytes: 32,
            ..EngineLimits::default()
        };
        assert!(matches!(
            AnimatedModel::load_bytes_with(&glb, &tiny_buf),
            Err(EngineError::ResourceLimit(_))
        ));

        let no_tris = EngineLimits {
            max_model_triangles: 0,
            ..EngineLimits::default()
        };
        assert!(matches!(
            AnimatedModel::load_bytes_with(&glb, &no_tris),
            Err(EngineError::ResourceLimit(_))
        ));

        let ext_gltf =
            br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":4,"uri":"skin.bin"}]}"#;
        let err = AnimatedModel::load_bytes(ext_gltf).unwrap_err();
        assert!(
            matches!(err, EngineError::Model(ref msg) if msg.contains("skin.bin")),
            "expected clear external buffer URI error, got {err:?}"
        );
    }

    #[test]
    fn find_keyframe_matches_linear_scan() {
        let linear = |times: &[f32], time: f32| -> usize {
            let mut i = 0;
            while i + 1 < times.len() && times[i + 1] < time {
                i += 1;
            }
            i
        };
        let tracks: &[Vec<f32>] = &[
            // Uniform 30 fps
            (0..=60).map(|i| i as f32 / 30.0).collect(),
            // Uniform starting at non-zero offset
            (0..=25).map(|i| 0.5 + i as f32 * 0.1).collect(),
            // Strongly non-uniform / clustered keyframes
            vec![0.0, 0.01, 0.02, 0.03, 0.5, 0.51, 0.98, 0.99, 1.0, 4.0],
            // Duplicate timestamps
            vec![0.0, 0.25, 0.25, 0.5, 0.75, 0.75, 1.0],
            // Two-keyframe minimal track
            vec![0.0, 1.0],
        ];
        for times in tracks {
            let t0 = times[0];
            let t1 = *times.last().unwrap();
            for step in 1..200 {
                let u = step as f32 / 200.0;
                let time = t0 + (t1 - t0) * u;
                if time > t0 && time < t1 {
                    let expected = linear(times, time);
                    let got = find_keyframe(times, time);
                    assert_eq!(
                        got,
                        expected,
                        "mismatch at time={time} for track len={}",
                        times.len()
                    );
                }
            }
            // Exact interior knot times
            for &t in &times[1..times.len() - 1] {
                if t > t0 && t < t1 {
                    assert_eq!(find_keyframe(times, t), linear(times, t));
                }
            }
        }
    }

    #[test]
    fn cached_pose_matches_uncached_write_pose() {
        let skeleton = Skeleton {
            joint_names: vec!["root".into(), "child".into()],
            parents: vec![None, Some(0)],
            inverse_bind: vec![
                Mat4::IDENTITY,
                Mat4::from_translation(Vec3::new(0.0, -1.0, 0.0)),
            ],
            joint_node_indices: vec![0, 1],
            root_transforms: vec![Mat4::IDENTITY, Mat4::IDENTITY],
        };
        let make_clip = |name: &str, angle: f32| AnimationClip {
            name: name.into(),
            duration: 1.0,
            channels: vec![
                JointChannels {
                    translation: Some(Vec3Track {
                        times: vec![0.0, 0.3, 1.0].into(),
                        values: vec![
                            Vec3::ZERO,
                            Vec3::new(0.2, 0.1, 0.0),
                            Vec3::new(0.0, 0.0, 0.4),
                        ]
                        .into(),
                    }),
                    rotation: Some(QuatTrack {
                        times: vec![0.0, 0.5, 1.0].into(),
                        values: vec![Quat::IDENTITY, Quat::from_rotation_y(angle), Quat::IDENTITY]
                            .into(),
                    }),
                    scale: None,
                },
                JointChannels {
                    translation: Some(Vec3Track {
                        times: vec![0.0, 1.0].into(),
                        values: vec![Vec3::Y, Vec3::new(0.0, 1.2, 0.1)].into(),
                    }),
                    rotation: Some(QuatTrack {
                        times: vec![0.0, 0.25, 0.75, 1.0].into(),
                        values: vec![
                            Quat::IDENTITY,
                            Quat::from_rotation_x(angle * 0.5),
                            Quat::from_rotation_x(-angle * 0.5),
                            Quat::IDENTITY,
                        ]
                        .into(),
                    }),
                    scale: None,
                },
            ]
            .into(),
        };
        let model = Arc::new(AnimatedModel {
            meshes: Vec::new(),
            skeleton,
            bind_local: vec![
                (Vec3::ZERO, Quat::IDENTITY, Vec3::ONE),
                (Vec3::Y, Quat::IDENTITY, Vec3::ONE),
            ],
            clips: vec![make_clip("idle", 0.4), make_clip("walk", 1.1)],
            morph_targets: Vec::new(),
            colliders: vec![],
            cloth: None,
        });
        let mut anim = Animator::new(model).unwrap();
        anim.set_blend_time(0.3);
        let mut scratch_cached = PoseScratch::default();
        let mut scratch_uncached = PoseScratch::default();
        let mut out_cached = Vec::new();
        let mut out_uncached = Vec::new();

        for step in 0..8 {
            if step == 3 {
                anim.play("walk").unwrap();
            }
            anim.tick(0.11);
            // Prepare FK first (as foot IK does), then finalize.
            anim.prepare_fk(&mut scratch_cached);
            anim.finalize_pose(&mut scratch_cached);
            assert!(anim.is_pose_cached());

            anim.write_pose(&mut scratch_cached, &mut out_cached);
            anim.compute_pose_uncached(&mut scratch_uncached, &mut out_uncached);
            assert_eq!(out_cached.len(), out_uncached.len());
            for (a, b) in out_cached.iter().zip(&out_uncached) {
                assert!(
                    a.abs_diff_eq(*b, 1e-6),
                    "skin matrix mismatch at step {step}"
                );
            }
            for (a, b) in scratch_cached.global.iter().zip(&scratch_uncached.global) {
                assert!(
                    a.abs_diff_eq(*b, 1e-6),
                    "global matrix mismatch at step {step}"
                );
            }
        }

        // The pose is a part shared by reference (the frame's lists hold
        // it while a frame is drawn). Whoever holds one keeps it whole when
        // the next pose is made ...
        let held = anim.shared_skin_matrices().expect("a final pose");
        let before = held.as_ref().clone();
        anim.tick(0.11);
        anim.finalize_pose(&mut scratch_cached);
        let next = anim.shared_skin_matrices().expect("a final pose");
        assert_eq!(*held, before, "a pose somebody holds was written over");
        assert!(!Arc::ptr_eq(&held, &next) && *next != before);
        // ... and once nobody does, the next one is written in place.
        let part = Arc::as_ptr(&next);
        drop((held, next));
        anim.tick(0.11);
        anim.finalize_pose(&mut scratch_cached);
        let again = anim.shared_skin_matrices().expect("a final pose");
        assert_eq!(
            Arc::as_ptr(&again),
            part,
            "a pose nobody holds got a new part"
        );
    }
}
