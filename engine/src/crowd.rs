//! Crowds: hundreds or thousands of animated people for little cost.
//!
//! A crowd is one [`AnimatedModel`] and a list of agents. Far agents are
//! drawn instanced in one draw per mesh, posed on the GPU from the model's
//! idle and walk clips baked into a texture. The agents nearest the camera
//! (within [`CrowdProfile::near`]) become full animated characters, picked
//! up at exactly the pose and step they had, so nothing jumps when they
//! swap; walking away, they drop back into the crowd the same way.
//!
//! You move the agents (from your own simulation or navigation); the crowd
//! plays walk or idle to match each one's speed.
//!
//! ```no_run
//! # use engine::prelude::*;
//! # use std::sync::Arc;
//! # fn demo(world: &mut World, model: Arc<AnimatedModel>) -> EngineResult<()> {
//! let crowd = world.add_crowd(model, CrowdProfile::new("idle", "walk").walk_speed(1.3))?;
//! let agent = world.add_crowd_agent(crowd, Place::new(10.0, 0.0, 4.0))?;
//! // Every frame:
//! world.set_crowd_agent(crowd, agent, Place::new(10.5, 0.0, 4.0).with_yaw_deg(90.0), 1.3)?;
//! # Ok(()) }
//! ```

use crate::anim::{AnimatedModel, SkinMesh, MAX_JOINTS};
use crate::error::{EngineError, EngineResult};
use crate::mesh::MaterialMaps;
use crate::place::Place;
use crate::shared::Shared;
use crate::world::EntityId;
use glam::Vec3;
use std::sync::Arc;

/// Frames per second the clips are baked at (the GPU blends between them).
pub const CROWD_BAKE_FPS: f32 = 30.0;

/// How a crowd's agents are animated and when they become full characters.
#[derive(Clone, Debug)]
pub struct CrowdProfile {
    pub idle: String,
    pub walk: String,
    /// The speed the walk clip was authored at (plays faster or slower to
    /// match each agent, 0.5x..2x).
    pub walk_mps: f32,
    /// Agents closer than this become full characters.
    pub near_m: f32,
    /// At most this many full characters at once (the nearest win).
    pub max_near: usize,
    /// Agents beyond this are not drawn.
    pub far_m: f32,
    /// Agents within this distance cast shadows.
    pub shadow_m: f32,
    /// Seconds to cross-fade between idle and walk.
    pub blend_s: f32,
    /// Share of the triangles kept for far agents (1: the full mesh).
    pub far_detail: f32,
    /// A ready-made far model (Actors' "Crowd" level exported, say) with the
    /// same skeleton; replaces the automatic simplification.
    pub far_model: Option<Arc<AnimatedModel>>,
    /// The automatic far model, simplified ahead of time
    /// ([`FarModel::simplify`], on any thread) instead of in `add_crowd`.
    pub far_simplified: Option<FarModel>,
    /// Extra clips an agent can hold instead of idle and walk (sitting,
    /// hands up, ...): see [`crate::world::World::set_crowd_agent_pose`].
    pub poses: Vec<String>,
    /// Whether they make way for the player (see
    /// [`CrowdProfile::making_way`]).
    pub makes_way: bool,
    /// The poses that end: played once from the top, then held as they end
    /// (see [`CrowdProfile::played_once`]).
    pub once: Vec<String>,
}

impl CrowdProfile {
    pub fn new(idle: impl Into<String>, walk: impl Into<String>) -> Self {
        Self {
            idle: idle.into(),
            walk: walk.into(),
            walk_mps: 1.4,
            near_m: 18.0,
            max_near: 24,
            far_m: 500.0,
            shadow_m: 60.0,
            blend_s: 0.2,
            far_detail: 0.05,
            far_model: None,
            far_simplified: None,
            poses: Vec::new(),
            makes_way: false,
            once: Vec::new(),
        }
    }

    /// Clips agents can be put in by name with
    /// [`crate::world::World::set_crowd_agent_pose`] (looping; they still
    /// move with their place). Baked with idle and walk, so a pose costs
    /// its clip's frames and nothing per agent.
    pub fn poses<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Self {
        self.poses = names.into_iter().map(Into::into).collect();
        self
    }

    /// Which of the poses are done once and then held (sitting down, getting
    /// up). Without it a pose goes round, and an agent that keeps it a frame
    /// too long is back where it began for that frame.
    pub fn played_once<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Self {
        self.once = names.into_iter().map(Into::into).collect();
        self
    }

    /// They make way for the character named with
    /// [`crate::world::World::set_crowds_make_way`]: who walks steps round
    /// it, beside the place you give them, and comes back to that place
    /// afterwards; the nearest have a body, so it can't walk through them.
    /// Off by default: herds and cats flee in ways of their own.
    pub fn making_way(mut self) -> Self {
        self.makes_way = true;
        self
    }

    /// Keep this share of the triangles far away (0.01..=1, 0.05 default).
    pub fn far_detail(mut self, fraction: f32) -> Self {
        self.far_detail = fraction;
        self
    }

    /// Draw far agents with this model (same skeleton) instead of a
    /// simplified copy.
    pub fn far_model(mut self, model: Arc<AnimatedModel>) -> Self {
        self.far_model = Some(model);
        self
    }

    /// Draw far agents with this simplification of the model, made ahead
    /// of time ([`FarModel::simplify`]): simplifying takes tens of
    /// milliseconds, too long for a frame of play, so make it on a loading
    /// thread and add the crowd when it is needed.
    pub fn far_simplified(mut self, far: FarModel) -> Self {
        self.far_simplified = Some(far);
        self
    }

    pub fn walk_speed(mut self, mps: f32) -> Self {
        self.walk_mps = mps;
        self
    }

    /// Full characters within `metres`, at most `max` of them (0: never).
    pub fn near(mut self, metres: f32, max: usize) -> Self {
        self.near_m = metres;
        self.max_near = max;
        self
    }

    pub fn far(mut self, metres: f32) -> Self {
        self.far_m = metres;
        self
    }

    pub fn shadows_within(mut self, metres: f32) -> Self {
        self.shadow_m = metres;
        self
    }

    /// The model's clip index for idle, walk, then each pose.
    pub fn validate(&self, model: &AnimatedModel) -> EngineResult<Vec<usize>> {
        let bad = |m: String| Err(EngineError::InvalidValue(m));
        let ok = |v: f32| v.is_finite() && v >= 0.0;
        if !ok(self.near_m) || !ok(self.far_m) || !ok(self.shadow_m) || !ok(self.blend_s) {
            return bad("crowd distances and blend must be finite and >= 0".into());
        }
        if !self.walk_mps.is_finite() || self.walk_mps <= 0.0 {
            return bad("crowd walk speed must be > 0".into());
        }
        if !self.far_detail.is_finite() || !(0.01..=1.0).contains(&self.far_detail) {
            return bad("crowd far detail must be within 0.01..=1".into());
        }
        if let Some(far) = &self.far_model {
            if far.skeleton.joint_names != model.skeleton.joint_names {
                return bad("crowd far model needs the same skeleton as the model".into());
            }
        }
        if let Some(far) = &self.far_simplified {
            let meshes = model.meshes.len();
            if far.model.skeleton.joint_names != model.skeleton.joint_names
                || far.source.iter().any(|&s| s >= meshes)
            {
                return bad("crowd far model was simplified from another model".into());
            }
        }
        if model.skeleton.joint_names.len() > MAX_JOINTS {
            return bad(format!("crowd model has more than {MAX_JOINTS} joints"));
        }
        if let Some(c) = self.once.iter().find(|c| !self.poses.contains(c)) {
            return bad(format!("crowd plays {c:?} once, but it is no pose of it"));
        }
        let find = |name: &str| model.clips.iter().position(|c| c.name == name);
        let names = [&self.idle, &self.walk].into_iter().chain(&self.poses);
        names
            .map(|name| {
                find(name).ok_or_else(|| {
                    EngineError::InvalidValue(format!(
                        "crowd model needs clip {name:?} (it has {:?})",
                        model.clip_names().collect::<Vec<_>>()
                    ))
                })
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CrowdId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CrowdAgentId(pub u32);

/// Which of the crowd's clips: 0 idle, 1 walk, then the poses.
/// The most agents that become full characters in one frame, over all crowds.
pub const NEAR_PER_TICK: usize = 2;
pub(crate) const IDLE: usize = 0;
pub(crate) const WALK: usize = 1;
pub(crate) const POSES: usize = 2;

/// The clip being faded out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AgentFade {
    pub clip: usize,
    pub time: f32,
    pub rate: f32,
    pub elapsed: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct CrowdAgent {
    pub place: Place,
    pub speed: f32,
    pub clip: usize,
    pub time: f32,
    pub fade: Option<AgentFade>,
    /// The full character standing in while near.
    pub near: Option<EntityId>,
    /// Held in this clip (an index into the crowd's clips, from
    /// [`POSES`]) instead of idle or walk.
    pub pose: Option<usize>,
    /// How they make way for the player; `place` and `speed` are then how
    /// they really walk.
    pub way: crate::crowd_way::Way,
    /// The place and the speed the game gave.
    pub given: (Place, f32),
}

impl CrowdAgent {
    /// The clip it should play: its pose, else walk or idle by its speed.
    pub fn wanted_clip(&self) -> usize {
        match self.pose {
            Some(p) => p,
            None if self.speed > 0.05 => WALK,
            None => IDLE,
        }
    }

    pub fn rate(&self, kind: &CrowdKind) -> f32 {
        if self.clip == WALK {
            (kind.feet.walk_speed(self) / kind.profile.walk_mps).clamp(0.5, 2.0)
        } else {
            kind.feet.pose_rate(self)
        }
    }
}

/// A four-legged rig already places its own feet. The default crowd's
/// two-foot IK would pick just the hind legs on some animal skeletons.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Feet {
    Standard,
    Four { run: Option<(usize, f32)> },
}

impl Feet {
    pub fn pose_rate(self, a: &CrowdAgent) -> f32 {
        if let Self::Four {
            run: Some((clip, speed)),
        } = self
        {
            if a.clip == clip {
                // Small ones swing their legs faster than large ones.
                return (a.speed / (speed * a.place.scale)).clamp(0.35, 1.8);
            }
        }
        1.
    }

    /// Its speed in the walk clip's own metres: a beast half as large takes
    /// twice the steps over the same ground.
    pub fn walk_speed(self, a: &CrowdAgent) -> f32 {
        match self {
            Self::Four { .. } => a.speed / a.place.scale.max(1e-3),
            Self::Standard => a.speed,
        }
    }

    pub fn needs_ik(self, a: &CrowdAgent) -> bool {
        matches!(self, Self::Standard) && a.pose.is_none()
    }
}

/// What a crowd is made of. It is fixed when the crowd is made, so the
/// world and a frame's lists share one copy.
#[derive(Debug)]
pub(crate) struct CrowdKind {
    pub feet: Feet,
    pub model: Arc<AnimatedModel>,
    pub profile: CrowdProfile,
    /// Model clip index for idle, walk and each pose (see [`POSES`]).
    pub clips: Vec<usize>,
    /// The simplified (or given) model drawn far away.
    pub far: Option<Arc<AnimatedModel>>,
    /// For each mesh of a simplified `far` model, the mesh of `model` whose
    /// maps it is drawn with (empty: a given far model carries its own).
    pub far_source: Vec<usize>,
}

impl CrowdKind {
    pub fn duration(&self, clip: usize) -> f32 {
        self.model.clips[self.clips[clip]].duration.max(1e-3)
    }

    /// Whether a clip ends and is held, instead of going round.
    pub fn once(&self, clip: usize) -> bool {
        clip >= POSES
            && self
                .profile
                .once
                .contains(&self.profile.poses[clip - POSES])
    }

    /// Where in a clip an agent is that has played it for `time`.
    fn at(&self, clip: usize, time: f32) -> f32 {
        let d = self.duration(clip);
        if self.once(clip) {
            time.min(d)
        } else {
            time.rem_euclid(d)
        }
    }
}

#[derive(Debug)]
pub(crate) struct Crowd {
    pub kind: Arc<CrowdKind>,
    pub agents: Vec<Option<CrowdAgent>>,
}

impl CrowdKind {
    /// The name of one of the crowd's clips.
    pub fn clip_name(&self, clip: usize) -> &str {
        &self.model.clips[self.clips[clip]].name
    }
}

impl std::ops::Deref for Crowd {
    type Target = CrowdKind;
    fn deref(&self) -> &CrowdKind {
        &self.kind
    }
}

/// One crowd as a frame draws it: its kind, shared, and a copy of its
/// agents as they stood when the frame's lists were filled.
#[derive(Debug)]
pub(crate) struct CrowdFrame {
    pub id: CrowdId,
    pub kind: Arc<CrowdKind>,
    pub agents: Vec<Option<CrowdAgent>>,
}

impl std::ops::Deref for CrowdFrame {
    type Target = CrowdKind;
    fn deref(&self) -> &CrowdKind {
        &self.kind
    }
}

impl CrowdFrame {
    /// Refill `frames` from `crowds`, keeping what is already allocated.
    pub fn fill<'a>(frames: &mut Vec<Self>, crowds: impl Iterator<Item = (CrowdId, &'a Crowd)>) {
        let mut n = 0;
        for (id, crowd) in crowds {
            match frames.get_mut(n) {
                Some(f) => {
                    f.id = id;
                    if !Arc::ptr_eq(&f.kind, &crowd.kind) {
                        f.kind = Arc::clone(&crowd.kind);
                    }
                    f.agents.clone_from(&crowd.agents);
                }
                None => frames.push(Self {
                    id,
                    kind: Arc::clone(&crowd.kind),
                    agents: crowd.agents.clone(),
                }),
            }
            n += 1;
        }
        frames.truncate(n);
    }
}

impl Crowd {
    pub fn new(kind: CrowdKind) -> Self {
        Self {
            kind: Arc::new(kind),
            agents: Vec::new(),
        }
    }

    /// Advance a far agent's clips by `dt`.
    #[cfg(test)]
    pub fn advance(&self, a: &mut CrowdAgent, dt: f32) {
        advance(&self.kind, a, dt);
    }
}

/// Advance a far agent: its pose, else walk or idle by its speed,
/// cross-fading on a change.
pub(crate) fn advance(kind: &CrowdKind, a: &mut CrowdAgent, dt: f32) {
    let p = &kind.profile;
    let want = a.wanted_clip();
    if want != a.clip {
        a.fade = (p.blend_s > 0.0).then_some(AgentFade {
            clip: a.clip,
            time: a.time,
            rate: a.rate(kind),
            elapsed: 0.0,
        });
        a.clip = want;
        // Start the new clip from the top, like a character's animator.
        a.time = 0.0;
    }
    if let Some(f) = a.fade.as_mut() {
        f.elapsed += dt;
        f.time = kind.at(f.clip, f.time + dt * f.rate);
        if f.elapsed >= p.blend_s {
            a.fade = None;
        }
    }
    a.time = kind.at(a.clip, a.time + dt * a.rate(kind));
}

/// One far agent as the GPU draws it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CrowdInstance {
    pub place: Place,
    /// (clip, time) now and the clip fading out with its weight.
    pub clip: usize,
    pub time: f32,
    pub fade: Option<(usize, f32, f32)>,
}

impl CrowdInstance {
    pub fn of(c: &CrowdKind, a: &CrowdAgent) -> Self {
        let fade = a.fade.map(|f| {
            let t = crate::ease::ease(f.elapsed / c.profile.blend_s.max(1e-6));
            // The animator's smoothstep: the old clip's weight.
            (f.clip, f.time, 1.0 - t)
        });
        Self {
            place: a.place,
            clip: a.clip,
            time: a.time,
            fade,
        }
    }
}

/// A start phase for agent `i`, so a crowd does not step in lockstep.
pub(crate) fn spread(i: u32) -> f32 {
    let mut x = i.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    (x & 0xFFFF) as f32 / 65_536.0
}

/// `mesh` with about `fraction` of its triangles (at least a few), for
/// drawing far away: meshoptimizer's edge collapse, then unused vertices
/// dropped. Tiny parts (eyes, lashes, teeth) vanish at crowd distance, so
/// meshes under `min_size_m` across are left out (None).
fn simplify_skin_mesh(mesh: &SkinMesh, fraction: f32, min_size_m: f32) -> Option<SkinMesh> {
    let (lo, hi) = mesh.positions.iter().fold(
        (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)),
        |(lo, hi), p| (lo.min(*p), hi.max(*p)),
    );
    if mesh.indices.len() < 3 || (hi - lo).max_element() < min_size_m {
        return None;
    }
    let target = ((mesh.indices.len() / 3) as f32 * fraction).max(16.0) as usize * 3;
    let bytes: &[u8] = bytemuck::cast_slice(&mesh.positions);
    let adapter = meshopt::VertexDataAdapter::new(bytes, 12, 0).ok()?;
    let indices = crate::mesh::lod_indices(
        &mesh.indices,
        &adapter,
        target,
        0.012,
        mesh.albedo.as_ref(),
        Some(&mesh.maps),
    );
    if indices.is_empty() {
        return None;
    }
    // Old vertex -> new, in first-use order (u32::MAX: unused).
    let mut remap = vec![u32::MAX; mesh.positions.len()];
    let mut order: Vec<usize> = Vec::new();
    for &i in &indices {
        if remap[i as usize] == u32::MAX {
            remap[i as usize] = order.len() as u32;
            order.push(i as usize);
        }
    }
    fn take<T: Copy>(order: &[usize], v: &[T]) -> Shared<T> {
        order.iter().map(|&i| v[i]).collect()
    }
    Some(SkinMesh {
        material: mesh.material.clone(),
        positions: take(&order, &mesh.positions),
        normals: take(&order, &mesh.normals),
        colors: take(&order, &mesh.colors.read()),
        uvs: if mesh.uvs.len() == mesh.positions.len() {
            take(&order, &mesh.uvs.read())
        } else {
            Shared::default()
        },
        joints: take(&order, &mesh.joints),
        weights: take(&order, &mesh.weights),
        indices: indices.iter().map(|i| remap[*i as usize]).collect(),
        double_sided: mesh.double_sided,
        // No copy of the maps: the far mesh is drawn with its source mesh's
        // (see `Crowd::far_source`), on the GPU too.
        albedo: None,
        maps: MaterialMaps {
            normal: None,
            orm: None,
            emissive: None,
            normal_scale: mesh.maps.normal_scale,
            normal_uv: mesh.maps.normal_uv,
            occlusion_strength: mesh.maps.occlusion_strength,
            emissive_factor: mesh.maps.emissive_factor,
            roughness: mesh.maps.roughness,
            metallic: mesh.maps.metallic,
            triplanar: mesh.maps.triplanar,
            triplanar_offset: mesh.maps.triplanar_offset,
            close_detail: mesh.maps.close_detail,
            breakup: mesh.maps.breakup,
            look: mesh.maps.look,
            relief: mesh.maps.relief,
            growth: mesh.maps.growth,
            sheds_snow: true,
            rock_beds: None,
        },
        // Too far to see a face move.
        morphs: Vec::new(),
        push: Default::default(),
    })
}

/// A copy of `model` simplified for crowd distance (see
/// [`simplify_skin_mesh`]), and for each of its meshes the index of the
/// mesh of `model` it was made from (whose maps it is drawn with).
/// A crowd's far model simplified ahead of time, on any thread: give it to
/// [`CrowdProfile::far_simplified`]. Drawn with the maps of the model it was
/// simplified from (it holds no copy of them).
#[derive(Clone, Debug)]
pub struct FarModel {
    pub(crate) model: Arc<AnimatedModel>,
    pub(crate) source: Vec<usize>,
}

impl FarModel {
    /// Aim for `fraction` of `model`'s triangles (0.01..=1), as
    /// [`CrowdProfile::far_detail`] does when the crowd is added.
    /// Texture seams and the allowed geometric error can keep more.
    pub fn simplify(model: &AnimatedModel, fraction: f32) -> Self {
        let (far, source) = far_model(model, fraction.clamp(0.01, 1.0));
        Self {
            model: Arc::new(far),
            source,
        }
    }

    /// Triangles kept.
    pub fn triangles(&self) -> usize {
        self.model.meshes.iter().map(|m| m.indices.len() / 3).sum()
    }
}

pub(crate) fn far_model(model: &AnimatedModel, fraction: f32) -> (AnimatedModel, Vec<usize>) {
    // Parts smaller than 6 cm (eyes, teeth, lashes) can't be seen from afar.
    let (meshes, source): (Vec<SkinMesh>, Vec<usize>) = model
        .meshes
        .iter()
        .enumerate()
        .filter_map(|(i, m)| simplify_skin_mesh(m, fraction, 0.06).map(|f| (f, i)))
        .unzip();
    let far = AnimatedModel {
        skeleton: model.skeleton.clone(),
        meshes,
        clips: Vec::new(),
        bind_local: model.bind_local.clone(),
        morph_targets: Vec::new(),
        colliders: vec![],
        cloth: None,
    };
    (far, source)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn far_props_and_skins_keep_separate_tiles_of_a_texture() {
        // Each square has its own four corners. Coincident edges in space
        // are separated in the texture, just like the islands of a hide.
        let mut prop = crate::mesh::Mesh::new();
        for tile in 0..144 {
            let x = (tile % 12) as f32;
            let y = (tile / 12) as f32;
            let face = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]].map(|[u, v]| {
                let p = prop.add_point((x + u, y + v, 0.)).unwrap();
                prop.set_point_normal(p, Vec3::Z).unwrap();
                prop.set_point_uv(p, [(tile as f32 + 0.25 + 0.5 * u) / 144., v])
                    .unwrap();
                p
            });
            prop.add_face(&face).unwrap();
        }
        let map = crate::mesh::AlbedoMap {
            width: 288,
            height: 1,
            rgba: vec![255; 288 * 4].into(),
        };
        let check = |indices: &[u32], uvs: &[[f32; 2]]| {
            assert!(!indices.is_empty());
            for triangle in indices.chunks_exact(3) {
                let tile = |i: u32| (uvs[i as usize][0] * 144.).floor() as u32;
                assert!(triangle.iter().all(|&i| tile(i) == tile(triangle[0])));
            }
        };
        let plain = prop.simplified(0.05).build();
        prop.set_albedo_map(map.clone()).unwrap();
        let far = prop.simplified(0.05).build();
        assert!(
            plain.positions.len() < far.positions.len(),
            "exercise the fallback"
        );
        check(&far.indices, &far.uvs);

        // Even a skin that has only a normal map depends on the same UVs.
        let full = prop.build();
        let count = full.positions.len();
        let skin = SkinMesh {
            positions: full.positions.into(),
            normals: full.normals.into(),
            colors: full.colors.into(),
            uvs: full.uvs.into(),
            indices: full.indices.into(),
            joints: vec![[0; 4]; count].into(),
            weights: vec![[1., 0., 0., 0.]; count].into(),
            double_sided: false,
            albedo: None,
            maps: MaterialMaps {
                normal: Some(map),
                ..Default::default()
            },
            morphs: vec![],
            material: String::new(),
            push: Default::default(),
        };
        let reduced = simplify_skin_mesh(&skin, 0.05, 0.).unwrap();
        check(&reduced.indices, &reduced.uvs);
    }

    fn character() -> AnimatedModel {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../examples/model_viewer/assets/character.glb"
        );
        let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples");
        AnimatedModel::load_with(path, examples, &crate::limits::EngineLimits::default()).unwrap()
    }

    #[test]
    #[ignore = "full"]
    fn far_model_is_a_small_fraction_of_the_character() {
        let model = character();
        let verts = |m: &AnimatedModel| m.meshes.iter().map(|m| m.positions.len()).sum::<usize>();
        let tris = |m: &AnimatedModel| m.meshes.iter().map(|m| m.indices.len() / 3).sum::<usize>();
        let (far, source) = far_model(&model, 0.05);
        println!(
            "full {} verts {} tris {} meshes; far {} verts {} tris {} meshes",
            verts(&model),
            tris(&model),
            model.meshes.len(),
            verts(&far),
            tris(&far),
            far.meshes.len()
        );
        assert!(verts(&far) * 8 < verts(&model));
        assert!(far.meshes.len() >= 3, "body, clothes and hair stay");
        for m in &far.meshes {
            assert!(m.indices.iter().all(|i| (*i as usize) < m.positions.len()));
        }
        // The far meshes hold no maps of their own: each is drawn with the
        // maps of the mesh it was made from.
        assert_eq!(source.len(), far.meshes.len());
        for (m, &s) in far.meshes.iter().zip(&source) {
            assert!(m.albedo.is_none() && m.maps.normal.is_none() && m.maps.orm.is_none());
            assert!(s < model.meshes.len());
        }
        assert!(
            source.iter().any(|&s| model.meshes[s].albedo.is_some()),
            "the test character is textured"
        );
    }

    #[test]
    fn four_feet_have_one_solver_and_slow_with_the_run() {
        let feet = Feet::Four {
            run: Some((POSES, 4.0)),
        };
        let mut a = CrowdAgent {
            place: Place {
                scale: 1.5,
                ..Place::default()
            },
            speed: 3.,
            clip: IDLE,
            time: 0.,
            fade: None,
            near: None,
            pose: None,
            way: Default::default(),
            given: (Place::default(), 0.0),
        };
        assert!(Feet::Standard.needs_ik(&a));
        assert!(!feet.needs_ik(&a));
        assert_eq!(feet.pose_rate(&a), 1.);
        a.pose = Some(POSES);
        a.clip = POSES;
        assert_eq!(feet.pose_rate(&a), 0.5);
        assert_eq!(Feet::Standard.pose_rate(&a), 1.);
    }

    #[test]
    #[ignore = "full"]
    fn far_agents_switch_clips_with_a_fade() {
        let model = Arc::new(character());
        let profile = CrowdProfile::new("idle", "walk");
        let clips = profile.validate(&model).unwrap();
        let crowd = Crowd::new(CrowdKind {
            feet: Feet::Standard,
            model,
            profile,
            clips,
            far: None,
            far_source: Vec::new(),
        });
        let mut a = CrowdAgent {
            place: Place::default(),
            speed: 0.0,
            clip: IDLE,
            time: 0.3,
            fade: None,
            near: None,
            pose: None,
            way: Default::default(),
            given: (Place::default(), 0.0),
        };
        crowd.advance(&mut a, 0.1);
        assert_eq!(a.clip, IDLE);
        a.speed = 1.4;
        crowd.advance(&mut a, 0.05);
        assert_eq!(a.clip, WALK);
        let i = CrowdInstance::of(&crowd, &a);
        let (_, _, w) = i.fade.unwrap();
        assert!(w > 0.5 && w < 1.0, "old clip still mostly there: {w}");
        crowd.advance(&mut a, 0.3);
        assert!(a.fade.is_none());
    }
}
