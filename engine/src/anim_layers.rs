//! Animation layers: clips played over the base pose on some joints only
//! (a sword swing on the upper body while the legs keep running) or added on
//! top of it (a flinch, a breath). Unreal calls these layered blends per
//! bone, additive animations and montage slots.
//!
//! ```ignore
//! // A swing on the arms and chest; the legs keep the run going.
//! world.play_layer(hero, "upper", "sword attack", LayerPlay::once().upper_body())?;
//! // A flinch added to whatever the body is doing, at 60 %.
//! world.play_layer(hero, "hit", "hit react", LayerPlay::once().additive().weight(0.6))?;
//! ```
//!
//! A layer has a name (its slot). Playing a clip on a slot that already
//! plays one fades the old one out while the new one fades in. Layers are
//! applied in the order they were started, after the base clips' cross-fade
//! and before foot IK, so planted feet stay planted.

use crate::anim::{sample_locals, Animator, Skeleton};
use crate::ease::ease as smooth;
use crate::error::{EngineError, EngineResult};
use glam::{Quat, Vec3};

/// How a layer's clip combines with the pose under it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LayerBlend {
    /// The layer's joints take the clip's pose (by the layer's weight).
    #[default]
    Override,
    /// The clip's motion away from its first frame is added to the pose
    /// under it: a flinch or a recoil that works on any stance.
    Additive,
}

/// How to play a clip on a layer: once or looped, which joints, how it
/// combines, how fast it fades. Build with [`LayerPlay::once`] or
/// [`LayerPlay::looped`] and the builder methods.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerPlay {
    pub looping: bool,
    /// For a clip played once: keep its last frame until the layer is
    /// stopped (a spell held ready), instead of fading out at the end.
    pub hold: bool,
    /// Playback speed (1 = as authored).
    pub speed: f32,
    /// Strength, 0..1.
    pub weight: f32,
    /// Seconds to fade in, and to fade out at the end or when stopped.
    pub fade_in: f32,
    pub fade_out: f32,
    pub blend: LayerBlend,
    /// Which joints the layer moves.
    pub mask: LayerMask,
    /// How fast the fade in may throw a joint over (m/s): a clip that starts
    /// far from the pose now takes longer than `fade_in`, up to
    /// [`LONGEST_FADE_S`].
    pub most_mps: Option<f32>,
}

/// The longest a fade in grows by [`LayerPlay::no_faster_than`], seconds.
pub const LONGEST_FADE_S: f32 = 0.5;

/// The joints a layer moves. Empty (the default) is the whole body.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LayerMask {
    /// Everything from the spine up (found from the legs, so it works on
    /// UE, Mixamo and Blender rigs).
    pub upper_body: bool,
    /// These joints and every joint below them.
    pub from: Vec<String>,
    /// These joints and everything below them are left out.
    pub without: Vec<String>,
    /// The first `ramp` joints below each mask root take the layer only in
    /// part (a third, two thirds, ...), so the turn of the spine is shared
    /// between the layer and the pose under it. Default 0; 2 for
    /// [`LayerPlay::upper_body`].
    pub ramp: u32,
}

impl LayerPlay {
    /// Play the clip once; the layer fades out as it ends.
    pub fn once() -> Self {
        Self {
            looping: false,
            hold: false,
            speed: 1.0,
            weight: 1.0,
            fade_in: 0.15,
            fade_out: 0.2,
            blend: LayerBlend::Override,
            mask: LayerMask::default(),
            most_mps: None,
        }
    }

    /// Loop the clip until the layer is stopped (carrying a torch, aiming).
    pub fn looped() -> Self {
        Self {
            looping: true,
            ..Self::once()
        }
    }

    /// Keep the last frame of a clip played once until the layer is stopped.
    pub fn hold(mut self) -> Self {
        self.hold = true;
        self
    }

    pub fn speed(mut self, speed: f32) -> Self {
        self.speed = speed;
        self
    }

    pub fn weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }

    /// Fade in and out over `seconds`.
    pub fn fade(mut self, seconds: f32) -> Self {
        self.fade_in = seconds;
        self.fade_out = seconds;
        self
    }

    pub fn fade_in(mut self, seconds: f32) -> Self {
        self.fade_in = seconds;
        self
    }

    pub fn fade_out(mut self, seconds: f32) -> Self {
        self.fade_out = seconds;
        self
    }

    /// Take the body over at no more than about `mps` metres a second. A blow
    /// that cuts the last one short can start two metres from where a foot
    /// is; in a fixed 0.1 s that is a snap, and near poses still fade in
    /// `fade_in` seconds.
    pub fn no_faster_than(mut self, mps: f32) -> Self {
        self.most_mps = Some(mps);
        self
    }

    /// Add the clip's motion to the pose instead of replacing it.
    pub fn additive(mut self) -> Self {
        self.blend = LayerBlend::Additive;
        self
    }

    /// Only the spine, arms and head; the hips and legs keep the pose under
    /// the layer. The lower spine shares the turn (see [`LayerMask::ramp`]).
    pub fn upper_body(mut self) -> Self {
        self.mask.upper_body = true;
        self.mask.ramp = 2;
        self
    }

    /// Only `joint` and the joints below it (can be called again to add more).
    pub fn from_joint(mut self, joint: impl Into<String>) -> Self {
        self.mask.from.push(joint.into());
        self
    }

    /// Leave `joint` and the joints below it alone.
    pub fn without(mut self, joint: impl Into<String>) -> Self {
        self.mask.without.push(joint.into());
        self
    }

    /// How many joints below each mask root blend in gradually.
    pub fn ramp(mut self, joints: u32) -> Self {
        self.mask.ramp = joints;
        self
    }

    pub(crate) fn validate(&self) -> EngineResult<()> {
        let ok = |v: f32| v.is_finite() && v >= 0.0;
        if !(ok(self.speed) && ok(self.fade_in) && ok(self.fade_out)) {
            return Err(EngineError::InvalidValue(
                "layer speed and fades must be finite and >= 0".into(),
            ));
        }
        if self.most_mps.is_some_and(|v| !(v.is_finite() && v > 0.0)) {
            return Err(EngineError::InvalidValue(
                "a layer's no_faster_than must be > 0 m/s".into(),
            ));
        }
        if !(self.weight.is_finite() && (0.0..=1.0).contains(&self.weight)) {
            return Err(EngineError::InvalidValue(format!(
                "layer weight must be 0..1, got {}",
                self.weight
            )));
        }
        Ok(())
    }
}

impl LayerMask {
    /// Weight of every joint (0 = untouched, 1 = fully the layer's).
    pub(crate) fn resolve(&self, skeleton: &Skeleton) -> EngineResult<Vec<f32>> {
        let n = skeleton.joint_names.len();
        let find = |name: &str| {
            skeleton.joint_index(name).ok_or_else(|| {
                EngineError::InvalidValue(format!("layer mask: no joint called {name:?}"))
            })
        };
        let mut roots = Vec::new();
        if self.upper_body {
            roots.push(upper_body_root(skeleton).ok_or_else(|| {
                EngineError::InvalidValue(
                    "layer mask: can't find the upper body (no legs or spine by name)".into(),
                )
            })?);
        }
        for name in &self.from {
            roots.push(find(name)?);
        }
        // Depth below the nearest mask root, per joint (parents come first).
        let mut depth: Vec<Option<u32>> = vec![None; n];
        if roots.is_empty() {
            for (i, p) in skeleton.parents.iter().enumerate() {
                depth[i] = Some(p.and_then(|p| depth[p]).map_or(0, |d| d + 1));
            }
        } else {
            for i in 0..n {
                depth[i] = if roots.contains(&i) {
                    Some(0)
                } else {
                    skeleton.parents[i].and_then(|p| depth[p]).map(|d| d + 1)
                };
            }
        }
        let mut cut = vec![false; n];
        for name in &self.without {
            cut[find(name)?] = true;
        }
        for i in 0..n {
            if let Some(p) = skeleton.parents[i] {
                cut[i] |= cut[p];
            }
        }
        let ramp = if roots.is_empty() { 0 } else { self.ramp };
        Ok((0..n)
            .map(|i| match depth[i] {
                Some(_) if cut[i] => 0.0,
                Some(d) if d < ramp => (d + 1) as f32 / (ramp + 1) as f32,
                Some(_) => 1.0,
                None => 0.0,
            })
            .collect())
    }
}

/// The first joint of the spine: the child of the hips (the legs' common
/// parent) with the most joints below it that is not a leg; by name when
/// the legs can't be found.
fn upper_body_root(skeleton: &Skeleton) -> Option<usize> {
    if let Some(legs) = skeleton.find_legs() {
        let hips = skeleton.parents[legs[0].thigh];
        if hips.is_some() && hips == skeleton.parents[legs[1].thigh] {
            let n = skeleton.joint_names.len();
            let mut below = vec![0usize; n];
            for i in (0..n).rev() {
                if let Some(p) = skeleton.parents[i] {
                    below[p] += below[i] + 1;
                }
            }
            let thighs = [legs[0].thigh, legs[1].thigh];
            if let Some(best) = (0..n)
                .filter(|&i| skeleton.parents[i] == hips && !thighs.contains(&i))
                .max_by_key(|&i| below[i])
            {
                return Some(best);
            }
        }
    }
    [
        "spine_01",
        "spine01",
        "spine",
        "spine1",
        "mixamorig:spine",
        "spine.001",
    ]
    .iter()
    .find_map(|n| skeleton.joint_index(n))
}

/// A clip playing on a layer.
#[derive(Clone, Debug)]
pub(crate) struct ActiveLayer {
    pub name: String,
    pub clip: usize,
    pub time: f32,
    /// Counts up per layer started on the animator, for clip events.
    pub serial: u64,
    play: LayerPlay,
    joints: Vec<f32>,
    /// For additive layers: the clip's first frame.
    reference: Vec<(Vec3, Quat, Vec3)>,
    /// Seconds since it started (for the fade in).
    age: f32,
    /// Fading out: (seconds so far, seconds in all, weight when it began).
    out: Option<(f32, f32, f32)>,
    /// Weight of the joints outside the mask (0 = they keep the pose under
    /// the layer, 1 = the whole body plays it), see `AnimGraph::overlay`.
    pub rest: f32,
}

impl ActiveLayer {
    /// The layer's strength now (fades and weight).
    pub fn strength(&self) -> f32 {
        let fade_in = if self.play.fade_in > 0.0 {
            smooth(self.age / self.play.fade_in)
        } else {
            1.0
        };
        let env = match self.out {
            Some((t, d, from)) => from * (1.0 - smooth(t / d.max(1e-6))),
            None => fade_in,
        };
        env * self.play.weight
    }

    pub fn fading_out(&self) -> bool {
        self.out.is_some()
    }

    fn start_fade_out(&mut self, seconds: f32) {
        if self.out.is_none() {
            let w = self.strength() / self.play.weight.max(1e-6);
            self.out = Some((0.0, seconds.max(1e-4), w));
        }
    }

    /// Advance; false once it has faded out.
    fn tick(&mut self, dt: f32, duration: f32) -> bool {
        self.age += dt;
        self.time += dt * self.play.speed;
        if let Some((t, d, _)) = self.out.as_mut() {
            *t += dt;
            if duration > 0.0 {
                self.time = if self.play.looping {
                    self.time.rem_euclid(duration)
                } else {
                    self.time.min(duration)
                };
            }
            return *t < *d;
        }
        if duration > 0.0 {
            if self.play.looping {
                self.time = self.time.rem_euclid(duration);
            } else {
                self.time = self.time.min(duration);
                let left = (duration - self.time) / self.play.speed.max(1e-6);
                let fade = self.play.fade_out;
                if !self.play.hold && left <= fade {
                    // Timed so the fade ends with the clip.
                    let from = self.strength() / self.play.weight.max(1e-6);
                    self.out = Some((fade - left, fade.max(1e-4), from));
                }
            }
        }
        true
    }
}

/// Most layers playing at once on one character (old fading ones go first).
pub const MAX_LAYERS: usize = 8;

impl Animator {
    /// Play `clip` on the layer called `layer` (see [`LayerPlay`]). A clip
    /// already playing there fades out as this one fades in.
    pub fn play_layer(&mut self, layer: &str, clip: &str, play: LayerPlay) -> EngineResult<()> {
        play.validate()?;
        let model = self.model().clone();
        let index = model
            .clips
            .iter()
            .position(|c| c.name == clip)
            .ok_or_else(|| {
                EngineError::Model(format!(
                    "unknown animation clip '{clip}' for layer {layer:?}"
                ))
            })?;
        let joints = play.mask.resolve(&model.skeleton)?;
        let mut reference = Vec::new();
        if play.blend == LayerBlend::Additive {
            sample_locals(&model, index, 0.0, &mut reference);
        }
        if play.fade_in > 0.0 {
            for l in self.layers.iter_mut().filter(|l| l.name == layer) {
                l.start_fade_out(play.fade_in);
            }
        } else {
            self.layers.retain(|l| l.name != layer);
        }
        while self.layers.len() >= MAX_LAYERS {
            let drop = self
                .layers
                .iter()
                .position(ActiveLayer::fading_out)
                .unwrap_or(0);
            self.layers.remove(drop);
        }
        self.layer_serial += 1;
        self.layers.push(ActiveLayer {
            name: layer.to_owned(),
            clip: index,
            time: 0.0,
            serial: self.layer_serial,
            play,
            joints,
            reference,
            age: 0.0,
            out: None,
            rest: 0.0,
        });
        self.invalidate_fk();
        self.pace_layer(layer);
        Ok(())
    }

    /// Lengthens the fade of the layer just started by how far it throws the
    /// joints ([`LayerPlay::no_faster_than`]).
    pub(crate) fn pace_layer(&mut self, layer: &str) {
        let Some(i) = self.layers.iter().rposition(|l| l.name == layer) else {
            return;
        };
        let l = &self.layers[i];
        let Some(mps) = l.play.most_mps.filter(|_| l.age == 0.0 && l.out.is_none()) else {
            return;
        };
        let (fade, time) = (l.play.fade_in, l.time);
        let from = self.joint_globals();
        // The same moment with the layer all there.
        self.layers[i].age = f32::MAX;
        self.layers[i].time = fade * self.layers[i].play.speed;
        self.invalidate_fk();
        let to = self.joint_globals();
        (self.layers[i].age, self.layers[i].time) = (0.0, time);
        self.invalidate_fk();
        let far = from
            .iter()
            .zip(&to)
            .map(|(a, b)| a.w_axis.distance(b.w_axis));
        // The middle of the fade runs half as fast again as all of it.
        let paced = far.fold(0.0, f32::max) * 1.5 / mps;
        let paced = paced.clamp(fade, LONGEST_FADE_S.max(fade));
        self.layers[i].play.fade_in = paced;
        for l in self.layers[..i].iter_mut().filter(|l| l.name == layer) {
            if let Some((t, d, _)) = l.out.as_mut().filter(|o| o.0 == 0.0) {
                (*t, *d) = (0.0, d.max(paced));
            }
        }
    }

    /// Fade the layer called `layer` out over `fade` seconds (0: at once).
    pub fn stop_layer(&mut self, layer: &str, fade: f32) {
        let fade = if fade.is_finite() { fade.max(0.0) } else { 0.0 };
        let mut changed = false;
        for l in self.layers.iter_mut().filter(|l| l.name == layer) {
            l.start_fade_out(fade);
            changed = true;
        }
        if fade == 0.0 {
            let before = self.layers.len();
            self.layers.retain(|l| l.name != layer);
            changed |= self.layers.len() != before;
        }
        if changed {
            self.invalidate_fk();
        }
    }

    /// How strongly the layer called `layer` shows now (0 when nothing
    /// plays on it).
    pub fn layer_weight(&self, layer: &str) -> f32 {
        self.layers
            .iter()
            .filter(|l| l.name == layer)
            .map(ActiveLayer::strength)
            .fold(0.0, f32::max)
    }

    /// Sets how much the joints outside the mask of `layer`'s `clip` follow
    /// it too (0..1): an upper-body swing taken by the whole body while
    /// the character stands.
    pub(crate) fn set_layer_rest(&mut self, layer: &str, clip: usize, rest: f32) {
        let rest = rest.clamp(0.0, 1.0);
        let mut changed = false;
        for l in self
            .layers
            .iter_mut()
            .filter(|l| l.name == layer && l.clip == clip)
        {
            if l.rest != rest {
                l.rest = rest;
                changed = true;
            }
        }
        if changed {
            self.invalidate_fk();
        }
    }

    pub(crate) fn tick_layers(&mut self, dt: f32) {
        if self.layers.is_empty() {
            return;
        }
        let model = self.model().clone();
        self.layers.retain_mut(|l| {
            let d = model.clips.get(l.clip).map_or(0.0, |c| c.duration);
            l.tick(dt, d)
        });
        self.invalidate_fk();
    }

    /// Lays the layers over `locals` (the base clips' pose).
    pub(crate) fn apply_layers(
        &self,
        locals: &mut [(Vec3, Quat, Vec3)],
        clip: &mut Vec<(Vec3, Quat, Vec3)>,
    ) {
        for l in &self.layers {
            let strength = l.strength();
            if strength <= 0.0 {
                continue;
            }
            sample_locals(self.model(), l.clip, l.time, clip);
            for (j, (cur, new)) in locals.iter_mut().zip(clip.iter()).enumerate() {
                let w = l.joints.get(j).copied().unwrap_or(0.0).max(l.rest) * strength;
                if w <= 0.0 {
                    continue;
                }
                match l.play.blend {
                    LayerBlend::Override => {
                        cur.0 = cur.0.lerp(new.0, w);
                        cur.1 = cur.1.slerp(new.1, w);
                        cur.2 = cur.2.lerp(new.2, w);
                    }
                    LayerBlend::Additive => {
                        let Some(r) = l.reference.get(j) else {
                            continue;
                        };
                        // The clip's change from its first frame, in the
                        // parent's frame, laid on the pose by `w`.
                        let turn = (new.1 * r.1.inverse()).normalize();
                        cur.1 = (Quat::IDENTITY.slerp(turn, w) * cur.1).normalize();
                        cur.0 += (new.0 - r.0) * w;
                        let grow =
                            Vec3::select(r.2.cmpgt(Vec3::splat(1e-6)), new.2 / r.2, Vec3::ONE);
                        cur.2 *= Vec3::ONE.lerp(grow, w);
                    }
                }
            }
        }
    }

    /// The layers playing now: (layer, clip index, time, serial, looping).
    pub(crate) fn layer_clocks(&self) -> impl Iterator<Item = (&str, usize, f32, u64, bool)> {
        self.layers
            .iter()
            .map(|l| (l.name.as_str(), l.clip, l.time, l.serial, l.play.looping))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anim::{AnimatedModel, AnimationClip, JointChannels, QuatTrack, SkinMesh};
    use glam::{Mat4, Vec4};
    use std::sync::Arc;

    /// hips -> spine -> arm, hips -> thigh -> calf -> foot (x2).
    fn body() -> AnimatedModel {
        let names = [
            "hips", "spine_01", "spine_02", "arm", "thigh_l", "calf_l", "foot_l", "thigh_r",
            "calf_r", "foot_r",
        ];
        let parents = vec![
            None,
            Some(0),
            Some(1),
            Some(2),
            Some(0),
            Some(4),
            Some(5),
            Some(0),
            Some(7),
            Some(8),
        ];
        let n = names.len();
        let spin = |name: &str, angle: f32| AnimationClip {
            name: name.into(),
            duration: 1.0,
            channels: (0..n)
                .map(|_| JointChannels {
                    translation: None,
                    rotation: Some(QuatTrack {
                        times: vec![0.0, 1.0].into(),
                        values: vec![Quat::IDENTITY, Quat::from_rotation_y(angle)].into(),
                    }),
                    scale: None,
                })
                .collect(),
        };
        AnimatedModel {
            skeleton: Skeleton {
                joint_names: names.iter().map(|s| s.to_string()).collect(),
                parents,
                inverse_bind: vec![Mat4::IDENTITY; n],
                joint_node_indices: (0..n).collect(),
                root_transforms: vec![Mat4::IDENTITY; n],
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
                morphs: Vec::new(),
                material: String::new(),
                push: Default::default(),
            }],
            // "run" turns every joint to +1 rad by 1 s, "swing" to -1 rad.
            clips: vec![spin("run", 1.0), spin("swing", -1.0)],
            bind_local: vec![(Vec3::ZERO, Quat::IDENTITY, Vec3::ONE); n],
            morph_targets: Vec::new(),
            colliders: vec![],
            cloth: None,
        }
    }

    fn yaw(animator: &Animator, joint: usize) -> f32 {
        let (locals, _) = animator.pose_now();
        let (axis, angle) = locals[joint].1.to_axis_angle();
        angle * axis.y.signum()
    }

    #[test]
    fn upper_body_layer_moves_the_arms_and_leaves_the_legs() {
        let mut a = Animator::new(Arc::new(body())).unwrap();
        a.play("run").unwrap();
        a.tick(0.25);
        a.play_layer("upper", "swing", LayerPlay::once().upper_body().fade(0.0))
            .unwrap();
        a.tick(0.25); // run at +0.5 rad on every joint, swing at -0.25
        assert!((yaw(&a, 3) - -0.25).abs() < 1e-3, "arm follows the swing");
        assert!((yaw(&a, 6) - 0.5).abs() < 1e-3, "feet keep the run");
        assert!((yaw(&a, 0) - 0.5).abs() < 1e-3, "hips keep the run");
        // spine_01 and spine_02 share the turn: 1/3 and 2/3 of the swing.
        assert!((yaw(&a, 1) - 0.25).abs() < 1e-3, "{}", yaw(&a, 1));
        assert!(yaw(&a, 2).abs() < 1e-3, "{}", yaw(&a, 2));
    }

    #[test]
    fn upper_body_is_found_from_the_legs_and_masks_can_be_cut() {
        let model = body();
        let w = LayerPlay::once()
            .upper_body()
            .ramp(0)
            .mask
            .resolve(&model.skeleton)
            .unwrap();
        assert_eq!(w, vec![0., 1., 1., 1., 0., 0., 0., 0., 0., 0.]);
        let w = LayerPlay::once()
            .without("thigh_r")
            .mask
            .resolve(&model.skeleton)
            .unwrap();
        assert_eq!(w, vec![1., 1., 1., 1., 1., 1., 1., 0., 0., 0.]);
        assert!(LayerPlay::once()
            .from_joint("tail")
            .mask
            .resolve(&model.skeleton)
            .is_err());
    }

    #[test]
    fn additive_layer_adds_its_motion_to_the_pose() {
        let mut a = Animator::new(Arc::new(body())).unwrap();
        a.play("run").unwrap();
        a.tick(0.25);
        a.play_layer(
            "hit",
            "swing",
            LayerPlay::once().additive().fade(0.0).weight(0.5),
        )
        .unwrap();
        a.tick(0.25); // run +0.5, swing -0.25 from its first frame, at half weight
        assert!((yaw(&a, 6) - (0.5 - 0.125)).abs() < 1e-3, "{}", yaw(&a, 6));
    }

    #[test]
    fn a_layer_fades_in_and_out_and_a_new_clip_takes_its_slot() {
        let mut a = Animator::new(Arc::new(body())).unwrap();
        a.play_layer("upper", "swing", LayerPlay::once().fade(0.2))
            .unwrap();
        assert_eq!(a.layer_weight("upper"), 0.0);
        a.tick(0.1);
        assert!((a.layer_weight("upper") - 0.5).abs() < 1e-3);
        a.tick(0.5);
        assert_eq!(a.layer_weight("upper"), 1.0);
        a.tick(0.3); // 0.1 s left of a 0.2 s fade out
        assert!(a.layer_weight("upper") < 1.0);
        a.tick(0.2);
        assert_eq!(a.layer_weight("upper"), 0.0);
        assert!(a.layers.is_empty(), "a finished layer is dropped");
        // Held: stays on its last frame until stopped.
        a.play_layer("upper", "swing", LayerPlay::once().hold().fade(0.0))
            .unwrap();
        a.tick(2.0);
        assert_eq!(a.layer_weight("upper"), 1.0);
        a.play_layer("upper", "run", LayerPlay::looped().fade(0.1))
            .unwrap();
        assert_eq!(a.layers.len(), 2, "the old clip fades under the new one");
        a.tick(0.2);
        assert_eq!(a.layers.len(), 1);
        a.stop_layer("upper", 0.0);
        assert!(a.layers.is_empty());
    }

    #[test]
    fn a_graph_overlay_swings_over_the_run_and_reports_its_events() {
        use crate::anim_graph::{AnimGraph, AnimGraphRun, AnimState, Overlay, When};
        use crate::world::EntityId;
        let mut a = Animator::new(Arc::new(body())).unwrap();
        let graph = AnimGraph::new("run")
            .state(AnimState::looped("run", "run"))
            .overlay(
                Overlay::new("upper", "swing", When::trigger("swing"))
                    .play(LayerPlay::once().upper_body().fade(0.0))
                    .whole_body_below("speed", 0.5),
            )
            .event("swing", 0.1, "blow");
        let mut run = AnimGraphRun::start(graph, &mut a).unwrap();
        let mut events = Vec::new();
        let frame = |run: &mut AnimGraphRun, a: &mut Animator, events: &mut Vec<_>| {
            run.step(a);
            a.tick(0.125);
            run.events(EntityId::test(1), a, events);
        };
        run.set_value("speed", 2.0).unwrap();
        frame(&mut run, &mut a, &mut events);
        run.trigger("swing").unwrap();
        frame(&mut run, &mut a, &mut events);
        assert_eq!(run.state_name(), "run", "the state goes on under the layer");
        assert!((yaw(&a, 3) - -0.125).abs() < 1e-3, "arm swings");
        assert!((yaw(&a, 6) - 0.25).abs() < 1e-3, "feet run");
        assert_eq!(events.len(), 1);
        assert_eq!(
            (events[0].name.as_str(), events[0].state.as_str()),
            ("blow", "upper")
        );
        // Standing still, the whole body takes the swing.
        run.set_value("speed", 0.0).unwrap();
        frame(&mut run, &mut a, &mut events);
        assert!((yaw(&a, 6) - -0.25).abs() < 1e-3, "{}", yaw(&a, 6));
        assert_eq!(events.len(), 1, "an event fires once");
    }

    /// A fighter who runs up, stops and strikes changes its clip twice within
    /// one fade: the body must go on from the pose it shows.
    #[test]
    fn a_clip_that_cuts_into_a_fade_moves_no_joint_at_once() {
        let mut a = Animator::new(Arc::new(body())).unwrap();
        a.set_blend_time(0.0);
        a.play("swing").unwrap();
        a.tick(0.9);
        a.set_blend_time(0.2);
        for (clip, frames) in [("run", 4), ("swing", 3), ("run", 1), ("run", 5)] {
            let before = yaw(&a, 3);
            a.play(clip).unwrap();
            let jump = (yaw(&a, 3) - before).abs();
            assert!(jump < 1e-4, "{clip} cuts in: {jump}");
            for _ in 0..frames {
                a.tick(1.0 / 60.0);
            }
        }
        // An arm that has to come so far round takes longer than the 0.2 s.
        a.tick(0.4);
        assert!((yaw(&a, 3) - a.time()).abs() < 1e-3, "the fade ends");
    }

    #[test]
    fn states_that_share_a_loop_go_on_with_it() {
        use crate::anim_graph::{AnimGraph, AnimGraphRun, AnimState, When};
        let graph = AnimGraph::new("idle")
            .state(AnimState::looped("idle", "run"))
            .state(AnimState::looped("guard", "run"))
            .transition("idle", "guard", When::flag("fighting", true));
        let mut a = Animator::new(Arc::new(body())).unwrap();
        let mut run = AnimGraphRun::start(graph, &mut a).unwrap();
        let mut events = Vec::new();
        for frame in 0..20 {
            run.set_flag("fighting", frame > 10).unwrap();
            run.step(&mut a);
            a.tick(0.03);
            run.events(crate::world::EntityId::test(1), &a, &mut events);
        }
        assert_eq!(run.state_name(), "guard");
        assert!((a.time() - 0.6).abs() < 1e-4, "{}", a.time());
    }

    #[test]
    fn a_blend_space_mixes_clips_by_a_value_and_keeps_step() {
        use crate::anim_graph::{AnimGraph, AnimGraphRun, AnimState, BlendSpace};
        let mut model = body();
        // "slow": like "run" but a 2 s cycle.
        let mut slow = model.clips[0].clone();
        slow.name = "slow".into();
        slow.duration = 2.0;
        for c in &mut slow.channels {
            if let Some(r) = c.rotation.as_mut() {
                r.times = vec![0.0, 2.0].into();
            }
        }
        model.clips.push(slow);
        let mut a = Animator::new(Arc::new(model)).unwrap();
        let space = BlendSpace::new("speed").clip("run", 0.0).clip("swing", 2.0);
        let graph = AnimGraph::new("move").state(AnimState::blend("move", space));
        let mut run = AnimGraphRun::start(graph, &mut a).unwrap();
        let frame = |run: &mut AnimGraphRun, a: &mut Animator, speed: f32| {
            run.set_value("speed", speed).unwrap();
            run.step(a);
            a.tick(0.25);
        };
        frame(&mut run, &mut a, 0.0);
        assert!(
            (yaw(&a, 3) - 0.25).abs() < 1e-3,
            "only the first clip: {}",
            yaw(&a, 3)
        );
        frame(&mut run, &mut a, 1.0);
        assert!(yaw(&a, 3).abs() < 1e-3, "half each cancels: {}", yaw(&a, 3));
        frame(&mut run, &mut a, 2.0);
        assert!(
            (yaw(&a, 3) + 0.75).abs() < 1e-3,
            "the second clip at the shared phase: {}",
            yaw(&a, 3)
        );

        // A 1 s and a 2 s cycle half and half: one cycle lasts 1.5 s.
        let space = BlendSpace::new("speed").clip("run", 0.0).clip("slow", 1.0);
        let graph = AnimGraph::new("move").state(AnimState::blend("move", space));
        let mut b = Animator::new(Arc::clone(a.model())).unwrap();
        let mut run = AnimGraphRun::start(graph, &mut b).unwrap();
        run.set_value("speed", 0.5).unwrap();
        run.step(&mut b);
        b.tick(0.3);
        assert!(
            (b.time() - 0.2).abs() < 1e-4,
            "cadence between the two: {}",
            b.time()
        );
    }

    #[test]
    fn blend_space_weights_peak_at_their_points() {
        use crate::anim_graph::BlendSpace;
        let line = BlendSpace::new("speed")
            .clip("idle", 0.0)
            .clip("walk", 1.4)
            .clip("jog", 3.2);
        let near =
            |w: Vec<f32>, want: [f32; 3]| w.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-4);
        assert!(near(line.weights(0.0, 0.0), [1.0, 0.0, 0.0]));
        assert!(near(line.weights(1.4, 0.0), [0.0, 1.0, 0.0]));
        assert!(near(line.weights(2.3, 0.0), [0.0, 0.5, 0.5]));
        assert!(near(line.weights(-1.0, 0.0), [1.0, 0.0, 0.0]));
        assert!(near(line.weights(7.0, 0.0), [0.0, 0.0, 1.0]));
        let plane = BlendSpace::new_2d("x", "z")
            .clip_at("idle", 0.0, 0.0)
            .clip_at("fwd", 0.0, 1.4)
            .clip_at("back", 0.0, -1.2)
            .clip_at("left", -1.3, 0.0)
            .clip_at("right", 1.3, 0.0);
        let w = plane.weights(1.3, 0.0);
        assert!((w[4] - 1.0).abs() < 1e-4, "{w:?}");
        let w = plane.weights(0.65, 0.7);
        assert!(
            w[1] > 0.2 && w[4] > 0.2 && w[2] == 0.0 && w[3] == 0.0,
            "{w:?}"
        );
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }
}
