//! Animated characters: clips, blending, morph targets, foot IK.
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::*;
use crate::anim_eyes::{EyeReport, Eyes};
use crate::anim_ik::{Aim, Hand, HandIk, LookAt};
use crate::flat;

impl World {
    /// Spawn a skinned model with clip playback.
    pub fn spawn_animated(&mut self, model: AnimatedModel, place: Place) -> EngineResult<EntityId> {
        self.spawn_animated_shared(Arc::new(model), place)
    }

    /// Spawn from a shared model so a herd does not clone the mesh per animal.
    pub fn spawn_animated_shared(
        &mut self,
        model: Arc<AnimatedModel>,
        place: Place,
    ) -> EngineResult<EntityId> {
        let animator = Animator::new(model)?;
        let id = EntityId(self.next_id);
        self.next_id += 1;
        self.animated.insert(
            id,
            AnimatedEntity {
                animator,
                graph: None,
                transform: place.to_matrix(),
                space: self.spawn_space,
                widened: None,
            },
        );
        self.animated_order.push(id);
        Ok(id)
    }

    /// Gives animated entity `id` another model with the same joints and
    /// clips: an outfit change, built with [`AnimatedModel::attach_meshes`].
    /// The animation goes on where it was (clip, time, graph, foot IK).
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # use std::sync::Arc;
    /// # fn f(world: &mut World, hero: EntityId, body: &AnimatedModel) -> EngineResult<()> {
    /// let mut dressed = body.clone();
    /// dressed.attach_meshes(&AnimatedModel::load("garments/hauberk.glb")?)?;
    /// world.set_animated_model(hero, Arc::new(dressed))?;
    /// # Ok(()) }
    /// ```
    pub fn set_animated_model(
        &mut self,
        id: EntityId,
        model: Arc<AnimatedModel>,
    ) -> EngineResult<()> {
        self.animated
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?
            .animator
            .set_model(model)
    }

    pub fn configure_animation(
        &mut self,
        id: EntityId,
        profile: AnimationProfile,
    ) -> EngineResult<()> {
        self.animated
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?
            .animator
            .configure_profile(profile)
    }

    pub fn set_locomotion(&mut self, id: EntityId, state: Locomotion) -> EngineResult<()> {
        self.animated
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?
            .animator
            .set_locomotion(state)
    }

    pub fn play_animation_action(
        &mut self,
        id: EntityId,
        action: AnimationAction,
    ) -> EngineResult<()> {
        self.animated
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?
            .animator
            .play_action(action)
    }

    pub fn play_animation(&mut self, id: EntityId, clip_name: &str) -> EngineResult<()> {
        let e = self
            .animated
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?;
        e.animator.play(clip_name)
    }

    /// Play once (`looping = false`) and hold the last frame when the clip ends.
    pub fn play_animation_once(&mut self, id: EntityId, clip_name: &str) -> EngineResult<()> {
        let e = self
            .animated
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?;
        e.animator.play_once(clip_name)
    }

    pub fn set_animation_speed(&mut self, id: EntityId, speed: f32) -> EngineResult<()> {
        if !speed.is_finite() {
            return Err(EngineError::InvalidValue(format!(
                "animation speed must be finite, got {speed}"
            )));
        }
        let e = self
            .animated
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?;
        e.animator.set_speed(speed);
        Ok(())
    }

    /// Sets the weight of an animated entity's morph target by name (see
    /// [`crate::anim::AnimatedModel::morph_targets`]): a face expression, a
    /// blink. Weights are usually 0..1 and stay until changed.
    pub fn set_morph_weight(
        &mut self,
        id: EntityId,
        target: &str,
        weight: f32,
    ) -> EngineResult<()> {
        let e = self
            .animated
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?;
        let index = e
            .animator
            .model()
            .morph_targets
            .iter()
            .position(|n| n == target)
            .ok_or_else(|| {
                EngineError::InvalidValue(format!("no morph target called {target:?}"))
            })?;
        e.animator.set_morph_weight(index, weight)
    }

    /// Sets the weights of an animated entity's morph targets in model order
    /// (one per [`crate::anim::AnimatedModel::morph_targets`]; a shorter slice
    /// sets the first ones). Cheaper than naming each one every frame.
    pub fn set_morph_weights(&mut self, id: EntityId, weights: &[f32]) -> EngineResult<()> {
        let e = self
            .animated
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?;
        let n = e.animator.model().morph_targets.len();
        if weights.len() > n {
            return Err(EngineError::InvalidValue(format!(
                "{} morph weights for {n} morph targets",
                weights.len()
            )));
        }
        for (i, &w) in weights.iter().enumerate() {
            e.animator.set_morph_weight(i, w)?;
        }
        Ok(())
    }

    /// Advance all skinned clip clocks (call once per frame before render sync).
    pub fn tick_animations(&mut self, dt: f32) {
        let mut t = crate::platform::time::Instant::now();
        // State machines pick this frame's clip and speed first.
        for e in self.animated.values_mut() {
            if let Some(g) = e.graph.as_mut() {
                g.step(&mut e.animator);
            }
        }
        self.step_spans.mark("anim.graphs", &mut t);
        let tick = |e: &mut AnimatedEntity| {
            let scale = e.transform.y_axis.truncate().length();
            e.animator.tick_scaled(dt, scale);
        };
        // Each clock is its own: on the frame's threads when there are many.
        let mut all: Vec<&mut AnimatedEntity> = self.animated.values_mut().collect();
        if all.len() >= ANIM_PARALLEL_CLOCKS {
            crate::parallel::frame_each_mut(&mut all, || (), |(), _, e| tick(e));
        } else {
            all.into_iter().for_each(tick);
        }
        self.step_spans.mark("anim.clocks", &mut t);
        // Clip events, in spawn order so runs repeat exactly.
        const MAX_PENDING_EVENTS: usize = 4096;
        for id in &self.animated_order {
            if let Some(e) = self.animated.get_mut(id) {
                if let Some(g) = e.graph.as_mut() {
                    g.events(*id, &e.animator, &mut self.anim_events);
                }
            }
        }
        if self.anim_events.len() > MAX_PENDING_EVENTS {
            let extra = self.anim_events.len() - MAX_PENDING_EVENTS;
            self.anim_events.drain(..extra);
        }
        self.step_spans.mark("anim.events", &mut t);
        self.tick_life(dt);
        self.step_spans.mark("anim.life", &mut t);
        self.tick_foot_ik(dt);
        self.tick_footing(dt);
        t = crate::platform::time::Instant::now();
        for e in self.animated.values_mut() {
            let mut ik_changed = false;
            if let Some(upper) = e.animator.upper.as_mut() {
                upper.tick(dt, e.transform.inverse());
                if upper.idle() {
                    e.animator.upper = None;
                }
                ik_changed = true;
            }
            if let Some(eyes) = e.animator.eyes.as_mut() {
                let look = e
                    .animator
                    .upper
                    .as_ref()
                    .and_then(|u| u.look.as_ref())
                    .map(|l| (l.ease.point, l.ease.weight, l.settings.max_pitch_deg));
                eyes.tick(dt, e.transform.inverse(), look);
                ik_changed = true;
            }
            if ik_changed {
                e.animator.invalidate_ik();
            }
        }
        self.step_spans.mark("anim.upper_eyes", &mut t);
        self.finalize_animated_poses();
        self.step_spans.mark("anim.poses", &mut t);
    }

    /// Move the life of every lively body on (see [`crate::anim_life`]).
    fn tick_life(&mut self, dt: f32) {
        let mut lively: Vec<&mut AnimatedEntity> = self
            .animated
            .values_mut()
            .filter(|e| e.animator.life.is_some())
            .collect();
        let step = |scratch: &mut crate::anim::PoseScratch, e: &mut AnimatedEntity| {
            let mood = e.graph.as_ref().map(|g| g.mood()).unwrap_or_default();
            e.animator.tick_life(dt, e.transform, mood, scratch);
        };
        if lively.len() >= ANIM_PARALLEL_POSES {
            crate::parallel::frame_each_mut(
                &mut lively,
                crate::anim::PoseScratch::default,
                |scratch, _, e| step(scratch, e),
            );
        } else {
            let mut scratch = crate::anim::PoseScratch::default();
            for e in lively {
                step(&mut scratch, e);
            }
        }
    }

    /// A blow lands on a [lively](crate::anim_graph::AnimGraph::lively) body:
    /// it is thrown the way the blow goes (`toward`, in the world), turned by
    /// where it hits (`at`), harder with `strength` (0 to 1). Bodies without
    /// life take no notice.
    pub fn strike(
        &mut self,
        id: EntityId,
        at: Vec3,
        toward: Vec3,
        strength: f32,
    ) -> EngineResult<()> {
        if !(at.is_finite() && toward.is_finite() && (0.0..=1.5).contains(&strength)) {
            return Err(EngineError::InvalidValue(format!(
                "strike: finite places and a strength of 0 to 1.5, got {at}, {toward}, {strength}"
            )));
        }
        let e = self
            .animated
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?;
        let to_model = e.transform.inverse();
        if let Some(life) = e.animator.life.as_mut() {
            let push = to_model.transform_vector3(toward).normalize_or_zero() * strength;
            let scale = e.transform.x_axis.truncate().length();
            life.strike(to_model.transform_point3(at), push, scale);
        }
        Ok(())
    }

    /// Finalize poses (applying foot IK, upper IK, eyes and skinning matrices)
    /// once in parallel for every animated entity whose pose cache is stale.
    pub(crate) fn finalize_animated_poses(&mut self) {
        let mut stale: Vec<&mut AnimatedEntity> = self
            .animated
            .values_mut()
            .filter(|e| !e.animator.is_pose_cached())
            .collect();
        if stale.is_empty() {
            return;
        }
        if stale.len() >= ANIM_PARALLEL_POSES {
            crate::parallel::frame_each_mut(
                &mut stale,
                crate::anim::PoseScratch::default,
                |scratch, _, e| e.animator.finalize_pose(scratch),
            );
        } else {
            let mut scratch = crate::anim::PoseScratch::default();
            for e in stale {
                e.animator.finalize_pose(&mut scratch);
            }
        }
    }

    /// Give `id`'s eyes life (see [`Eyes`]): blinks, small darts, a gaze
    /// that rests on [`Eyes::look`] or on whatever the head's look-at looks
    /// at (the eyes get there first), and upper lids that follow the eyes
    /// down. Call again with new settings (a new point to look at) any
    /// frame; the blink and dart timing runs on. `None` stops them. Errors
    /// if the model has neither eye joints nor a blink morph
    /// ([`AnimatedModel::rig_eyes`] makes eye joints from eye meshes).
    pub fn set_eyes(&mut self, id: EntityId, eyes: Option<Eyes>) -> EngineResult<()> {
        let e = self.animated.get_mut(&id).ok_or_else(|| {
            EngineError::InvalidValue(format!(
                "set_eyes: entity {id} is not animated (spawn_animated)"
            ))
        })?;
        let Some(eyes) = eyes else {
            e.animator.eyes = None;
            e.animator.invalidate_ik();
            return Ok(());
        };
        let model = e.animator.model().clone();
        match e.animator.eyes.as_mut() {
            Some(state) => state.update(&model, eyes)?,
            None => {
                let seed = id.raw();
                e.animator.eyes = Some(Box::new(crate::anim_eyes::EyeState::new(
                    &model, eyes, seed,
                )?));
            }
        }
        e.animator.invalidate_ik();
        Ok(())
    }

    /// Make `id` blink now (a flinch, dust in the air); needs
    /// [`World::set_eyes`] first.
    pub fn blink(&mut self, id: EntityId) -> EngineResult<()> {
        let e = self.animated.get_mut(&id).ok_or_else(|| {
            EngineError::InvalidValue(format!("blink: entity {id} has no eyes (set_eyes)"))
        })?;
        let eyes = e.animator.eyes.as_mut().ok_or_else(|| {
            EngineError::InvalidValue(format!("blink: entity {id} has no eyes (set_eyes)"))
        })?;
        eyes.blink();
        e.animator.invalidate_ik();
        Ok(())
    }

    /// What `id`'s eyes are doing (lids, blinks and darts so far), if
    /// [`World::set_eyes`] gave it eyes.
    pub fn eyes(&self, id: EntityId) -> Option<EyeReport> {
        self.animated
            .get(&id)
            .and_then(|e| e.animator.eyes.as_ref())
            .map(|e| e.report())
    }

    /// Run `f` on `id`'s look-at, aim and hand IK (made on first use).
    fn with_upper_ik(
        &mut self,
        id: EntityId,
        what: &str,
        on: bool,
        f: impl FnOnce(&mut crate::anim_ik::UpperIk, &crate::anim::Skeleton) -> EngineResult<()>,
    ) -> EngineResult<()> {
        let e = self.animated.get_mut(&id).ok_or_else(|| {
            EngineError::InvalidValue(format!(
                "{what}: entity {id} is not animated (spawn_animated)"
            ))
        })?;
        // Nothing to ease out: games say "look at nothing" every frame, and
        // finding the bones by their names is not free.
        if !on && e.animator.upper.is_none() {
            return Ok(());
        }
        let model = e.animator.model().clone();
        let upper = e.animator.upper.get_or_insert_with(|| {
            Box::new(crate::anim_ik::UpperIk::new(
                &model.skeleton,
                &model.bind_local,
            ))
        });
        let res = f(upper, &model.skeleton);
        if res.is_ok() {
            e.animator.invalidate_ik();
        }
        res
    }

    /// Turn `id`'s head (and a little of its upper spine) toward a world
    /// point, within limits a neck can turn; `None` eases back to the
    /// clips. Call again every frame to follow something that moves (the
    /// gaze eases after it). Errors if the skeleton has no head joint.
    pub fn set_look_at(&mut self, id: EntityId, look: Option<LookAt>) -> EngineResult<()> {
        self.with_upper_ik(id, "set_look_at", look.is_some(), |u, _| u.set_look(look))
    }

    /// Turn `id`'s spine so a joint's axis (a bow hand, a staff) or the
    /// chest points at a world point: an aim offset over whatever the legs
    /// play. `None` eases back. A look-at set too turns the head after it.
    pub fn set_aim(&mut self, id: EntityId, aim: Option<Aim>) -> EngineResult<()> {
        self.with_upper_ik(id, "set_aim", aim.is_some(), |u, sk| u.set_aim(sk, aim))
    }

    /// Make one of `id`'s hands reach a world point, or a place on one of
    /// its own joints (the second grip on a two-handed weapon); `None`
    /// eases back to the clip. Finds the arm by bone names (UE, Mixamo,
    /// Blender).
    pub fn set_hand_ik(
        &mut self,
        id: EntityId,
        hand: Hand,
        ik: Option<HandIk>,
    ) -> EngineResult<()> {
        self.with_upper_ik(id, "set_hand_ik", ik.is_some(), |u, sk| {
            u.set_hand(sk, hand, ik)
        })
    }

    /// Let a state machine choose `id`'s clips (see [`AnimGraph`]): it
    /// starts in the graph's start state. Errors name any state, clip or
    /// value the graph gets wrong. Replaces a graph set before; while one
    /// runs, don't also call `play_animation` or `set_locomotion`.
    pub fn set_anim_graph(&mut self, id: EntityId, graph: AnimGraph) -> EngineResult<()> {
        let e = self.animated.get_mut(&id).ok_or_else(|| {
            EngineError::InvalidValue(format!(
                "set_anim_graph: entity {id} is not animated (spawn_animated)"
            ))
        })?;
        let mut graph = graph;
        if let Some(life) = graph.life.as_mut() {
            life.seed ^= id.0;
        }
        e.graph = Some(Box::new(crate::anim_graph::AnimGraphRun::start(
            graph,
            &mut e.animator,
        )?));
        Ok(())
    }

    /// Stop the state machine; the clip playing keeps playing.
    pub fn remove_anim_graph(&mut self, id: EntityId) {
        if let Some(e) = self.animated.get_mut(&id) {
            e.graph = None;
            e.animator.life = None;
            e.animator.invalidate_fk();
            e.animator.set_speed(1.0);
        }
    }

    fn graph_of(&mut self, id: EntityId) -> EngineResult<&mut crate::anim_graph::AnimGraphRun> {
        self.animated
            .get_mut(&id)
            .and_then(|e| e.graph.as_deref_mut())
            .ok_or_else(|| {
                EngineError::InvalidValue(format!(
                    "entity {id} has no anim graph (set_anim_graph first)"
                ))
            })
    }

    /// Set a number the graph's conditions read ("speed").
    pub fn set_anim_value(&mut self, id: EntityId, name: &str, value: f32) -> EngineResult<()> {
        self.graph_of(id)?.set_value(name, value)
    }

    /// Set a yes/no the graph's conditions read ("grounded").
    pub fn set_anim_flag(&mut self, id: EntityId, name: &str, on: bool) -> EngineResult<()> {
        self.graph_of(id)?.set_flag(name, on)
    }

    /// Fire a one-off trigger ("attack"). It is used by the next frame's
    /// transitions and dropped if none of them takes it.
    pub fn anim_trigger(&mut self, id: EntityId, name: &str) -> EngineResult<()> {
        self.graph_of(id)?.trigger(name)
    }

    /// The state `id`'s graph is in.
    pub fn anim_state(&self, id: EntityId) -> Option<&str> {
        self.animated
            .get(&id)?
            .graph
            .as_deref()
            .map(|g| g.state_name())
    }

    /// Clip events ("footstep") since the last call, oldest first. Every
    /// event names an entity that still exists: despawning one drops its
    /// events not taken yet.
    pub fn take_anim_events(&mut self) -> Vec<AnimEvent> {
        std::mem::take(&mut self.anim_events)
    }

    /// Cross-fade time between clips for one animated entity (default 0.2 s,
    /// 0 switches at once).
    pub fn set_animation_blend(&mut self, id: EntityId, seconds: f32) -> EngineResult<()> {
        if !seconds.is_finite() || seconds < 0.0 {
            return Err(EngineError::InvalidValue(format!(
                "animation blend must be finite and >= 0, got {seconds}"
            )));
        }
        self.animated
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?
            .animator
            .set_blend_time(seconds);
        Ok(())
    }

    /// Play `clip` on the layer called `layer` over whatever the entity's
    /// clips or graph play (see [`crate::anim_layers`]): a swing on the
    /// upper body while the legs keep running, a flinch added on top. A
    /// clip already on that layer fades out as this one fades in.
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # fn f(world: &mut World, hero: EntityId) -> EngineResult<()> {
    /// world.play_layer(hero, "upper", "sword attack", LayerPlay::once().upper_body())?;
    /// world.play_layer(hero, "hit", "hit react", LayerPlay::once().additive().weight(0.6))?;
    /// # Ok(()) }
    /// ```
    pub fn play_layer(
        &mut self,
        id: EntityId,
        layer: &str,
        clip: &str,
        play: crate::anim_layers::LayerPlay,
    ) -> EngineResult<()> {
        self.animated
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?
            .animator
            .play_layer(layer, clip, play)
    }

    /// Fade out what plays on the layer called `layer` over `fade` seconds.
    pub fn stop_layer(&mut self, id: EntityId, layer: &str, fade: f32) -> EngineResult<()> {
        self.animated
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?
            .animator
            .stop_layer(layer, fade);
        Ok(())
    }

    /// How strongly the layer called `layer` shows now (0 when idle).
    pub fn layer_weight(&self, id: EntityId, layer: &str) -> EngineResult<f32> {
        Ok(self
            .animated
            .get(&id)
            .ok_or(EngineError::UnknownEntity)?
            .animator
            .layer_weight(layer))
    }

    /// Let a character's feet find the ground (slopes, steps, rocks, other
    /// bodies), or `None` to switch it off. Finds the legs by bone name
    /// (UE, Mixamo and Blender style rigs); errors if it can't.
    pub fn set_foot_ik(
        &mut self,
        id: EntityId,
        ik: Option<crate::anim::FootIk>,
    ) -> EngineResult<()> {
        let e = self
            .animated
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?;
        let Some(settings) = ik else {
            e.animator.ik = None;
            e.animator.invalidate_ik();
            return Ok(());
        };
        if !(settings.max_step.is_finite() && settings.max_step >= 0.0)
            || !(settings.response.is_finite() && settings.response > 0.0)
        {
            return Err(EngineError::InvalidValue(
                "foot IK max_step must be >= 0 and response > 0".into(),
            ));
        }
        let skeleton = &e.animator.model().skeleton;
        let legs = skeleton.find_legs().ok_or_else(|| {
            EngineError::InvalidValue(
                "no legs found (looked for foot_l/foot_r, LeftFoot/RightFoot, foot.L/foot.R)"
                    .into(),
            )
        })?;
        let hips = (skeleton.parents[legs[0].thigh] == skeleton.parents[legs[1].thigh])
            .then_some(skeleton.parents[legs[0].thigh])
            .flatten();
        let (feet, drop, ground, ground_drop, patch_cache) = match e.animator.ik.take() {
            Some(old) => (
                old.feet,
                old.drop,
                old.ground,
                old.ground_drop,
                old.patch_cache,
            ),
            None => ([Vec3::ZERO; 2], Vec3::ZERO, [0.0; 2], 0.0, None),
        };
        let model = e.animator.model();
        let soles = legs.map(|l| model.sole_points(l.foot));
        let legs = legs.map(|l| crate::anim::Leg {
            hinge: crate::anim::hinge_of(model, l.thigh, l.calf, l.foot, l.tip),
            ..l
        });
        e.animator.ik = Some(crate::anim::IkState {
            settings,
            legs,
            hips,
            feet,
            drop,
            soles,
            ground,
            ground_drop,
            patch_cache,
        });
        e.animator.invalidate_ik();
        Ok(())
    }

    /// Lets any body stand and lie on the ground as it is, whatever it is
    /// built like: every foot finds the ground, a body on four legs and more
    /// tips with the slope, one without legs lies on it, and so does one whose
    /// state is lifeless. `None` switches it off. `rig` is the one its
    /// [`Liveliness`](crate::anim_life::Liveliness) has, read once per model.
    pub fn set_footing(
        &mut self,
        id: EntityId,
        rig: Option<std::sync::Arc<crate::anim_life::LifeRig>>,
    ) -> EngineResult<()> {
        let e = self
            .animated
            .get_mut(&id)
            .ok_or(EngineError::UnknownEntity)?;
        let joints = e.animator.model().skeleton.parents.len();
        if let Some(rig) = rig.as_ref().filter(|r| r.joints != joints) {
            return Err(EngineError::InvalidValue(format!(
                "footing read from a model of {} joints, this one has {joints}",
                rig.joints
            )));
        }
        if rig.is_some() == e.animator.footing.is_some() {
            return Ok(());
        }
        e.animator.footing = rig.map(crate::anim_footing::Footing::new);
        e.animator.invalidate_ik();
        Ok(())
    }

    /// Whether an entity's feet look for the ground ([`Self::set_footing`]).
    pub fn has_footing(&self, id: EntityId) -> bool {
        (self.animated.get(&id)).is_some_and(|e| e.animator.footing.is_some())
    }

    /// Feet on what is drawn: each sole is set on the highest surface
    /// under it (a mesh's upward faces, the terrain, a physics body) as
    /// high above it as the clip lifts it above the character's floor, so
    /// a planted foot stands on the ground even where the character's
    /// origin is a little off (a server's rougher ground, a step). The hips
    /// follow the lower foot, down or up.
    pub(super) fn tick_foot_ik(&mut self, dt: f32) {
        // Below this lift a foot counts as planted, and is eased onto the
        // ground (a clip's sole a centimetre into its floor stands on it).
        const PLANT: f32 = 0.03;
        const PATCH_PAD_XZ: f32 = 4.0;
        const PATCH_PAD_Y: f32 = 1.5;
        let mut t = crate::platform::time::Instant::now();
        // Evaluate and cache FK once per foot-IK entity in parallel so
        // `finalize_animated_poses` reuses the cached FK locals/globals without
        // sampling the clips a second time.
        let mut with_ik: Vec<(EntityId, &mut AnimatedEntity)> = self
            .animated
            .iter_mut()
            .filter(|(_, e)| e.animator.ik.is_some())
            .map(|(id, e)| (*id, e))
            .collect();
        if with_ik.is_empty() {
            self.step_spans.mark("anim.feet_soles", &mut t);
            return;
        }
        if with_ik.len() >= ANIM_PARALLEL_POSES {
            crate::parallel::frame_each_mut(
                &mut with_ik,
                crate::anim::PoseScratch::default,
                |scratch, _, (_, e)| e.animator.prepare_fk(scratch),
            );
        } else {
            let mut scratch = crate::anim::PoseScratch::default();
            for (_, e) in &mut with_ik {
                e.animator.prepare_fk(&mut scratch);
            }
        }
        let legs: Vec<(EntityId, Vec3, [Vec3; 2], crate::anim::FootIk, Mat4)> = with_ik
            .iter()
            .map(|&(id, ref e)| {
                let ik = e.animator.ik.as_ref().expect("filtered on foot IK");
                let tr = e.transform;
                let globals = e
                    .animator
                    .cached_fk_globals()
                    .expect("prepare_fk cached FK globals");
                let root = tr.w_axis.truncate();
                let soles = [0, 1].map(|i| {
                    let g = tr * globals[ik.legs[i].foot];
                    let [heel, toe] = ik.soles[i].map(|p| g.transform_point3(p));
                    if heel.y <= toe.y {
                        heel
                    } else {
                        toe
                    }
                });
                (id, root, soles, ik.settings, tr.inverse())
            })
            .collect();
        drop(with_ik);
        self.step_spans.mark("anim.feet_soles", &mut t);

        // Reuse each character's padded GroundPatch cache while the
        // character stays within the padded disc and no ground changed
        // within it (things moving elsewhere in town don't count).
        let mut miss_ids: Vec<(EntityId, Vec3)> = Vec::new();
        let mut miss_discs: Vec<(Vec3, f32)> = Vec::new();
        let ground_rev = self.ground_revision();
        for &(id, root, _, _, _) in &legs {
            let valid = self
                .animated
                .get_mut(&id)
                .and_then(|e| e.animator.ik.as_mut())
                .and_then(|ik| ik.patch_cache.as_mut())
                .is_some_and(|(cached_root, rev, _)| {
                    flat::dist(root, *cached_root) <= PATCH_PAD_XZ - 0.1
                        && (root.y - cached_root.y).abs() <= PATCH_PAD_Y
                        && self
                            .ground
                            .validate_patch(rev, *cached_root, 1.5 + PATCH_PAD_XZ)
                });
            if !valid {
                miss_ids.push((id, root));
                miss_discs.push((
                    Vec3::new(root.x, root.y + PATCH_PAD_Y, root.z),
                    1.5 + PATCH_PAD_XZ,
                ));
            }
        }
        if !miss_discs.is_empty() {
            let fresh = self.ground_patches(&miss_discs);
            for ((id, root), patch) in miss_ids.into_iter().zip(fresh) {
                if let Some(ik) = self
                    .animated
                    .get_mut(&id)
                    .and_then(|e| e.animator.ik.as_mut())
                {
                    ik.patch_cache = Some((root, ground_rev, patch));
                }
            }
        }

        t = crate::platform::time::Instant::now();
        // Probing the ground under every foot reads the world only: on the
        // frame's threads, results in the characters' order.
        let probe = |&(id, root, soles, settings, to_model): &(
            EntityId,
            Vec3,
            [Vec3; 2],
            crate::anim::FootIk,
            Mat4,
        )| {
            let max = settings.max_step;
            let patch = self
                .animated
                .get(&id)
                .and_then(|e| e.animator.ik.as_ref())
                .and_then(|ik| ik.patch_cache.as_ref())
                .map(|(_, _, p)| p);
            let empty = crate::ground_probe::GroundPatch::default();
            let patch = patch.unwrap_or(&empty);
            // Per foot: the ground's height over the origin (eased: steps
            // and slopes), and what the clip's own sole needs to stand
            // on its floor (at once: it changes every frame of a walk).
            let parts = soles.map(|sole| {
                let from = Vec3::new(sole.x, root.y.max(sole.y) + max, sole.z);
                let lift = sole.y - root.y;
                let want = if lift <= 0.0 {
                    0.0
                } else if lift < PLANT {
                    lift * lift / PLANT
                } else {
                    lift
                };
                self.ground_below_in(patch, from, 2.0 * max + 0.5, Some(id))
                    .map(|g| ((g - root.y).clamp(-max, max), want - lift))
            });
            (id, parts, settings, to_model)
        };
        let updates: Vec<_> = if legs.len() >= ANIM_PARALLEL_POSES {
            crate::parallel::frame_map(&legs, probe)
        } else {
            legs.iter().map(probe).collect()
        };
        self.step_spans.mark("anim.feet_probe", &mut t);
        for (id, parts, settings, to_model) in updates {
            let Some(e) = self.animated.get_mut(&id) else {
                continue;
            };
            let Some(ik) = e.animator.ik.as_mut() else {
                continue;
            };
            let k = 1.0 - (-settings.response * dt.max(0.0)).exp();
            let max = settings.max_step;
            let fix = parts.map(|p| p.map_or(0.0, |(_, f)| f));
            // Up at once (a foot never stays inside a kerb or a step it
            // walked onto), down eased (no snapping off ledges).
            let follow = |now: &mut f32, to: f32| {
                *now = if to > *now {
                    to
                } else {
                    *now + (to - *now) * k
                };
            };
            for (now, p) in ik.ground.iter_mut().zip(parts) {
                follow(now, p.map_or(0.0, |(g, _)| g));
            }
            let lower = match parts {
                [Some(a), Some(b)] => a.0.min(b.0),
                [Some(a), None] | [None, Some(a)] => a.0.min(0.0),
                [None, None] => 0.0,
            };
            follow(&mut ik.ground_drop, lower);
            for ((foot, g), f) in ik.feet.iter_mut().zip(ik.ground).zip(fix) {
                *foot = to_model.transform_vector3(Vec3::Y * (g + f).clamp(-max, max));
            }
            let drop = if settings.drop_hips {
                (ik.ground_drop + fix[0].min(fix[1])).clamp(-max, max)
            } else {
                0.0
            };
            ik.drop = to_model.transform_vector3(Vec3::Y * drop);
            // Foot IK updated: invalidate final pose only (cached FK stays valid!).
            e.animator.invalidate_ik();
        }
    }

    /// Bodies on the ground as it is (see [`Self::set_footing`]).
    fn tick_footing(&mut self, dt: f32) {
        // How far a gathered patch of ground reaches beyond the body.
        const PAD: f32 = 3.0;
        let mut on: Vec<(EntityId, &mut AnimatedEntity)> = (self.animated.iter_mut())
            .filter(|(_, e)| e.animator.footing.is_some())
            .map(|(id, e)| (*id, e))
            .collect();
        if on.is_empty() {
            return;
        }
        crate::parallel::frame_each_mut(
            &mut on,
            crate::anim::PoseScratch::default,
            |scratch, _, (_, e)| {
                e.animator.prepare_fk(scratch);
                if let Some(mut f) = e.animator.footing.take() {
                    let globals = e.animator.cached_fk_globals().expect("just prepared");
                    f.look(globals, e.transform);
                    e.animator.footing = Some(f);
                }
            },
        );
        // In spawn order, so that a run repeats exactly.
        on.sort_unstable_by_key(|(id, _)| *id);
        let discs: Vec<(EntityId, Vec3, f32)> = on
            .iter()
            .filter_map(|(id, e)| {
                let f = e.animator.footing.as_ref()?;
                let scale = e.transform.y_axis.truncate().length();
                let due = f.asks.iter().any(|a| a.due());
                due.then(|| (*id, e.transform.w_axis.truncate(), f.reach() * scale + PAD))
            })
            .collect();
        drop(on);
        let rev = self.ground_revision();
        let mut missing = Vec::new();
        for &(id, at, reach) in &discs {
            let footing = |w: &mut Self| {
                let e = w.animated.get_mut(&id)?;
                e.animator.footing.as_mut()?.patch.take()
            };
            let kept = footing(self).filter(|(was, _, _)| was.distance(at) < PAD - 0.5);
            let kept = kept.and_then(|(was, mut since, patch)| {
                let same = self.ground.validate_patch(&mut since, was, reach);
                same.then_some((was, since, patch))
            });
            match kept {
                Some(p) => self.keep_patch(id, p),
                None => missing.push((id, at, reach)),
            }
        }
        let asked: Vec<(Vec3, f32)> = missing.iter().map(|&(_, at, r)| (at, r)).collect();
        let fresh = self.ground_patches(&asked);
        for ((id, at, _), patch) in missing.into_iter().zip(fresh) {
            self.keep_patch(id, (at, rev, patch));
        }
        // Looking for the ground only reads the world: on the frame's threads.
        let look = |&(id, _, _): &(EntityId, Vec3, f32)| -> Vec<(usize, Option<f32>)> {
            let Some((f, e)) =
                (self.animated.get(&id)).and_then(|e| Some((e.animator.footing.as_ref()?, e)))
            else {
                return Vec::new();
            };
            let Some((_, _, patch)) = &f.patch else {
                return Vec::new();
            };
            let deep = f.depth() * e.transform.y_axis.truncate().length();
            (f.asks.iter().enumerate())
                .filter(|(_, a)| a.due())
                .map(|(i, a)| {
                    let from = a.at + Vec3::Y * deep;
                    (i, self.floor_below_in(patch, from, 2.0 * deep, id))
                })
                .collect()
        };
        let found = crate::parallel::frame_map(&discs, look);
        for ((id, _, _), found) in discs.iter().zip(found) {
            let f = (self.animated.get_mut(id)).and_then(|e| e.animator.footing.as_mut());
            let Some(f) = f else { continue };
            for (i, ground) in found {
                f.asks[i].answer(ground);
            }
        }
        for e in self.animated.values_mut() {
            let Some(mut f) = e.animator.footing.take() else {
                continue;
            };
            let lifeless = e.graph.as_ref().is_some_and(|g| g.mood().lifeless);
            if let Some(globals) = e.animator.cached_fk_globals() {
                f.settle(globals, e.transform, lifeless, dt.max(0.0));
            }
            e.animator.footing = Some(f);
            e.animator.invalidate_ik();
        }
    }

    fn keep_patch(&mut self, id: EntityId, patch: (Vec3, u64, crate::ground_probe::GroundPatch)) {
        if let Some(f) = (self.animated.get_mut(&id)).and_then(|e| e.animator.footing.as_mut()) {
            f.patch = Some(patch);
        }
    }

    /// Each foot's lowest sole point in the world as drawn now (after foot
    /// IK), for checks that feet stand on the ground. `None` without legs.
    pub fn sole_points(&self, id: EntityId) -> Option<[Vec3; 2]> {
        let e = self.animated.get(&id)?;
        let model = e.animator.model();
        let (legs, soles) = match e.animator.ik.as_ref() {
            Some(ik) => (ik.legs, ik.soles),
            None => {
                let legs = model.skeleton.find_legs()?;
                (legs, legs.map(|l| model.sole_points(l.foot)))
            }
        };
        let owned;
        let globals = match e.animator.cached_globals() {
            Some(g) => g,
            None => {
                owned = e.animator.joint_globals();
                &owned
            }
        };
        Some([0, 1].map(|i| {
            let g = e.transform * globals[legs[i].foot];
            let [heel, toe] = soles[i].map(|p| g.transform_point3(p));
            if heel.y <= toe.y {
                heel
            } else {
                toe
            }
        }))
    }

    /// How fast an animated entity's `clip` carries it over the ground,
    /// m/s at scale 1 ([`AnimatedModel::ground_speed`]): set the animation
    /// speed to the real speed divided by this and the feet do not skate.
    pub fn animation_ground_speed(&self, id: EntityId, clip: &str) -> EngineResult<Option<f32>> {
        Ok(self
            .animated_entity(id)?
            .animator
            .model()
            .ground_speed(clip))
    }

    /// Look up one skinned/animated entity by its typed render identity.
    pub fn animated_entity(&self, id: EntityId) -> EngineResult<&AnimatedEntity> {
        self.animated.get(&id).ok_or(EngineError::UnknownEntity)
    }
    pub fn animated_entities(&self) -> impl Iterator<Item = (&EntityId, &AnimatedEntity)> {
        self.animated_order
            .iter()
            .filter_map(|id| self.animated.get(id).map(|e| (id, e)))
    }
}
