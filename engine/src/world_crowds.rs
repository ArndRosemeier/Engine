//! `World`'s crowds (see `crate::crowd`).

use super::{EntityId, World};
use crate::anim::{AnimatedModel, AnimationProfile, Locomotion};
use crate::crowd::{
    far_model, spread, Crowd, CrowdAgent, CrowdAgentId, CrowdId, CrowdKind, CrowdProfile, Feet,
    IDLE, NEAR_PER_TICK, POSES, WALK,
};
use crate::error::{EngineError, EngineResult};
use crate::place::Place;
use std::sync::Arc;

fn no_crowd(id: CrowdId) -> EngineError {
    EngineError::InvalidValue(format!("no crowd {}", id.0))
}

fn no_agent(id: CrowdAgentId) -> EngineError {
    EngineError::InvalidValue(format!("no crowd agent {}", id.0))
}

impl World {
    pub(crate) fn turn_crowd_agent(
        &mut self,
        id: EntityId,
        rig: &Arc<crate::anim_life::LifeRig>,
        turn: &crate::anim_life::turn::Turning,
    ) {
        if let Some(e) = self.animated.get_mut(&id).filter(|e| e.graph.is_none()) {
            turn.animate(&mut e.animator, rig, e.transform);
        }
    }

    /// A crowd of `model` (which needs the profile's idle and walk clips).
    pub fn add_crowd(
        &mut self,
        model: Arc<AnimatedModel>,
        profile: CrowdProfile,
    ) -> EngineResult<CrowdId> {
        self.add_crowd_with_feet(model, profile, Feet::Standard)
    }

    pub(crate) fn add_crowd_with_feet(
        &mut self,
        model: Arc<AnimatedModel>,
        profile: CrowdProfile,
        feet: Feet,
    ) -> EngineResult<CrowdId> {
        let clips = profile.validate(&model)?;
        // (Taken out: the crowd's profile is copied every frame.)
        let mut profile = profile;
        let simplified = profile.far_simplified.take();
        let (far, far_source) = match (&profile.far_model, simplified) {
            (Some(m), _) => (Some(m.clone()), Vec::new()),
            (None, Some(f)) => (Some(f.model), f.source),
            (None, None) if profile.far_detail < 1.0 => {
                let (far, source) = far_model(&model, profile.far_detail);
                (Some(Arc::new(far)), source)
            }
            (None, None) => (None, Vec::new()),
        };
        let crowd = Crowd::new(CrowdKind {
            feet,
            model,
            profile,
            clips,
            far,
            far_source,
        });
        if let Some(i) = self.crowds.iter().position(|c| c.is_none()) {
            self.crowds[i] = Some(crowd);
            return Ok(CrowdId(i as u32));
        }
        self.crowds.push(Some(crowd));
        Ok(CrowdId(self.crowds.len() as u32 - 1))
    }

    /// Remove a crowd and the full characters standing in for its agents.
    pub fn remove_crowd(&mut self, id: CrowdId) -> bool {
        let Some(crowd) = self.crowds.get_mut(id.0 as usize).and_then(|c| c.take()) else {
            return false;
        };
        for a in crowd.agents.iter().flatten() {
            if let Some(e) = a.near {
                self.despawn(e);
            }
        }
        true
    }

    fn crowd_mut(&mut self, id: CrowdId) -> EngineResult<&mut Crowd> {
        self.crowds
            .get_mut(id.0 as usize)
            .and_then(|c| c.as_mut())
            .ok_or(no_crowd(id))
    }

    fn crowd_ref(&self, id: CrowdId) -> EngineResult<&Crowd> {
        self.crowds
            .get(id.0 as usize)
            .and_then(|c| c.as_ref())
            .ok_or(no_crowd(id))
    }

    /// A person in the crowd, standing at `place`.
    pub fn add_crowd_agent(&mut self, crowd: CrowdId, place: Place) -> EngineResult<CrowdAgentId> {
        let c = self.crowd_mut(crowd)?;
        let slot = c
            .agents
            .iter()
            .position(|a| a.is_none())
            .unwrap_or(c.agents.len());
        let agent = CrowdAgent {
            place,
            speed: 0.0,
            clip: IDLE,
            time: spread(slot as u32) * c.duration(IDLE),
            fade: None,
            near: None,
            pose: None,
        };
        if slot == c.agents.len() {
            c.agents.push(Some(agent));
        } else {
            c.agents[slot] = Some(agent);
        }
        Ok(CrowdAgentId(slot as u32))
    }

    /// Move an agent; it walks (at a rate matching `speed_mps`) or idles.
    pub fn set_crowd_agent(
        &mut self,
        crowd: CrowdId,
        agent: CrowdAgentId,
        place: Place,
        speed_mps: f32,
    ) -> EngineResult<()> {
        if !speed_mps.is_finite() || speed_mps < 0.0 {
            return Err(EngineError::InvalidValue(
                "crowd agent speed must be finite and >= 0".into(),
            ));
        }
        let a = self
            .crowd_mut(crowd)?
            .agents
            .get_mut(agent.0 as usize)
            .and_then(|a| a.as_mut())
            .ok_or(no_agent(agent))?;
        a.place = place;
        a.speed = speed_mps;
        Ok(())
    }

    /// Holds an agent in one of the profile's poses (by name; see
    /// [`CrowdProfile::poses`]), or back to idle and walk with `None`. It
    /// still moves with its place; a full character standing in for it
    /// plays the pose too, without foot IK (a seated rider's feet are not
    /// on the ground).
    pub fn set_crowd_agent_pose(
        &mut self,
        crowd: CrowdId,
        agent: CrowdAgentId,
        pose: Option<&str>,
    ) -> EngineResult<()> {
        let c = self.crowd_mut(crowd)?;
        let pose = match pose {
            None => None,
            Some(name) => {
                let k = c
                    .profile
                    .poses
                    .iter()
                    .position(|p| p == name)
                    .ok_or_else(|| {
                        EngineError::InvalidValue(format!(
                            "crowd has no pose {name:?} (it has {:?})",
                            c.profile.poses
                        ))
                    })?;
                Some(POSES + k)
            }
        };
        let a = c
            .agents
            .get_mut(agent.0 as usize)
            .and_then(|a| a.as_mut())
            .ok_or(no_agent(agent))?;
        a.pose = pose;
        Ok(())
    }

    pub fn crowd_agent_place(&self, crowd: CrowdId, agent: CrowdAgentId) -> EngineResult<Place> {
        self.crowd_ref(crowd)?
            .agents
            .get(agent.0 as usize)
            .and_then(|a| a.as_ref())
            .map(|a| a.place)
            .ok_or(no_agent(agent))
    }

    pub fn remove_crowd_agent(&mut self, crowd: CrowdId, agent: CrowdAgentId) -> bool {
        let Ok(c) = self.crowd_mut(crowd) else {
            return false;
        };
        let Some(a) = c.agents.get_mut(agent.0 as usize).and_then(|a| a.take()) else {
            return false;
        };
        if let Some(e) = a.near {
            self.despawn(e);
        }
        true
    }

    pub fn crowd_agent_count(&self, crowd: CrowdId) -> usize {
        self.crowd_ref(crowd)
            .map_or(0, |c| c.agents.iter().flatten().count())
    }

    /// How many agents are full characters right now.
    pub fn crowd_near_count(&self, crowd: CrowdId) -> usize {
        self.crowd_ref(crowd).map_or(0, |c| {
            c.agents
                .iter()
                .flatten()
                .filter(|a| a.near.is_some())
                .count()
        })
    }

    /// The full character standing in for an agent while it is near (to
    /// hit it, put a decal on it, ragdoll it).
    pub fn crowd_agent_character(&self, crowd: CrowdId, agent: CrowdAgentId) -> Option<EntityId> {
        self.crowd_ref(crowd)
            .ok()?
            .agents
            .get(agent.0 as usize)?
            .as_ref()?
            .near
    }

    pub(crate) fn crowds(&self) -> impl Iterator<Item = (CrowdId, &Crowd)> {
        self.crowds
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.as_ref().map(|c| (CrowdId(i as u32), c)))
    }

    /// Animate the far agents and swap the nearest to full characters and
    /// back. Runs every frame before the animations (call it yourself only
    /// when driving the world by hand).
    pub fn tick_crowds(&mut self, dt: f32) {
        let eye = self.camera().eye();
        // A full character is a model, its skin buffers and its animation
        // set up: a few a frame, so a crowd coming into reach (a town's
        // people put out near the camera) never stalls one.
        let mut room = NEAR_PER_TICK;
        for ci in 0..self.crowds.len() {
            let Some(mut crowd) = self.crowds[ci].take() else {
                continue;
            };
            self.tick_crowd(&mut crowd, eye, dt, &mut room);
            self.crowds[ci] = Some(crowd);
        }
    }

    fn tick_crowd(&mut self, crowd: &mut Crowd, eye: glam::Vec3, dt: f32, room: &mut usize) {
        let Crowd { kind, agents } = crowd;
        let CrowdKind {
            profile: p,
            model,
            clips,
            ..
        } = &**kind;
        // The nearest within reach, a little stickier for those already near.
        let mut want: Vec<(f32, usize)> = agents
            .iter()
            .enumerate()
            .filter_map(|(i, a)| {
                let a = a.as_ref()?;
                let d = a.place.position.distance(eye) / if a.near.is_some() { 1.1 } else { 1.0 };
                (d < p.near_m).then_some((d, i))
            })
            .collect();
        want.sort_by(|x, y| x.0.total_cmp(&y.0));
        want.truncate(p.max_near);
        let mut wanted = vec![false; agents.len()];
        for (_, i) in &want {
            wanted[*i] = true;
        }
        // A clip's name, and the clip a full character plays as its idle.
        let clip_name = |clip: usize| -> &str { &model.clips[clips[clip]].name };
        let idle_of = |a: &CrowdAgent| -> &str { a.pose.map_or(p.idle.as_str(), clip_name) };
        let state = |a: &CrowdAgent| {
            if a.clip == WALK {
                Locomotion::Moving {
                    speed_mps: kind.feet.walk_speed(a).max(0.06),
                }
            } else {
                Locomotion::Idle
            }
        };
        for (i, slot) in agents.iter_mut().enumerate() {
            let Some(a) = slot.as_mut() else { continue };
            if let Some(e) = a.near {
                let alive = self.animated.contains_key(&e);
                if alive && wanted[i] {
                    continue;
                }
                // Back into the crowd, at the step the character was on.
                if let Some(anim) = self.animated.get(&e) {
                    let playing = anim.animator.clip_name();
                    a.clip = match a.pose {
                        Some(k) if clip_name(k) == playing => k,
                        _ if playing == p.walk => WALK,
                        _ => IDLE,
                    };
                    a.time = anim.animator.time();
                    a.fade = None;
                }
                a.near = None;
                if alive {
                    self.despawn(e);
                }
            } else if wanted[i] && *room > 0 {
                // Out of the crowd as a full character with the same pose.
                *room -= 1;
                let want_clip = a.wanted_clip();
                if want_clip != a.clip {
                    a.clip = want_clip;
                    a.time = 0.0;
                }
                let Ok(e) = self.spawn_animated_shared(model.clone(), a.place) else {
                    continue;
                };
                let setup = AnimationProfile::new()
                    .idle(idle_of(a))
                    .walk(p.walk.as_str())
                    .walk_speed(p.walk_mps);
                let ok = self.configure_animation(e, setup).is_ok()
                    && self.set_animation_blend(e, p.blend_s).is_ok()
                    && self.set_locomotion(e, state(a)).is_ok();
                if !ok {
                    self.despawn(e);
                    continue;
                }
                if let Some(anim) = self.animated.get_mut(&e) {
                    anim.animator.go_round(!kind.once(a.clip));
                    anim.animator.snap_to(a.time);
                }
                // Up close, feet stand on what is drawn (a rig without
                // legs we can find just goes without); not in a pose.
                if kind.feet.needs_ik(a) {
                    let _ = self.set_foot_ik(e, Some(crate::anim::FootIk::default()));
                }
                a.fade = None;
                a.near = Some(e);
            }
        }
        for a in agents.iter_mut().flatten() {
            match a.near {
                Some(e) => {
                    let want = a.wanted_clip();
                    let posed_before = a.clip >= POSES;
                    let changed = want != a.clip && (want >= POSES || posed_before);
                    a.clip = want;
                    if changed {
                        // Into a pose or out of one: the character's idle
                        // becomes that clip, and feet stand only when not
                        // posed.
                        let setup = AnimationProfile::new()
                            .idle(idle_of(a))
                            .walk(p.walk.as_str())
                            .walk_speed(p.walk_mps);
                        if let Some(anim) = self.animated.get_mut(&e) {
                            anim.animator.go_round(true); // to take the new clip
                            let _ = anim.animator.configure_profile(setup);
                            anim.animator.go_round(!kind.once(want));
                        }
                        let ik = kind.feet.needs_ik(a).then(crate::anim::FootIk::default);
                        let _ = self.set_foot_ik(e, ik);
                    }
                    if let Some(anim) = self.animated.get_mut(&e) {
                        if matches!(kind.feet, Feet::Four { .. }) {
                            anim.animator.set_speed(kind.feet.pose_rate(a));
                        }
                        let m = a.place.to_matrix();
                        if anim.transform != m {
                            anim.transform = m;
                            self.hierarchy.mark_moved(e);
                        }
                        let want_state = state(a);
                        if anim.animator.locomotion() != want_state || !anim.animator.is_looping() {
                            let _ = anim.animator.set_locomotion(want_state);
                        }
                    }
                }
                None => crate::crowd::advance(kind, a, dt),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;
    use std::sync::Arc;

    fn character() -> Arc<AnimatedModel> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../examples/model_viewer/assets/character.glb"
        );
        let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples");
        Arc::new(
            AnimatedModel::load_with(path, examples, &crate::limits::EngineLimits::default())
                .unwrap(),
        )
    }

    #[test]
    #[ignore = "full"]
    fn a_pose_that_ends_is_held_near_and_far() {
        for near_m in [0.0, 16.0] {
            let mut world = World::new();
            let profile = CrowdProfile::new("idle", "walk")
                .poses(["walk", "idle"])
                .played_once(["walk"])
                .near(near_m, 2);
            let crowd = world.add_crowd(character(), profile).unwrap();
            let agent = world.add_crowd_agent(crowd, Place::default()).unwrap();
            world.look_first_person((-5.0, 1.7, 0.0), 90.0, 0.0);
            let run = |world: &mut World, pose: &str| {
                let name = Some(pose);
                world.set_crowd_agent_pose(crowd, agent, name).unwrap();
                for _ in 0..200 {
                    world.tick_crowds(0.1);
                    world.tick_animations(0.1);
                }
                let c = world.crowd_ref(crowd).unwrap();
                let a = c.agents[0].as_ref().unwrap();
                let at = a.near.map_or(a.time, |e| {
                    let body = world.animated_entity(e).unwrap().animator();
                    assert_eq!(body.clip_name(), pose);
                    body.time()
                });
                assert_eq!(a.near.is_some(), near_m > 0.0);
                (at, c.duration(a.clip))
            };
            let (at, ends) = run(&mut world, "walk");
            assert_eq!(at, ends, "held as it ends ({near_m} m)");
            let (at, ends) = run(&mut world, "idle");
            assert!(at < ends, "the next pose goes round again ({near_m} m)");
        }
    }

    #[test]
    #[ignore = "full"]
    fn near_agents_become_characters_at_the_same_step() {
        let mut world = World::new();
        let crowd = world
            .add_crowd(
                character(),
                CrowdProfile::new("idle", "walk")
                    .near(16.0, 2)
                    .walk_speed(1.3),
            )
            .unwrap();
        let agents: Vec<_> = (0..5)
            .map(|i| {
                world
                    .add_crowd_agent(crowd, Place::new(i as f32 * 10.0, 0.0, 0.0))
                    .unwrap()
            })
            .collect();
        world.look_first_person((-5.0, 1.7, 0.0), 90.0, 0.0);
        for a in &agents {
            let p = world.crowd_agent_place(crowd, *a).unwrap();
            world.set_crowd_agent(crowd, *a, p, 1.3).unwrap();
        }
        let dt = 1.0 / 60.0;
        for _ in 0..30 {
            world.tick_crowds(dt);
            world.tick_animations(dt);
        }
        // Two within 16 m, at most two at once.
        assert_eq!(world.crowd_near_count(crowd), 2);
        let e = world.crowd_agent_character(crowd, agents[0]).unwrap();
        assert!(world.crowd_agent_character(crowd, agents[3]).is_none());

        // Walking away hands the step back without a jump in phase.
        let step = world.animated_entity(e).unwrap().animator().time();
        world.look_first_person((-500.0, 1.7, 0.0), 90.0, 0.0);
        world.tick_crowds(dt);
        assert_eq!(world.crowd_near_count(crowd), 0);
        assert!(!world.contains_animated(e));
        let c = world.crowds().next().unwrap().1;
        let back = c.agents[0].as_ref().unwrap();
        assert_eq!(back.clip, crate::crowd::WALK);
        assert!(
            (back.time - step - dt * 1.0).abs() < 0.02,
            "{step} -> {}",
            back.time
        );
        assert_eq!(world.crowd_agent_count(crowd), 5);
        assert!(world.remove_crowd(crowd));
    }

    #[test]
    #[ignore = "full"]
    fn posed_agents_hold_their_pose_far_and_near() {
        let mut world = World::new();
        let crowd = world
            .add_crowd(
                character(),
                CrowdProfile::new("idle", "walk")
                    .near(16.0, 4)
                    .poses(["walk"]),
            )
            .unwrap();
        // An unknown pose is refused, a known one taken.
        let a = world
            .add_crowd_agent(crowd, Place::new(60.0, 0.0, 0.0))
            .unwrap();
        assert!(world.set_crowd_agent_pose(crowd, a, Some("sit")).is_err());
        world.set_crowd_agent_pose(crowd, a, Some("walk")).unwrap();
        world.look_first_person((0.0, 1.7, 0.0), 90.0, 0.0);
        let dt = 1.0 / 60.0;
        // Standing still, far: it plays its pose, not idle.
        for _ in 0..30 {
            world.tick_crowds(dt);
        }
        let agent = |w: &World| w.crowds().next().unwrap().1.agents[0].clone().unwrap();
        assert_eq!(agent(&world).clip, crate::crowd::POSES);
        // Near: a character playing the pose, with no foot IK.
        world
            .set_crowd_agent(crowd, a, Place::new(5.0, 0.0, 0.0), 0.0)
            .unwrap();
        world.tick_crowds(dt);
        world.tick_animations(dt);
        let e = world.crowd_agent_character(crowd, a).unwrap();
        let anim = world.animated_entity(e).unwrap().animator();
        assert_eq!(anim.clip_name(), "walk");
        assert!(anim.ik.is_none());
        // Let go: back to idle, feet on the ground again.
        world.set_crowd_agent_pose(crowd, a, None).unwrap();
        world.tick_crowds(dt);
        world.tick_animations(1.0);
        let anim = world.animated_entity(e).unwrap().animator();
        assert_eq!(anim.clip_name(), "idle");
        assert!(anim.ik.is_some());
        assert_eq!(world.crowds().next().unwrap().1.clips.len(), 3);
    }
}
