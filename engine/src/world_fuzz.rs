//! A random world: things are spawned, hung on each other, given bodies, joints, triggers and
//! characters, moved, knocked over and taken away in any order, and after every few steps the
//! world must still hold together: no broken numbers, no link to something gone, the same
//! world for the same seed, and nothing left over once everything is despawned.
//!
//! `ENGINE_FUZZ_SEEDS=200 cargo test -p engine --lib a_random_world -- --ignored`

use super::*;
use crate::anim::AnimatedModel;
use crate::physics::{Body, BodyShape, Character, Joint, JointId, Trigger};
use crate::rng::SplitMix64;
use std::sync::OnceLock;

struct Tag(u64);

struct Fuzz {
    world: World,
    rng: SplitMix64,
    ids: Vec<EntityId>,
    animated: Vec<EntityId>,
    joints: Vec<JointId>,
    lamps: Vec<crate::lamps::LampId>,
    crowds: Vec<crate::crowd::CrowdId>,
    buildings: Vec<EntityId>,
    lods: Vec<LodId>,
    solids: Vec<crate::solids::SolidsId>,
    boxes: Vec<crate::world::ColliderBox>,
    spells: Vec<crate::fx::FxHandle>,
    /// What was done, for a failure's message.
    log: Vec<String>,
    /// An answer that cannot be right, found while acting.
    wrong: Option<String>,
}

/// Spells of the example, for their layers of every kind.
fn spells() -> &'static [crate::fx::Fx] {
    static ALL: OnceLock<Vec<crate::fx::Fx>> = OnceLock::new();
    ALL.get_or_init(|| {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples/spell_fx/fx");
        ["fire_bolt", "root", "shadow_curse", "lightning"]
            .map(|name| {
                let text = std::fs::read_to_string(format!("{dir}/{name}.json")).unwrap();
                crate::fx::Fx::from_json(&text, std::path::Path::new(dir)).unwrap()
            })
            .into()
    })
}

pub(crate) fn person_model() -> Arc<AnimatedModel> {
    static MODEL: OnceLock<Arc<AnimatedModel>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples");
            let path = format!("{examples}/model_viewer/assets/character.glb");
            let limits = EngineLimits::default();
            let mut m = AnimatedModel::load_with(path, examples, &limits).unwrap();
            // Only the bones matter here.
            for mesh in &mut m.meshes {
                mesh.albedo = None;
                mesh.maps = Default::default();
            }
            Arc::new(m)
        })
        .clone()
}

fn tower() -> Arc<crate::building::BuildingPlan> {
    static PLAN: OnceLock<Arc<crate::building::BuildingPlan>> = OnceLock::new();
    PLAN.get_or_init(|| {
        let spec = crate::building::TowerSpec::default();
        Arc::new(crate::building::BuildingPlan::tower(&spec).unwrap())
    })
    .clone()
}

impl Fuzz {
    fn new(seed: u64) -> Fuzz {
        let mut world = World::new();
        world.set_destruction_effects(false);
        let mut rng = SplitMix64::new(seed);
        let ground = [
            crate::physics::PhysicsGround::Auto,
            crate::physics::PhysicsGround::Plane(-1.0),
            crate::physics::PhysicsGround::None,
        ][(rng.next_u64() % 3) as usize];
        let settings = crate::physics::PhysicsSettings {
            ground,
            ..world.physics_settings()
        };
        world.set_physics_settings(settings).unwrap();
        Fuzz {
            world,
            rng,
            ids: vec![],
            animated: vec![],
            joints: vec![],
            lamps: vec![],
            crowds: vec![],
            buildings: vec![],
            lods: vec![],
            solids: vec![],
            boxes: vec![],
            spells: vec![],
            log: vec![],
            wrong: None,
        }
    }

    fn below(&mut self, n: usize) -> usize {
        (self.rng.next_u64() % n.max(1) as u64) as usize
    }

    fn unit(&mut self) -> f32 {
        (self.rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn within(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    fn point(&mut self, r: f32) -> Vec3 {
        Vec3::new(self.within(-r, r), self.within(-1.0, r), self.within(-r, r))
    }

    fn place(&mut self) -> Place {
        let p = self.point(6.0);
        let yaw = self.within(-720.0, 720.0);
        let scale = [1.0, 1.0, 0.3, 2.5][self.below(4)];
        Place::new(p.x, p.y, p.z)
            .with_yaw_deg(yaw)
            .with_scale(scale)
    }

    /// Something of the world, now and then something that is long gone.
    fn any(&mut self) -> Option<EntityId> {
        let n = self.ids.len();
        let i = self.below(n);
        self.ids.get(i).copied()
    }

    fn person(&mut self) -> Option<EntityId> {
        let n = self.animated.len();
        let i = self.below(n);
        self.animated.get(i).copied()
    }

    fn body(&mut self) -> Body {
        let kind = [Body::dynamic(), Body::fixed(), Body::kinematic()][self.below(3)].clone();
        let size = self.within(0.1, 1.5);
        let shape = match self.below(6) {
            0 => BodyShape::Box(Vec3::new(size, size * 0.5, size)),
            1 => BodyShape::Ball(size),
            2 => BodyShape::Capsule {
                half_height: size,
                radius: size * 0.4,
            },
            3 => BodyShape::BoundingBox,
            4 => BodyShape::Mesh,
            _ => BodyShape::Hull,
        };
        let v = self.point(12.0);
        kind.shape(shape).velocity(v)
    }

    fn joint(&mut self) -> Joint {
        let axis = self.point(1.0) + Vec3::splat(0.01);
        let made = match self.below(5) {
            0 => Joint::weld(),
            1 => Joint::hinge(axis).limits(-40.0, 90.0).motor(60.0, 50.0),
            2 => Joint::ball(),
            3 => Joint::slider(axis).limits(-1.0, 2.0),
            _ => Joint::rope(1.5),
        };
        if self.unit() < 0.5 {
            let at = self.point(5.0);
            made.at(at)
        } else {
            made
        }
    }

    fn say(&mut self, what: impl Into<String>) {
        self.log.push(what.into());
    }

    /// One random thing. Refusals are fine; panics and broken worlds are not.
    fn act(&mut self) {
        let id = self.any();
        if self.unit() < 0.35 {
            return self.act_more(id);
        }
        let what = self.below(40);
        match what {
            0..=4 if self.ids.len() < 40 => {
                let size = self.within(0.2, 1.5);
                let mesh =
                    crate::mesh::Shape::box_at((0.0, 0.0, 0.0), (size, size, size), Color::WHITE);
                let place = self.place();
                let id = self.world.place(mesh.unwrap(), place).unwrap();
                self.say(format!("spawn {id}"));
                self.world.insert(id, Tag(id.raw())).unwrap();
                self.ids.push(id);
            }
            5 if self.animated.len() < 4 => {
                let place = self.place().with_scale(1.0);
                let id = self
                    .world
                    .spawn_animated_shared(person_model(), place)
                    .unwrap();
                self.say(format!("person {id}"));
                self.ids.push(id);
                self.animated.push(id);
            }
            6 => {
                let place = self.place();
                let id = self.world.spawn_pivot(place);
                self.say(format!("pivot {id}"));
                self.ids.push(id);
            }
            7..=9 => {
                if let Some(id) = id {
                    self.say(format!("despawn {id}"));
                    self.world.despawn(id);
                }
            }
            10..=14 => {
                if let Some(id) = id {
                    let body = self.body();
                    let ok = self.world.add_body(id, body.clone()).is_ok();
                    self.say(format!("body {id} {:?} {:?} {ok}", body.kind, body.shape));
                }
            }
            15 => {
                if let Some(id) = id {
                    self.say(format!("no body {id}"));
                    self.world.remove_body(id);
                }
            }
            16..=18 => {
                if let (Some(a), Some(b)) = (id, self.any()) {
                    let place = self.place();
                    let ok = self.world.attach(a, b, place).is_ok();
                    self.say(format!("attach {a} to {b} {ok}"));
                }
            }
            19 => {
                if let Some(id) = id {
                    let ok = self.world.detach(id).is_ok();
                    self.say(format!("detach {id} {ok}"));
                }
            }
            20..=22 => {
                if let (Some(a), Some(b)) = (id, self.any()) {
                    let joint = self.joint();
                    let made = if self.unit() < 0.5 {
                        self.world.add_joint(a, b, joint)
                    } else {
                        self.world.pin(a, joint)
                    };
                    self.say(format!("joint {a} {b} {}", made.is_ok()));
                    self.joints.extend(made);
                }
            }
            23 => {
                let n = self.joints.len();
                if n > 0 {
                    let i = self.below(n);
                    let j = self.joints[i];
                    self.say(format!("no joint {j:?}"));
                    self.world.remove_joint(j);
                }
            }
            24..=25 => {
                if let Some(id) = id {
                    let mut c = Character::default();
                    if self.unit() < 0.5 {
                        c = c.climbs().swims();
                    }
                    let ok = self.world.add_character(id, c).is_ok();
                    self.say(format!("character {id} {ok}"));
                }
            }
            26..=28 => {
                if let Some(id) = id {
                    let v = self.point(8.0);
                    let walked = self.world.walk(id, v).is_ok();
                    if self.unit() < 0.3 {
                        let _ = self.world.jump(id, 5.0);
                    }
                    if self.unit() < 0.1 {
                        self.world.remove_character(id);
                    }
                    self.say(format!("walk {id} {walked}"));
                }
            }
            29 => {
                if let Some(id) = id {
                    let ok = self.world.add_trigger(id, Trigger::ball(2.0)).is_ok();
                    self.say(format!("trigger {id} {ok}"));
                }
            }
            30..=32 => {
                if let Some(id) = id {
                    let place = self.place();
                    let ok = self.world.set_place(id, place).is_ok();
                    self.say(format!("move {id} {ok}"));
                }
            }
            33 => {
                let at = self.point(5.0);
                self.say("blast");
                self.world.blast(at, 6.0, 10.0);
                if self.unit() < 0.5 {
                    self.world.knock_down_in(at, 6.0, 5.0);
                }
            }
            34 => {
                if let Some(id) = self.person() {
                    let hit = self.point(300.0);
                    let ok = self
                        .world
                        .knock_down(id, crate::ragdoll::Knock::new(hit))
                        .is_ok();
                    self.say(format!("knock {id} {ok}"));
                }
            }
            35 => {
                let at = self.point(5.0);
                let lamp = crate::lamps::Lamp::point(at, Color::WHITE, 1.0, 5.0);
                let lamp = self.world.add_lamp(lamp).unwrap();
                if let Some(id) = id {
                    let _ = self.world.attach_lamp(lamp, id, Vec3::Y);
                }
                self.say(format!("lamp {lamp:?} on {id:?}"));
                self.lamps.push(lamp);
            }
            36 => {
                if self.crowds.is_empty() {
                    let profile = crate::crowd::CrowdProfile::new("idle", "walk");
                    self.crowds
                        .push(self.world.add_crowd(person_model(), profile).unwrap());
                }
                let place = self.place().with_scale(1.0);
                let crowd = self.crowds[0];
                let _ = self.world.add_crowd_agent(crowd, place);
                self.say("agent");
            }
            37 if self.buildings.len() < 2 => {
                let place = self.place().with_scale(1.0);
                let id = self.world.spawn_building(tower(), place).unwrap();
                self.say(format!("building {id}"));
                self.ids.push(id);
                self.buildings.push(id);
            }
            38 => {
                let at = self.point(6.0);
                self.say("hit buildings");
                self.world.hit_buildings(at, 2.5, 50.0);
            }
            _ => {
                if let Some(id) = id {
                    let v = self.point(20.0);
                    let _ = self.world.push(id, v);
                    let _ = self.world.set_body_velocity(id, v);
                    self.say(format!("push {id}"));
                }
            }
        }
    }

    /// Animation, effects, detail levels, solids, doorways, rooms and names.
    fn act_more(&mut self, id: Option<EntityId>) {
        let person = self.person();
        let clips: Vec<&str> = ["idle", "walk", "run", "no such clip"].to_vec();
        let clip = clips[self.below(clips.len())];
        match self.below(25) {
            0..=1 => {
                if let Some(p) = person {
                    let ok = match self.below(3) {
                        0 => self.world.play_animation(p, clip),
                        1 => self.world.play_animation_once(p, clip),
                        _ => {
                            let fade = crate::anim_layers::LayerPlay::once();
                            self.world.play_layer(p, "upper", clip, fade)
                        }
                    };
                    self.say(format!("clip {clip} on {p} {}", ok.is_ok()));
                }
            }
            2 => {
                if let Some(p) = person {
                    let speed_mps = self.within(0.0, 6.0);
                    let walk = crate::anim::Locomotion::Moving { speed_mps };
                    let ok = self.world.set_locomotion(p, walk).is_ok();
                    self.say(format!("gait of {p} {speed_mps} {ok}"));
                }
            }
            3..=4 => {
                if let Some(p) = person {
                    let at = self.point(8.0);
                    let look = (self.unit() < 0.7).then(|| crate::anim_ik::LookAt::at(at));
                    let _ = self.world.set_look_at(p, look);
                    let feet = (self.unit() < 0.7).then(crate::anim::FootIk::default);
                    let _ = self.world.set_foot_ik(p, feet);
                    let eyes = (self.unit() < 0.5).then(crate::anim_eyes::Eyes::default);
                    let _ = self.world.set_eyes(p, eyes);
                    self.say(format!("{p} looks at {at}"));
                }
            }
            5 => {
                if let (Some(p), Some(a)) = (person, id) {
                    let bones = person_model().skeleton.joint_names.clone();
                    let bone = bones[self.below(bones.len())].clone();
                    let place = self.place();
                    let ok = self.world.attach_to_bone(a, p, &bone, place).is_ok();
                    self.say(format!("{a} on {bone} of {p} {ok}"));
                }
            }
            6..=9 => {
                if let (Some(a), Some(b)) = (id, self.any()) {
                    let which = self.below(spells().len());
                    let play = match self.below(3) {
                        0 => crate::fx::FxPlay::between(a, b),
                        1 => crate::fx::FxPlay::on(a),
                        _ => crate::fx::FxPlay::points(self.point(5.0), self.point(5.0)),
                    };
                    let play = play.cast_time(self.unit()).power(self.within(0.2, 3.0));
                    let made = self.world.play_fx(&spells()[which], play);
                    self.say(format!("spell {which} {a} to {b} {}", made.is_ok()));
                    self.spells.extend(made);
                }
            }
            10 => {
                let n = self.spells.len();
                if n > 0 {
                    let i = self.below(n);
                    self.world.stop_fx(self.spells[i]);
                    self.say("stop spell");
                }
            }
            11 => {
                if let Some(id) = id {
                    let fx = crate::body_fx::BodyFx::frost(id).amount(0.5);
                    let _ = self.world.body_fx_mut().spawn(fx);
                    let jet = crate::plumes::Plume::thruster(Vec3::ZERO, Vec3::Z, 0.1);
                    let _ = self.world.plumes_mut().spawn_on(id, jet);
                    let _ = self.world.set_label(id, crate::labels::Label::new("thing"));
                    let hide = self.unit() < 0.5;
                    let _ = self.world.set_unseen(id, hide);
                    let _ = self.world.set_exterior(id, hide);
                    self.say(format!("frost and name on {id}"));
                }
            }
            12..=13 if self.lods.len() < 4 => {
                let cube = |s: f32| {
                    crate::mesh::Shape::box_at((0.0, 0.0, 0.0), (s, s, s), Color::WHITE).unwrap()
                };
                let levels = vec![
                    crate::lod::LodLevel::new(cube(1.0), 20.0),
                    crate::lod::LodLevel::new(cube(0.9), 200.0),
                ];
                let places = [self.place(), self.place()];
                let lod = self.world.spawn_lod_at(levels, &places).unwrap();
                self.say(format!("lod {lod:?}"));
                self.lods.push(lod);
            }
            14..=15 => {
                let n = self.lods.len();
                if n > 0 {
                    let i = self.below(n);
                    let lod = self.lods[i];
                    if self.unit() < 0.3 {
                        self.world.despawn_lod(lod);
                        self.lods.remove(i);
                        self.say(format!("no lod {lod:?}"));
                    } else if let Some(id) = id {
                        let place = self.place();
                        let ok = self.world.attach_lod(lod, id, place).is_ok();
                        self.say(format!("lod {lod:?} on {id} {ok}"));
                    }
                }
            }
            16..=17 => {
                let foot = self.point(5.0);
                let post = crate::solids::Solid::Post {
                    foot,
                    radius: 0.3,
                    height: 3.0,
                };
                let set = self.world.add_solids(vec![post]).unwrap();
                self.solids.push(set);
                let half = Vec3::splat(self.within(0.1, 2.0));
                let place = self.place();
                self.boxes
                    .push(self.world.add_collider_box(place, half).unwrap());
                self.say("solids");
            }
            18 => {
                if let Some(set) = self.solids.pop() {
                    self.world.remove_solids(set);
                }
                if let Some(b) = self.boxes.pop() {
                    self.world.remove_collider_box(b);
                }
                self.say("no solids");
            }
            19 => {
                if let (Some(a), Some(b)) = (id, self.any()) {
                    let made = self.world.create_portal(a, b, Default::default());
                    self.say(format!("doorway {a} {b} {}", made.is_ok()));
                }
            }
            20 => {
                let hz = [None, Some(20.0), Some(60.0)][self.below(3)];
                self.world.set_sim_rate(hz).unwrap();
                self.say(format!("rate {hz:?}"));
            }
            21 => {
                if let Some(id) = id {
                    self.world.begin_sim_step();
                    let place = self.place();
                    let ok = self.world.set_sim_place(id, place).is_ok();
                    self.say(format!("sim place {id} {ok}"));
                }
            }
            23 => {
                // Everything falls towards a point, or straight down again.
                let to = self.point(4.0);
                let pull = move |p: &crate::physics::FieldProbe| {
                    (to - p.position).normalize_or_zero() * 6.0
                };
                let on = self.below(3) > 0;
                self.world
                    .set_gravity_field(on.then(|| Arc::new(pull) as crate::physics::SharedField));
                self.say(format!("pull {on}"));
            }
            22 => {
                if let Some(id) = id {
                    let agent = NavAgent::new(2.0);
                    let _ = self.world.add_nav_agent(id, agent);
                    let goal = self.point(6.0);
                    let _ = self.world.set_nav_goal(id, Some(goal));
                    self.say(format!("agent {id}"));
                }
            }
            _ => {
                let (from, to) = (self.point(8.0), self.point(8.0));
                let slid = self.world.slide(from, to, 0.4);
                assert!(slid.is_finite(), "slide from {from} to {to} gave {slid}");
                let dir = to - from;
                if let Some(hit) = self.world.cast_ray(from, dir, 50.0) {
                    assert!(hit.point.is_finite() && hit.distance >= 0.0, "{hit:?}");
                    if let Some(e) = hit.entity {
                        if !self.exists(e) {
                            self.wrong = Some(format!("a ray hit {e}, which is gone"));
                        }
                    }
                }
            }
        }
    }

    fn tick(&mut self, dt: f32) {
        self.world.tick_crowds(dt);
        self.world.tick_headless(dt);
        self.world.tick_effects(dt);
        self.world.tick_lods();
        self.world.tick_audio(dt);
    }

    fn exists(&self, id: EntityId) -> bool {
        self.world.matrix_of(id).is_some()
    }

    /// What must hold at any time.
    fn check(&self) -> Result<(), String> {
        if let Some(wrong) = &self.wrong {
            return Err(wrong.clone());
        }
        let w = &self.world;
        for &id in &self.ids {
            if let Some(m) = w.matrix_of(id) {
                if !m.is_finite() {
                    return Err(format!("{id} stands at {m}"));
                }
                // Nothing here is thrown faster than some 10 m/s.
                let far = m.w_axis.truncate().length();
                if far > 20_000.0 {
                    return Err(format!("{id} flew off to {far} m"));
                }
            }
        }
        for (child, link) in &w.hierarchy.links {
            if !self.exists(*child) || !self.exists(link.parent) {
                return Err(format!("{child} hangs on {}, one is gone", link.parent));
            }
            if !w.children(link.parent).contains(child) {
                return Err(format!("{} does not know its child {child}", link.parent));
            }
            let mut up = link.parent;
            for _ in 0..200 {
                match w.parent(up) {
                    Some(p) => up = p,
                    None => break,
                }
            }
            if w.parent(up).is_some() {
                return Err(format!("{child} hangs in a circle"));
            }
        }
        for (lamp, link) in &w.hierarchy.lamps {
            if w.lamp(*lamp).is_none() || !self.exists(link.entity) {
                return Err(format!("{lamp:?} hangs on {}, one is gone", link.entity));
            }
        }
        for (id, tag) in w.query::<Tag>() {
            if tag.0 != id.raw() || !self.exists(id) {
                return Err(format!("{id} has the component of {}", tag.0));
            }
        }
        // A ray down onto a thing names what physics knows it by.
        for &id in &self.ids {
            if w.has_body(id) && w.is_character(id) {
                return Err(format!("{id} is a body and a character"));
            }
        }
        Ok(())
    }

    /// Everything goes; what is left behind is a leak.
    fn end(mut self) -> Result<(), String> {
        for id in self.ids.clone() {
            self.world.despawn(id);
        }
        for lamp in std::mem::take(&mut self.lamps) {
            self.world.remove_lamp(lamp);
        }
        for crowd in std::mem::take(&mut self.crowds) {
            self.world.remove_crowd(crowd);
        }
        for lod in std::mem::take(&mut self.lods) {
            self.world.despawn_lod(lod);
        }
        for set in std::mem::take(&mut self.solids) {
            self.world.remove_solids(set);
        }
        for b in std::mem::take(&mut self.boxes) {
            self.world.remove_collider_box(b);
        }
        // Rubble sinks and goes on its own.
        for _ in 0..400 {
            self.tick(0.25);
        }
        self.check()?;
        let w = &self.world;
        let left = [
            ("entities", w.entity_count()),
            ("animated", w.animated.len()),
            ("lamps", w.lamps.len()),
            ("links", w.hierarchy.links.len()),
            ("parents", w.hierarchy.children.len()),
            ("pivots", w.hierarchy.pivots.len()),
            ("lamp links", w.hierarchy.lamps.len()),
            ("bodies", w.physics.body_count()),
            ("joints", w.joint_count()),
            ("characters", w.character_count()),
            ("triggers", w.trigger_count()),
            ("ragdolls", w.ragdoll_count().0),
            ("buildings", w.buildings.len()),
            ("falling parts", w.falling.len()),
            ("detail sets", w.lods.len()),
            ("detail followers", w.lod_follow.len()),
            ("detail members", w.lod_members.len()),
            ("solids", w.solid_count().0),
            ("doorways", w.portals.len()),
            ("sim poses", w.sim_poses.len()),
            ("nav agents", w.nav_agents().len()),
            ("spells", w.fx_player().playing()),
            ("body looks", w.body_fx.len()),
            ("fx lines", w.fx_lines.len()),
            ("fx volumes", w.fx_volumes.len()),
            ("plumes", w.plumes.len()),
            ("pieces", w.pieces.len()),
            ("labels", w.query::<crate::labels::Label>().count()),
            ("unseen", w.unseen.len()),
            ("exterior", w.rooms.exterior.len()),
            ("names", w.entity_names.len()),
            ("components", w.query::<Tag>().count()),
            ("rooms", w.rooms.rooms.iter().flatten().count()),
            ("openings", w.rooms.openings.iter().flatten().count()),
            ("rapier bodies", w.physics.rapier_counts().0),
            ("rapier colliders", w.physics.rapier_counts().1),
            ("rapier joints", w.physics.rapier_counts().2),
        ];
        let left: Vec<_> = left.iter().filter(|(_, n)| *n > 0).collect();
        if left.is_empty() {
            Ok(())
        } else {
            Err(format!("left behind: {left:?}"))
        }
    }

    /// Where everything stands, bit for bit.
    fn print(&self) -> Vec<(u64, [u32; 16])> {
        (self.ids.iter())
            .filter_map(|&id| {
                let m = self.world.matrix_of(id)?;
                Some((id.raw(), m.to_cols_array().map(f32::to_bits)))
            })
            .collect()
    }
}

/// Where everything stood after a step, and how much had been done by then.
type Stand = (Vec<(u64, [u32; 16])>, Vec<String>, usize);

fn run(seed: u64, steps: usize) -> Result<(Vec<Stand>, Vec<String>), String> {
    let mut f = Fuzz::new(seed);
    let mut stands = vec![];
    for step in 0..steps {
        for _ in 0..1 + f.below(3) {
            f.act();
        }
        let dt = [1.0 / 60.0, 1.0 / 144.0, 0.05, 0.3][f.below(4)];
        f.tick(dt);
        f.check().map_err(|e| {
            let from = f.log.len().saturating_sub(40);
            format!("seed {seed} step {step}: {e}\n{}", f.log[from..].join("\n"))
        })?;
        stands.push((f.print(), f.world.physics.rapier_bodies(), f.log.len()));
    }
    let done = f.log.clone();
    let log = done.join("\n");
    f.end().map_err(|e| {
        let short: String = log.lines().rev().take(60).collect::<Vec<_>>().join("\n");
        format!("seed {seed}: {e}\nnewest first:\n{short}")
    })?;
    Ok((stands, done))
}

/// The first step after which two runs of one seed differ, and what led to it.
fn parted(seed: u64, a: &[Stand], b: &[Stand], log: &[String]) -> Result<(), String> {
    let Some(step) = a.iter().zip(b).position(|(a, b)| a != b) else {
        return Ok(());
    };
    let who: Vec<u64> = (a[step].0.iter().zip(&b[step].0))
        .filter(|(a, b)| a != b)
        .map(|(a, _)| a.0)
        .collect();
    let physics: Vec<String> = (a[step].1.iter().zip(&b[step].1))
        .filter(|(a, b)| a != b)
        .take(4)
        .map(|(a, b)| format!("  {a}\n  {b}"))
        .collect();
    Err(format!(
        "seed {seed} went another way the second time at step {step}: {who:?}\n{}\n{}",
        physics.join("\n"),
        log[..a[step].2].join("\n")
    ))
}

#[test]
#[ignore = "full"]
fn a_random_world_holds_together_repeats_and_leaves_nothing_behind() {
    let seeds: u64 = crate::env::number("ENGINE_FUZZ_SEEDS").unwrap_or(24);
    let first: u64 = crate::env::number("ENGINE_FUZZ_FIRST").unwrap_or(0);
    let mut failed = vec![];
    for seed in first..first + seeds {
        let out = std::panic::catch_unwind(|| {
            let (once, log) = run(seed, 150)?;
            let (twice, _) = run(seed, 150)?;
            parted(seed, &once, &twice, &log)
        });
        match out {
            Ok(Ok(())) => {}
            Ok(Err(e)) => failed.push(e),
            Err(_) => failed.push(format!("seed {seed} panicked")),
        }
        if failed.len() >= 4 {
            break;
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n\n"));
}
