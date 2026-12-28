//! Life, moves and lent moves on bodies made of a few boxes.
use crate::anim::{
    globals_from_locals, sample_locals, AnimatedModel, AnimationClip, Animator, JointChannels,
    QuatTrack, Skeleton, SkinMesh,
};
use crate::anim_change::Change;
use crate::anim_fall::fall;
use crate::anim_graph::{AnimGraph, AnimState, When};
use crate::anim_ik::LookAt;
use crate::anim_life::{BodyPlan, LifeRig, LifeState, Liveliness, Mood};
use crate::anim_moves::{lend, ArmPosture, FootPosture, Key, Move, Posture};
use crate::jitter::JitterCheck;
use crate::prelude::{Mesh, Place};
use crate::world::World;
use glam::{Mat4, Quat, Vec3, Vec4};
use std::sync::Arc;

/// `(name, parent, place in the model, the skin's box: from, to)`.
type Part = (&'static str, Option<usize>, [f32; 3], [[f32; 3]; 2]);

/// A model whose joints each move a box, with a still clip called `stand`.
fn body(parts: &[Part]) -> AnimatedModel {
    let at = |j: usize| Vec3::from(parts[j].2);
    let (mut positions, mut joints) = (Vec::new(), Vec::new());
    for (j, part) in parts.iter().enumerate() {
        let [a, b] = part.3;
        for i in 0..8 {
            let pick = |axis: usize| if i >> axis & 1 == 0 { a[axis] } else { b[axis] };
            positions.push(Vec3::new(pick(0), pick(1), pick(2)));
            joints.push([j as u16, 0, 0, 0]);
        }
    }
    let n = positions.len();
    AnimatedModel {
        skeleton: Skeleton {
            joint_names: parts.iter().map(|p| p.0.to_owned()).collect(),
            parents: parts.iter().map(|p| p.1).collect(),
            inverse_bind: (0..parts.len())
                .map(|j| Mat4::from_translation(-at(j)))
                .collect(),
            joint_node_indices: (0..parts.len()).collect(),
            root_transforms: vec![Mat4::IDENTITY; parts.len()],
        },
        meshes: vec![SkinMesh {
            positions: positions.into(),
            normals: vec![Vec3::Y; n].into(),
            colors: vec![Vec4::ONE; n].into(),
            uvs: vec![[0.0, 0.0]; n].into(),
            joints: joints.into(),
            weights: vec![[1.0, 0.0, 0.0, 0.0]; n].into(),
            indices: (0..n as u32 / 3 * 3).collect::<Vec<_>>().into(),
            double_sided: false,
            albedo: None,
            maps: Default::default(),
            morphs: Vec::new(),
            material: String::new(),
            push: Default::default(),
        }],
        clips: ["stand", "stand too"].map(|c| still(c, parts.len())).into(),
        bind_local: parts
            .iter()
            .enumerate()
            .map(|(j, p)| {
                let from = p.1.map_or(Vec3::ZERO, at);
                (at(j) - from, Quat::IDENTITY, Vec3::ONE)
            })
            .collect(),
        morph_targets: Vec::new(),
        colliders: Vec::new(),
        cloth: None,
    }
}

fn still(name: &str, joints: usize) -> AnimationClip {
    let mut channels = vec![JointChannels::default(); joints];
    channels[0].rotation = Some(QuatTrack {
        times: vec![0.0, 1.0].into(),
        values: vec![Quat::IDENTITY; 2].into(),
    });
    AnimationClip {
        name: name.into(),
        duration: 1.0,
        channels: channels.into(),
    }
}

/// Stands 1.8 m tall, leans on a staff that reaches the floor from its right
/// hand (the hand's own skin does too) and has its carved head at the top.
fn walker() -> AnimatedModel {
    body(&[
        (
            "hips",
            None,
            [0., 0.9, 0.],
            [[-0.2, 0.8, -0.1], [0.2, 1.0, 0.1]],
        ),
        (
            "chest",
            Some(0),
            [0., 1.2, 0.],
            [[-0.25, 1.0, -0.15], [0.25, 1.5, 0.15]],
        ),
        (
            "neck",
            Some(1),
            [0., 1.5, 0.],
            [[-0.05, 1.5, -0.05], [0.05, 1.6, 0.05]],
        ),
        (
            "head",
            Some(2),
            [0., 1.6, 0.],
            [[-0.1, 1.6, -0.1], [0.1, 1.8, 0.2]],
        ),
        (
            "upper_arm.L",
            Some(1),
            [0.3, 1.45, 0.],
            [[0.25, 1.2, -0.05], [0.35, 1.45, 0.05]],
        ),
        (
            "forearm.L",
            Some(4),
            [0.3, 1.2, 0.],
            [[0.25, 0.95, -0.05], [0.35, 1.2, 0.05]],
        ),
        (
            "hand.L",
            Some(5),
            [0.3, 0.95, 0.],
            [[0.25, 0.85, -0.05], [0.35, 0.95, 0.05]],
        ),
        (
            "upper_arm.R",
            Some(1),
            [-0.3, 1.45, 0.],
            [[-0.35, 1.2, -0.05], [-0.25, 1.45, 0.05]],
        ),
        (
            "forearm.R",
            Some(7),
            [-0.3, 1.2, 0.],
            [[-0.35, 0.95, -0.05], [-0.25, 1.2, 0.05]],
        ),
        (
            "hand.R",
            Some(8),
            [-0.3, 0.95, 0.1],
            [[-0.35, 0.0, 0.05], [-0.25, 0.95, 0.15]],
        ),
        (
            "staff",
            Some(9),
            [-0.3, 0.95, 0.1],
            [[-0.32, 0.9, 0.08], [-0.28, 1.9, 0.12]],
        ),
        (
            "thigh.L",
            Some(0),
            [0.12, 0.85, 0.],
            [[0.05, 0.45, -0.08], [0.2, 0.85, 0.08]],
        ),
        (
            "shin.L",
            Some(11),
            [0.12, 0.45, 0.03],
            [[0.07, 0.08, -0.05], [0.17, 0.45, 0.05]],
        ),
        (
            "foot.L",
            Some(12),
            [0.12, 0.08, 0.],
            [[0.07, 0.0, -0.05], [0.17, 0.08, 0.2]],
        ),
        (
            "thigh.R",
            Some(0),
            [-0.12, 0.85, 0.],
            [[-0.2, 0.45, -0.08], [-0.05, 0.85, 0.08]],
        ),
        (
            "shin.R",
            Some(14),
            [-0.12, 0.45, 0.03],
            [[-0.17, 0.08, -0.05], [-0.07, 0.45, 0.05]],
        ),
        (
            "foot.R",
            Some(15),
            [-0.12, 0.08, 0.],
            [[-0.17, 0.0, -0.05], [-0.07, 0.08, 0.2]],
        ),
    ])
}

/// Four legs and a tail; one paw is lifted off the floor.
fn hound() -> AnimatedModel {
    let mut parts: Vec<Part> = vec![
        (
            "hips",
            None,
            [0., 0.6, -0.4],
            [[-0.15, 0.5, -0.5], [0.15, 0.7, 0.]],
        ),
        (
            "chest",
            Some(0),
            [0., 0.6, 0.2],
            [[-0.15, 0.5, 0.], [0.15, 0.75, 0.4]],
        ),
        (
            "neck",
            Some(1),
            [0., 0.7, 0.4],
            [[-0.05, 0.7, 0.4], [0.05, 0.8, 0.5]],
        ),
        (
            "head",
            Some(2),
            [0., 0.8, 0.5],
            [[-0.1, 0.75, 0.5], [0.1, 0.95, 0.8]],
        ),
        (
            "tail1",
            Some(0),
            [0., 0.65, -0.5],
            [[-0.03, 0.6, -0.7], [0.03, 0.66, -0.5]],
        ),
        (
            "tail2",
            Some(4),
            [0., 0.6, -0.7],
            [[-0.03, 0.5, -0.95], [0.03, 0.6, -0.7]],
        ),
    ];
    for (names, on, x, z, lift) in [
        (
            ["upper_fore.L", "lower_fore.L", "fore_paw.L"],
            1,
            0.1,
            0.25,
            0.2,
        ),
        (
            ["upper_fore.R", "lower_fore.R", "fore_paw.R"],
            1,
            -0.1,
            0.25,
            0.0,
        ),
        (["thigh.L", "shin.L", "hind_paw.L"], 0, 0.1, -0.4, 0.0),
        (["thigh.R", "shin.R", "hind_paw.R"], 0, -0.1, -0.4, 0.0),
    ] {
        let from = parts.len();
        for (i, (y, bend)) in [(0.55, 0.0), (0.3 + lift, 0.05), (0.06 + lift, 0.0)]
            .into_iter()
            .enumerate()
        {
            let z = z + bend;
            let low = [(0.3 + lift), (0.06 + lift), lift][i];
            parts.push((
                names[i],
                Some(if i == 0 { on } else { from + i - 1 }),
                [x, y, z],
                [[x - 0.04, low, z - 0.04], [x + 0.04, y, z + 0.06]],
            ));
        }
    }
    body(&parts)
}

fn joint(model: &AnimatedModel, name: &str) -> usize {
    let names = &model.skeleton.joint_names;
    names.iter().position(|n| n == name).unwrap()
}

/// Where the joints of `clip` are at `t` seconds.
fn posed(model: &AnimatedModel, clip: usize, t: f32) -> Vec<Mat4> {
    let (mut locals, mut globals) = (Vec::new(), Vec::new());
    sample_locals(model, clip, t, &mut locals);
    globals_from_locals(&model.skeleton, &locals, &mut globals);
    globals
}

fn place(of: &[Mat4], j: usize) -> Vec3 {
    of[j].w_axis.truncate()
}

#[test]
fn a_body_is_read_from_its_joints_and_skin() {
    let model = walker();
    let rig = LifeRig::of(&model);
    // The hand on the staff reaches the floor, but it is no foot.
    assert_eq!((rig.plan(), rig.leg_count()), (BodyPlan::Biped, 2));
    assert!(rig.armed());
    assert_eq!(rig.held(&model).collect::<Vec<_>>(), ["staff"]);
    // The lifted paw is a foot all the same.
    let hound = hound();
    let rig = LifeRig::of(&hound);
    assert_eq!((rig.plan(), rig.leg_count()), (BodyPlan::Beast, 4));
    assert!(!rig.armed());
    let swings: Vec<&str> = rig.swinging(&hound).collect();
    assert!(
        swings.contains(&"tail1") && swings.contains(&"tail2"),
        "{swings:?}"
    );
    assert!(!swings.contains(&"thigh.L"), "{swings:?}");
}

#[test]
fn a_turn_keeps_a_diagonal_down_and_a_glance_needs_no_step() {
    use crate::anim_life::turn::{Goal, Turning};
    let m = hound();
    let rig = LifeRig::of(&m);
    for (degrees, hz) in [(12., 60.), (90., 30.), (-90., 60.), (178., 120.)] {
        let mut turn = Turning::default();
        let mut angle = 0.;
        let mut lifted = [false; 4];
        let mut last: Vec<_> = rig.legs.iter().map(|l| l.stands).collect();
        for i in 0..(5. * hz) as usize {
            let yaw = turn.advance(&rig, degrees - angle, Goal::Watch, 65., 1. / hz);
            angle += yaw;
            if i == 2 {
                assert_eq!(angle, 0.);
            }
            let mut down = 0;
            for (j, leg) in rig.legs.iter().enumerate() {
                let foot = turn.paw(leg, rig.leg_m());
                let at = Quat::from_rotation_y(angle.to_radians()) * foot;
                let raised = foot.y - leg.stands.y;
                lifted[j] |= raised > 0.02;
                if raised < 1e-5 {
                    if (last[j].y - leg.stands.y).abs() < 1e-5 {
                        assert!(at.distance(last[j]) < 0.001);
                    }
                    down += 1;
                }
                last[j] = at;
            }
            assert!(down >= 2);
        }
        let small = degrees == 12.;
        assert_eq!(lifted, [!small; 4]);
        assert!((angle - if small { 0. } else { degrees }).abs() < 0.01);
    }
}

#[test]
fn flight_finishes_a_step_and_leaves_room_for_the_arc() {
    use crate::anim_life::turn::{Goal, Turning};
    let rig = LifeRig::of(&hound());
    let mut turn = Turning::default();
    let mut yaw = 0.;
    for _ in 0..21 {
        yaw += turn.advance(&rig, 120. - yaw, Goal::Watch, 70., 1. / 60.);
    }
    assert!(turn.stepping());
    for _ in 0..150 {
        yaw += turn.advance(&rig, -120. - yaw, Goal::Flee, 180., 1. / 60.);
        if !turn.stepping() {
            assert!((yaw + 45.).abs() < 0.1, "premature run at {yaw}");
        }
    }
    assert!(!turn.stepping() && (yaw + 45.).abs() < 0.1);
    assert_eq!(Turning::arc_limit(&rig, 0.), 0.);
    assert!(Turning::arc_limit(&rig, 0.01) < 2.);
}

#[test]
fn a_file_that_rests_in_a_leap_is_read_as_it_stands() {
    let mut leaps = hound();
    let mut idle = still("Idle", leaps.bind_local.len());
    let mut channels = idle.channels.to_vec();
    for name in ["thigh.L", "thigh.R"] {
        let j = joint(&leaps, name);
        leaps.bind_local[j].1 = Quat::from_rotation_x(1.6);
        channels[j].rotation = channels[0].rotation.clone();
    }
    idle.channels = channels.into();
    leaps.clips.clear();
    assert_eq!(LifeRig::of(&leaps).leg_count(), 2);
    leaps.clips.push(idle);
    let rig = LifeRig::of(&leaps);
    assert_eq!((rig.plan(), rig.leg_count()), (BodyPlan::Beast, 4));
}

#[test]
fn a_struck_body_gives_way_and_its_feet_stay() {
    let model = walker();
    let life = Liveliness::of(&model).breath(0.0).fidget(0.0);
    let mut state = LifeState::new(life);
    let (mut rest, mut stood) = (Vec::new(), Vec::new());
    sample_locals(&model, 0, 0.0, &mut rest);
    globals_from_locals(&model.skeleton, &rest, &mut stood);
    let pose = |state: &LifeState| {
        let (mut locals, mut globals) = (rest.clone(), stood.clone());
        state.apply(&model.skeleton, &mut locals, &mut globals);
        globals
    };
    let step = |state: &mut LifeState| {
        state.step(
            1.0 / 60.0,
            Mat4::IDENTITY,
            &model.skeleton,
            &rest,
            Mood::default(),
        );
    };
    step(&mut state);
    state.strike(Vec3::new(0.0, 1.3, 0.15), Vec3::NEG_Z, 1.0);
    let (head, feet) = (
        joint(&model, "head"),
        ["foot.L", "foot.R"].map(|f| joint(&model, f)),
    );
    let mut furthest = 0.0f32;
    for _ in 0..180 {
        step(&mut state);
        let now = pose(&state);
        furthest = furthest.min(place(&now, head).z - place(&stood, head).z);
        for f in feet {
            let slid = place(&now, f).distance(place(&stood, f));
            assert!(slid < 0.01, "a foot slid {slid} m");
        }
    }
    assert!(furthest < -0.03, "the head goes with the blow: {furthest}");
    let left = place(&pose(&state), head).distance(place(&stood, head));
    assert!(left < 0.02, "it stands again: {left}");
}

#[test]
fn a_move_goes_there_and_back_and_keeps_its_feet() {
    let model = hound();
    let rig = LifeRig::of(&model);
    let bite = Move {
        name: "bite".into(),
        plans: vec![BodyPlan::Beast],
        sting: false,
        both: true,
        hit: 0.5,
        keys: vec![Key {
            at: 0.5,
            shift: [0.05, -0.05, 0.2],
            neck: [20.0, 0.0, 0.0],
            ..Key::default()
        }],
    };
    bite.check().unwrap();
    assert!(bite.suits(&rig) && !bite.suits(&LifeRig::of(&walker())));
    let mut heads = Vec::new();
    for side in bite.clone().sides() {
        let mut m = model.clone();
        m.clips.push(side.bake(&model, &rig, "stand", 1.0).unwrap());
        let [start, hit, end] = [0.0, 0.5, 1.0].map(|t| posed(&m, 2, t));
        let head = joint(&m, "head");
        assert!(place(&start, head).distance(place(&end, head)) < 1e-3);
        heads.push(place(&hit, head) - place(&start, head));
        for f in ["fore_paw.R", "hind_paw.L", "hind_paw.R"].map(|f| joint(&m, f)) {
            let slid = place(&hit, f).distance(place(&start, f));
            assert!(slid < 0.02, "a paw slid {slid} m");
        }
    }
    let [one, other] = heads[..] else { panic!() };
    assert!(
        one.z > 0.1 && (one.x + other.x).abs() < 0.01 && one.x > 0.02,
        "{one} {other}"
    );
    assert!(bite.bake(&model, &rig, "no such clip", 1.0).is_err());
}

#[test]
fn a_lent_move_points_arm_and_weapon_where_the_actor_does() {
    let model = walker();
    let rig = LifeRig::of(&model);
    let reach = ArmPosture {
        upper: Vec3::Z,
        lower: Vec3::Z,
        held: Some(Vec3::new(0.0, 1.0, 1.0).normalize()),
    };
    let posture = |t: f32| Posture {
        weight: (4.0 * t * (1.0 - t)).min(1.0),
        arms: [ArmPosture::default(), reach],
        ..Posture::default()
    };
    let mut m = model.clone();
    let clip = lend(&model, &rig, "reach", "stand", 1.0, posture).unwrap();
    m.clips.push(clip);
    let now = posed(&m, 2, 0.5);
    let [upper, lower, hand, staff] =
        ["upper_arm.R", "forearm.R", "hand.R", "staff"].map(|j| joint(&m, j));
    let ahead = (place(&now, lower) - place(&now, upper)).normalize();
    assert!(ahead.dot(Vec3::Z) > 0.999, "{ahead}");
    // The staff's carved end, not its foot, points where the blade did.
    let top = now[staff].transform_point3(Vec3::Y * 0.95) - place(&now, hand);
    assert!(top.normalize().dot(reach.held.unwrap()) > 0.98, "{top}");
    assert!(place(&now, joint(&m, "foot.L")).distance(Vec3::new(0.12, 0.08, 0.0)) < 0.01);
    // A shield has no point to aim: it lies as the forearm carries it.
    let mut m = model.clone();
    m.skeleton.joint_names[staff] = "shield".into();
    let clip = lend(&m, &LifeRig::of(&m), "reach", "stand", 1.0, posture).unwrap();
    m.clips.push(clip);
    let now = posed(&m, 2, 0.5);
    let turn = |j: usize| crate::anim::rotation_of(now[j]);
    assert!(turn(hand).angle_between(turn(lower)) < 0.01);
    let mirrored = posture(0.5).mirrored();
    assert_eq!(mirrored.arms[0].upper, Vec3::Z);
    assert_eq!(mirrored.mirrored(), posture(0.5));
    let hound = hound();
    assert!(lend(&hound, &LifeRig::of(&hound), "reach", "stand", 1.0, posture).is_err());
}

#[test]
fn a_state_with_several_clips_never_plays_one_twice_running() {
    let mut model = walker();
    for c in ["a", "b", "c"] {
        model.clips.push(still(c, model.skeleton.parents.len()));
    }
    let graph = |clips: [&'static str; 2]| {
        AnimGraph::new("idle")
            .state(AnimState::looped("idle", "stand"))
            .state(AnimState::once("attack", "a").or(clips).then("idle"))
            .transition_any("attack", When::trigger("attack"))
    };
    assert!(graph(["b", "nowhere"]).validate(&model).is_err());
    let mut animator = Animator::new(Arc::new(model)).unwrap();
    let mut run = crate::anim_graph::AnimGraphRun::start(graph(["b", "c"]), &mut animator).unwrap();
    let mut played = Vec::new();
    for _ in 0..24 {
        run.trigger("attack").unwrap();
        run.step(&mut animator);
        played.push(animator.clip_name().to_owned());
        animator.seek(1.0);
        run.step(&mut animator);
        assert_eq!(run.state_name(), "idle");
    }
    assert!(played.windows(2).all(|w| w[0] != w[1]), "{played:?}");
    assert!(["a", "b", "c"]
        .iter()
        .all(|c| played.iter().any(|p| p == c)));
}

#[test]
fn a_standing_body_does_things_now_and_then_and_can_leave_at_any_moment() {
    let mut model = walker();
    for c in ["look", "scratch", "go"] {
        model.clips.push(still(c, model.skeleton.parents.len()));
    }
    let graph = |share: f32, clips: [&'static str; 2]| {
        AnimGraph::new("idle")
            .state(AnimState::looped("idle", "stand").now_and_then(share, clips))
            .state(AnimState::looped("walk", "go"))
            .transition("idle", "walk", When::above("speed", 0.1))
            .transition("walk", "idle", When::below("speed", 0.1))
    };
    assert!(graph(0.5, ["look", "nowhere"]).validate(&model).is_err());
    assert!(graph(1.5, ["look", "scratch"]).validate(&model).is_err());
    let mut animator = Animator::new(Arc::new(model)).unwrap();
    let half = graph(0.5, ["look", "scratch"]);
    let mut run = crate::anim_graph::AnimGraphRun::start(half, &mut animator).unwrap();
    let mut seen = vec![animator.clip_name().to_owned()];
    for _ in 0..1200 {
        run.step(&mut animator);
        assert_eq!(run.state_name(), "idle");
        if seen.last().is_some_and(|c| c != animator.clip_name()) {
            seen.push(animator.clip_name().to_owned());
        }
        animator.tick(0.05);
    }
    // Always a stand between two of them, and never the same one twice.
    assert_eq!(seen[0], "stand");
    let did: Vec<&String> = seen.iter().skip(1).step_by(2).collect();
    assert!(seen.iter().step_by(2).all(|c| c == "stand"), "{seen:?}");
    assert!(
        (8..30).contains(&did.len()),
        "{} times in 60 rounds",
        did.len()
    );
    assert!(did.windows(2).all(|w| w[0] != w[1]), "{did:?}");
    // It walks off in the middle of one.
    while animator.clip_name() == "stand" {
        run.step(&mut animator);
        animator.tick(0.05);
    }
    run.set_value("speed", 1.0).unwrap();
    run.step(&mut animator);
    assert_eq!(run.state_name(), "walk");
}

#[test]
fn life_in_a_world_repeats_and_a_blow_leaves_people_alone() {
    let film = || {
        let mut world = World::default();
        let model = Arc::new(hound());
        let life = Liveliness::of(&model);
        let mut spawn = |lively: bool| {
            let id = world
                .spawn_animated_shared(model.clone(), Place::new(0.0, 0.0, 0.0))
                .unwrap();
            let g = AnimGraph::new("idle").state(AnimState::looped("idle", "stand"));
            let g = if lively { g.lively(life.clone()) } else { g };
            world.set_anim_graph(id, g).unwrap();
            id
        };
        let [dog, statue] = [spawn(true), spawn(false)];
        let head = |world: &World, id| place(&[world.bone_transform(id, "head").unwrap()], 0);
        let still = head(&world, statue);
        let mut seen = Vec::new();
        for i in 0..60 {
            if i == 5 {
                for id in [dog, statue] {
                    world.strike(id, Vec3::Y * 0.7, Vec3::X, 1.0).unwrap();
                }
            }
            world.tick_animations(1.0 / 60.0);
            seen.push(head(&world, dog));
            assert_eq!(head(&world, statue), still);
        }
        assert!(world.strike(dog, Vec3::NAN, Vec3::X, 1.0).is_err());
        seen
    };
    let seen = film();
    assert_eq!(seen, film());
    assert!(seen.iter().any(|p| p.x > 0.03), "{:?}", seen.last());
}

/// Ten times as big is not ten times as fast: a giant takes a blow more
/// slowly, or his head is a metre off in one frame.
#[test]
fn a_blow_does_not_whip_a_giant() {
    let model = Arc::new(hound());
    let life = Liveliness::of(&model);
    let fastest = |scale: f32| {
        let mut world = World::default();
        let place = Place::new(0.0, 0.0, 0.0).with_scale(scale);
        let id = world.spawn_animated_shared(model.clone(), place).unwrap();
        let g = AnimGraph::new("idle").state(AnimState::looped("idle", "stand"));
        world.set_anim_graph(id, g.lively(life.clone())).unwrap();
        let head = |world: &World| world.bone_transform(id, "head").unwrap().w_axis.truncate();
        world.tick_animations(1.0 / 60.0);
        world
            .strike(id, Vec3::Y * 0.7 * scale, Vec3::X, 1.0)
            .unwrap();
        let (mut last, mut most) = (head(&world), 0.0f32);
        for _ in 0..20 {
            world.tick_animations(1.0 / 60.0);
            let now = head(&world);
            most = most.max(now.distance(last) * 60.0);
            last = now;
        }
        most
    };
    let (own, giant) = (fastest(1.0), fastest(10.0));
    assert!(own > 0.2 && giant < own * 6.0, "{own} and {giant} m/s");
}

/// Who fights right under a giant's chin is now left and now right of it: the
/// head follows, but never swaps shoulders from one frame to the next. And it
/// does look at who stands to its side.
#[test]
fn a_head_keeps_its_calm_over_someone_right_below_it() {
    let model = Arc::new(walker());
    let mut world = World::default();
    let id = world
        .spawn_animated_shared(model, Place::default())
        .unwrap();
    let nose = |world: &World| {
        let g = world.bone_transform(id, "head").unwrap();
        g.transform_vector3(Vec3::Z).normalize()
    };
    let look = |world: &mut World, at: Vec3| {
        world.set_look_at(id, Some(LookAt::at(at))).unwrap();
        world.tick_animations(1.0 / 60.0);
    };
    let side = Vec3::new(2.0, 1.6, 2.0);
    (0..90).for_each(|_| look(&mut world, side));
    let to = (side - Vec3::Y * 1.6).normalize();
    assert!(nose(&world).dot(to) > 0.99, "looks at {}", nose(&world));

    let (mut last, mut most) = (nose(&world), 0.0f32);
    for i in 0..60 {
        // Past below the head at a run, a hand's breadth before it.
        look(&mut world, Vec3::new(1.5 - i as f32 * 0.08, 0.3, 0.03));
        let now = nose(&world);
        most = most.max(now.angle_between(last).to_degrees());
        last = now;
    }
    assert!(most < 9.0, "{most} degrees in one frame");
}

/// The falls of `model` away from blows from ahead and from its right.
fn with_falls(mut model: AnimatedModel) -> AnimatedModel {
    let rig = LifeRig::of(&model);
    for (name, blow) in [("back", Vec3::NEG_Z), ("left", Vec3::X)] {
        let clip = fall(&model, &rig, name, "stand", blow).unwrap();
        model.clips.push(clip);
    }
    model
}

// Over budget: it works out two falls of a body in the physics engine, which every death shows.
#[test]
fn a_dead_body_falls_away_from_the_blow_and_lies_still_on_the_ground() {
    let model = with_falls(walker());
    let head = joint(&model, "head");
    let start = place(&posed(&model, 0, 0.0), head);
    for (clip, toward) in [(2, Vec3::NEG_Z), (3, Vec3::X)] {
        let long = model.clips[clip].duration;
        assert!(place(&posed(&model, clip, 0.0), head).distance(start) < 1e-3);
        let end = posed(&model, clip, long);
        let lies = place(&end, head);
        assert!(lies.y < 0.6 && (lies - start).dot(toward) > 0.3, "{lies}");
        let before = place(&posed(&model, clip, long - 0.1), head);
        assert!(
            before.distance(lies) < 0.02,
            "still moving: {before} {lies}"
        );
        for t in 0..=20 {
            let now = posed(&model, clip, long * t as f32 / 20.0);
            let skin = &model.meshes[0];
            for (p, j) in skin.positions.iter().zip(&skin.joints) {
                let j = j[0] as usize;
                let y = (now[j] * model.skeleton.inverse_bind[j])
                    .transform_point3(*p)
                    .y;
                assert!(
                    y > -0.03,
                    "{} is {y} m under the ground",
                    model.skeleton.joint_names[j]
                );
            }
        }
    }
}

#[test]
fn a_struck_state_plays_the_clip_of_the_last_blow() {
    let mut model = walker();
    // Lying each its own way.
    let lying = [Quat::from_rotation_x(-1.5), Quat::from_rotation_z(-1.5)];
    for (c, lies) in ["back", "left"].into_iter().zip(lying) {
        let mut clip = still(c, model.skeleton.parents.len());
        let mut channels = clip.channels.to_vec();
        channels[0].rotation.as_mut().unwrap().values = vec![lies; 2].into();
        clip.channels = channels.into();
        model.clips.push(clip);
    }
    let life = Liveliness::of(&model);
    let graph = || {
        let falls = [(Vec3::NEG_Z, "back"), (Vec3::X, "left")];
        AnimGraph::new("idle")
            .state(AnimState::looped("idle", "stand"))
            .state(AnimState::struck("death", falls).lifeless())
            .transition_any("death", When::flag("dead", true))
            .lively(life.clone())
    };
    assert!(graph()
        .state(AnimState::struck("x", [(Vec3::X, "no")]))
        .validate(&model)
        .is_err());
    let model = Arc::new(model);
    let mut world = World::default();
    for (toward, falls) in [(Vec3::NEG_X, Vec3::NEG_X), (Vec3::NEG_Z, Vec3::NEG_Z)] {
        // It faces +X: what drives it toward -X hits it from ahead.
        let at = Place::new(0.0, 0.0, 0.0).with_yaw_deg(90.0);
        let id = world.spawn_animated_shared(model.clone(), at).unwrap();
        world.set_anim_graph(id, graph()).unwrap();
        world.strike(id, Vec3::Y, toward, 0.8).unwrap();
        world.set_anim_flag(id, "dead", true).unwrap();
        for _ in 0..60 {
            world.tick_animations(1.0 / 60.0);
        }
        let chest = world.bone_transform(id, "chest").unwrap().w_axis;
        assert!(chest.truncate().with_y(0.0).dot(falls) > 0.25, "{chest}");
    }
}

/// `walker` with a clip that stands otherwise: turns of some joints, and the
/// hips so far up.
fn walker_with(name: &str, turned: &[(&str, Quat)], up: f32) -> AnimatedModel {
    let mut model = walker();
    let mut clip = still(name, model.skeleton.parents.len());
    let mut channels = clip.channels.to_vec();
    for &(joint, turn) in turned {
        let j = model.skeleton.joint_names.iter().position(|n| n == joint);
        channels[j.unwrap()].rotation = Some(QuatTrack {
            times: vec![0.0, 1.0].into(),
            values: vec![turn; 2].into(),
        });
    }
    channels[0].translation = Some(crate::anim::Vec3Track {
        times: vec![0.0, 1.0].into(),
        values: vec![model.bind_local[0].0 + Vec3::Y * up; 2].into(),
    });
    clip.channels = channels.into();
    model.clips.push(clip);
    model
}

/// However far apart two clips are (an arm on the other side of the body, a
/// flight five metres up), no joint gets from one to the other in one frame.
#[test]
fn no_change_of_clip_makes_a_joint_jump() {
    let half = |a: f32| Quat::from_rotation_x(a);
    let swings = [("upper_arm.L", half(3.1)), ("forearm.L", half(-2.5))];
    let about = [
        ("hips", Quat::from_rotation_y(3.1)),
        ("thigh.L", half(-1.2)),
    ];
    for (turned, up) in [(&swings[..], 0.0), (&about[..], 0.0), (&[], 5.0)] {
        let model = Arc::new(walker_with("other", turned, up));
        let mut world = World::default();
        let id = world
            .spawn_animated_shared(model, Place::default())
            .unwrap();
        let mut check = JitterCheck::new(None);
        for frame in 0..240 {
            match frame {
                0 => world.play_animation(id, "stand").unwrap(),
                // Back again while it is still on its way.
                30 | 100 => world.play_animation(id, "other").unwrap(),
                45 => world.play_animation(id, "stand").unwrap(),
                _ => {}
            }
            world.tick_animations(1.0 / 60.0);
            check.look(&world, 1.0 / 60.0);
        }
        let hips = world.bone_transform(id, "hips").unwrap().w_axis.y;
        assert!((hips - 0.9 - up).abs() < 0.01, "it got there: {hips}");
        assert!(check.report().is_empty(), "{:?}", check.report());
    }
}

/// A loop that ends elsewhere than it began goes round without a jump, and one
/// that plays once still ends where it did.
#[test]
fn a_smoothed_loop_closes() {
    let mut model = walker();
    let mut clip = still("swing", model.skeleton.parents.len());
    let mut channels = clip.channels.to_vec();
    let ends = Quat::from_rotation_x(0.6);
    channels[1].rotation = Some(QuatTrack {
        times: vec![0.0, 0.5, 1.0].into(),
        values: vec![Quat::IDENTITY, Quat::from_rotation_x(1.0), ends].into(),
    });
    clip.channels = channels.into();
    model.clips.push(clip.clone());
    clip.name = "once".into();
    model.clips.push(clip);
    model.smooth_clip("swing", true).unwrap();
    model.smooth_clip("once", false).unwrap();
    assert!(model.smooth_clip("no such clip", true).is_err());
    let chest = |name: &str, t: f32| {
        let clip = model.clips.iter().position(|c| c.name == name).unwrap();
        let mut locals = vec![];
        sample_locals(&model, clip, t, &mut locals);
        locals[1].1
    };
    let mut last = chest("swing", 0.0);
    for i in 1..=120 {
        let now = chest("swing", (i % 60) as f32 / 60.0);
        assert!(
            last.angle_between(now) < 0.12,
            "frame {i}: {}",
            last.angle_between(now)
        );
        last = now;
    }
    assert!(chest("once", 1.0).angle_between(ends) < 1e-3);
    assert!(chest("once", 0.0).angle_between(Quat::IDENTITY) < 1e-3);
}

/// A knee that two poses together bent the wrong way is put right before the
/// foot reaches for the ground; a right one stays as it is.
#[test]
fn a_knee_never_stays_on_the_wrong_side() {
    let model = walker();
    let sk = &model.skeleton;
    let j = |name: &str| sk.joint_names.iter().position(|n| n == name).unwrap();
    let leg = crate::anim::Leg {
        thigh: j("thigh.L"),
        calf: j("shin.L"),
        foot: j("foot.L"),
        tip: Vec3::ZERO,
        hinge: Vec3::X,
    };
    let bend = |bent: f32| {
        let mut locals = model.bind_local.clone();
        locals[leg.calf].1 = Quat::from_rotation_x(bent);
        let mut globals = vec![];
        globals_from_locals(sk, &locals, &mut globals);
        let foot = globals[leg.foot].w_axis.truncate();
        crate::anim::two_bone_ik(sk, leg, foot, &mut locals, &mut globals);
        let at = |j: usize| globals[j].w_axis.truncate();
        let (thigh, shin) = (at(leg.calf) - at(leg.thigh), at(leg.foot) - at(leg.calf));
        (thigh.cross(shin).x, at(leg.foot).distance(foot))
    };
    for bent in [0.9, 0.5] {
        let (side, off) = bend(bent);
        assert!(side > 0.0 && off < 0.01, "a right knee: {side}, {off}");
    }
    for bent in [-0.5, -0.9] {
        let (side, _) = bend(bent);
        assert!(side > -1e-3, "a wrong knee: {side}");
    }
}

/// A front leg bends against its usual hinge in the grazing clip. Lifting
/// the foot to turn must not switch the knee from one side to the other.
#[test]
fn a_grazing_knee_lifts_smoothly_through_an_ambiguous_bend() {
    let model = walker();
    let sk = &model.skeleton;
    let j = |name: &str| sk.joint_names.iter().position(|n| n == name).unwrap();
    let leg = crate::anim::Leg {
        thigh: j("thigh.L"),
        calf: j("shin.L"),
        foot: j("foot.L"),
        tip: Vec3::ZERO,
        hinge: Vec3::X,
    };
    let mut previous: Option<Vec3> = None;
    for i in 25..65 {
        let mut locals = model.bind_local.clone();
        locals[leg.calf].1 = Quat::from_rotation_x(-0.01 * i as f32);
        let mut globals = vec![];
        globals_from_locals(sk, &locals, &mut globals);
        let target = globals[leg.foot].w_axis.truncate() + 0.1 * Vec3::Y;
        crate::anim::bend_to(sk, leg, target, &mut locals, &mut globals);
        let knee = globals[leg.calf].w_axis.truncate();
        if let Some(last) = previous {
            assert!(last.distance(knee) < 0.03, "frame {i}: {last} to {knee}");
        }
        previous = Some(knee);
    }
}

/// A kick was to end with the knee folded, and the new clip folds or stretches
/// that leg at once: what is left of the kick takes the knee neither through
/// the thigh nor backwards, and no frame turns it far.
#[test]
fn what_is_left_of_a_move_keeps_a_knee_on_its_side() {
    let model = walker();
    let sk = &model.skeleton;
    let j = |name: &str| sk.joint_names.iter().position(|n| n == name).unwrap();
    let leg = crate::anim::Leg {
        thigh: j("thigh.L"),
        calf: j("shin.L"),
        foot: j("foot.L"),
        tip: Vec3::ZERO,
        hinge: Vec3::X,
    };
    let pose = |bent: f32| {
        let mut locals = model.bind_local.clone();
        locals[leg.calf].1 = Quat::from_rotation_x(bent);
        locals
    };
    for (kick, from, to) in [(2.2, 0.1, 2.2), (0.1, 2.2, 0.1)] {
        let mut change = Change::new(pose(kick), pose(kick), 0.4);
        change.meet(sk, &[leg], 1.0, &pose(from), &pose(from));
        let mut last = kick;
        for i in 1..40 {
            // The new clip gets there in a sixth of a second.
            let clip = |i: usize| pose(from + (to - from) * (i as f32 / 10.0).min(1.0));
            let mut locals = clip(i);
            change.follow(&clip(i - 1));
            change.tick(1.0 / 60.0);
            change.show(0.0, &mut locals);
            let mut globals = vec![];
            globals_from_locals(sk, &locals, &mut globals);
            let at = |j: usize| globals[j].w_axis.truncate();
            let (thigh, shin) = (at(leg.calf) - at(leg.thigh), at(leg.foot) - at(leg.calf));
            let bent = thigh.cross(shin).x.atan2(thigh.dot(shin));
            assert!((-0.01..2.65).contains(&bent), "frame {i}: {bent}");
            if i > 1 {
                assert!((bent - last).abs() < 0.3, "frame {i}: {last} to {bent}");
            }
            last = bent;
        }
    }
}

/// A walk had a leg behind the body and the run that follows swings it there
/// from the front at once: what is left of the walk gives way, so the leg goes
/// hardly farther back than either has it. It went more than twice as far, and
/// tore the skin at the flank.
#[test]
fn what_is_left_of_a_move_takes_no_limb_farther_than_both() {
    let model = walker();
    let sk = &model.skeleton;
    let thigh = sk.joint_names.iter().position(|n| n == "thigh.L").unwrap();
    let pose = |turned: f32| {
        let mut locals = model.bind_local.clone();
        locals[thigh].1 = Quat::from_rotation_x(turned);
        locals
    };
    let run = |i: usize| -0.6 * (i as f32 / 10.0 * std::f32::consts::PI).cos();
    let mut change = Change::new(pose(0.6), pose(0.6), 0.6);
    change.meet(sk, &[], 1.0, &pose(run(0)), &pose(run(1)));
    let mut last = 0.6;
    for i in 1..60 {
        let mut locals = pose(run(i));
        change.follow(&pose(run(i - 1)));
        let going = change.tick(1.0 / 60.0);
        if going {
            change.show(0.0, &mut locals);
        }
        let turned = locals[thigh].1.to_scaled_axis().x;
        assert!(turned.abs() < 0.75, "frame {i}: {turned}");
        assert!(
            (turned - last).abs() < 0.25,
            "frame {i}: {last} to {turned}"
        );
        last = turned;
    }
}

/// From five metres up a body does not drop: it is on its way for longer than
/// a fall takes, and one drawn twice as big for longer still.
#[test]
fn a_body_that_flew_comes_down_softly() {
    let model = Arc::new(walker_with("fly", &[], 5.0));
    let lands_after = |scale: f32| {
        let mut world = World::default();
        let place = Place::default().with_scale(scale);
        let id = world.spawn_animated_shared(model.clone(), place).unwrap();
        world.play_animation(id, "fly").unwrap();
        world.tick_animations(1.0);
        world.tick_animations(3.0);
        world.play_animation(id, "stand").unwrap();
        let up = |world: &World| world.bone_transform(id, "hips").unwrap().w_axis.y / scale - 0.9;
        assert!(up(&world) > 4.9, "it starts in the air: {}", up(&world));
        let mut frames = 0;
        while up(&world) > 0.05 {
            world.tick_animations(1.0 / 60.0);
            frames += 1;
            assert!(frames < 600, "it never lands");
        }
        frames as f32 / 60.0
    };
    let (small, big) = (lands_after(1.0), lands_after(2.0));
    assert!(
        small > 1.2 && small < 2.0 && big > small * 1.5,
        "{small} and {big} s"
    );
}

/// A halo keeps still over a body that leans a little, and goes along with
/// the head of one that lunges, also when the body is turned and scaled.
#[test]
#[ignore = "full"]
fn a_sign_over_the_head_goes_along_with_a_lunge() {
    let fx = crate::fx::Fx::from_json(
        r#"{"layers":[{"phase":"status","at":"target_top",
             "kind":"volume","look":"glow","radius":[0.05,0.05]}]}"#,
        std::path::Path::new("."),
    )
    .unwrap();
    let sign_over = |bend: f32| {
        let bent = [("hips", Quat::from_rotation_x(bend))];
        let model = Arc::new(walker_with("bent", &bent, 0.0));
        let mut world = World::default();
        let place = Place::new(3.0, 1.0, 2.0).with_yaw_deg(90.0);
        let id = world.spawn_animated_shared(model, place).unwrap();
        world.play_animation(id, "bent").unwrap();
        for _ in 0..60 {
            world.tick_animations(1.0 / 60.0);
        }
        let on = crate::fx::FxPlay::on(id).height(1.8);
        world.play_fx(&fx, on).unwrap();
        world.tick_fx(0.016);
        let sign = world
            .fx_volumes()
            .visible(|_| true)
            .next()
            .unwrap()
            .1
            .center;
        let head = world.bone_transform(id, "head").unwrap().w_axis.truncate();
        (sign, head)
    };
    let still = Vec3::new(3.0, 2.8, 2.0);
    assert!(sign_over(0.0).0.distance(still) < 1e-3);
    assert!(sign_over(0.2).0.distance(still) < 1e-3, "it leans");
    let (sign, head) = sign_over(1.2);
    let aside = (sign - head).with_y(0.0).length();
    assert!(head.x > 3.5, "it lunges to where it looks: {head}");
    assert!(aside < 0.25 && sign.y > head.y, "sign {sign}, head {head}");
}

/// A blow that starts far from the pose takes longer to come in, so no joint
/// is thrown over; one that starts near keeps its short fade.
#[test]
#[ignore = "full"]
fn a_blow_far_from_the_pose_takes_its_time() {
    use crate::anim_layers::LayerPlay;
    let blow = LayerPlay::once().fade_in(0.1).carried();
    let start = |up: f32| {
        let model = Arc::new(walker_with("blow", &[], up));
        let mut world = World::default();
        let id = world
            .spawn_animated_shared(model, Place::default())
            .unwrap();
        world.play_animation(id, "stand").unwrap();
        world.play_layer(id, "upper", "blow", blow.clone()).unwrap();
        let head = |w: &World| w.bone_transform(id, "head").unwrap().w_axis.y;
        let (mut last, mut most, mut there) = (head(&world), 0.0_f32, 0);
        for frame in 1..=45 {
            world.tick_animations(1.0 / 60.0);
            let now = head(&world);
            most = most.max((now - last).abs() * 60.0);
            if there == 0 && now > 1.6 + up * 0.98 {
                there = frame;
            }
            last = now;
        }
        (most, there)
    };
    let (far, there) = start(1.5);
    assert!((3.0..6.3).contains(&far), "{far} m/s");
    assert!((25..42).contains(&there), "there after {there} frames");
    let (_, there) = start(0.05);
    assert!(there <= 9, "a near blow took {there} frames");
}

/// How high the lowest skin of each foot is over `ground`, in the pose `now`.
fn soles_over(model: &AnimatedModel, now: &[Mat4], ground: impl Fn(Vec3) -> f32) -> Vec<f32> {
    let rig = LifeRig::of(model);
    let skin = &model.meshes[0];
    rig.feet()
        .map(|f| {
            (skin.positions.iter().zip(&skin.joints))
                .filter(|(_, j)| j[0] as usize == f)
                .map(|(p, _)| {
                    let p = (now[f] * model.skeleton.inverse_bind[f]).transform_point3(*p);
                    p.y - ground(p)
                })
                .fold(f32::MAX, f32::min)
        })
        .collect()
}

/// A hill `y = ahead * z + left * x`.
fn hill(world: &mut World, ahead: f32, left: f32) -> impl Fn(Vec3) -> f32 {
    let lies = move |p: Vec3| ahead * p.z + left * p.x;
    let mut mesh = Mesh::new();
    let corners = [(-20.0, -20.0), (-20.0, 20.0), (20.0, 20.0), (20.0, -20.0)];
    let [a, b, c, d] = corners.map(|(x, z)| {
        let p = Vec3::new(x, 0.0, z);
        mesh.add_point(p.with_y(lies(p))).unwrap()
    });
    mesh.add_quad(a, b, c, d).unwrap();
    world.spawn(mesh);
    lies
}

#[test]
fn feet_find_a_slope_on_two_legs_and_on_four_and_the_dead_lie_along_it() {
    for (model, tips) in [(walker(), false), (hound(), true)] {
        let model = Arc::new(model);
        let life = Liveliness::of(&model).breath(0.0).fidget(0.0);
        let mut world = World::default();
        let ground = hill(&mut world, 0.35, 0.12);
        let at = Place::new(2.0, ground(Vec3::new(2.0, 0.0, 3.0)), 3.0);
        let id = world.spawn_animated_shared(model.clone(), at).unwrap();
        let graph = AnimGraph::new("idle")
            .state(AnimState::looped("idle", "stand"))
            .state(AnimState::looped("death", "stand").lifeless())
            .transition_any("death", When::flag("dead", true))
            .lively(life.clone());
        world.set_anim_graph(id, graph).unwrap();
        world.set_footing(id, Some(life.rig.clone())).unwrap();
        let up = |world: &mut World| {
            for _ in 0..90 {
                world.tick_animations(1.0 / 60.0);
            }
            let to_world = world.world_transform(id).unwrap();
            let now: Vec<Mat4> = (model.skeleton.joint_names.iter())
                .map(|n| world.bone_transform(id, n).unwrap())
                .collect();
            let off = soles_over(&model, &now, &ground);
            let hips =
                crate::anim::rotation_of(now[0]) * crate::anim::rotation_of(to_world).inverse();
            (off, hips * Vec3::Y)
        };
        let slope = Vec3::new(-0.12, 1.0, -0.35).normalize();
        let (off, stands) = up(&mut world);
        // The clip lifts one paw of the hound.
        let on = off.iter().filter(|o| o.abs() < 0.02).count();
        assert!(on >= off.len() - usize::from(tips), "{off:?}");
        let along = if tips { slope } else { Vec3::Y };
        assert!(stands.dot(along) > 0.995, "{stands}");
        world.set_anim_flag(id, "dead", true).unwrap();
        let (_, lies) = up(&mut world);
        assert!(lies.dot(slope) > 0.995, "{lies}");
    }
}

#[test]
fn a_foot_takes_no_player_and_no_wall_for_the_ground() {
    use crate::prelude::{Character, Solid};
    let model = Arc::new(walker());
    let life = Liveliness::of(&model).breath(0.0).fidget(0.0);
    let mut world = World::default();
    let ground = hill(&mut world, 0.0, 0.0);
    let stands = Place::new(2.0, 0.0, 3.0);
    let id = world.spawn_animated_shared(model.clone(), stands).unwrap();
    let graph = AnimGraph::new("idle").state(AnimState::looped("idle", "stand"));
    world
        .set_anim_graph(id, graph.lively(life.clone()))
        .unwrap();
    world.set_footing(id, Some(life.rig.clone())).unwrap();
    // A small player at one foot, a wall round the other.
    let small = Character::default().size(0.7, 0.2);
    let player = world.spawn(Mesh::new());
    world.set_place(player, Place::new(2.2, 0.0, 3.0)).unwrap();
    world.add_character(player, small).unwrap();
    let wall = Solid::cuboid(Vec3::new(1.7, 0.5, 3.0), Vec3::new(0.2, 0.5, 0.6), 0.0);
    world.add_solids(vec![wall]).unwrap();
    for _ in 0..60 {
        world.tick_physics(1.0 / 60.0);
        world.tick_animations(1.0 / 60.0);
    }
    let now: Vec<Mat4> = (model.skeleton.joint_names.iter())
        .map(|n| world.bone_transform(id, n).unwrap())
        .collect();
    let off = soles_over(&model, &now, &ground);
    assert!(off.iter().all(|o| o.abs() < 0.02), "{off:?}");
}

#[test]
fn a_borrowed_step_puts_the_sole_down_and_the_body_where_the_legs_reach() {
    let model = walker();
    let rig = LifeRig::of(&model);
    // A long stride: the heel behind lifted, the toes before it.
    let foot = |z: f32, tipped: f32| FootPosture {
        moved: Vec3::Z * z,
        turned: Quat::from_rotation_x(tipped),
        clear: 0.0,
    };
    let posture = |_: f32| Posture {
        weight: 1.0,
        feet: [foot(0.6, -0.4), foot(-0.6, 0.6)],
        ..Posture::default()
    };
    let mut m = model.clone();
    m.clips
        .push(lend(&model, &rig, "stride", "stand", 1.0, posture).unwrap());
    let now = posed(&m, 2, 0.5);
    let off = soles_over(&m, &now, |_| 0.0);
    assert!(off.iter().all(|o| o.abs() < 0.01), "{off:?}");
    let hips = place(&now, 0).y;
    assert!(hips < 0.85, "{hips}");
}
