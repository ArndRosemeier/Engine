//! More than one piece of streamed ground in a world: several moons, a
//! hollow asteroid beside them, a garden on a tilted deck. Each land is a
//! [`WorldStream`] of its own, set down at a [`Place`]: its generator speaks
//! the land's own metres, with +Y up as always, and the land may stand
//! anywhere and at any tilt.
//!
//! ```no_run
//! # use engine::prelude::*;
//! # use engine::glam::Vec2;
//! # use engine::stream::{StreamSettings, WorldStream};
//! # fn put(world: &mut World, moon: impl RoundGenerator, garden: impl engine::stream::WorldGenerator) -> EngineResult<()> {
//! let moon = world.add_land(
//!     WorldStream::round(moon, StreamSettings::default()),
//!     Place::new(0.0, 0.0, 900.0),
//! )?;
//! let deck = world.add_land(
//!     WorldStream::new(garden, StreamSettings { land_within: Some((Vec2::splat(-128.0), Vec2::splat(128.0))), ..Default::default() }),
//!     Place::new(300.0, 50.0, 0.0).with_roll_deg(30.0),
//! )?;
//! world.dig_land(moon, world.land(moon).unwrap().to_world(Vec3::new(0.0, 120.0, 0.0)), 3.0);
//! # let _ = deck; Ok(())
//! # }
//! ```
//!
//! [`crate::world::World::set_stream`] still sets the one land that is not
//! placed: the only one with a water window, far land under the haze, saves
//! and navigation. A game on one planet needs nothing else.

use crate::place::Place;
use crate::round::Round;
use crate::stream::WorldStream;
use crate::voxel_terrain::VoxelTerrain;
use glam::{Mat4, Quat, Vec3};
use std::sync::Arc;

/// Where a land is drawn after a tick, and how fast it goes and turns there
/// while it moves.
pub(crate) type LandWent = (LandId, Pose, Option<(Vec3, Vec3)>);

/// A land set down by [`crate::world::World::add_land`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LandId(pub(crate) u32);

/// Where a land stands: the way from its own metres to the world's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Pose {
    pub at: Vec3,
    pub turn: Quat,
}

impl Pose {
    pub fn of(place: &Place) -> Self {
        let (_, turn, at) = place.to_matrix().to_scale_rotation_translation();
        Self {
            at,
            turn: turn.normalize(),
        }
    }

    pub fn to_world(self, p: Vec3) -> Vec3 {
        self.at + self.turn * p
    }

    pub fn to_local(self, p: Vec3) -> Vec3 {
        self.turn.inverse() * (p - self.at)
    }

    /// The way there from `from`, for points of the world.
    pub fn since(self, from: Self) -> Mat4 {
        self.matrix() * from.matrix().inverse()
    }

    /// Between this and `to`, `share` of the way.
    pub fn toward(self, to: Self, share: f32) -> Self {
        Self {
            at: self.at.lerp(to.at, share),
            turn: self.turn.slerp(to.turn, share),
        }
    }

    pub fn matrix(self) -> Mat4 {
        Mat4::from_rotation_translation(self.turn, self.at)
    }

    /// A thing's place on the land, in the world.
    pub fn place(self, p: &Place) -> Place {
        let own = Quat::from_euler(
            glam::EulerRot::YXZ,
            p.yaw_degrees.to_radians(),
            p.pitch_degrees.to_radians(),
            p.roll_degrees.to_radians(),
        );
        let mut out = (*p).with_rotation(self.turn * own);
        out.position = self.to_world(p.position);
        out
    }

    /// The rows of [`Self::matrix`], as shaders take them.
    pub fn rows(self) -> [[f32; 4]; 3] {
        let m = self.matrix();
        [0, 1, 2].map(|i| m.row(i).to_array())
    }

    /// The rows of the way back.
    pub fn rows_back(self) -> [[f32; 4]; 3] {
        let m = self.matrix().inverse();
        [0, 1, 2].map(|i| m.row(i).to_array())
    }
}

/// Everything the world knows of one land's ground. The land without a place
/// has the same as fields of the world; [`crate::world::World`] changes
/// places with one of these while its stream works.
#[derive(Default)]
pub(crate) struct LandGround {
    pub voxel_terrain: Option<VoxelTerrain>,
    pub baseline_rev: u64,
    pub ground_map: Option<Arc<crate::ground_map::GroundMap>>,
    pub ground_map_view: Option<Arc<crate::ground_map::GroundMap>>,
    pub ground_map_far: Option<Arc<crate::ground_map::GroundMap>>,
    pub land_top: Option<Arc<crate::ground_map::LandTop>>,
    pub land_top_epoch: u64,
    pub ground_paint: [Option<Arc<crate::ground_paint::PaintMap>>; 3],
    /// In the land's own metres.
    pub round: Option<Round>,
}

pub(crate) struct PlacedLand {
    pub id: LandId,
    /// Where it stands in this frame's picture, and stood in the last one's.
    pub pose: Pose,
    pub before: Pose,
    /// Where the game wants it. Physics takes it there with whoever stands
    /// on it, and draws it between two steps as it does everything else.
    pub goal: Pose,
    /// How it goes: metres a second at [`Pose::at`], and its turning
    /// (radians a second about the axis it points along).
    pub speed: (Vec3, Vec3),
    /// Hangs where the land stands, with everything on the land on it.
    pub pivot: crate::world::EntityId,
    /// The trunks and walls on it, in its own metres, for walkers without
    /// physics (`World::slide`); physics has its own copy on the land's body.
    pub solids: crate::solids::Solids,
    /// What the game put on it: sets of models with their places in the
    /// land's own metres, and what is solid of its meshes.
    pub models: Vec<(crate::lod::LodId, Vec<crate::place::MeshInstance>)>,
    pub bodies: Vec<(crate::world::EntityId, crate::physics::LandSolid)>,
    /// Taken out while it works.
    pub stream: Option<Box<WorldStream>>,
    pub ground: LandGround,
    /// The middle of what it covers and how far it reaches, in its own
    /// metres; hills and air to breathe included.
    pub reach: (Vec3, f32),
}

impl PlacedLand {
    /// How far a flat land without an edge is taken to reach.
    const OPEN_M: f32 = 4000.0;

    /// See [`Self::reach`].
    pub fn reach_of(stream: &WorldStream) -> (Vec3, f32) {
        match (stream.round_place(), stream.settings().land_within) {
            // As high over the ground as the place is wide, at most.
            (Some(r), _) if r.inside => (r.centre, r.reach(40.0).length()),
            (Some(r), _) => (r.centre, r.reach(0.0).length() + r.radius_m.min(400.0)),
            (None, Some((lo, hi))) => {
                let mid = (lo + hi) * 0.5;
                (
                    Vec3::new(mid.x, 0.0, mid.y),
                    (hi - lo).length() * 0.5 + 60.0,
                )
            }
            (None, None) => (Vec3::ZERO, Self::OPEN_M),
        }
    }

    /// Which way is up at `p` (world), as this land has it.
    pub fn up(&self, p: Vec3) -> Vec3 {
        match &self.ground.round {
            Some(r) => self.pose.turn * r.up(self.pose.to_local(p)),
            None => self.pose.turn * Vec3::Y,
        }
    }

    /// How high `p` (world) is over the land's bare shape.
    pub fn altitude(&self, p: Vec3) -> f32 {
        let q = self.pose.to_local(p);
        self.ground.round.map_or(q.y, |r| r.altitude(q))
    }

    pub fn holds(&self, p: Vec3) -> bool {
        self.pose.to_local(p).distance(self.reach.0) <= self.reach.1
    }

    /// How fast its ground goes at `p` (world, m/s).
    pub fn velocity_at(&self, p: Vec3) -> Vec3 {
        self.speed.0 + self.speed.1.cross(p - self.pose.at)
    }

    pub fn is_solid(&self, p: Vec3) -> bool {
        (self.ground.voxel_terrain.as_ref()).is_some_and(|t| t.is_solid(self.pose.to_local(p)))
    }

    /// Where a ray meets the land's ground. Looked for only inside its reach:
    /// a ray through empty space to a moon far off costs nothing on the way.
    pub fn raycast(&self, origin: Vec3, dir: Vec3, max: f32) -> Option<crate::physics::RayHit> {
        let ground = self.ground.voxel_terrain.as_ref()?;
        let dir = dir.try_normalize()?;
        let (from, along) = (self.pose.to_local(origin), self.pose.turn.inverse() * dir);
        let (mid, far) = self.reach;
        let to = mid - from;
        let nearest = to.dot(along);
        let off2 = (to.length_squared() - nearest * nearest).max(0.0);
        let half = (far * far - off2).max(0.0).sqrt();
        let (start, end) = ((nearest - half).max(0.0), (nearest + half).min(max));
        if half <= 0.0 || end <= start {
            return None;
        }
        let at = ground.raycast(from + along * start, along, end - start)?;
        let point = self.pose.to_world(at);
        Some(crate::physics::RayHit {
            entity: None,
            point,
            normal: self.pose.turn * ground.normal_at(at),
            distance: point.distance(origin),
        })
    }

    /// For the shaders: where and how round it is, or a point of it and its
    /// up; then the middle of its reach. As `land_up` in `round_wgsl!` reads.
    pub fn raw(&self) -> [[f32; 4]; 3] {
        let (mid, far) = self.reach;
        let reach = self.pose.to_world(mid).extend(far).to_array();
        match self.ground.round {
            Some(r) => {
                let [at, axis] = Round::raw(Some(r.moved(self.pose)));
                [at, axis, reach]
            }
            None => [
                self.pose.at.extend(0.0).to_array(),
                (self.pose.turn * Vec3::Y).extend(0.0).to_array(),
                reach,
            ],
        }
    }
}

impl std::fmt::Debug for PlacedLand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlacedLand")
            .field("id", &self.id)
            .field("pose", &self.pose)
            .field("round", &self.ground.round)
            .finish_non_exhaustive()
    }
}

/// What pulls at a point near a land: straight down on it, nothing beyond.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pull {
    pub pose: Pose,
    round: Option<Round>,
    reach: (Vec3, f32),
}

impl Pull {
    pub fn of(land: &PlacedLand) -> Self {
        Self {
            pose: land.pose,
            round: land.ground.round,
            reach: land.reach,
        }
    }

    /// How near the ground is, and up there; `None` out of its reach.
    pub fn at(&self, p: Vec3) -> Option<(f32, Vec3)> {
        let q = self.pose.to_local(p);
        (q.distance(self.reach.0) <= self.reach.1).then(|| match self.round {
            Some(r) => (r.altitude(q).abs(), self.pose.turn * r.up(q)),
            None => (q.y.abs(), self.pose.turn * Vec3::Y),
        })
    }
}

/// The pulls of all lands, with each land where physics has it: shared by
/// the world's physics and every field of [`crate::world::World::land_gravity`].
pub(crate) type Pulls = Arc<std::sync::RwLock<Vec<(LandId, Pull)>>>;

/// A land as the game sees it ([`crate::world::World::land`]).
#[derive(Clone, Copy)]
pub struct Land<'a>(pub(crate) &'a PlacedLand);

impl<'a> Land<'a> {
    pub fn id(&self) -> LandId {
        self.0.id
    }

    /// What loads it, with its settings and numbers.
    pub fn stream(&self) -> Option<&'a WorldStream> {
        self.0.stream.as_deref()
    }

    /// Its ground, in the land's own metres.
    pub fn terrain(&self) -> Option<&'a VoxelTerrain> {
        self.0.ground.voxel_terrain.as_ref()
    }

    /// How it is round, in its own metres; `None`: flat.
    pub fn round(&self) -> Option<Round> {
        self.0.ground.round
    }

    /// A point of the land's own metres in the world.
    pub fn to_world(&self, p: impl Into<Vec3>) -> Vec3 {
        self.0.pose.to_world(p.into())
    }

    /// A point of the world in the land's own metres.
    pub fn to_local(&self, p: impl Into<Vec3>) -> Vec3 {
        self.0.pose.to_local(p.into())
    }

    /// A thing's place on the land, in the world: `Round::stand` or a place
    /// on its flat ground, ready for `set_place`.
    pub fn place(&self, on_land: Place) -> Place {
        self.0.pose.place(&on_land)
    }

    /// Which way is up at a point of the world, as this land has it.
    pub fn up(&self, p: impl Into<Vec3>) -> Vec3 {
        self.0.up(p.into())
    }

    /// The pivot everything on the land hangs on, for the game's own things
    /// too: what is attached to it at a place of the land's own metres goes
    /// where the land goes.
    pub fn pivot(&self) -> crate::world::EntityId {
        self.0.pivot
    }

    /// How fast the land's ground goes at a point of the world (m/s): what a
    /// thing put down there needs to lie still on it.
    pub fn velocity_at(&self, p: impl Into<Vec3>) -> Vec3 {
        self.0.velocity_at(p.into())
    }

    /// How the land turned since the last frame. A game that keeps a view of
    /// its own (a heading, a free look) turns it by this to look steadily at
    /// the land it stands on.
    pub fn turned(&self) -> Quat {
        self.0.pose.turn * self.0.before.turn.inverse()
    }

    /// How high a point of the world is over the land's bare shape (its
    /// y = 0 when it is flat).
    pub fn altitude(&self, p: impl Into<Vec3>) -> f32 {
        self.0.altitude(p.into())
    }
}

/// The lands a frame is drawn with, as shaders ask for up: at most this many
/// answer, those nearest the eye.
pub(crate) const MAX_LANDS: usize = 8;

/// How a land went since the last frame, for the pictures of frames before
/// to be found again: the middle and reach of the land now, and the way back.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LandMove {
    pub reach: glam::Vec4,
    pub back: Mat4,
}

/// The lands that moved, those nearest `eye` first.
pub(crate) fn moves(lands: &[PlacedLand], eye: Vec3) -> Vec<LandMove> {
    let mut moved: Vec<LandMove> = (lands.iter())
        .filter(|l| l.before != l.pose)
        .map(|l| LandMove {
            reach: l.pose.to_world(l.reach.0).extend(l.reach.1),
            back: l.before.since(l.pose),
        })
        .collect();
    let off = |m: &LandMove| m.reach.truncate().distance(eye) - m.reach.w;
    moved.sort_by(|a, b| off(a).total_cmp(&off(b)));
    moved
}

/// How many of them there are, then an `[at, axis, reach]` for each.
pub(crate) type LandsRaw = [[f32; 4]; 1 + 3 * MAX_LANDS];

/// [`LandsRaw`] in a shader that holds it as `lands` in its uniform `$uniform`,
/// and which land has a point: the index of its row, below 0 for none.
macro_rules! lands_wgsl {
    ($uniform:literal) => {
        concat!(
            r#"
fn land_at(p: vec3<f32>) -> i32 {
    var land = -1;
    var nearest = 1e30;
    for (var i = 0; i < i32("#,
            $uniform,
            r#".lands.n.x); i++) {
        let reach = "#,
            $uniform,
            r#".lands.rows[i * 3 + 2];
        if distance(p, reach.xyz) < reach.w {
            let off = abs(round_altitude(p, "#,
            $uniform,
            r#".lands.rows[i * 3], "#,
            $uniform,
            r#".lands.rows[i * 3 + 1]));
            if off < nearest {
                nearest = off;
                land = i * 3;
            }
        }
    }
    return land;
}
"#
        )
    };
}
pub(crate) use lands_wgsl;

pub(crate) fn raw(lands: &[PlacedLand], eye: Vec3) -> LandsRaw {
    let mut near: Vec<&PlacedLand> = lands.iter().collect();
    if near.len() > MAX_LANDS {
        let off = |l: &PlacedLand| (l.pose.to_local(eye).distance(l.reach.0) - l.reach.1).max(0.0);
        near.sort_by(|a, b| off(a).total_cmp(&off(b)).then(a.id.cmp(&b.id)));
        near.truncate(MAX_LANDS);
    }
    let mut out = [[0.0; 4]; 1 + 3 * MAX_LANDS];
    out[0][0] = near.len() as f32;
    for (rows, l) in out[1..].chunks_exact_mut(3).zip(&near) {
        rows.copy_from_slice(&l.raw());
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;
    use crate::stream::{StreamSettings, WorldGenerator, WorldStream};
    use glam::{Quat, Vec2, Vec3};

    struct Ball(f32);
    impl RoundGenerator for Ball {
        fn round(&self) -> Round {
            Round::moon(Vec3::ZERO, self.0)
        }
        fn height(&self, _: Vec3) -> f32 {
            0.0
        }
        fn relief_m(&self) -> f32 {
            1.0
        }
    }

    struct Deck;
    impl WorldGenerator for Deck {
        fn height(&self, _: f32, _: f32) -> f32 {
            2.0
        }
        fn populate(&self, tile: &mut crate::stream::Tile) -> EngineResult<()> {
            if tile.min() == Vec2::ZERO {
                tile.add_solid(Solid::cuboid((10.0, 4.0, 10.0), (1.0, 2.0, 1.0), 0.0));
            }
            Ok(())
        }
    }

    fn run(world: &mut World, steps: usize) {
        for _ in 0..steps {
            world.tick_physics(1.0 / 60.0);
        }
    }

    /// Two moons and a flat deck tilted by 50 degrees in one world, and no
    /// land of the world's own: a walker stands upright on each, a ray finds
    /// each, a hole dug in one is in no other, and what stands on the tilted
    /// deck stands in the way there.
    #[test]
    #[ignore = "full"]
    fn several_lands_are_stood_on_dug_and_found_each_by_itself() {
        let mut world = World::new();
        world
            .set_physics_settings(PhysicsSettings {
                ground: PhysicsGround::None,
                ..Default::default()
            })
            .unwrap();
        world.look_first_person((0.0, 30.0, 0.0), 0.0, 0.0);
        let settings = || StreamSettings {
            voxel_blocks: 2,
            ..Default::default()
        };
        let tilt = Quat::from_rotation_z(50f32.to_radians());
        let a = world
            .add_land(
                WorldStream::round(Ball(40.0), settings()),
                Place::new(-90.0, 0.0, 0.0),
            )
            .unwrap();
        let b = world
            .add_land(
                WorldStream::round(Ball(25.0), settings()),
                Place::new(0.0, 0.0, 90.0).with_rotation(tilt),
            )
            .unwrap();
        let block = settings().block_size();
        let deck = StreamSettings {
            land_within: Some((Vec2::ZERO, Vec2::splat(block))),
            ..settings()
        };
        let c = world
            .add_land(
                WorldStream::new(Deck, deck),
                Place::new(60.0, 0.0, -40.0).with_rotation(tilt),
            )
            .unwrap();
        assert!(world.prepare_stream(60.0));
        world.set_gravity_field(Some(world.land_gravity(9.81)));
        let spots = [
            (a, Vec3::new(0.3, -41.0, 0.2)),
            (a, Vec3::new(41.0, 0.4, 0.3)),
            (b, Vec3::new(0.3, 0.2, 26.0)),
            (c, Vec3::new(6.0, 3.0, 10.0)),
        ];
        let mut walkers = vec![];
        for (land, at) in spots {
            let l = world.land(land).unwrap();
            let at = l.to_world(at);
            assert_eq!(world.land_at(at).map(|l| l.id()), Some(land));
            let up = world.up_at(at);
            let hit = world.cast_ray(at + up * 5.0, -up, 20.0).expect("ground");
            assert!((hit.distance - 6.0).abs() < 0.3, "{land:?}: {hit:?}");
            assert!(hit.normal.dot(up) > 0.98, "{land:?}: {hit:?} up {up}");
            let id = world.spawn_pivot(Place::new(at.x, at.y, at.z));
            world
                .add_character(id, Character::default().up(CharacterUp::field()))
                .unwrap();
            walkers.push((land, id));
        }
        run(&mut world, 90);
        for &(land, id) in &walkers {
            let s = world.character(id).unwrap();
            let at = world.world_transform(id).unwrap().w_axis.truncate();
            let l = world.land(land).unwrap();
            let ground = if land == c { 2.0 } else { 0.0 };
            assert!(s.grounded, "{land:?}: {s:?}");
            assert!((l.altitude(at) - ground).abs() < 0.3, "{land:?}: {at}");
            assert!((s.up - l.up(at)).length() < 0.05, "{land:?}: {s:?}");
        }
        // The deck's box stops who walks into it: 6 + 3 < 10 - 1 - 0.3.
        let along =
            world.land(c).unwrap().to_world(Vec3::X) - world.land(c).unwrap().to_world(Vec3::ZERO);
        world.walk(walkers[3].1, along * 3.0).unwrap();
        run(&mut world, 180);
        let at = world
            .world_transform(walkers[3].1)
            .unwrap()
            .w_axis
            .truncate();
        let x = world.land(c).unwrap().to_local(at).x;
        assert!((8.0..9.0).contains(&x), "walked to {x}");
        // Dug under one walker, who falls in; the others stay.
        let feet = |w: &World, i: usize| w.world_transform(walkers[i].1).unwrap().w_axis.truncate();
        let before: Vec<Vec3> = (0..3).map(|i| feet(&world, i)).collect();
        world.dig_land(a, before[1], 3.0);
        run(&mut world, 120);
        assert!(before[1].distance(feet(&world, 1)) > 2.0);
        assert!(before[0].distance(feet(&world, 0)) < 0.05);
        assert!(before[2].distance(feet(&world, 2)) < 0.05);
        // And gone with all it had.
        let over = world.land(c).unwrap().to_world(Vec3::new(10.0, 9.0, 10.0));
        let down = -world.up_at(over);
        assert!(world.cast_ray(over, down, 20.0).is_some());
        world.remove_land(c).unwrap();
        run(&mut world, 2);
        assert!(world.cast_ray(over, down, 20.0).is_none());
        assert!(world.land(c).is_none() && world.remove_land(c).is_err());
        assert_eq!(world.lands().count(), 2);
    }

    /// A moon that spins and flies at 50 m/s and a deck that swings, at 144,
    /// 60 and 25 pictures a second: whoever stands or climbs on them stays
    /// where they are on the land, what is drawn, what rays find and what a
    /// walker without physics bumps into go along.
    #[test]
    #[ignore = "full"]
    fn lands_that_move_carry_all_that_is_on_them() {
        let mut world = World::new();
        world
            .set_physics_settings(PhysicsSettings {
                ground: PhysicsGround::None,
                ..Default::default()
            })
            .unwrap();
        world.look_first_person((0.0, 30.0, 0.0), 0.0, 0.0);
        let settings = || StreamSettings {
            voxel_blocks: 2,
            ..Default::default()
        };
        let moon_at = |t: f32| {
            Place::new(-90.0, 0.0, 50.0 * t)
                .with_rotation(Quat::from_axis_angle(Vec3::new(0.6, 0.8, 0.0), 0.4 * t))
        };
        let deck_at = |t: f32| {
            Place::new(60.0, 5.0 * t.sin(), -40.0)
                .with_rotation(Quat::from_rotation_z(0.6 * (0.7 * t).sin()))
        };
        let moon = world
            .add_land(WorldStream::round(Ball(40.0), settings()), moon_at(0.0))
            .unwrap();
        let block = settings().block_size();
        let deck = StreamSettings {
            land_within: Some((Vec2::ZERO, Vec2::splat(block))),
            ..settings()
        };
        let deck = world
            .add_land(WorldStream::new(Deck, deck), deck_at(0.0))
            .unwrap();
        assert!(world.prepare_stream(60.0));
        world.set_gravity_field(Some(world.land_gravity(9.81)));
        let mut put = |land, at: Vec3| {
            let at = world.land(land).unwrap().to_world(at);
            let id = world.spawn_pivot(Place::new(at.x, at.y, at.z));
            let spec = Character::default().up(CharacterUp::field()).climbs();
            world.add_character(id, spec).unwrap();
            (land, id)
        };
        let who = [
            put(moon, Vec3::new(0.3, -41.0, 0.2)),
            put(moon, Vec3::new(41.0, 0.4, 0.3)),
            put(deck, Vec3::new(6.0, 3.0, 6.0)),
            put(deck, Vec3::new(10.0, 3.0, 8.4)),
        ];
        run(&mut world, 60);
        // The last one goes up the deck's box, 4 m high.
        let ahead = world.land(deck).unwrap().0.pose.turn * Vec3::Z;
        world.walk(who[3].1, ahead).unwrap();
        run(&mut world, 60);
        assert!(world.character(who[3].1).unwrap().climbing);
        world.walk(who[3].1, Vec3::ZERO).unwrap();
        run(&mut world, 30);
        let own = |w: &World, (land, id): (LandId, EntityId)| {
            let at = w.world_transform(id).unwrap().w_axis.truncate();
            w.land(land).unwrap().to_local(at)
        };
        let start = who.map(|k| own(&world, k));
        world.set_camera_land(Some(moon));
        let mut t = 0.0;
        for (dt, frames) in [(1.0 / 144.0, 200), (1.0 / 60.0, 90), (1.0 / 25.0, 60)] {
            for _ in 0..frames {
                t += dt;
                world.set_land_place(moon, moon_at(t)).unwrap();
                world.set_land_place(deck, deck_at(t)).unwrap();
                let eye = who[0];
                let at = world.world_transform(eye.1).unwrap().w_axis.truncate();
                let up = world.land(moon).unwrap().up(at);
                world.look_first_person(at + up * 1.7, 0.0, 0.0);
                let seen = world.land(moon).unwrap().to_local(world.camera().eye());
                world.tick_physics(dt);
                let now = world.land(moon).unwrap().to_local(world.camera().eye());
                assert!(seen.distance(now) < 1e-3, "the camera slips: {seen} {now}");
                for (k, from) in who.iter().zip(start) {
                    let off = own(&world, *k).distance(from);
                    assert!(
                        off < 0.12,
                        "{k:?} slipped {off} m by {t} s: {:?}",
                        world.character(k.1)
                    );
                }
            }
        }
        for (k, &(land, id)) in who.iter().enumerate() {
            let s = world.character(id).unwrap();
            assert!(if k == 3 { s.climbing } else { s.grounded }, "{k}: {s:?}");
            assert_eq!(world.character_land(id), Some(land));
            let at = world.world_transform(id).unwrap().w_axis.truncate();
            let l = world.land(land).unwrap();
            assert!((s.up - l.up(at)).length() < 0.05, "{k}: {s:?}");
            let felt = l.velocity_at(at);
            assert!(k > 1 || felt.length() > 40.0, "{k}: {felt}");
            if k < 3 {
                assert!((world.character_platform_velocity(id) - felt).length() < 0.5);
                let hit = world.cast_ray_ignoring(at + s.up * 3.0, -s.up, 9.0, id);
                let hit = hit.expect("ground");
                assert!((hit.distance - 3.0).abs() < 0.3, "{k}: {hit:?}");
            }
        }
        // A leap keeps the ground's speed: one comes down near where one was.
        let post = Shape::box_at((0.0, 0.0, 0.0), (1.0, 4.0, 1.0), rgb(90, 90, 90)).unwrap();
        let post = world.spawn(post);
        let foot = Place::new(0.0, 43.0, 0.0);
        let solid = Shape::box_at((0.0, 0.0, 0.0), (1.0, 4.0, 1.0), rgb(90, 90, 90)).unwrap();
        let solid = SolidMesh::new(&solid.prepare(), &foot).unwrap();
        world.put_on_land(moon, post, foot, Some(&solid)).unwrap();
        world.jump(who[1].1, 4.0).unwrap();
        let mut top = 0.0f32;
        for i in 1..=90 {
            t += 1.0 / 60.0;
            world.set_land_place(moon, moon_at(t)).unwrap();
            world.set_land_place(deck, deck_at(t)).unwrap();
            world.tick_physics(1.0 / 60.0);
            top = top.max(own(&world, who[1]).length() - start[1].length());
            let l = world.land(moon).unwrap();
            let at = world.world_transform(post).unwrap().w_axis.truncate();
            assert!(
                at.distance(l.to_world(foot.position)) < 1e-2,
                "the post lags"
            );
            if i > 2 {
                let from = l.to_world(Vec3::new(5.0, 44.0, 0.0));
                let hit = world.cast_ray(from, at + l.up(at) - from, 9.0);
                let hit = hit.expect("the post");
                assert_eq!(hit.entity, Some(post));
                assert!((hit.distance - 4.5).abs() < 0.1, "{hit:?}");
            }
        }
        let off = own(&world, who[1]).distance(start[1]);
        assert!(
            top > 0.6 && off < 5.0,
            "it rose {top} m and landed {off} m off"
        );
        assert!(world.character(who[1].1).unwrap().grounded);
        world.despawn(post);
        run(&mut world, 2);
        let l = world.land(moon).unwrap();
        let from = l.to_world(Vec3::new(5.0, 44.0, 0.0));
        let to = l.to_world(Vec3::new(-5.0, 44.0, 0.0));
        assert!(world.cast_ray(from, to - from, 10.0).is_none());
        // One who leaps right off it goes on as fast as before.
        world.jump(who[1].1, 60.0).unwrap();
        let (mut last, mut left) = (None::<Vec3>, false);
        for _ in 0..120 {
            t += 1.0 / 60.0;
            world.set_land_place(moon, moon_at(t)).unwrap();
            world.set_land_place(deck, deck_at(t)).unwrap();
            world.tick_physics(1.0 / 60.0);
            let v = world.character(who[1].1).unwrap().velocity;
            let turned = last.map_or(0.0, |l| l.distance(v));
            assert!(turned < 1.2, "from {last:?} to {v} m/s at once");
            last = Some(v);
            left |= world.character_land(who[1].1).is_none();
        }
        assert!(left && own(&world, who[1]).length() > 85.0);
        // It stood still again: nobody is thrown off, and a mob is stopped.
        run(&mut world, 60);
        let l = world.land(deck).unwrap();
        let (a, b) = (Vec3::new(6.0, 2.0, 10.0), Vec3::new(9.5, 2.0, 10.0));
        let got = l.to_local(world.slide(l.to_world(a), l.to_world(b), 0.4));
        assert!(got.x < 8.7, "a mob went through to {got}");
        for (k, from) in who.iter().zip(start).filter(|(k, _)| k.1 != who[1].1) {
            let off = own(&world, *k).distance(from);
            assert!(off < 0.12, "{k:?} slipped {off} m");
        }
    }
}
