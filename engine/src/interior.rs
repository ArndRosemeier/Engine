//! The inside of something very large that one walks through: a ship with
//! forty decks, a station, a castle, a mine ([`World::spawn_interior`]).
//!
//! The game says which rooms there are and which doorways join them
//! ([`InteriorPlan`]), and what is in a room when it is asked. The engine
//! asks on background threads for the rooms one sees and those one could
//! walk to soon, near ones with everything in them and far ones plain, and
//! lets go of them again. Only what shows through the doorways is drawn
//! ([`crate::rooms`]), so the cost of a frame and the memory depend on what
//! is round the player and not on how large the whole thing is. All of it
//! hangs on one entity and goes where that goes.
//!
//! ```no_run
//! use engine::prelude::*;
//!
//! # fn f(world: &mut World) -> EngineResult<()> {
//! // Two hundred cabins in a row, 4 m each, a doorway between neighbours.
//! let mut plan = InteriorPlan::new();
//! let half = Vec3::new(2.0, 1.5, 2.0);
//! for i in 0..200 {
//!     plan.add_room(Room::new((i as f32 * 4.0, 1.5, 0.0), half));
//! }
//! for i in 1..200 {
//!     let sill = Vec3::new(i as f32 * 4.0 - 2.0, 0.0, 0.0);
//!     plan.add_doorway(Doorway::rect(i - 1, Some(i), sill, Vec3::X, 1.2, 2.1));
//! }
//! // On a worker thread, in metres from the middle of the room.
//! let cabin = move |_room: usize, detail: RoomDetail| {
//!     let floor = Shape::box_at((0.0, -1.55, 0.0), (4.0, 0.1, 4.0), rgb(90, 92, 96))?;
//!     let content = RoomContent::default().with_solid(floor);
//!     Ok(match detail {
//!         RoomDetail::Full => content.lamp(Lamp::point((0.0, 1.2, 0.0), rgb(255, 236, 210), 3.0, 7.0)),
//!         RoomDetail::Far => content,
//!     })
//! };
//! let ship = world.spawn_interior(plan, cabin, InteriorSettings::default())?;
//! world.look_first_person((0.0, 1.7, 0.0), 90.0, 0.0);
//! world.prepare_interior(ship, 20.0); // what is near now, before the first frame
//! # Ok(()) }
//! ```
//!
//! [`World::spawn_interior`]: crate::World::spawn_interior

use crate::custom_material::CustomMaterialId;
use crate::error::{EngineError, EngineResult};
use crate::fast_map::HashMap;
use crate::lamps::{Lamp, LampId};
use crate::lod::LodId;
use crate::mesh::{Mesh, PreparedMesh};
use crate::parallel::Job;
use crate::physics::SolidMesh;
use crate::place::{MeshInstance, Place};
use crate::portal::SpaceId;
use crate::rooms::{Opening, OpeningId, Room, RoomId};
use crate::world::{CardReady, EntityId};
use glam::{Mat4, Vec3};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::{Arc, Mutex, PoisonError};

/// Updates a room nobody needs any more is kept for, in case one turns back.
const KEEP_UPDATES: u64 = 300;
/// How far a doorway may be from the boxes of its rooms, metres.
const DOOR_OFF_M: f32 = 0.6;

/// A way from one room into another or to the outside: a doorway, a hatch in
/// the floor, a window, an open side of a hall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Doorway {
    /// Rooms by the numbers [`InteriorPlan::add_room`] gave them; `b` is
    /// `None` for the outside.
    pub a: usize,
    pub b: Option<usize>,
    /// Going round, in the interior's own metres. Any plane will do.
    pub corners: [Vec3; 4],
    /// Whether one sees through it at the start
    /// ([`crate::World::set_doorway_open`]).
    pub open: bool,
    /// Whether one can go through it. Rooms behind a window are loaded when
    /// they are seen, not because one could walk there.
    pub walk: bool,
}

impl Doorway {
    pub fn new(a: usize, b: Option<usize>, corners: [Vec3; 4]) -> Self {
        Self {
            a,
            b,
            corners,
            open: true,
            walk: true,
        }
    }
    /// An upright rectangle, `width` by `height`, standing on `sill` (the
    /// middle of its lower edge) and facing along `normal`.
    pub fn rect(
        a: usize,
        b: Option<usize>,
        sill: impl Into<Vec3>,
        normal: Vec3,
        width: f32,
        height: f32,
    ) -> Self {
        let of = Opening::rect(RoomId(0), None, sill.into(), normal, width, height);
        Self::new(a, b, of.corners)
    }
    /// A level rectangle round `center`, `x` by `z` metres: a stairwell, a
    /// hatch, the next storey of a shaft.
    pub fn level(a: usize, b: Option<usize>, center: impl Into<Vec3>, x: f32, z: f32) -> Self {
        let c = center.into();
        let (x, z) = (Vec3::X * x * 0.5, Vec3::Z * z * 0.5);
        Self::new(a, b, [c - x - z, c + x - z, c + x + z, c - x + z])
    }
    /// A door that is shut at the start.
    pub fn shut(mut self) -> Self {
        self.open = false;
        self
    }
    /// One looks through it and cannot pass.
    pub fn window(mut self) -> Self {
        self.walk = false;
        self
    }
    fn middle(&self) -> Vec3 {
        self.corners.iter().sum::<Vec3>() * 0.25
    }
}

/// Which rooms something has and how they are joined. In its own metres;
/// rooms and doorways are known by their numbers, in the order they came.
#[derive(Clone, Debug, Default)]
pub struct InteriorPlan {
    rooms: Vec<Room>,
    doorways: Vec<Doorway>,
}

impl InteriorPlan {
    pub fn new() -> Self {
        Self::default()
    }
    /// Boxes of neighbours meet in the doorway between them: who stands in
    /// it is in one of the two. Cut a hall that is not a box, or a corridor
    /// longer than some 30 m, into several rooms with doorways as wide as
    /// the hall.
    pub fn add_room(&mut self, room: Room) -> usize {
        self.rooms.push(room);
        self.rooms.len() - 1
    }
    pub fn add_doorway(&mut self, doorway: Doorway) -> usize {
        self.doorways.push(doorway);
        self.doorways.len() - 1
    }
    pub fn rooms(&self) -> &[Room] {
        &self.rooms
    }
    pub fn doorways(&self) -> &[Doorway] {
        &self.doorways
    }

    /// Whether every room is a box and every doorway lies at its rooms.
    pub fn validate(&self) -> EngineResult<()> {
        let wrong = |what: String| Err(EngineError::InvalidValue(format!("interior: {what}")));
        for (i, r) in self.rooms.iter().enumerate() {
            if let Err(e) = r.validate() {
                return wrong(format!("room {i}: {e}"));
            }
        }
        for (i, d) in self.doorways.iter().enumerate() {
            if Some(d.a) == d.b || d.corners.iter().any(|c| !c.is_finite()) {
                return wrong(format!("doorway {i} needs two rooms and finite corners"));
            }
            for r in [Some(d.a), d.b].into_iter().flatten() {
                let Some(room) = self.rooms.get(r) else {
                    return wrong(format!("doorway {i} leads to room {r}, which is not there"));
                };
                let off = distance(room, d.middle());
                if off > DOOR_OFF_M {
                    return wrong(format!("doorway {i} is {off:.1} m away from its room {r}"));
                }
            }
        }
        Ok(())
    }
}

/// Metres from `p` to the nearest point of a room, 0 inside.
fn distance(room: &Room, p: Vec3) -> f32 {
    let own = room.rotation.inverse() * (p - room.center);
    (own.abs() - room.half).max(Vec3::ZERO).length()
}

/// How a room stands in the interior.
fn stands(room: &Room) -> Mat4 {
    Mat4::from_rotation_translation(room.rotation, room.center)
}

/// How much of a room is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RoomDetail {
    /// Everything: one stands in it or close by.
    Full,
    /// What shows from [`InteriorSettings::full_within_m`] and farther:
    /// walls, floor, the large things, the lamps that light it.
    Far,
}

/// What is in a room, in metres from the middle of its box and turned with
/// it: the floor is at `y = -half.y`.
#[derive(Default)]
pub struct RoomContent {
    parts: Vec<(Mesh, Option<CustomMaterialId>, bool)>,
    solids: Vec<Mesh>,
    models: Vec<(LodId, Vec<Place>)>,
    lamps: Vec<Lamp>,
}

impl RoomContent {
    /// A mesh that is drawn and that nothing bumps into.
    pub fn with(mut self, mesh: Mesh) -> Self {
        self.parts.push((mesh, None, false));
        self
    }
    /// A mesh that is drawn and stops bodies and characters.
    pub fn with_solid(mut self, mesh: Mesh) -> Self {
        self.parts.push((mesh, None, true));
        self
    }
    /// A mesh drawn with a material of the game's
    /// ([`crate::World::add_material`]).
    pub fn with_material(mut self, mesh: Mesh, material: CustomMaterialId) -> Self {
        self.parts.push((mesh, Some(material), false));
        self
    }
    /// A plain mesh that is not drawn and stops bodies and characters, in
    /// place of a finely shaped one.
    pub fn solid(mut self, mesh: Mesh) -> Self {
        self.solids.push(mesh);
        self
    }
    /// Copies of a model the game spawned once ([`crate::World::spawn_lod`]):
    /// the way to fill thousands of rooms from a set of parts, which are in
    /// memory once and drawn together. Keep the model as long as the interior.
    pub fn place(mut self, model: LodId, places: Vec<Place>) -> Self {
        if !places.is_empty() {
            self.models.push((model, places));
        }
        self
    }
    /// A lamp. It is there while the room is; make the room
    /// [`Room::walled`] to keep its light from shining through the walls.
    pub fn lamp(mut self, lamp: Lamp) -> Self {
        self.lamps.push(lamp);
        self
    }
}

/// How an interior is loaded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InteriorSettings {
    /// Rooms one could walk to within this many metres are loaded before
    /// they are seen, through shut doors too.
    pub ahead_m: f32,
    /// Rooms nearer than this are loaded in full ([`RoomDetail::Full`]),
    /// the others plain. `f32::INFINITY`: all in full.
    pub full_within_m: f32,
    /// Within this many metres of the eye solid things stop bodies.
    /// Not more than `full_within_m`.
    pub solid_within_m: f32,
    /// From outside, rooms are seen through windows and doorways nearer than
    /// this, metres. Farther off nothing of the inside is loaded.
    pub windows_within_m: f32,
    /// How many rooms are made at the same time.
    pub workers: usize,
}

impl Default for InteriorSettings {
    fn default() -> Self {
        Self {
            ahead_m: 60.0,
            full_within_m: 40.0,
            solid_within_m: 30.0,
            windows_within_m: 150.0,
            workers: 3,
        }
    }
}

impl InteriorSettings {
    pub fn ahead_m(mut self, v: f32) -> Self {
        self.ahead_m = v;
        self
    }
    pub fn full_within_m(mut self, v: f32) -> Self {
        self.full_within_m = v;
        self
    }
    pub fn solid_within_m(mut self, v: f32) -> Self {
        self.solid_within_m = v;
        self
    }
    pub fn windows_within_m(mut self, v: f32) -> Self {
        self.windows_within_m = v;
        self
    }
    pub fn workers(mut self, n: usize) -> Self {
        self.workers = n;
        self
    }
    pub fn validate(&self) -> EngineResult<()> {
        let sound = |v: f32| v.is_finite() && v >= 0.0;
        if sound(self.ahead_m)
            && self.full_within_m >= self.solid_within_m
            && sound(self.solid_within_m)
            && sound(self.windows_within_m)
            && self.workers > 0
        {
            return Ok(());
        }
        Err(EngineError::InvalidValue(format!(
            "interior: distances must not be negative, full_within_m ({}) not less than solid_within_m ({}), workers at least 1",
            self.full_within_m, self.solid_within_m
        )))
    }
}

/// How far the loading of an interior has come
/// ([`crate::World::interior_state`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InteriorState {
    /// Rooms in the plan.
    pub rooms: usize,
    /// Rooms the camera saw in the last frame.
    pub seen: usize,
    /// Rooms in memory, in full and plain.
    pub full: usize,
    pub far: usize,
    /// Rooms that should be there and are not yet.
    pub waiting: usize,
    /// Of those, the ones the camera sees: a hole in the picture. Keep doors
    /// shut until the room behind is ready and it stays 0.
    pub missing: usize,
    /// The first room that could not be made, and why. It stays empty.
    pub problem: Option<String>,
}

type Maker = dyn Fn(usize, RoomDetail) -> EngineResult<RoomContent> + Send + Sync;

/// A room ready to be handed over.
pub(crate) struct Made {
    pub parts: Vec<(CardReady, Option<CustomMaterialId>)>,
    pub solids: Vec<SolidMesh>,
    pub models: Vec<(LodId, Vec<MeshInstance>)>,
    pub lamps: Vec<Lamp>,
}

type MadeResult = Result<Made, String>;

/// A room in the world, drawn or kept hidden.
pub(crate) struct Here {
    /// What its parts, solids and lamps hang on.
    pub pivot: EntityId,
    pub parts: Vec<EntityId>,
    pub solids: Vec<(EntityId, SolidMesh)>,
    pub models: Vec<(LodId, Vec<MeshInstance>)>,
    pub lamps: Vec<Lamp>,
    pub lit: Vec<LampId>,
    pub shown: bool,
    pub solid: bool,
}

enum State {
    /// Being made. (In a lock only so that the world may be read from many
    /// threads; nobody ever waits for it.)
    Asked(Mutex<Job<MadeResult>>),
    /// Boxed: most rooms of a large interior are not here.
    Here(Box<Here>),
    /// It could not be made.
    Failed,
}

struct Slot {
    state: State,
    /// The update that last needed it.
    used: u64,
}

type Key = (usize, RoomDetail);

/// A room that should be there.
#[derive(Clone, Copy)]
struct Wish {
    seen: bool,
    /// Metres from the eye to its box.
    off: f32,
    key: Key,
}

/// Where an interior's rooms go.
pub(crate) trait InteriorHome {
    fn put(&mut self, room: usize, at: Place, made: Made) -> EngineResult<Here>;
    fn show(&mut self, room: usize, here: &mut Here, on: bool);
    fn stop_bodies(&mut self, here: &mut Here, on: bool);
    fn drop(&mut self, here: Here);
    /// Whether the frame has time for a room that can wait.
    fn time_to_spare(&mut self) -> bool;
    fn spent(&mut self, since: crate::platform::time::Instant);
}

fn make(maker: &Maker, key: Key) -> MadeResult {
    let told = |e: EngineError| format!("room {} ({:?}): {e}", key.0, key.1);
    let content = maker(key.0, key.1).map_err(told)?;
    // Nothing is solid far away.
    let touch = key.1 == RoomDetail::Full;
    let mut made = Made {
        parts: Vec::new(),
        solids: Vec::new(),
        models: Vec::new(),
        lamps: content.lamps,
    };
    for (model, places) in content.models {
        for p in &places {
            crate::place::ensure_finite_mat(p.to_matrix()).map_err(told)?;
        }
        (made.models).push((model, crate::lod::instances_from(&places)));
    }
    for lamp in &made.lamps {
        lamp.validate().map_err(told)?;
    }
    let solid = |mesh: &PreparedMesh| SolidMesh::new(mesh, &Place::default());
    for (mesh, material, stops) in content.parts {
        if mesh.point_count() == 0 {
            continue;
        }
        let mesh = CardReady::new(mesh);
        if stops && touch {
            made.solids.push(solid(&mesh.mesh).map_err(told)?);
        }
        made.parts.push((mesh, material));
    }
    for mesh in content.solids {
        if touch && mesh.point_count() > 0 {
            made.solids.push(solid(&mesh.prepare()).map_err(told)?);
        }
    }
    Ok(made)
}

/// One interior, hanging on a pivot of the world.
pub(crate) struct Interior {
    maker: Arc<Maker>,
    pub(crate) settings: InteriorSettings,
    pub(crate) plan: InteriorPlan,
    pub(crate) space: SpaceId,
    /// Its rooms and doorways among the world's, in the plan's order.
    pub(crate) frame: u32,
    pub(crate) ids: Arc<[RoomId]>,
    pub(crate) openings: Vec<OpeningId>,
    /// Where the pivot stood when rooms and models were last put there.
    pub(crate) stood: Mat4,
    /// Doorways one can walk through, by room, and those to the outside.
    links: Vec<Vec<u32>>,
    outside: Vec<u32>,
    slots: HashMap<Key, Slot>,
    update: u64,
    waiting: usize,
    missing: usize,
    problem: Option<String>,
}

impl std::fmt::Debug for Interior {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Interior({:?}, {:?})", self.settings, self.state())
    }
}

/// What an interior knows of the eye in one update.
pub(crate) struct Looking<'a> {
    /// In its own metres.
    pub eye: Vec3,
    /// The room the eye is in.
    pub room: Option<usize>,
    /// Which rooms the camera sees.
    pub sees: &'a dyn Fn(usize) -> bool,
}

impl Interior {
    pub(crate) fn new(
        plan: InteriorPlan,
        maker: Arc<Maker>,
        settings: InteriorSettings,
        space: SpaceId,
    ) -> EngineResult<Self> {
        plan.validate()?;
        settings.validate()?;
        let mut links = vec![Vec::new(); plan.rooms.len()];
        let mut outside = Vec::new();
        for (i, d) in plan.doorways.iter().enumerate().filter(|(_, d)| d.walk) {
            links[d.a].push(i as u32);
            match d.b {
                Some(b) => links[b].push(i as u32),
                None => outside.push(i as u32),
            }
        }
        Ok(Self {
            maker,
            settings,
            plan,
            space,
            frame: 0,
            ids: Arc::new([]),
            openings: Vec::new(),
            stood: Mat4::IDENTITY,
            links,
            outside,
            slots: HashMap::default(),
            update: 0,
            waiting: usize::MAX,
            missing: 0,
            problem: None,
        })
    }

    pub(crate) fn state(&self) -> InteriorState {
        let many = |detail| {
            let here = |(k, s): &(&Key, &Slot)| k.1 == detail && matches!(s.state, State::Here(_));
            self.slots.iter().filter(here).count()
        };
        InteriorState {
            rooms: self.plan.rooms.len(),
            seen: 0,
            full: many(RoomDetail::Full),
            far: many(RoomDetail::Far),
            waiting: self.waiting,
            missing: self.missing,
            problem: self.problem.clone(),
        }
    }

    fn here(&self, key: Key) -> bool {
        (self.slots.get(&key)).is_some_and(|s| matches!(s.state, State::Here(_)))
    }

    /// Whether all of a room is there to be walked into.
    pub(crate) fn ready(&self, room: usize) -> bool {
        let slot = self.slots.get(&(room, RoomDetail::Full));
        slot.is_some_and(|s| !matches!(s.state, State::Asked(_)))
    }

    pub(crate) fn lamps_in(&self, room: usize) -> Vec<LampId> {
        let of = |detail| match self.slots.get(&(room, detail)).map(|s| &s.state) {
            Some(State::Here(h)) => h.lit.clone(),
            _ => Vec::new(),
        };
        let mut all = of(RoomDetail::Full);
        all.extend(of(RoomDetail::Far));
        all
    }

    /// Everything of it that is in the world, for taking it away.
    pub(crate) fn into_rooms(self) -> impl Iterator<Item = Here> {
        self.slots.into_values().filter_map(|s| match s.state {
            State::Here(h) => Some(*h),
            _ => None,
        })
    }

    /// The copies of models in it, with the room each stands in.
    pub(crate) fn models(&self) -> impl Iterator<Item = (LodId, &[MeshInstance], Mat4)> {
        self.slots.iter().flat_map(|(key, s)| {
            let models = match &s.state {
                State::Here(h) => &h.models[..],
                _ => &[],
            };
            let at = stands(&self.plan.rooms[key.0]);
            models.iter().map(move |(id, own)| (*id, &own[..], at))
        })
    }

    /// Rooms one can walk to within [`InteriorSettings::ahead_m`].
    fn ahead(&self, look: &Looking<'_>) -> Vec<usize> {
        let most = self.settings.ahead_m;
        let mut way: HashMap<usize, f32> = HashMap::default();
        // Nearest first; distances in tenths of a millimetre to be ordered.
        let mut open = BinaryHeap::new();
        let rank = |m: f32| Reverse((m * 1.0e4) as u64);
        // Where one entered a room: the walk goes from there to its doorways.
        let mut enter = |open: &mut BinaryHeap<_>, room: usize, m: f32, door: u32| {
            if m <= most && way.get(&room).is_none_or(|old| m < *old) {
                way.insert(room, m);
                open.push((rank(m), room, door));
            }
        };
        const EYE: u32 = u32::MAX;
        match look.room {
            Some(r) => enter(&mut open, r, 0.0, EYE),
            None => {
                for &d in &self.outside {
                    let door = &self.plan.doorways[d as usize];
                    enter(&mut open, door.a, door.middle().distance(look.eye), d);
                }
            }
        }
        let mut walked: HashMap<usize, ()> = HashMap::default();
        while let Some((Reverse(m), room, from)) = open.pop() {
            if walked.insert(room, ()).is_some() {
                continue;
            }
            let at = match from {
                EYE => look.eye,
                d => self.plan.doorways[d as usize].middle(),
            };
            for &d in &self.links[room] {
                let door = &self.plan.doorways[d as usize];
                let next = if door.a == room { door.b } else { Some(door.a) };
                if let Some(next) = next {
                    let m = m as f32 * 1.0e-4 + at.distance(door.middle());
                    enter(&mut open, next, m, d);
                }
            }
        }
        walked.into_keys().collect()
    }

    /// Which rooms should be there, the most needed first.
    fn plan(&self, look: &Looking<'_>) -> Vec<Wish> {
        let mut wishes: HashMap<usize, Wish> = HashMap::default();
        let mut add = |room: usize, seen: bool| {
            let off = distance(&self.plan.rooms[room], look.eye);
            // In full a little farther once it is, or it would flip to and fro.
            let full = (self.slots.get(&(room, RoomDetail::Full)))
                .is_some_and(|s| s.used + 1 >= self.update);
            let limit = self.settings.full_within_m * if full { 1.2 } else { 1.0 };
            let detail = if off <= limit {
                RoomDetail::Full
            } else {
                RoomDetail::Far
            };
            let key = (room, detail);
            wishes.insert(room, Wish { seen, off, key });
        };
        self.ahead(look).into_iter().for_each(|r| add(r, false));
        let reach = match look.room {
            Some(_) => f32::INFINITY,
            None => self.settings.windows_within_m,
        };
        for room in (0..self.plan.rooms.len()).filter(|r| (look.sees)(*r)) {
            if distance(&self.plan.rooms[room], look.eye) <= reach {
                add(room, true);
            }
        }
        let mut wishes: Vec<Wish> = wishes.into_values().collect();
        // (Plainly in front of one, seen or not, comes before all else: one
        // stands on it.)
        let rank = |w: &Wish| (w.off > 3.0 && !w.seen, w.off);
        wishes.sort_by(|a, b| {
            let (x, y) = (rank(a), rank(b));
            (x.0.cmp(&y.0))
                .then(x.1.total_cmp(&y.1))
                .then(a.key.0.cmp(&b.key.0))
        });
        wishes
    }

    fn take_in(&mut self, key: Key, made: MadeResult, home: &mut dyn InteriorHome) {
        let put = made.and_then(|m| {
            let r = &self.plan.rooms[key.0];
            let at = Place::new(r.center.x, r.center.y, r.center.z).with_rotation(r.rotation);
            (home.put(key.0, at, m)).map_err(|e| format!("room {} ({:?}): {e}", key.0, key.1))
        });
        let state = match put {
            Ok(here) => State::Here(Box::new(here)),
            Err(e) => {
                if self.problem.is_none() {
                    eprintln!("engine: interior: {e}");
                    self.problem = Some(e);
                }
                State::Failed
            }
        };
        let used = self.update;
        self.slots.insert(key, Slot { state, used });
    }

    /// Hands over what is finished: what one sees or is about to touch at
    /// once, the rest when the frame has the time.
    fn collect(&mut self, wishes: &[Wish], home: &mut dyn InteriorHome) {
        let mut urgent = 0;
        for w in wishes {
            let Some(State::Asked(job)) = self.slots.get_mut(&w.key).map(|s| &mut s.state) else {
                continue;
            };
            let job = job.get_mut().unwrap_or_else(PoisonError::into_inner);
            let Some(made) = job.poll() else { continue };
            let made = made.unwrap_or_else(Err);
            // (A finished job gives its room once, so it is taken in now.)
            let since = crate::platform::time::Instant::now();
            self.take_in(w.key, made, home);
            home.spent(since);
            urgent += 1;
            if urgent >= 2 || !home.time_to_spare() {
                break;
            }
        }
    }

    /// Draws each room in the detail that is wanted, or in the other while
    /// that is not there, and lets go of what nobody needed for a while.
    fn settle(&mut self, wishes: &[Wish], home: &mut dyn InteriorHome) {
        let near = self.settings.solid_within_m;
        let mut drawn: HashMap<Key, f32> = HashMap::default();
        for w in wishes {
            let (room, detail) = w.key;
            let other = match detail {
                RoomDetail::Full => RoomDetail::Far,
                RoomDetail::Far => RoomDetail::Full,
            };
            let key = if self.here(w.key) {
                w.key
            } else {
                (room, other)
            };
            drawn.insert(key, w.off);
            for key in [w.key, key] {
                if let Some(s) = self.slots.get_mut(&key) {
                    s.used = self.update;
                }
            }
        }
        let mut gone = Vec::new();
        for (key, s) in self.slots.iter_mut() {
            let stale = s.used + KEEP_UPDATES < self.update;
            match &mut s.state {
                State::Asked(_) => {}
                State::Failed if stale => gone.push(*key),
                State::Failed => {}
                State::Here(here) => {
                    let off = drawn.get(key);
                    if here.shown != off.is_some() {
                        home.show(key.0, here, off.is_some());
                    }
                    let reach = if here.solid { near * 1.2 } else { near };
                    let solid = off.is_some_and(|m| near > 0.0 && *m <= reach);
                    if here.solid != solid {
                        home.stop_bodies(here, solid);
                    }
                    if stale {
                        gone.push(*key);
                    }
                }
            }
        }
        for key in gone {
            if let Some(State::Here(here)) = self.slots.remove(&key).map(|s| s.state) {
                home.drop(*here);
            }
        }
    }

    /// One step: hand over what is finished, choose what to draw, ask for
    /// what is missing. `at_once` makes all of it before it returns.
    pub(crate) fn step(&mut self, look: &Looking<'_>, at_once: bool, home: &mut dyn InteriorHome) {
        self.update += 1;
        let wishes = self.plan(look);
        if at_once {
            self.make_all(&wishes, home);
        } else {
            self.collect(&wishes, home);
        }
        self.settle(&wishes, home);
        self.drop_unwanted();
        let asked = |s: &Slot| matches!(s.state, State::Asked(_));
        let lacks = |w: &&Wish| self.slots.get(&w.key).is_none_or(asked);
        self.waiting = wishes.iter().filter(lacks).count();
        let hole = |w: &&Wish| {
            let any = [RoomDetail::Full, RoomDetail::Far];
            let there = |d| (self.slots.get(&(w.key.0, d))).is_some_and(|s| !asked(s));
            w.seen && !any.into_iter().any(there)
        };
        self.missing = wishes.iter().filter(hole).count();
        let busy = self.slots.values().filter(|s| asked(s)).count();
        let free = self.settings.workers.saturating_sub(busy);
        let next: Vec<Key> = (wishes.iter().map(|w| w.key))
            .filter(|k| !self.slots.contains_key(k))
            .take(free)
            .collect();
        for key in next {
            let maker = Arc::clone(&self.maker);
            let job = Job::start("engine-room", move || make(&*maker, key));
            // No thread to be had now: ask again at the next step.
            let Ok(job) = job else { break };
            let state = State::Asked(Mutex::new(job));
            let used = self.update;
            self.slots.insert(key, Slot { state, used });
        }
    }

    /// Lets go of rooms that were asked for and are finished, but that one
    /// has long turned away from.
    fn drop_unwanted(&mut self) {
        let update = self.update;
        self.slots.retain(|_, s| match &mut s.state {
            State::Asked(job) if s.used + KEEP_UPDATES < update => {
                let job = job.get_mut().unwrap_or_else(PoisonError::into_inner);
                job.poll().is_none()
            }
            _ => true,
        });
    }

    /// Makes all that `wishes` miss on every core, and takes it in.
    fn make_all(&mut self, wishes: &[Wish], home: &mut dyn InteriorHome) {
        let mut missing = Vec::new();
        for w in wishes {
            match self.slots.remove(&w.key) {
                None => missing.push(w.key),
                Some(Slot {
                    state: State::Asked(job),
                    ..
                }) => {
                    let job = job.into_inner().unwrap_or_else(PoisonError::into_inner);
                    self.take_in(w.key, job.wait().unwrap_or_else(Err), home);
                }
                Some(slot) => {
                    self.slots.insert(w.key, slot);
                }
            }
        }
        let maker = Arc::clone(&self.maker);
        let made = crate::parallel::build_all(&missing, |key| Ok(make(&*maker, *key)));
        // `build_all` fails only when the work itself does, which `make` keeps.
        for (key, made) in missing.into_iter().zip(made.unwrap_or_default()) {
            self.take_in(key, made, home);
        }
    }

    /// The number of a room of the world's in this plan.
    pub(crate) fn number_of(&self, room: RoomId) -> Option<usize> {
        // (As a rule it got its rooms one after the other.)
        let first = self.ids.first()?.raw();
        let guess = room.raw().wrapping_sub(first) as usize;
        if self.ids.get(guess) == Some(&room) {
            return Some(guess);
        }
        self.ids.iter().position(|r| *r == room)
    }
}
