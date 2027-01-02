//! Very large things that are not land, loaded in pieces: a ship kilometres
//! long, a station, a ring round a star, a city in one block ([`PieceSource`]).
//!
//! The game says what is inside a cube of the thing at some detail; the
//! engine asks for the cubes it needs. Close to the eye it asks for small
//! cubes with everything on them, far off for ever larger and plainer ones,
//! and from very far one cube holds the whole thing. Pieces are made on
//! background threads, handed over a few a frame, and a coarse one stays
//! until all that replaces it is there: nothing is ever missing.
//!
//! ```no_run
//! use engine::prelude::*;
//!
//! struct Hulk; // whatever it takes to know its shape
//!
//! impl PieceSource for Hulk {
//!     fn bounds(&self) -> (Vec3, Vec3) {
//!         (Vec3::new(-300.0, -200.0, -4000.0), Vec3::new(300.0, 200.0, 4000.0))
//!     }
//!     fn finest_m(&self) -> f32 {
//!         32.0
//!     }
//!     fn piece(&self, cube: &PieceCube) -> EngineResult<Option<Piece>> {
//!         // Leave out what is smaller than a cube of this size can show.
//!         let side = Vec3::splat(cube.size - cube.size / 64.0);
//!         let mesh = Shape::box_at(side * 0.5, side, rgb(120, 116, 110))?;
//!         Ok(Some(Piece::new(mesh)))
//!     }
//! }
//!
//! # fn f(world: &mut World) -> EngineResult<()> {
//! let ship = world.spawn_in_pieces(Hulk, PieceSettings::default())?;
//! world.prepare_pieces(ship, 20.0); // what is seen now, before the first frame
//! world.set_place(ship, Place::new(0.0, 0.0, 9000.0))?; // it moves as one
//! # Ok(()) }
//! ```
use crate::custom_material::CustomMaterialId;
use crate::error::{EngineError, EngineResult};
use crate::fast_map::HashMap;
use crate::mesh::Mesh;
use crate::parallel::Job;
use crate::physics::SolidMesh;
use crate::place::Place;
use crate::portal::SpaceId;
use crate::world::{CardReady, EntityId};
use glam::{IVec3, Vec3};
use std::sync::{Arc, Mutex, PoisonError};

/// Most levels of cubes: the largest is 2^19 times the finest.
const MAX_LEVELS: u32 = 20;
/// Updates a piece nobody needs any more is kept for, in case one turns back.
const KEEP_UPDATES: u64 = 180;
/// Lines of the screen that [`PieceSettings::error_px`] is told for.
const LINES: f32 = 1080.0;

/// One cube of a thing loaded in pieces, at one level of detail.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PieceCube {
    /// 0 is the finest; every level's cubes are twice as large as the last's.
    pub level: u32,
    /// Which cube of its level this is, counted from the thing's origin.
    pub at: IVec3,
    /// Its lowest corner, in the thing's own metres.
    pub min: Vec3,
    /// The length of its sides, metres.
    pub size: f32,
}

impl PieceCube {
    fn new(level: u32, at: IVec3, finest_m: f32) -> Self {
        let size = finest_m * (1u32 << level) as f32;
        let min = at.as_vec3() * size;
        Self {
            level,
            at,
            min,
            size,
        }
    }
    pub fn max(&self) -> Vec3 {
        self.min + self.size
    }
    pub fn center(&self) -> Vec3 {
        self.min + self.size * 0.5
    }
    /// Whether any of the box from `min` to `max` lies in it.
    pub fn touches(&self, min: Vec3, max: Vec3) -> bool {
        self.min.cmplt(max).all() && self.max().cmpgt(min).all()
    }
    /// Metres from `p` to the nearest point of it, 0 inside.
    pub fn distance(&self, p: Vec3) -> f32 {
        p.distance(p.clamp(self.min, self.max()))
    }
    /// The eight cubes of the next finer level that fill this one.
    fn halves(&self) -> impl Iterator<Item = (u32, IVec3)> {
        let (level, at) = (self.level - 1, self.at * 2);
        (0..8).map(move |i| (level, at + IVec3::new(i & 1, (i >> 1) & 1, i >> 2)))
    }
}

/// What is in one cube: any number of meshes, each with its own material.
/// Their points are in metres from the cube's lowest corner
/// ([`PieceCube::min`]), so a point far along a huge thing stays exact.
#[derive(Default)]
pub struct Piece {
    /// With whether it stays loose when the piece is solid.
    parts: Vec<(Mesh, Option<CustomMaterialId>, bool)>,
    solid: bool,
}

impl Piece {
    pub fn new(mesh: Mesh) -> Self {
        Self::default().with(mesh)
    }
    /// One more mesh.
    pub fn with(mut self, mesh: Mesh) -> Self {
        self.parts.push((mesh, None, false));
        self
    }
    /// One more mesh, drawn with a material of the game's
    /// ([`crate::World::add_material`]).
    pub fn with_material(mut self, mesh: Mesh, material: CustomMaterialId) -> Self {
        self.parts.push((mesh, Some(material), false));
        self
    }
    /// One more mesh with a material that nothing bumps into, even when the
    /// piece is [`Self::solid`]: pebbles, weeds.
    pub fn with_loose(mut self, mesh: Mesh, material: CustomMaterialId) -> Self {
        self.parts.push((mesh, Some(material), true));
        self
    }
    #[cfg(test)]
    pub(crate) fn first_mesh(&self) -> &Mesh {
        &self.parts[0].0
    }
    /// One can touch it: its triangles stop bodies and characters. Counts
    /// for the finest level only, near the eye
    /// ([`PieceSettings::solid_within_m`]).
    pub fn solid(mut self) -> Self {
        self.solid = true;
        self
    }
}

/// Knows a very large thing and makes any cube of it. Called on worker
/// threads; the same cube must always give the same piece.
pub trait PieceSource: Send + Sync + 'static {
    /// The box all of it lies in, in its own metres.
    fn bounds(&self) -> (Vec3, Vec3);

    /// Sides of the finest cubes, metres.
    fn finest_m(&self) -> f32;

    /// A quick no for a cube with nothing in it, at any level: neither it
    /// nor any cube inside it is asked for then. Called on the main thread,
    /// once a cube, so it must take microseconds.
    fn holds(&self, _cube: &PieceCube) -> bool {
        true
    }

    /// How far a piece of this cube may be off the real thing, metres. This
    /// decides from how near finer cubes are asked for. The default says
    /// details down to a 64th of the cube's side are there.
    fn error_m(&self, cube: &PieceCube) -> f32 {
        cube.size / 64.0
    }

    /// What is in this cube. `None` when nothing shows at this level.
    ///
    /// A surface that goes on into the next cube must end where that one's
    /// begins. Beside a coarser neighbour a hair's gap can open: let the
    /// surface reach a little past the cube, or build of closed parts.
    fn piece(&self, cube: &PieceCube) -> EngineResult<Option<Piece>>;
}

/// How a thing is loaded in pieces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PieceSettings {
    /// How many pixels a piece may be off the real thing before finer ones
    /// are asked for, on a screen 1080 lines high. Smaller is finer and
    /// dearer: 2 for what one looks at, 6 for a backdrop.
    pub error_px: f32,
    /// How many pieces are made at the same time.
    pub workers: usize,
    /// How many finished pieces are handed to the world a frame at most; none
    /// in a frame without the time for it ([`crate::World::spare_ms`]).
    pub per_frame: usize,
    /// Within this many metres of the eye the finest pieces are loaded
    /// whatever their size on the screen, and those that are
    /// [`Piece::solid`] stop bodies. 0: nothing is solid.
    pub solid_within_m: f32,
    /// Draw it where it stands, whatever the land's curve
    /// ([`crate::World::set_outside_curve`]).
    pub outside_curve: bool,
}

impl Default for PieceSettings {
    fn default() -> Self {
        Self {
            error_px: 2.0,
            workers: 3,
            per_frame: 1,
            solid_within_m: 0.0,
            outside_curve: false,
        }
    }
}

impl PieceSettings {
    pub fn error_px(mut self, v: f32) -> Self {
        self.error_px = v;
        self
    }
    pub fn workers(mut self, n: usize) -> Self {
        self.workers = n;
        self
    }
    pub fn per_frame(mut self, n: usize) -> Self {
        self.per_frame = n;
        self
    }
    pub fn solid_within_m(mut self, v: f32) -> Self {
        self.solid_within_m = v;
        self
    }
    pub fn outside_curve(mut self, on: bool) -> Self {
        self.outside_curve = on;
        self
    }
    pub fn validate(&self) -> EngineResult<()> {
        let sound = |v: f32, least: f32| v.is_finite() && v >= least;
        if sound(self.error_px, 0.1)
            && self.workers > 0
            && self.per_frame > 0
            && sound(self.solid_within_m, 0.0)
        {
            return Ok(());
        }
        Err(EngineError::InvalidValue(format!(
            "pieces: error_px {} must be 0.1 or more, workers {} and per_frame {} at least 1, solid_within_m {} not negative",
            self.error_px, self.workers, self.per_frame, self.solid_within_m
        )))
    }
}

/// How far the loading of a thing has come ([`crate::World::pieces_state`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PiecesState {
    /// Pieces drawn now.
    pub shown: usize,
    /// Pieces in memory, those kept for later among them.
    pub loaded: usize,
    /// Pieces wanted that are not there yet. 0: all is as fine as it should be.
    pub waiting: usize,
    /// The level of the finest piece drawn (0 is the finest there is).
    pub finest: Option<u32>,
    /// The first piece that could not be made, and why. Its place stays
    /// empty.
    pub problem: Option<String>,
}

/// A piece ready to be handed over.
struct Made {
    parts: Vec<Part>,
}

type Part = (CardReady, Option<SolidMesh>, Option<CustomMaterialId>);

type MadeResult = Result<Option<Made>, String>;

enum State {
    /// Has something in it, and nobody has begun to make it.
    Wanted,
    /// Being made. (In a lock only so that the world may be read from many
    /// threads; nobody ever waits for it.)
    Asked(Mutex<Job<MadeResult>>),
    /// Made, and coming into the world mesh by mesh, hidden. (In a lock for
    /// the same reason.)
    Coming(Mutex<std::vec::IntoIter<Part>>, Vec<Stands>),
    /// Nothing in it at this level.
    Bare,
    /// Nothing in it at any level.
    Void,
    /// In the world, drawn or kept hidden.
    Here(Vec<Stands>),
}

/// A mesh of a piece in the world, with what makes it solid.
type Stands = (EntityId, Option<SolidMesh>);

impl State {
    /// Being made or on its way in.
    fn asked(&self) -> bool {
        matches!(self, State::Asked(_) | State::Coming(..))
    }
}

struct Node {
    state: State,
    /// The update that last needed it.
    used: u64,
    shown: bool,
    solid: bool,
    /// Finer cubes are drawn in its place.
    split: bool,
}

type Key = (u32, IVec3);

/// One thing loaded in pieces, hanging on a pivot of the world.
pub(crate) struct Pieces {
    source: Arc<dyn PieceSource>,
    pub(crate) settings: PieceSettings,
    /// The eye the game chose, in the thing's own metres.
    pub(crate) eye: Option<Vec3>,
    pub(crate) space: SpaceId,
    finest_m: f32,
    roots: Vec<Key>,
    nodes: HashMap<Key, Node>,
    update: u64,
    waiting: usize,
    problem: Option<String>,
}

/// What an update wants of the world.
#[derive(Default)]
struct Wish {
    show: Vec<Key>,
    /// Missing pieces, with how much each is missed.
    missing: Vec<(f32, Key)>,
}

/// Where a thing's pieces go.
pub(crate) trait PieceHome {
    /// Puts a mesh into the world, hidden, `at` in the thing's own metres.
    fn put(
        &mut self,
        mesh: CardReady,
        at: Vec3,
        material: Option<CustomMaterialId>,
        outside_curve: bool,
    ) -> EngineResult<EntityId>;
    fn show(&mut self, id: EntityId, on: bool);
    fn stop_bodies(&mut self, id: EntityId, solid: Option<&SolidMesh>);
    fn drop(&mut self, id: EntityId);
    /// Whether the frame has time for another mesh.
    fn time_to_spare(&mut self) -> bool;
    fn spent(&mut self, since: crate::platform::time::Instant);
}

fn make(source: &dyn PieceSource, cube: &PieceCube, solid: bool) -> MadeResult {
    let told = |e: EngineError| format!("piece {} of level {}: {e}", cube.at, cube.level);
    let Some(piece) = source.piece(cube).map_err(told)? else {
        return Ok(None);
    };
    let mut parts = Vec::new();
    for (mesh, material, loose) in piece.parts {
        if mesh.point_count() == 0 {
            continue;
        }
        let mesh = CardReady::new(mesh);
        let solid = (piece.solid && solid && !loose && cube.level == 0)
            .then(|| SolidMesh::new(&mesh.mesh, &Place::default()))
            .transpose()
            .map_err(told)?;
        parts.push((mesh, solid, material));
    }
    Ok((!parts.is_empty()).then_some(Made { parts }))
}

impl std::fmt::Debug for Pieces {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Pieces({:?}, {:?})", self.settings, self.state())
    }
}

impl Pieces {
    pub(crate) fn new(
        source: Arc<dyn PieceSource>,
        settings: PieceSettings,
        space: SpaceId,
    ) -> EngineResult<Self> {
        settings.validate()?;
        let (lo, hi) = source.bounds();
        let finest_m = source.finest_m();
        if !(lo.is_finite() && hi.is_finite() && lo.cmplt(hi).all()) {
            return Err(EngineError::InvalidValue(format!(
                "pieces: bounds {lo} to {hi} are not a box"
            )));
        }
        if !(finest_m.is_finite() && finest_m > 0.0) {
            return Err(EngineError::InvalidValue(format!(
                "pieces: finest_m {finest_m} must be above 0"
            )));
        }
        // The level whose cubes are as large as the whole thing. Its cubes
        // start at the origin, so there may be up to eight of them.
        let long = (hi - lo).max_element();
        let mut level = 0;
        while level + 1 < MAX_LEVELS && finest_m * ((1u32 << level) as f32) < long {
            level += 1;
        }
        let size = PieceCube::new(level, IVec3::ZERO, finest_m).size;
        let (a, b) = (
            (lo / size).floor().as_ivec3(),
            (hi / size).ceil().as_ivec3(),
        );
        let many = (b - a).as_i64vec3().element_product();
        if many > 512 {
            return Err(EngineError::InvalidValue(format!(
                "pieces: finest_m {finest_m} is too small for a thing {long} m long"
            )));
        }
        let mut roots = Vec::new();
        for x in a.x..b.x {
            for y in a.y..b.y {
                for z in a.z..b.z {
                    roots.push((level, IVec3::new(x, y, z)));
                }
            }
        }
        Ok(Self {
            source,
            settings,
            eye: None,
            space,
            finest_m,
            roots,
            nodes: HashMap::default(),
            update: 0,
            waiting: usize::MAX,
            problem: None,
        })
    }

    pub(crate) fn state(&self) -> PiecesState {
        let here = |n: &&Node| matches!(n.state, State::Here(_));
        let shown = || self.nodes.iter().filter(|(_, n)| n.shown);
        PiecesState {
            shown: shown().count(),
            loaded: self.nodes.values().filter(here).count(),
            waiting: self.waiting,
            finest: shown().map(|(k, _)| k.0).min(),
            problem: self.problem.clone(),
        }
    }

    /// Walks down from `key` to the cubes to draw. True when all of it is
    /// covered by what is there.
    fn walk(&mut self, key: Key, eye: Vec3, lens: f32, wish: &mut Wish) -> bool {
        let cube = PieceCube::new(key.0, key.1, self.finest_m);
        let distance = cube.distance(eye);
        let px = self.source.error_m(&cube) / distance.max(1e-3) * lens;
        // The coarsest first: they are all there is to see till then.
        let roots = &self.roots;
        let first = |key: Key, px: f32| if roots.contains(&key) { 1e30 } else { px };
        let Some(node) = self.nodes.get_mut(&key) else {
            let (lo, hi) = self.source.bounds();
            if cube.touches(lo, hi) && self.source.holds(&cube) {
                wish.missing.push((first(key, px), key));
                self.nodes.insert(key, self.fresh(State::Wanted));
                return false;
            }
            self.nodes.insert(key, self.fresh(State::Void));
            return true;
        };
        node.used = self.update;
        match node.state {
            State::Void => return true,
            State::Asked(_) | State::Coming(..) => return false,
            State::Wanted => {
                wish.missing.push((first(key, px), key));
                return false;
            }
            State::Bare | State::Here(_) => {}
        }
        // Once split it stays so a little longer, or a thing at the very
        // distance would flip to and fro.
        let limit = self.settings.error_px * if node.split { 0.85 } else { 1.0 };
        let touch = self.settings.solid_within_m > 0.0 && distance < self.settings.solid_within_m;
        if key.0 > 0 && (px > limit || touch) {
            let from = wish.show.len();
            let mut all = true;
            for half in cube.halves() {
                all &= self.walk(half, eye, lens, wish);
            }
            if all {
                if let Some(n) = self.nodes.get_mut(&key) {
                    n.split = true;
                }
                return true;
            }
            wish.show.truncate(from);
        }
        if let Some(n) = self.nodes.get_mut(&key) {
            n.split = false;
        }
        wish.show.push(key);
        true
    }

    fn plan(&mut self, eye: Vec3, lens: f32) -> Wish {
        let mut wish = Wish::default();
        for key in self.roots.clone() {
            self.walk(key, eye, lens, &mut wish);
        }
        wish.missing.sort_by(|a, b| {
            let place = |k: &Key| (k.0, k.1.to_array());
            b.0.total_cmp(&a.0).then(place(&a.1).cmp(&place(&b.1)))
        });
        wish
    }

    fn asked(&self) -> usize {
        self.nodes.values().filter(|n| n.state.asked()).count()
    }

    /// Takes a finished piece into the world, hidden: all of it `at_once`, or
    /// what this frame has time for. True when nothing of it is left.
    fn take_in(
        &mut self,
        key: Key,
        made: MadeResult,
        at_once: bool,
        home: &mut dyn PieceHome,
    ) -> bool {
        let state = match made {
            Ok(Some(made)) => State::Coming(Mutex::new(made.parts.into_iter()), Vec::new()),
            Ok(None) => State::Bare,
            Err(e) => self.failed(e),
        };
        if let Some(n) = self.nodes.get_mut(&key) {
            n.state = state;
        }
        self.go_on(key, at_once, home)
    }

    /// The same for a piece that is on its way in.
    fn go_on(&mut self, key: Key, at_once: bool, home: &mut dyn PieceHome) -> bool {
        let cube = PieceCube::new(key.0, key.1, self.finest_m);
        let outside = self.settings.outside_curve;
        let Some(n) = self.nodes.get_mut(&key) else {
            return true;
        };
        let State::Coming(parts, here) = &mut n.state else {
            return true;
        };
        let parts = parts.get_mut().unwrap_or_else(PoisonError::into_inner);
        let mut problem = None;
        while let Some((mesh, solid, material)) = parts.next() {
            let since = crate::platform::time::Instant::now();
            match home.put(mesh, cube.min, material, outside) {
                Ok(id) => here.push((id, solid)),
                Err(e) => {
                    here.iter().for_each(|(id, _)| home.drop(*id));
                    problem = Some(format!("piece {} of level {}: {e}", cube.at, cube.level));
                    break;
                }
            }
            home.spent(since);
            if !at_once && parts.len() > 0 && !home.time_to_spare() {
                return false;
            }
        }
        let here = std::mem::take(here);
        let state = match problem {
            None => State::Here(here),
            Some(e) => self.failed(e),
        };
        if let Some(n) = self.nodes.get_mut(&key) {
            n.state = state;
        }
        true
    }

    /// Keeps the first problem, and leaves the piece's place empty.
    fn failed(&mut self, e: String) -> State {
        if self.problem.is_none() {
            eprintln!("engine: {e}");
            self.problem = Some(e);
        }
        State::Bare
    }

    /// Draws what `wish` names and nothing else, sets what is solid, and
    /// lets go of what nobody needed for a while.
    fn settle(&mut self, wish: &Wish, eye: Vec3, home: &mut dyn PieceHome) {
        let show: crate::fast_map::HashSet<Key> = wish.show.iter().copied().collect();
        let near = self.settings.solid_within_m;
        let mut gone = Vec::new();
        for (key, n) in self.nodes.iter_mut() {
            let State::Here(ids) = &n.state else {
                if n.used + KEEP_UPDATES < self.update && !n.state.asked() {
                    gone.push(*key);
                }
                continue;
            };
            let shown = show.contains(key);
            if n.shown != shown {
                ids.iter().for_each(|(id, _)| home.show(*id, shown));
                n.shown = shown;
            }
            if key.0 == 0 {
                let cube = PieceCube::new(0, key.1, self.finest_m);
                // A little farther before it lets go again.
                let reach = if n.solid { near * 1.2 } else { near };
                let solid = near > 0.0 && cube.distance(eye) < reach;
                if n.solid != solid {
                    for (id, shape) in ids.iter().filter(|(_, s)| s.is_some()) {
                        home.stop_bodies(*id, shape.as_ref().filter(|_| solid));
                    }
                    n.solid = solid;
                }
            }
            if !shown && n.used + KEEP_UPDATES < self.update {
                gone.push(*key);
            }
        }
        for key in gone {
            if let Some(State::Here(ids)) = self.nodes.remove(&key).map(|n| n.state) {
                ids.iter().for_each(|(id, _)| home.drop(*id));
            }
        }
    }

    /// One step: hand over what is finished, choose what to draw, ask for
    /// what is missing. `eye` in the thing's own metres; `lens` is
    /// [`lens_px`]. `at_once` makes all of it before it returns.
    pub(crate) fn step(&mut self, eye: Vec3, lens: f32, at_once: bool, home: &mut dyn PieceHome) {
        let eye = self.eye.unwrap_or(eye);
        self.update += 1;
        // In a fixed order, not the map's.
        let mut asked: Vec<(bool, Key)> = (self.nodes.iter())
            .filter(|(_, n)| n.state.asked())
            // What has begun to come in goes first.
            .map(|(k, n)| (matches!(n.state, State::Asked(_)), *k))
            .collect();
        asked.sort_by_key(|(made, k)| (*made, std::cmp::Reverse(k.0), k.1.to_array()));
        if !at_once && !asked.is_empty() && !home.time_to_spare() {
            asked.clear(); // (they wait, done or not)
        }
        let mut handed = 0;
        for (_, key) in asked {
            if handed >= self.settings.per_frame && !at_once {
                break;
            }
            let Some(n) = self.nodes.get_mut(&key) else {
                continue;
            };
            let all = if let State::Asked(job) = &mut n.state {
                let job = job.get_mut().unwrap_or_else(PoisonError::into_inner);
                let Some(made) = job.poll() else { continue };
                self.take_in(key, made.unwrap_or_else(Err), at_once, home)
            } else {
                self.go_on(key, at_once, home)
            };
            handed += 1;
            if !at_once && (!all || !home.time_to_spare()) {
                break;
            }
        }
        let mut wish = self.plan(eye, lens);
        if at_once {
            while !wish.missing.is_empty() || self.asked() > 0 {
                self.wait_for_all(&wish, home);
                wish = self.plan(eye, lens);
            }
        }
        self.settle(&wish, eye, home);
        let asked = self.asked();
        self.waiting = wish.missing.len() + asked;
        let free = self.settings.workers.saturating_sub(asked);
        for (_, key) in wish.missing.iter().take(free) {
            let cube = PieceCube::new(key.0, key.1, self.finest_m);
            let source = Arc::clone(&self.source);
            let solid = self.settings.solid_within_m > 0.0;
            let job = Job::start("engine-piece", move || make(&*source, &cube, solid));
            // No thread to be had now: ask again at the next step.
            let Ok(job) = job else { break };
            self.nodes
                .insert(*key, self.fresh(State::Asked(Mutex::new(job))));
        }
    }

    fn fresh(&self, state: State) -> Node {
        Node {
            state,
            used: self.update,
            shown: false,
            solid: false,
            split: false,
        }
    }

    /// Makes all that `wish` misses on every core, and takes it in.
    fn wait_for_all(&mut self, wish: &Wish, home: &mut dyn PieceHome) {
        let asked: Vec<Key> = (self.nodes.iter())
            .filter(|(_, n)| n.state.asked())
            .map(|(k, _)| *k)
            .collect();
        for key in asked {
            let Some(n) = self.nodes.get_mut(&key) else {
                continue;
            };
            if matches!(n.state, State::Coming(..)) {
                self.go_on(key, true, home);
            } else if let State::Asked(job) = std::mem::replace(&mut n.state, State::Bare) {
                let job = job.into_inner().unwrap_or_else(PoisonError::into_inner);
                self.take_in(key, job.wait().unwrap_or_else(Err), true, home);
            }
        }
        let solid = self.settings.solid_within_m > 0.0;
        let (source, finest_m) = (Arc::clone(&self.source), self.finest_m);
        let keys: Vec<Key> = wish.missing.iter().map(|(_, k)| *k).collect();
        let made = crate::parallel::build_all(&keys, |k| {
            Ok(make(&*source, &PieceCube::new(k.0, k.1, finest_m), solid))
        });
        // `build_all` fails only when the work itself does, which `make` keeps.
        for (key, made) in keys.into_iter().zip(made.unwrap_or_default()) {
            self.nodes.insert(key, self.fresh(State::Bare));
            self.take_in(key, made, true, home);
        }
    }
}

/// Pixels that a metre fills at a metre's distance, on a screen of [`LINES`].
pub(crate) fn lens_px(fov_y_degrees: f32) -> f32 {
    LINES * 0.5 / (fov_y_degrees.to_radians() * 0.5).tan().max(1e-3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    /// A wall 512 m long along x, 8 m thick, in cubes of 8 m.
    struct Wall;

    impl PieceSource for Wall {
        fn bounds(&self) -> (Vec3, Vec3) {
            (Vec3::ZERO, Vec3::new(512.0, 8.0, 8.0))
        }
        fn finest_m(&self) -> f32 {
            8.0
        }
        fn piece(&self, cube: &PieceCube) -> EngineResult<Option<Piece>> {
            let size = Vec3::new(cube.size, 8.0, 8.0);
            let mesh = Shape::box_at(size * 0.5, size, Color::WHITE)?;
            Ok(Some(Piece::new(mesh).solid()))
        }
    }

    /// How much of the wall is drawn, metres, and in how many pieces.
    fn drawn(world: &World, wall: EntityId) -> (f32, usize) {
        let mut long = 0.0;
        let children = world.children(wall);
        let shown = children.iter().filter(|id| !world.is_unseen(**id));
        for id in shown.clone() {
            let (_, e) = world.entities().find(|(i, _)| i == id).unwrap();
            let xs = || e.mesh().positions.iter().map(|p| p.x);
            long += xs().fold(f32::MIN, f32::max) - xs().fold(f32::MAX, f32::min);
        }
        (long, shown.count())
    }

    #[test]
    fn cubes_halve_into_the_cube_they_came_from() {
        let cube = PieceCube::new(3, IVec3::new(-1, 0, 2), 4.0);
        assert_eq!((cube.size, cube.min), (32.0, Vec3::new(-32.0, 0.0, 64.0)));
        let halves: Vec<_> = (cube.halves())
            .map(|(l, at)| PieceCube::new(l, at, 4.0))
            .collect();
        assert_eq!(halves.len(), 8);
        for h in &halves {
            assert!(h.min.cmpge(cube.min).all() && h.max().cmple(cube.max()).all());
        }
        assert_eq!(cube.distance(cube.center()), 0.0);
        assert_eq!(cube.distance(Vec3::new(3.0, 1.0, 70.0)), 3.0);
    }

    #[test]
    #[ignore = "full"]
    fn a_wall_is_whole_at_every_moment_and_fine_where_one_stands() {
        let mut world = World::new();
        let settings = PieceSettings::default().solid_within_m(20.0);
        let wall = world.spawn_in_pieces(Wall, settings).unwrap();
        // It comes in piece by piece; once something shows, all of it does.
        world.look_at_up((4.0, 4.0, 20.0), (4.0, 4.0, 0.0), Vec3::Y);
        let (mut seen, mut steps) = (false, 0);
        while world.pieces_state(wall).unwrap().waiting > 0 {
            world.tick_pieces();
            let (long, _) = drawn(&world, wall);
            seen |= long > 0.0;
            assert!(!seen || (long - 512.0).abs() < 0.1, "{long} m drawn");
            steps += 1;
            assert!(steps < 20_000, "never done");
            crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(1));
        }
        let state = world.pieces_state(wall).unwrap();
        assert_eq!(state.finest, Some(0));
        assert!(state.problem.is_none() && state.shown > 4, "{state:?}");
        // Solid by the eye, and it moves as one.
        let down = |w: &World, x: f32| {
            let hit = w.cast_ray((x, 30.0, 4.0), Vec3::NEG_Y, 40.0);
            hit.filter(|h| h.entity.is_some()) // not the ground under it
        };
        world.tick_physics(1.0 / 60.0);
        let top = down(&world, 4.0).unwrap().point;
        assert!((top.y - 8.0).abs() < 0.01, "{top}");
        assert!(down(&world, 400.0).is_none(), "far off nothing is solid");
        // From afar one piece is enough, and the rest is let go.
        world.look_at_up((0.0, 0.0, 90_000.0), Vec3::ZERO, Vec3::Y);
        for _ in 0..KEEP_UPDATES + 2 {
            world.tick_pieces();
        }
        let state = world.pieces_state(wall).unwrap();
        assert_eq!((state.shown, state.loaded), (1, 1), "{state:?}");
        // Back again, all at once.
        world.look_at_up((500.0, 4.0, 30.0), (500.0, 4.0, 0.0), Vec3::Y);
        assert!(world.prepare_pieces(wall, 20.0));
        assert!((drawn(&world, wall).0 - 512.0).abs() < 0.1);
        world.despawn(wall);
        assert!(world.pieces_state(wall).is_none());
        assert_eq!(world.entity_count(), 0);
    }

    /// The game's thread only puts a piece in, one a frame: its vertices are
    /// packed on the worker that made it.
    #[test]
    fn pieces_come_one_a_frame_and_ready_for_the_card() {
        let mut world = World::new();
        world.look_at_up((4.0, 4.0, 20.0), (4.0, 4.0, 0.0), Vec3::Y);
        let wall = world.spawn_in_pieces(Wall, PieceSettings::default());
        let wall = wall.unwrap();
        let mut here = 0;
        while world.pieces_state(wall).unwrap().waiting > 0 || here == 0 {
            world.tick_pieces();
            let now = world.children(wall).len();
            assert!(now <= here + 1, "{} came at once", now - here);
            here = now;
            crate::platform::thread::sleep(crate::platform::time::Duration::from_micros(200));
        }
        let children = world.children(wall);
        assert!(children
            .iter()
            .all(|id| world.packed_ahead.contains_key(id)));
    }

    #[test]
    fn a_piece_that_fails_says_so_and_a_bad_source_is_refused() {
        struct Broken(f32);
        impl PieceSource for Broken {
            fn bounds(&self) -> (Vec3, Vec3) {
                (Vec3::ZERO, Vec3::ONE)
            }
            fn finest_m(&self) -> f32 {
                self.0
            }
            fn piece(&self, _: &PieceCube) -> EngineResult<Option<Piece>> {
                Err(EngineError::InvalidValue("no plan".into()))
            }
        }
        let mut world = World::new();
        let settings = PieceSettings::default();
        assert!(world.spawn_in_pieces(Broken(0.0), settings).is_err());
        assert!(world
            .spawn_in_pieces(Broken(1.0), settings.workers(0))
            .is_err());
        let id = world.spawn_in_pieces(Broken(1.0), settings).unwrap();
        world.prepare_pieces(id, 5.0);
        let state = world.pieces_state(id).unwrap();
        assert!(state.problem.unwrap().contains("no plan"));
        assert_eq!((state.shown, state.waiting), (0, 0));
    }
}
