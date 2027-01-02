//! Rooms and openings: indoor visibility culling.
//!
//! Interiors are expensive and mostly hidden. Give the world **rooms** (boxes)
//! and the **openings** between them (doors, windows, holes) and put what is
//! inside a room into it. Each frame the engine walks from the room the
//! camera is in (or from outside) through the openings it can see, narrowing
//! the view to each opening's outline on screen, and draws only the rooms it
//! reaches. From the street that is the rooms seen through open windows and
//! doors; inside, the room you are in and what its doorways show.
//!
//! ```ignore
//! let hall = world.add_room(Room::new(Vec3::new(0.0, 1.5, 0.0), Vec3::new(4.0, 1.5, 3.0)))?;
//! let kitchen = world.add_room(Room::new(Vec3::new(7.0, 1.5, 0.0), Vec3::new(3.0, 1.5, 3.0)))?;
//! world.add_opening(Opening::door(hall, Some(kitchen), quad), true)?; // a doorway
//! world.add_opening(Opening::door(hall, None, window), true)?;       // a window to the street
//! world.set_room(table, Some(hall))?;
//! // A wall blown open later:
//! world.set_opening_open(hole, true)?;
//! ```
//!
//! Breakable buildings ([`crate::building`]) make their rooms and openings
//! themselves: windows are open, and every wall panel or floor tile that
//! breaks opens up the rooms on either side.
//!
//! Something far too large to have all its rooms in memory, or that moves, is
//! an interior of its own ([`crate::interior`]): its rooms are loaded as one
//! walks, and they go where it goes.
//!
//! Unassigned objects (including shells, floors and player equipment) are
//! always eligible. Use World::set_exterior for outdoor-only geometry.
//! Give each room its own instanced batch and assign its prototype.

use crate::error::{EngineError, EngineResult};
use crate::fast_map::HashMap;
use glam::{IVec3, Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
use std::collections::VecDeque;

/// A room's handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RoomId(pub(crate) u32);

impl RoomId {
    pub fn raw(self) -> u32 {
        self.0
    }
}

/// An opening's handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OpeningId(pub(crate) u32);

impl OpeningId {
    pub fn raw(self) -> u32 {
        self.0
    }
}

/// A room: a box, optionally turned.
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct Room {
    pub center: Vec3,
    pub half: Vec3,
    pub rotation: Quat,
    /// Whether its walls hold lamplight ([`Room::walled`]).
    pub walled: bool,
    /// How far past the box on each side of x, y and z its lamps light all
    /// the same ([`Room::walled_past`]).
    pub light_past: Vec3,
    /// Whether nothing shows behind its box ([`Room::roomier_than_it_looks`]).
    pub hides: bool,
    /// How wide its near end is, as a share of its far one
    /// ([`Room::tapered`]).
    pub taper: f32,
}

/// How far outside its box a point still counts as in the room (m). Someone
/// who stands on the floor has their origin exactly on the box's face, and
/// rounding puts them on either side of it.
const AT_THE_FACE: f32 = 0.01;

impl Room {
    pub fn new(center: impl Into<Vec3>, half: impl Into<Vec3>) -> Self {
        Self {
            center: center.into(),
            half: half.into(),
            rotation: Quat::IDENTITY,
            walled: false,
            light_past: Vec3::ZERO,
            hides: true,
            taper: 1.0,
        }
    }

    /// Its walls hold the light of the lamps in it ([`World::set_lamp_room`]):
    /// while such a lamp casts no shadows, it lights nothing beyond the box.
    /// For a house, whose fire would otherwise shine through the wall onto
    /// the street. The box must reach the outside of the walls and stand
    /// upright (only its turn about Y counts). Leave it off for a room that
    /// opens wide onto the next.
    ///
    /// [`World::set_lamp_room`]: crate::world::World::set_lamp_room
    pub fn walled(mut self) -> Self {
        self.walled = true;
        self
    }

    /// [`Self::walled`] for a room open on some sides: its lamps light up to
    /// `past` metres beyond the box along its own x, y and z. A stretch of
    /// corridor that runs along z and is joined to the next takes
    /// `(0, 0, 12)`: no light comes through its walls, floor and ceiling,
    /// and none stops in the middle of the corridor.
    pub fn walled_past(mut self, past: impl Into<Vec3>) -> Self {
        self.walled = true;
        self.light_past = past.into();
        self
    }

    /// Its box is bigger than what one sees of it, so it hides nothing
    /// behind it. For a house open to its pitched roof: a box up to the ridge
    /// holds a camera under the rafters, but its upper corners stand in the
    /// open air beside the roof.
    pub fn roomier_than_it_looks(mut self) -> Self {
        self.hides = false;
        self
    }

    /// Narrower at one end: `half.x` holds at the far end (its own +z), and
    /// `share` of it at the near one. For the rooms of anything round, which
    /// are slices of a cake: boxes round two such slices overlap, and someone
    /// near the wall between them would be taken to be in the wrong room.
    /// Slices made this way meet in a plane. For one from `r0` to `r1` metres
    /// from the axis and `a` to both sides of its middle: `half.x` is
    /// `r1 * a.tan()` and the share `r0 / r1`.
    ///
    /// It hides nothing behind it ([`Self::roomier_than_it_looks`]).
    pub fn tapered(mut self, share: f32) -> Self {
        self.taper = share;
        self.hides = false;
        self
    }

    pub fn rotated(mut self, rotation: Quat) -> Self {
        self.rotation = rotation.normalize();
        self
    }

    /// Is `p` inside the box? A point on its face is.
    pub fn contains(&self, p: Vec3) -> bool {
        let l = self.rotation.inverse() * (p - self.center);
        let far = (l.z / self.half.z * 0.5 + 0.5).clamp(0.0, 1.0);
        let wide = self.half.x * (self.taper + (1.0 - self.taper) * far);
        let half = Vec3::new(wide, self.half.y, self.half.z);
        l.abs().cmple(half + Vec3::splat(AT_THE_FACE)).all()
    }

    pub fn volume(&self) -> f32 {
        self.half.x * self.half.y * self.half.z * 4.0 * (1.0 + self.taper)
    }

    pub(crate) fn validate(&self) -> EngineResult<()> {
        if self.center.is_finite()
            && self.half.is_finite()
            && self.half.min_element() > 0.0
            && self.rotation.is_finite()
            && self.light_past.is_finite()
            && self.light_past.min_element() >= 0.0
            && self.taper > 0.0
            && self.taper <= 1.0
        {
            Ok(())
        } else {
            Err(EngineError::InvalidValue(
                "room needs a finite centre, positive half sizes, no negative light_past and a taper above 0, up to 1".into(),
            ))
        }
    }
}

/// A gap between room `a` and room `b` (`None`: the outside), outlined by a
/// quad in world space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opening {
    pub a: RoomId,
    pub b: Option<RoomId>,
    pub corners: [Vec3; 4],
}

impl Opening {
    pub fn door(a: RoomId, b: Option<RoomId>, corners: [Vec3; 4]) -> Self {
        Self { a, b, corners }
    }

    /// Whether `p` is before or behind the opening, not beside it.
    fn frames(&self, p: Vec3) -> bool {
        let c = &self.corners;
        let normal = (c[1] - c[0]).cross(c[3] - c[0]);
        (0..4).all(|i| {
            let along = c[(i + 1) % 4] - c[i];
            normal.cross(along).dot(p - c[i]) >= -0.05 * normal.length() * along.length()
        })
    }

    /// How far `p` is from the nearest point of the opening.
    fn distance(&self, p: Vec3) -> f32 {
        let c = &self.corners;
        let along = |to: Vec3| {
            let side = to - c[0];
            side * ((p - c[0]).dot(side) / side.length_squared().max(1.0e-6)).clamp(0.0, 1.0)
        };
        p.distance(c[0] + along(c[1]) + along(c[3]))
    }

    /// A rectangle `width` × `height` standing on `bottom_center`, facing
    /// `normal` (horizontal).
    pub fn rect(
        a: RoomId,
        b: Option<RoomId>,
        bottom_center: Vec3,
        normal: Vec3,
        width: f32,
        height: f32,
    ) -> Self {
        let n = Vec3::new(normal.x, 0.0, normal.z).normalize_or(Vec3::Z);
        let side = Vec3::Y.cross(n) * (width * 0.5);
        let up = Vec3::Y * height;
        let c = bottom_center;
        Self {
            a,
            b,
            corners: [c - side, c + side, c + side + up, c - side + up],
        }
    }

    pub(crate) fn validate(&self) -> EngineResult<()> {
        if self.corners.iter().all(|c| c.is_finite()) && Some(self.a) != self.b {
            Ok(())
        } else {
            Err(EngineError::InvalidValue(
                "opening needs finite corners between two different rooms".into(),
            ))
        }
    }
}

/// A screen rectangle in NDC.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rect {
    lo: Vec2,
    hi: Vec2,
}

impl Rect {
    pub const FULL: Rect = Rect {
        lo: Vec2::splat(-1.0),
        hi: Vec2::splat(1.0),
    };

    fn intersect(self, o: Rect) -> Option<Rect> {
        let lo = self.lo.max(o.lo);
        let hi = self.hi.min(o.hi);
        (lo.x < hi.x && lo.y < hi.y).then_some(Rect { lo, hi })
    }

    fn holds(self, o: Rect) -> bool {
        self.lo.cmple(o.lo).all() && self.hi.cmpge(o.hi).all()
    }

    fn union(self, o: Rect) -> Rect {
        Rect {
            lo: self.lo.min(o.lo),
            hi: self.hi.max(o.hi),
        }
    }
}

/// The opening's outline on screen, or `None` when it is behind the eye.
/// An outline crossing the eye's plane covers the whole screen.
fn project(vp: Mat4, corners: &[Vec3; 4]) -> Option<Rect> {
    let mut lo = Vec2::splat(f32::MAX);
    let mut hi = Vec2::splat(f32::MIN);
    let mut behind = 0;
    for c in corners {
        let p = vp * Vec4::new(c.x, c.y, c.z, 1.0);
        if p.w <= 1e-4 {
            behind += 1;
            continue;
        }
        let ndc = Vec2::new(p.x, p.y) / p.w;
        lo = lo.min(ndc);
        hi = hi.max(ndc);
    }
    match behind {
        4 => None,
        0 => Some(Rect { lo, hi }),
        _ => Some(Rect::FULL),
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct OpeningSlot {
    pub opening: Opening,
    pub open: bool,
    /// Something is always in it that light passes and air does not.
    pub glazed: bool,
}

/// How much of a wall an open doorway, a shut door and glass are to a sound,
/// and what it is at most: then it comes through the walls themselves.
const OPEN_DOOR: f32 = 0.12;
const SHUT_DOOR: f32 = 0.65;
const ALL_WALLS: f32 = 2.0;

/// How a sound gets from the room of the ears into the others. Worked out
/// again only when the ears change rooms or a door moves.
#[derive(Debug, Default)]
pub(crate) struct SoundWays {
    made_for: Option<(Option<RoomId>, u64)>,
    walls: HashMap<Option<u32>, f32>,
}

impl SoundWays {
    /// How many walls are between the ears in `ears` and a sound in `from`
    /// (`None`: outside): every doorway on the easiest way counts.
    pub fn walls(&mut self, rooms: &Rooms, ears: Option<RoomId>, from: Option<RoomId>) -> f32 {
        if self.made_for != Some((ears, rooms.doors_rev)) {
            self.made_for = Some((ears, rooms.doors_rev));
            self.walk(rooms, ears.map(|r| r.0));
        }
        self.walls
            .get(&from.map(|r| r.0))
            .copied()
            .unwrap_or(ALL_WALLS)
    }

    fn walk(&mut self, rooms: &Rooms, ears: Option<u32>) {
        self.walls.clear();
        self.walls.insert(ears, 0.0);
        // Few steps of few sizes, so a room is rarely seen twice.
        let mut next = vec![(ears, 0.0f32)];
        while let Some((here, so_far)) = next.pop() {
            if self.walls.get(&here).is_some_and(|w| *w < so_far) {
                continue;
            }
            let links = here.map_or(&rooms.outside, |r| &rooms.links[r as usize]);
            for slot in links
                .iter()
                .filter_map(|o| rooms.openings[*o as usize].as_ref())
            {
                let (a, b) = (Some(slot.opening.a.0), slot.opening.b.map(|r| r.0));
                let there = if a == here { b } else { a };
                let clear = slot.open && !slot.glazed;
                let walls = so_far + if clear { OPEN_DOOR } else { SHUT_DOOR };
                if walls < ALL_WALLS && self.walls.get(&there).is_none_or(|w| walls < *w) {
                    self.walls.insert(there, walls);
                    next.push((there, walls));
                }
            }
            next.sort_by(|a, b| b.1.total_cmp(&a.1));
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct RoomSlot {
    pub room: Room,
    /// The building it belongs to: no room hides another of its building.
    pub owner: Option<u64>,
    pub frame: u32,
}

/// Sides of the cubes rooms are looked up by, metres.
const LOOKUP_M: f32 = 16.0;
/// A room in more cubes than this is kept in a list of its own.
const MOST_CUBES: i64 = 4096;

/// What a set of rooms stands on: the world, or a thing that carries them
/// about. Its rooms and openings are in its own metres.
#[derive(Debug)]
pub(crate) struct RoomFrame {
    to_world: Mat4,
    to_own: Mat4,
    /// The rooms in each cube of [`LOOKUP_M`], so that finding the room of a
    /// point takes as long among ten thousand as among ten.
    cubes: HashMap<IVec3, Vec<u32>>,
    wide: Vec<u32>,
}

impl RoomFrame {
    fn at(to_world: Mat4) -> Self {
        Self {
            to_world,
            to_own: to_world.inverse(),
            cubes: HashMap::default(),
            wide: Vec::new(),
        }
    }

    fn cubes_of(room: &Room) -> Option<impl Iterator<Item = IVec3>> {
        let turn = Mat3::from_quat(room.rotation);
        let half = turn.x_axis.abs() * room.half.x
            + turn.y_axis.abs() * room.half.y
            + turn.z_axis.abs() * room.half.z
            + Vec3::splat(AT_THE_FACE * 2.0);
        let a = ((room.center - half) / LOOKUP_M).floor().as_ivec3();
        let b = ((room.center + half) / LOOKUP_M).floor().as_ivec3();
        let many = (b.as_i64vec3() - a.as_i64vec3() + 1).element_product();
        (many <= MOST_CUBES).then(|| {
            (a.x..=b.x).flat_map(move |x| {
                (a.y..=b.y).flat_map(move |y| (a.z..=b.z).map(move |z| IVec3::new(x, y, z)))
            })
        })
    }

    fn file(&mut self, i: u32, room: &Room) {
        match Self::cubes_of(room) {
            Some(cubes) => cubes.for_each(|c| self.cubes.entry(c).or_default().push(i)),
            None => self.wide.push(i),
        }
    }

    fn unfile(&mut self, i: u32, room: &Room) {
        let Some(cubes) = Self::cubes_of(room) else {
            return self.wide.retain(|x| *x != i);
        };
        for c in cubes {
            if let Some(list) = self.cubes.get_mut(&c) {
                list.retain(|x| *x != i);
                if list.is_empty() {
                    self.cubes.remove(&c);
                }
            }
        }
    }
}

/// How far out of the room it was in an eye may get (into a wall, past a
/// corner) and still look from there, metres.
const INTO_A_WALL_M: f32 = 1.0;
/// How far past an opening an eye may be and still count as standing in it.
const PAST_A_DOOR_M: f32 = 0.6;

/// How much of a lamp's light there is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Spill {
    /// Outside its own room: rises once the lamp lights something in view.
    pub outside: f32,
    /// Everywhere: falls once it does not.
    pub glow: f32,
}

/// All rooms and openings, and what the last frame could see.
#[derive(Debug, Default)]
pub(crate) struct Rooms {
    pub rooms: Vec<Option<RoomSlot>>,
    /// The world first, then whatever carries rooms of its own.
    frames: Vec<Option<RoomFrame>>,
    /// Width over height of the picture last looked at.
    pub aspect: f32,
    /// The room the eye was in last.
    last: Option<u32>,
    pub openings: Vec<Option<OpeningSlot>>,
    /// Openings touching each room (by room index), and the outside.
    pub links: Vec<Vec<u32>>,
    pub outside: Vec<u32>,
    pub free_rooms: Vec<u32>,
    pub free_openings: Vec<u32>,
    /// Rooms seen last frame (by index).
    pub visible: Vec<bool>,
    pub outside_hidden: bool,
    pub exterior: crate::fast_map::HashSet<crate::world::EntityId>,
    pub lamps: crate::fast_map::HashMap<crate::lamps::LampId, RoomId>,
    /// The light of each lamp in a room that lights something in view or did
    /// a moment ago ([`crate::world::World::step_lamp_spill`]).
    pub spill: crate::fast_map::HashMap<crate::lamps::LampId, Spill>,
    /// Whether a picture has been taken with lamps in rooms.
    pub spilled: bool,
    pub enabled: bool,
    pub computed: bool,
    /// Counts every change to what is joined to what, and how.
    doors_rev: u64,
    /// Monotonic revision bumped whenever room visibility, room culling
    /// or room membership changes.
    pub vis_rev: std::sync::atomic::AtomicU64,
}

impl Rooms {
    pub fn new() -> Self {
        Self {
            enabled: true,
            aspect: 16.0 / 9.0,
            frames: vec![Some(RoomFrame::at(Mat4::IDENTITY))],
            ..Default::default()
        }
    }

    pub fn bump_vis_rev(&self) {
        self.vis_rev
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn vis_rev(&self) -> u64 {
        self.vis_rev.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn add_room(&mut self, room: Room, owner: Option<u64>) -> RoomId {
        self.add_room_in(0, room, owner)
    }

    /// A frame for the rooms of something that stands at `to_world`.
    pub fn add_frame(&mut self, to_world: Mat4) -> u32 {
        let free = self.frames.iter().position(Option::is_none);
        let i = free.unwrap_or_else(|| {
            self.frames.push(None);
            self.frames.len() - 1
        });
        self.frames[i] = Some(RoomFrame::at(to_world));
        i as u32
    }

    /// Put a frame's rooms where the thing stands now.
    pub fn move_frame(&mut self, frame: u32, to_world: Mat4) {
        if let Some(Some(f)) = self.frames.get_mut(frame as usize) {
            f.to_world = to_world;
            f.to_own = to_world.inverse();
        }
    }

    /// Take a frame away with every room and opening in it.
    pub fn remove_frame(&mut self, frame: u32) {
        let mut openings = Vec::new();
        for i in 0..self.rooms.len() {
            if self.rooms[i].as_ref().is_some_and(|r| r.frame == frame) {
                openings.append(&mut self.links[i]);
                self.rooms[i] = None;
                self.visible[i] = true;
                self.free_rooms.push(i as u32);
            }
        }
        for o in openings {
            if self.openings[o as usize].take().is_some() {
                self.free_openings.push(o);
            }
        }
        self.doors_rev += 1;
        let openings = &self.openings;
        self.outside.retain(|o| openings[*o as usize].is_some());
        let rooms = &self.rooms;
        self.lamps.retain(|_, r| rooms[r.0 as usize].is_some());
        self.frames[frame as usize] = None;
        self.bump_vis_rev();
    }

    pub fn add_room_in(&mut self, frame: u32, room: Room, owner: Option<u64>) -> RoomId {
        // Until the eye has looked: all there is in the world, but not the
        // thousand rooms of something that loads what is seen.
        let visible = frame == 0;
        let slot = Some(RoomSlot { room, owner, frame });
        let i = match self.free_rooms.pop() {
            Some(i) => {
                self.rooms[i as usize] = slot;
                self.links[i as usize].clear();
                i
            }
            None => {
                self.rooms.push(slot);
                self.links.push(Vec::new());
                self.visible.push(visible);
                (self.rooms.len() - 1) as u32
            }
        };
        self.visible[i as usize] = visible;
        if let Some(Some(f)) = self.frames.get_mut(frame as usize) {
            f.file(i, &room);
        }
        self.bump_vis_rev();
        RoomId(i)
    }

    fn slot(&self, id: RoomId) -> Option<&RoomSlot> {
        self.rooms.get(id.0 as usize)?.as_ref()
    }

    /// In the metres of what it stands on.
    pub fn room(&self, id: RoomId) -> Option<&Room> {
        self.slot(id).map(|r| &r.room)
    }

    /// As it stands in the world.
    pub fn room_in_world(&self, id: RoomId) -> Option<Room> {
        let slot = self.slot(id)?;
        let m = self.frames[slot.frame as usize].as_ref()?.to_world;
        let (_, turn, _) = m.to_scale_rotation_translation();
        Some(Room {
            center: m.transform_point3(slot.room.center),
            rotation: (turn * slot.room.rotation).normalize(),
            ..slot.room
        })
    }

    pub fn remove_room(&mut self, id: RoomId) {
        let Some(slot) = self.slot(id).cloned() else {
            return;
        };
        let touching: Vec<u32> = self.links[id.0 as usize].clone();
        for o in touching {
            self.remove_opening(OpeningId(o));
        }
        if let Some(Some(f)) = self.frames.get_mut(slot.frame as usize) {
            f.unfile(id.0, &slot.room);
        }
        self.lamps.retain(|_, r| *r != id);
        self.rooms[id.0 as usize] = None;
        self.visible[id.0 as usize] = true;
        self.free_rooms.push(id.0);
        self.bump_vis_rev();
    }

    pub fn add_opening(&mut self, opening: Opening, open: bool) -> EngineResult<OpeningId> {
        opening.validate()?;
        if self.room(opening.a).is_none() || opening.b.is_some_and(|b| self.room(b).is_none()) {
            return Err(EngineError::InvalidValue(
                "opening to a room that does not exist".into(),
            ));
        }
        let frame = |r: RoomId| self.slot(r).map(|s| s.frame);
        if opening.b.is_some_and(|b| frame(b) != frame(opening.a)) {
            return Err(EngineError::InvalidValue(
                "opening between rooms of two different things".into(),
            ));
        }
        self.doors_rev += 1;
        let slot = OpeningSlot {
            opening,
            open,
            glazed: false,
        };
        let i = match self.free_openings.pop() {
            Some(i) => {
                self.openings[i as usize] = Some(slot);
                i
            }
            None => {
                self.openings.push(Some(slot));
                (self.openings.len() - 1) as u32
            }
        };
        self.links[opening.a.0 as usize].push(i);
        match opening.b {
            Some(b) => self.links[b.0 as usize].push(i),
            None => self.outside.push(i),
        }
        Ok(OpeningId(i))
    }

    pub fn remove_opening(&mut self, id: OpeningId) {
        let Some(Some(slot)) = self.openings.get(id.0 as usize).copied() else {
            return;
        };
        self.doors_rev += 1;
        let o = slot.opening;
        self.links[o.a.0 as usize].retain(|x| *x != id.0);
        match o.b {
            Some(b) => self.links[b.0 as usize].retain(|x| *x != id.0),
            None => self.outside.retain(|x| *x != id.0),
        }
        self.openings[id.0 as usize] = None;
        self.free_openings.push(id.0);
    }

    pub fn set_open(&mut self, id: OpeningId, open: bool) -> EngineResult<()> {
        let slot = self
            .openings
            .get_mut(id.0 as usize)
            .and_then(|s| s.as_mut())
            .ok_or_else(|| EngineError::InvalidValue("no such opening".into()))?;
        if slot.open != open {
            slot.open = open;
            self.doors_rev += 1;
        }
        Ok(())
    }

    pub fn set_glazed(&mut self, id: OpeningId, glazed: bool) {
        if let Some(Some(slot)) = self.openings.get_mut(id.0 as usize) {
            slot.glazed = glazed;
            self.doors_rev += 1;
        }
    }

    /// The room a sound at `p` is in. One made in a doorway or in a wall (a
    /// door that slides, a knock) belongs to the room beside it.
    pub fn room_beside(&self, p: Vec3) -> Option<RoomId> {
        const NEAR: f32 = 0.5;
        self.room_at(p).or_else(|| {
            [
                Vec3::X,
                Vec3::NEG_X,
                Vec3::Z,
                Vec3::NEG_Z,
                Vec3::Y,
                Vec3::NEG_Y,
            ]
            .into_iter()
            .find_map(|to| self.room_at(p + to * NEAR))
        })
    }

    /// Whether the two have their air in common: both outside, or both in
    /// rooms of one thing (a house, a ship).
    pub fn share_air(&self, a: Option<RoomId>, b: Option<RoomId>) -> bool {
        let of = |r: Option<RoomId>| r.and_then(|r| self.slot(r)).map(|s| s.frame);
        matches!((of(a), of(b)), (Some(a), Some(b)) if a == b)
    }

    /// The smallest room containing `p`, a place in the world.
    pub fn room_at(&self, p: Vec3) -> Option<RoomId> {
        let mut best: Option<(f32, u32)> = None;
        for f in self.frames.iter().flatten() {
            let own = f.to_own.transform_point3(p);
            let cube = (own / LOOKUP_M).floor().as_ivec3();
            let here = f.cubes.get(&cube).map_or(&[][..], Vec::as_slice);
            for &i in here.iter().chain(&f.wide) {
                let Some(r) = &self.rooms[i as usize] else {
                    continue;
                };
                let size = (r.room.volume(), i);
                if r.room.contains(own) && best.is_none_or(|b| size < b) {
                    best = Some(size);
                }
            }
        }
        best.map(|(_, i)| RoomId(i))
    }

    pub fn count(&self) -> (usize, usize) {
        (
            self.rooms.iter().filter(|r| r.is_some()).count(),
            self.openings.iter().filter(|o| o.is_some()).count(),
        )
    }

    fn owner_of(&self, room: usize) -> u64 {
        self.rooms[room]
            .as_ref()
            .and_then(|r| r.owner)
            .unwrap_or(u64::MAX - room as u64)
    }

    /// The room an eye looks from: the one it is in, or the one it was in a
    /// moment ago while it is stuck in that room's wall. (Not out of a room
    /// that opens to the outside: there it may have stepped out.)
    pub fn room_of_eye(&mut self, eye: Vec3) -> Option<RoomId> {
        let stuck = || {
            let last = self.last?;
            let slot = self.rooms.get(last as usize)?.as_ref()?;
            let f = self.frames[slot.frame as usize].as_ref()?;
            let r = &slot.room;
            let own = r.rotation.inverse() * (f.to_own.transform_point3(eye) - r.center);
            let out = (own.abs() - r.half).max(Vec3::ZERO).length();
            let leads_out = self.links[last as usize].iter().any(|o| {
                (self.openings[*o as usize].as_ref())
                    .is_some_and(|o| o.open && o.opening.b.is_none())
            });
            (out < INTO_A_WALL_M && !leads_out).then_some(RoomId(last))
        };
        let room = self.room_at(eye).or_else(stuck);
        self.last = room.map(|r| r.0);
        room
    }

    /// What the room the eye was in last stands on, for the light in there.
    pub fn riding(&self) -> crate::render::gi::Riding {
        let of_room = || {
            let on = self.rooms.get(self.last? as usize)?.as_ref()?.frame;
            let at = self.frames[on as usize].as_ref()?.to_world;
            (on != 0).then_some(crate::render::gi::Riding { on, at })
        };
        of_room().unwrap_or(crate::render::gi::Riding::WORLD)
    }

    /// Whether the light of a lamp in `room` falls through open openings
    /// into a room that is seen. What it lights there must not go dark and
    /// bright as the lamp's own room comes into view and leaves it.
    pub fn shines_into_view(&self, room: RoomId, lamp: &crate::lamps::Lamp) -> bool {
        let Some(Some(slot)) = self.rooms.get(room.0 as usize) else {
            return false;
        };
        let Some(frame) = &self.frames[slot.frame as usize] else {
            return false;
        };
        let at = frame.to_own.transform_point3(lamp.position);
        let mut reached = vec![room.0];
        let mut next = 0;
        while let Some(&from) = reached.get(next) {
            next += 1;
            for o in &self.links[from as usize] {
                let Some(o) = self.openings[*o as usize].as_ref().filter(|o| o.open) else {
                    continue;
                };
                let Some(b) = o.opening.b else { continue };
                let to = if b.0 == from { o.opening.a.0 } else { b.0 };
                if reached.contains(&to) || o.opening.distance(at) >= lamp.range {
                    continue;
                }
                if self.visible[to as usize] {
                    return true;
                }
                reached.push(to);
            }
        }
        false
    }

    /// Which rooms an eye at `eye` with view-projection `vp` sees.
    #[cfg(test)]
    pub fn visibility(&self, eye: Vec3, vp: Mat4) -> Vec<bool> {
        self.traverse(eye, vp, self.room_at(eye)).0
    }

    /// Which rooms an eye at `eye` with view-projection `vp` sees, and
    /// whether the outside is hidden from it.
    ///
    /// From the room the eye is in (or outside), through every open opening
    /// whose outline is on screen and faces the eye, narrowing the view to
    /// the outline each time. A room reached by several openings is looked
    /// at through all of them together.
    pub fn traverse(&self, eye: Vec3, vp: Mat4, start: Option<RoomId>) -> (Vec<bool>, bool) {
        let n = self.rooms.len();
        let start = start.map(|r| r.0 as usize);
        let views: Vec<Option<(Vec3, Mat4)>> = (self.frames.iter())
            .map(|f| {
                let f = f.as_ref()?;
                Some((f.to_own.transform_point3(eye), vp * f.to_world))
            })
            .collect();
        // The part of the screen each room shows in (and the outside, last).
        // It only grows, and a node is gone through again when it did.
        let mut shown: Vec<Option<Rect>> = vec![None; n + 1];
        let mut queued = vec![false; n + 1];
        let mut queue = VecDeque::new();
        shown[start.unwrap_or(n)] = Some(Rect::FULL);
        if let Some(r) = start {
            queue.push_back(r);
            queued[r] = true;
        }
        let mut outside_waits = start.is_none();
        let mut occluders = None;
        loop {
            // The outside last: the rooms one looks out through are known then.
            let node = match queue.pop_front() {
                Some(r) => {
                    queued[r] = false;
                    Some(r)
                }
                None if outside_waits => {
                    outside_waits = false;
                    None
                }
                None => break,
            };
            let Some(rect) = shown[node.unwrap_or(n)] else {
                continue;
            };
            // What stands in front of a window seen from outside. Indoors
            // the outlines alone say what shows.
            let before = match node {
                Some(_) => None,
                None => Some(
                    &*occluders
                        .get_or_insert_with(|| Occluders::build(self, vp, |i| shown[i].is_some())),
                ),
            };
            let links = node.map_or(&self.outside, |r| &self.links[r]);
            for &o in links {
                let Some(slot) = self.openings[o as usize].as_ref().filter(|s| s.open) else {
                    continue;
                };
                let op = slot.opening;
                let a = op.a.0 as usize;
                let other = if Some(a) == node {
                    op.b.map(|b| b.0 as usize)
                } else {
                    Some(a)
                };
                let centre_of = |i: usize| self.rooms[i].as_ref().map(|r| r.room.center);
                let view = (self.rooms[a].as_ref()).and_then(|r| views[r.frame as usize]);
                let Some((eye, vp)) = view else { continue };
                // Rooms are convex: looking from `node` into `other`, the
                // eye is on `node`'s side of the opening.
                let c = (op.corners[0] + op.corners[1] + op.corners[2] + op.corners[3]) * 0.25;
                let normal = (op.corners[1] - op.corners[0])
                    .cross(op.corners[3] - op.corners[0])
                    .normalize_or_zero();
                let far_side = match other {
                    Some(i) => centre_of(i),
                    None => node.and_then(centre_of).map(|r| 2.0 * c - r),
                };
                let mut within = false;
                if let Some(far) = far_side {
                    let into = normal.dot(far - c);
                    let eye_side = normal.dot(eye - c);
                    if into * eye_side > 0.0 && eye_side.abs() > 0.05 {
                        // Gone through it, and still in the box of the room it
                        // leaves: boxes reach a little past their doors. What
                        // is ahead is the next room, all over the screen.
                        within = eye_side.abs() < PAST_A_DOOR_M && op.frames(eye);
                        if !within {
                            continue;
                        }
                    }
                }
                let outline = if within {
                    Some(Rect::FULL)
                } else {
                    project(vp, &op.corners)
                };
                let Some(r) = outline.and_then(|r| r.intersect(rect)) else {
                    continue;
                };
                if before.is_some_and(|b| !b.shows(vp, &op.corners, r, self.owner_of(a))) {
                    continue;
                }
                let k = other.unwrap_or(n);
                if shown[k].is_some_and(|e| e.holds(r)) {
                    continue;
                }
                shown[k] = Some(shown[k].map_or(r, |e| e.union(r)));
                match other {
                    None => outside_waits = true,
                    Some(i) if !queued[i] => {
                        queued[i] = true;
                        queue.push_back(i);
                    }
                    Some(_) => {}
                }
            }
        }
        let outside_hidden = shown[n].is_none();
        (
            shown[..n].iter().map(Option::is_some).collect(),
            outside_hidden,
        )
    }
}

/// A small software depth buffer of every room box, so a window behind
/// another building is known to be hidden. Each pixel keeps the nearest
/// depth and its owner (building), and the nearest depth of any other owner:
/// a building never hides its own openings.
struct Occluders {
    near: Vec<(f32, u64)>,
    other: Vec<f32>,
}

const OCC_W: usize = 128;
const OCC_H: usize = 72;

fn to_pixels(r: Rect) -> (usize, usize, usize, usize) {
    let px = |x: f32, size: usize| ((x * 0.5 + 0.5) * size as f32).clamp(0.0, size as f32);
    let (x0, x1) = (
        px(r.lo.x, OCC_W).floor() as usize,
        px(r.hi.x, OCC_W).ceil() as usize,
    );
    let (y0, y1) = (
        px(r.lo.y, OCC_H).floor() as usize,
        px(r.hi.y, OCC_H).ceil() as usize,
    );
    (x0, x1.max(x0 + 1).min(OCC_W), y0, y1.max(y0 + 1).min(OCC_H))
}

impl Occluders {
    /// Of every room but those `looked_through`.
    fn build(rooms: &Rooms, vp: Mat4, looked_through: impl Fn(usize) -> bool) -> Self {
        let mut me = Self {
            near: vec![(0.0, 0); OCC_W * OCC_H],
            other: vec![0.0; OCC_W * OCC_H],
        };
        const FACES: [[usize; 4]; 6] = [
            [0, 1, 3, 2],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 3, 7, 6],
            [0, 2, 6, 4],
            [1, 3, 7, 5],
        ];
        for (i, r) in rooms.rooms.iter().enumerate() {
            // (Inside what moves, its own hull does the hiding.)
            let here = |s: &&RoomSlot| s.room.hides && s.frame == 0 && !looked_through(i);
            let Some(RoomSlot { room, .. }) = r.as_ref().filter(here) else {
                continue;
            };
            let owner = rooms.owner_of(i);
            let mut pts = [(Vec2::ZERO, 0.0f32); 8];
            let mut ok = true;
            for (k, p) in pts.iter_mut().enumerate() {
                let s = Vec3::new(
                    if k & 1 == 0 { -1.0 } else { 1.0 },
                    if k & 2 == 0 { -1.0 } else { 1.0 },
                    if k & 4 == 0 { -1.0 } else { 1.0 },
                );
                let w = room.center + room.rotation * (room.half * s);
                let c = vp * Vec4::new(w.x, w.y, w.z, 1.0);
                if c.w <= 1e-3 {
                    ok = false;
                    break;
                }
                let ndc = Vec2::new(c.x, c.y) / c.w;
                *p = (
                    Vec2::new(
                        (ndc.x * 0.5 + 0.5) * OCC_W as f32,
                        (ndc.y * 0.5 + 0.5) * OCC_H as f32,
                    ),
                    1.0 / c.w,
                );
            }
            if !ok {
                continue;
            }
            for f in FACES {
                me.triangle(pts[f[0]], pts[f[1]], pts[f[2]], owner);
                me.triangle(pts[f[0]], pts[f[2]], pts[f[3]], owner);
            }
        }
        me
    }

    /// Rasterise one triangle (screen position, 1/w) at pixel centres.
    fn triangle(&mut self, a: (Vec2, f32), b: (Vec2, f32), c: (Vec2, f32), owner: u64) {
        let area = (b.0 - a.0).perp_dot(c.0 - a.0);
        if area.abs() < 1e-6 {
            return;
        }
        let lo = a.0.min(b.0).min(c.0).max(Vec2::ZERO);
        let hi =
            a.0.max(b.0)
                .max(c.0)
                .min(Vec2::new(OCC_W as f32, OCC_H as f32));
        if lo.x >= hi.x || lo.y >= hi.y {
            return;
        }
        for y in (lo.y.floor() as usize)..(hi.y.ceil() as usize).min(OCC_H) {
            for x in (lo.x.floor() as usize)..(hi.x.ceil() as usize).min(OCC_W) {
                let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let wa = (b.0 - p).perp_dot(c.0 - p) / area;
                let wb = (c.0 - p).perp_dot(a.0 - p) / area;
                let wc = 1.0 - wa - wb;
                if wa < 0.0 || wb < 0.0 || wc < 0.0 {
                    continue;
                }
                let d = wa * a.1 + wb * b.1 + wc * c.1;
                let i = y * OCC_W + x;
                let (d1, o1) = self.near[i];
                if o1 == owner {
                    self.near[i].0 = d1.max(d);
                } else if d > d1 {
                    self.near[i] = (d, owner);
                    self.other[i] = d1;
                } else {
                    self.other[i] = self.other[i].max(d);
                }
            }
        }
    }

    /// Could an opening of `owner` with these corners show anywhere in `r`?
    fn shows(&self, vp: Mat4, corners: &[Vec3; 4], r: Rect, owner: u64) -> bool {
        let mut nearest = 0.0f32;
        for c in corners {
            let p = vp * Vec4::new(c.x, c.y, c.z, 1.0);
            if p.w <= 1e-3 {
                return true;
            }
            nearest = nearest.max(1.0 / p.w);
        }
        let (x0, x1, y0, y1) = to_pixels(r);
        for y in y0..y1 {
            for x in x0..x1 {
                let i = y * OCC_W + x;
                let (d1, o1) = self.near[i];
                let occ = if o1 == owner { self.other[i] } else { d1 };
                if occ <= nearest * 1.0001 {
                    return true;
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;

    /// Two rooms side by side along x with a door between, the first with a
    /// window to the street at z = -3.
    fn house() -> (Rooms, RoomId, RoomId, OpeningId, OpeningId) {
        let mut r = Rooms::new();
        let a = r.add_room(Room::new((0.0, 1.5, 0.0), (3.0, 1.5, 3.0)), None);
        let b = r.add_room(Room::new((6.0, 1.5, 0.0), (3.0, 1.5, 3.0)), None);
        let door = r
            .add_opening(
                Opening::rect(a, Some(b), Vec3::new(3.0, 0.0, 0.0), Vec3::X, 1.0, 2.1),
                true,
            )
            .unwrap();
        let window = r
            .add_opening(
                Opening::rect(a, None, Vec3::new(0.0, 1.0, -3.0), Vec3::Z, 1.5, 1.2),
                true,
            )
            .unwrap();
        (r, a, b, door, window)
    }

    fn vp(cam: &Camera) -> Mat4 {
        cam.view_projection(16.0 / 9.0)
    }

    #[test]
    fn from_the_street_through_a_window() {
        let (mut r, a, b, door, window) = house();
        let cam = Camera::look_at((0.0, 1.6, -12.0), (0.0, 1.6, 0.0));
        let seen = r.visibility(cam.eye(), vp(&cam));
        assert!(seen[a.0 as usize], "the room behind the window");
        // The door is at the room's far right: from straight in front it is
        // outside the window's outline.
        assert!(!seen[b.0 as usize], "the next room is hidden");
        r.set_open(window, false).unwrap();
        let seen = r.visibility(cam.eye(), vp(&cam));
        assert!(!seen[a.0 as usize] && !seen[b.0 as usize]);
        // Looking away from the window: nothing inside.
        r.set_open(window, true).unwrap();
        let away = Camera::look_at((0.0, 1.6, -12.0), (0.0, 1.6, -30.0));
        assert!(!r.visibility(away.eye(), vp(&away)).iter().any(|v| *v));
        let _ = door;
    }

    /// The box of a room reaches past its door, as those of round rooms do:
    /// for a step the eye is past the door and still in the room it leaves.
    #[test]
    fn one_step_past_a_door_the_next_room_is_there() {
        let mut r = Rooms::new();
        let small = r.add_room(Room::new((0.0, 1.5, 0.0), (1.0, 1.5, 1.2)), None);
        let large = r.add_room(Room::new((0.0, 1.5, 4.0), (5.0, 1.5, 3.0)), None);
        let at = Vec3::new(0.0, 0.0, 1.0);
        r.add_opening(
            Opening::rect(small, Some(large), at, Vec3::Z, 0.9, 2.1),
            true,
        )
        .unwrap();
        for step in 0..60 {
            let z = 0.5 + 0.02 * step as f32;
            for x in [-3.0, 0.0, 3.0] {
                let cam = Camera::look_at((0.0, 1.6, z), (x, 1.5, z + 2.0));
                assert!(
                    r.visibility(cam.eye(), vp(&cam))[large.0 as usize],
                    "gone at {z}, looking to {x}"
                );
            }
        }
        // Beside the door, past its wall, one does not look through it.
        let cam = Camera::look_at((0.8, 1.6, 1.15), (0.8, 1.6, 4.0));
        assert!(!r.visibility(cam.eye(), vp(&cam))[large.0 as usize]);
    }

    #[test]
    fn inside_sees_through_the_door() {
        let (mut r, a, b, door, _) = house();
        let cam = Camera::look_at((-2.0, 1.6, 0.0), (6.0, 1.6, 0.0));
        let seen = r.visibility(cam.eye(), vp(&cam));
        assert!(seen[a.0 as usize] && seen[b.0 as usize]);
        r.set_open(door, false).unwrap();
        let seen = r.visibility(cam.eye(), vp(&cam));
        assert!(seen[a.0 as usize] && !seen[b.0 as usize]);
        // Facing the other way, the door is behind.
        r.set_open(door, true).unwrap();
        let back = Camera::look_at((-2.0, 1.6, 0.0), (-10.0, 1.6, 0.0));
        let seen = r.visibility(back.eye(), vp(&back));
        assert!(seen[a.0 as usize] && !seen[b.0 as usize]);
    }

    #[test]
    fn through_window_room_and_door_to_the_next() {
        let (r, _, b, _, _) = house();
        // From the street at an angle, the door shows through the window.
        let cam = Camera::look_at((-3.0, 1.6, -6.0), (3.0, 1.2, 0.0));
        assert!(r.visibility(cam.eye(), vp(&cam))[b.0 as usize]);
    }

    #[test]
    fn a_building_in_front_hides_the_one_behind() {
        let mut r = Rooms::new();
        let near = r.add_room(Room::new((0.0, 1.5, 0.0), (4.0, 1.5, 3.0)), Some(1));
        let far = r.add_room(Room::new((0.0, 1.5, 12.0), (4.0, 1.5, 3.0)), Some(2));
        // Both have a window toward the camera (at -z), and the far one a
        // window at its back too.
        r.add_opening(
            Opening::rect(far, None, Vec3::new(0.0, 1.0, 9.0), Vec3::Z, 1.5, 1.2),
            true,
        )
        .unwrap();
        let back = r
            .add_opening(
                Opening::rect(far, None, Vec3::new(2.0, 1.0, 15.0), Vec3::Z, 1.5, 1.2),
                true,
            )
            .unwrap();
        let cam = Camera::look_at((0.0, 1.6, -12.0), (0.0, 1.6, 12.0));
        let seen = r.visibility(cam.eye(), vp(&cam));
        assert!(!seen[far.0 as usize], "behind the near building");
        assert!(!seen[near.0 as usize], "no opening on the near one");
        // Without the near building the far room shows through its front
        // window, but its back window faces away.
        r.remove_room(near);
        assert!(r.visibility(cam.eye(), vp(&cam))[far.0 as usize]);
        r.set_open(OpeningId(0), false).unwrap();
        assert!(
            !r.visibility(cam.eye(), vp(&cam))[far.0 as usize],
            "a back window faces away"
        );
        let _ = back;
    }

    /// A room up to the ridge of a pitched roof holds the eye under the
    /// rafters without hiding the house seen past the slope.
    #[test]
    fn a_room_under_a_pitched_roof_hides_nothing_behind_it() {
        let gable = Room::new((0.0, 2.0, 0.0), (4.0, 2.0, 3.0));
        for (room, shows) in [(gable, false), (gable.roomier_than_it_looks(), true)] {
            let mut r = Rooms::new();
            let near = r.add_room(room, Some(1));
            let far = r.add_room(Room::new((0.0, 1.5, 12.0), (4.0, 1.5, 3.0)), Some(2));
            r.add_opening(
                Opening::rect(far, None, Vec3::new(0.0, 1.0, 9.0), Vec3::Z, 1.5, 1.2),
                true,
            )
            .unwrap();
            let cam = Camera::look_at((0.0, 1.6, -12.0), (0.0, 1.6, 12.0));
            let seen = r.visibility(cam.eye(), vp(&cam));
            assert_eq!(seen[far.0 as usize], shows);
            assert_eq!(r.room_at(Vec3::new(0.0, 3.9, 0.0)), Some(near));
        }
    }

    /// Feet exactly on a floor, at any height and turn, far from the origin.
    #[test]
    fn someone_standing_on_the_floor_is_in_the_room() {
        for i in 0..200 {
            let t = i as f32;
            let floor = Vec3::new(3000.0 + t * 7.31, 80.0 + t * 0.377, -5000.0 + t * 3.17);
            let room = Room::new(floor + Vec3::Y * 1.27, (2.05, 1.27, 1.6))
                .rotated(Quat::from_rotation_y(t * 0.13));
            assert!(room.contains(floor), "at {floor}");
            assert!(!room.contains(floor - Vec3::Y * 0.05));
        }
    }

    /// Slices round an axis meet in a plane: one stands in one of them only.
    #[test]
    fn slices_of_a_round_deck_do_not_overlap() {
        let (r0, r1, turn) = (4.0f32, 12.0f32, 30.0f32);
        let half_turn = (turn * 0.5).to_radians();
        let slice = |i: u32| {
            let way = Quat::from_rotation_y((turn * i as f32).to_radians());
            let half = Vec3::new(r1 * half_turn.tan(), 1.5, (r1 - r0) * 0.5);
            Room::new(way * Vec3::new(0.0, 1.5, (r0 + r1) * 0.5), half)
                .rotated(way)
                .tapered(r0 / r1)
        };
        let all: Vec<Room> = (0..12).map(slice).collect();
        for k in 0..720 {
            let a = (k as f32 * 0.5 + 0.2).to_radians();
            for r in [4.2f32, 7.0, 11.5] {
                let at = Vec3::new(a.sin() * r, 1.0, a.cos() * r);
                let off = (k as f32 * 0.5 + 0.2 + 15.0) % turn;
                let edge = off.min(turn - off).to_radians() * r < 0.02;
                let n = all.iter().filter(|q| q.contains(at)).count();
                assert!(n == 1 || edge, "{n} rooms at {at}");
            }
        }
        assert!(slice(0).volume() < 8.0 * slice(0).half.element_product());
    }

    /// Rooms in a row along z, a door between each and the next.
    fn enfilade(n: usize) -> (Rooms, Vec<RoomId>) {
        let mut r = Rooms::new();
        let ids: Vec<RoomId> = (0..n)
            .map(|i| r.add_room(Room::new((0.0, 1.5, i as f32 * 6.0), (3.0, 1.5, 3.0)), None))
            .collect();
        for i in 1..n {
            let at = Vec3::new(0.0, 0.0, i as f32 * 6.0 - 3.0);
            let door = Opening::rect(ids[i - 1], Some(ids[i]), at, Vec3::Z, 2.0, 2.4);
            r.add_opening(door, true).unwrap();
        }
        (r, ids)
    }

    #[test]
    fn one_sees_down_a_row_of_open_doors_to_its_end() {
        for n in [3, 4, 60] {
            let (r, ids) = enfilade(n);
            let cam = Camera::look_at((0.0, 1.6, -1.0), (0.0, 1.6, 20.0));
            let seen = r.visibility(cam.eye(), vp(&cam));
            let missing = ids.iter().filter(|i| !seen[i.0 as usize]).count();
            assert_eq!(missing, 0, "of {n} rooms in a row");
        }
    }

    /// A hall with doors at its left, right and middle; what stands behind
    /// the far middle door shows through the near middle one only.
    #[test]
    fn a_middle_door_counts_when_both_side_doors_lead_to_the_same_hall() {
        for order in [[-3.0, 3.0, 0.0], [0.0, -3.0, 3.0], [3.0, 0.0, -3.0]] {
            let mut r = Rooms::new();
            let a = r.add_room(Room::new((0.0, 1.5, 0.0), (9.0, 1.5, 3.0)), Some(1));
            let b = r.add_room(Room::new((0.0, 1.5, 6.0), (9.0, 1.5, 3.0)), Some(1));
            let c = r.add_room(Room::new((0.0, 1.5, 12.0), (1.0, 1.5, 3.0)), Some(1));
            for x in order {
                let door = Opening::rect(a, Some(b), Vec3::new(x, 0.0, 3.0), Vec3::Z, 1.0, 2.2);
                r.add_opening(door, true).unwrap();
            }
            let far = Opening::rect(b, Some(c), Vec3::new(0.0, 0.0, 9.0), Vec3::Z, 0.5, 2.0);
            r.add_opening(far, true).unwrap();
            let cam = Camera::look_at((0.0, 1.6, -2.5), (0.0, 1.6, 6.0));
            assert!(
                r.visibility(cam.eye(), vp(&cam))[c.0 as usize],
                "doors in the order {order:?}"
            );
        }
    }

    #[test]
    fn a_sound_comes_through_doors_and_hardly_through_walls() {
        // Four rooms in a row, the last without a way in.
        let (mut r, mut ids, mut doors) = (Rooms::new(), Vec::new(), Vec::new());
        for i in 0..4 {
            let z = i as f32 * 4.0;
            ids.push(r.add_room(Room::new((0.0, 1.5, z), (2.0, 1.5, 1.9)), None));
            if (1..3).contains(&i) {
                let at = Vec3::new(0.0, 0.0, z - 2.0);
                let way = Opening::rect(ids[i - 1], Some(ids[i]), at, Vec3::Z, 1.0, 2.0);
                doors.push(r.add_opening(way, true).unwrap());
            }
        }
        let mut ways = SoundWays::default();
        let mut from = |r: &Rooms, i: usize| ways.walls(r, Some(ids[0]), Some(ids[i]));
        assert_eq!(from(&r, 0), 0.0);
        let open = (from(&r, 1), from(&r, 2));
        assert!(open.0 > 0.0 && open.1 > open.0 && open.1 < 0.4, "{open:?}");
        r.set_open(doors[0], false).unwrap();
        let shut = from(&r, 2);
        assert!(
            shut > 0.7 && shut < from(&r, 3),
            "a shut door, then a wall: {shut}"
        );
        r.set_open(doors[0], true).unwrap();
        r.set_glazed(doors[0], true);
        assert_eq!(from(&r, 2), shut, "glass is no open door");
        // Between two rooms, where a sliding door makes its noise.
        assert!(r.room_beside(Vec3::new(0.0, 1.0, 2.0)).is_some());
        assert!(r.share_air(Some(ids[0]), Some(ids[3])) && !r.share_air(Some(ids[0]), None));
    }

    #[test]
    fn rooms_and_openings_are_reused() {
        let (mut r, a, _, _, _) = house();
        assert_eq!(r.count(), (2, 2));
        r.remove_room(a);
        assert_eq!(r.count(), (1, 0), "openings of a removed room go too");
        let c = r.add_room(Room::new(Vec3::ZERO, Vec3::ONE), None);
        assert_eq!(c, a);
        assert_eq!(r.room_at(Vec3::new(0.5, 0.0, 0.0)), Some(c));
        assert!(Opening::door(c, Some(c), [Vec3::ZERO; 4])
            .validate()
            .is_err());
    }
}
