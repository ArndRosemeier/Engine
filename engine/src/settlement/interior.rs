//! The inside of a town building, every storey of it: rooms the size of each
//! storey's walls (jettied ones wider), the stairs up, the hearth under the
//! chimney, the fixtures (tables and benches, a counter, a forge and anvil,
//! beds, chests ...) by the building's kind, and the places people use them
//! (spots). It reads the same [`house_shape`] as the outside, so the storeys,
//! windows and chimney match what is seen from the street. Pure;
//! [`interior_mesh`] draws it with the building's materials, to be merged
//! with [`open_building_mesh`](super::building::open_building_mesh) in its
//! place.
//!
//! A port of AssetGenerator's `interior.ts` (`planInterior`, `interiorMesh`,
//! `interiorSolids`, `interiorBlocked`).
//!
//! Coordinates: the building's own frame, metres. a runs along the street
//! front (u), b from the street into the plot (v), y up from the building's
//! floor (`floor_y`); (0, 0) is the footprint's middle, the door in the front
//! wall (b = -hb) at a = 0.

use crate::flat;
use std::f64::consts::PI;

use super::building::{
    house_shape, shade_rgb, BuildingMat, BuildingMesh, ChimneyWall, Frame, HouseShape, HouseStorey,
    Out, Rgb, PROUD, V3, WALL_THICK,
};
use super::rng::Rng;
use super::town::{BuildingForm, BuildingKind, Ruin, TownBuilding, WallKind};

use super::wares;

mod joinery;
pub(super) use joinery::{RAIL_H, STRING_T};
mod ruin;

impl TownBuilding {
    /// The opening used when drawing and planning this building as walk-in.
    /// Only straight framed buildings with an intact floor are supported.
    /// Invalid bounds, wall cuts, temples, burrows and ruins leave the floor intact.
    /// Choose a clear spot away from the doorway, chimney and fixed fittings.
    pub fn ground_opening(&self) -> Option<[f64; 4]> {
        let [a0, a1, b0, b1] = self.floor_opening?;
        let (a, b) = (self.hu - WALL, self.hv - WALL);
        (self.form == BuildingForm::Framed
            && self.kind != BuildingKind::Temple
            && self.style.bow_m == 0.
            && self.style.ruin.is_none()
            && a0 > -a
            && a1 < a
            && a1 - a0 > 1e-3
            && b0 > -b
            && b1 < b
            && b1 - b0 > 1e-3)
            .then_some([a0, a1, b0, b1])
    }
}

/// What a fixture inside is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InteriorFixtureKind {
    Table,
    Bench,
    Counter,
    Barrel,
    Hearth,
    Bed,
    Chest,
    Shelf,
    Forge,
    Anvil,
    Tub,
    Workbench,
    Woodpile,
    Oven,
    Basin,
    /// A hall's weapon rack against a wall.
    Rack,
    /// A practice post on a hall's floor.
    Pell,
    /// A flight of stairs up to the next storey (walked on).
    Stair,
    /// The hole a stair from below comes up through (open floor).
    Well,
    /// The rail round a stair's hole.
    Rail,
    /// The chimney breast on the storeys above the hearth.
    Flue,
    /// A leaf of the front door, standing open against the wall inside.
    Door,
    /// A round table on one foot (people sit round it on stools).
    RoundTable,
    /// A three-legged stool.
    Stool,
    /// A timber-framed, plastered wall between two rooms, floor to ceiling
    /// (a doorway is the gap between two of them; a lintel spans it).
    Partition,
    /// An armchair with a fur thrown over it, facing the nearest hearth.
    Chair,
    /// A sack of grain or flour, slumped.
    Sack,
    /// A kitchen's worktable, with bread, onions, flour and a cleaver on it.
    Worktable,
    /// Where a fallen roof broke through this storey's floor (open: one falls).
    Fallen,
    /// What came down through a fallen roof, heaped on the floor that held.
    Wreck,
}

/// A fixture: an axis-aligned block (in the building's frame) from its
/// storey's floor up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InteriorFixture {
    pub kind: InteriorFixtureKind,
    /// The storey it stands on (0: the ground floor).
    pub storey: usize,
    /// Middle along a (m).
    pub a: f64,
    /// Middle along b (m).
    pub b: f64,
    /// Extent along a.
    pub w: f64,
    /// Extent along b.
    pub d: f64,
    /// Height.
    pub h: f64,
}

/// What someone does at a spot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InteriorSpotKind {
    Sit,
    Drink,
    Serve,
    Smith,
    Stoke,
    Quench,
    Craft,
    Bake,
    Sleep,
    Pray,
    Tend,
    Warm,
    Drill,
    /// At a kitchen's range or worktable.
    Cook,
    /// Beside a hearth, facing the room: a bard plays here.
    Play,
    /// One of two facing seats at a table for a game (its partner is
    /// [`InteriorSpot::pair`]): two people take them together.
    Game,
    /// A seat in a corner facing the room, apart from the rest.
    Lurk,
}

/// What a route inside is walked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InteriorRouteKind {
    /// From the counter to a table and back: serving drinks and food.
    Carry,
}

/// A way across a storey's floor (points in the building's frame, a and b),
/// clear of everything standing, from its start to its end.
#[derive(Clone, Debug, PartialEq)]
pub struct InteriorRoute {
    pub kind: InteriorRouteKind,
    pub storey: usize,
    pub points: Vec<[f64; 2]>,
}

/// Where someone stands or sits to do something, and which way they face
/// (yaw in the frame: atan2(b, a)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InteriorSpot {
    pub kind: InteriorSpotKind,
    pub storey: usize,
    pub a: f64,
    pub b: f64,
    pub yaw: f64,
    /// For a [`InteriorSpotKind::Game`] seat: the index (in
    /// [`InteriorPlan::spots`]) of the seat facing it.
    pub pair: Option<usize>,
}

/// One storey inside: its floor over the building's floor, its clear
/// height, and its walls' inner faces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InteriorStorey {
    pub y: f64,
    pub height: f64,
    pub a0: f64,
    pub a1: f64,
    pub b0: f64,
    pub b1: f64,
    /// Where one first stands on it: inside the door, or off the top of the stairs.
    pub entry: [f64; 2],
}

/// A flight of stairs from `storey` to the one above: its foot (the first
/// step's front edge, in the middle) and the way up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InteriorStair {
    pub storey: usize,
    pub a: f64,
    pub b: f64,
    /// Unit direction up the flight, along a or b.
    pub da: f64,
    pub db: f64,
    pub w: f64,
    pub steps: usize,
    /// Each step's depth.
    pub tread: f64,
    /// Each step's rise.
    pub riser: f64,
}

impl InteriorStair {
    /// How far the flight goes along the floor (m).
    pub fn run(&self) -> f64 {
        self.steps as f64 * self.tread
    }

    /// How high it climbs (m).
    pub fn rise(&self) -> f64 {
        self.steps as f64 * self.riser
    }

    /// How high one stands `x` metres up the flight from its first riser, over
    /// its storey's floor: on the slope through the front edges of its treads
    /// ([`super::solids::append_open_building_solids`]).
    pub fn slope_at(&self, x: f64) -> f64 {
        (self.riser * (x / self.tread + 1.0)).clamp(0.0, self.rise())
    }

    /// The point `x` metres up the flight and `side` metres across it (over
    /// 0: toward `(-db, da)`), in the building's frame.
    pub fn at(&self, x: f64, side: f64) -> [f64; 2] {
        [
            self.a + self.da * x - self.db * side,
            self.b + self.db * x + self.da * side,
        ]
    }

    /// Which of its sides (-1, then +1) stand free of its storey's walls.
    pub fn open_sides(&self, st: &InteriorStorey) -> [bool; 2] {
        [-1.0, 1.0].map(|side| {
            let [a, b] = self.at(0.0, side * self.w / 2.0);
            let gap = if self.da != 0.0 {
                (b - st.b0).min(st.b1 - b)
            } else {
                (a - st.a0).min(st.a1 - a)
            };
            gap > 0.25
        })
    }
}

/// A building's inside.
#[derive(Clone, Debug, PartialEq)]
pub struct InteriorPlan {
    pub building: usize,
    /// The ground floor's inner half width (along a).
    pub ha: f64,
    /// The ground floor's back (b).
    pub hb: f64,
    /// The ground floor's clear height.
    pub height: f64,
    /// The door's half width (in the front wall, at a = 0).
    pub door_w: f64,
    /// The door's height.
    pub door_h: f64,
    /// Stone floor (flags) or boards.
    pub stone_floor: bool,
    pub storeys: Vec<InteriorStorey>,
    pub stairs: Vec<InteriorStair>,
    pub fixtures: Vec<InteriorFixture>,
    pub spots: Vec<InteriorSpot>,
    /// Ways walked inside: in an inn, from the counter to each table.
    pub routes: Vec<InteriorRoute>,
    /// How far the building has gone to ruin (its style's), if it is abandoned.
    pub ruin: Option<Ruin>,
}

/// An axis-aligned box in the building's frame (y over its floor): what the
/// inside walls a body in with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InteriorBox {
    pub a0: f64,
    pub a1: f64,
    pub y0: f64,
    pub y1: f64,
    pub b0: f64,
    pub b1: f64,
}

const WALL: f64 = WALL_THICK;
/// A storey's floor stands this far over its walls' foot, its ceiling this far under their top.
pub(super) const FLOOR: f64 = 0.05;
const CEILING: f64 = 0.17;
/// How wide a flight is and how much free floor lies before its foot (m): in
/// an inn, where many go up and down, the wide one wherever it fits.
const STAIR: [f64; 2] = [1.3, 0.8];
const STAIR_WIDE: [f64; 2] = [1.8, 1.4];
/// The walkway between a taproom's tables and what stands next to them (m).
pub const AISLE: f64 = 1.6;
/// The narrowest taproom walkway (m).
pub const AISLE_NARROW: f64 = 1.2;
const TREAD: f64 = 0.28;
const RISER: f64 = 0.2;
const FACE_A: f64 = 0.0;
const FACE_B: f64 = PI / 2.0;
const FACE_NA: f64 = PI;
const FACE_NB: f64 = -PI / 2.0;

/// Whether a building has an inside worth walking into first: inns, shops
/// and workshops (a trade), temples and halls. Every building can be planned.
pub fn enterable(b: &TownBuilding) -> bool {
    matches!(
        b.kind,
        BuildingKind::Inn
            | BuildingKind::Temple
            | BuildingKind::Hall
            | BuildingKind::Smithy
            | BuildingKind::Bakery
    ) || (!b.trade.is_empty() && b.kind != BuildingKind::Barn && b.kind != BuildingKind::Stable)
}

/// Where someone could step from to use a spot: on it, or beside it within a metre.
fn spot_ring() -> Vec<[f64; 2]> {
    let mut v = vec![[0.0, 0.0]];
    for d in [0.4, 0.7, 1.0] {
        for k in 0..16 {
            let t = k as f64 * PI / 8.0;
            v.push([d * t.cos(), d * t.sin()]);
        }
    }
    v
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockKind {
    Fix(InteriorFixtureKind),
    /// Free floor kept clear (before a stair's foot).
    Keep,
}

#[derive(Clone, Copy, Debug)]
struct Block {
    kind: BlockKind,
    a: f64,
    b: f64,
    w: f64,
    d: f64,
    h: f64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Rect {
    pub(super) a0: f64,
    pub(super) a1: f64,
    pub(super) b0: f64,
    pub(super) b1: f64,
}

#[derive(Clone, Copy, Debug)]
struct Win {
    r: Rect,
    sill: f64,
}

#[derive(Clone, Copy, Debug)]
struct Spot {
    kind: InteriorSpotKind,
    a: f64,
    b: f64,
    yaw: f64,
}

/// The floor a person can walk to, on a 0.2 m grid.
#[derive(Clone, Debug)]
struct Reach {
    a0: f64,
    b0: f64,
    na: usize,
    nb: usize,
    seen: Vec<bool>,
}

impl Reach {
    /// The shortest way over reached floor from `from` to within `near` of
    /// `to` (on the grid, its bends kept), or None.
    fn route(&self, from: [f64; 2], to: [f64; 2], near: f64) -> Option<Vec<[f64; 2]>> {
        let s = 0.2;
        let cell = |a: f64, b: f64| -> Option<usize> {
            let (i, j) = (((a - self.a0) / s).floor(), ((b - self.b0) / s).floor());
            (i >= 0.0 && j >= 0.0 && (i as usize) < self.na && (j as usize) < self.nb)
                .then(|| j as usize * self.na + i as usize)
                .filter(|&c| self.seen[c])
        };
        let mid = |c: usize| {
            [
                self.a0 + ((c % self.na) as f64 + 0.5) * s,
                self.b0 + ((c / self.na) as f64 + 0.5) * s,
            ]
        };
        let start = cell(from[0], from[1])?;
        let mut came = vec![usize::MAX; self.seen.len()];
        came[start] = start;
        let mut q = std::collections::VecDeque::from([start]);
        let mut end = None;
        while let Some(c) = q.pop_front() {
            let [a, b] = mid(c);
            if flat::dist([a, b], to) <= near {
                end = Some(c);
                break;
            }
            let (i, j) = ((c % self.na) as i64, (c / self.na) as i64);
            for (di, dj) in [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)] {
                let (ii, jj) = (i + di, j + dj);
                if ii < 0 || jj < 0 || ii >= self.na as i64 || jj >= self.nb as i64 {
                    continue;
                }
                let n = jj as usize * self.na + ii as usize;
                if self.seen[n] && came[n] == usize::MAX {
                    came[n] = c;
                    q.push_back(n);
                }
            }
        }
        let mut c = end?;
        let mut cells = vec![c];
        while c != start {
            c = came[c];
            cells.push(c);
        }
        cells.reverse();
        // Keep the ends and the bends.
        let pts: Vec<[f64; 2]> = cells.iter().map(|&c| mid(c)).collect();
        let mut out = vec![pts[0]];
        for w in pts.windows(3) {
            let (d0, d1) = (
                [w[1][0] - w[0][0], w[1][1] - w[0][1]],
                [w[2][0] - w[1][0], w[2][1] - w[1][1]],
            );
            if (d0[0] - d1[0]).abs() > 1e-9 || (d0[1] - d1[1]).abs() > 1e-9 {
                out.push(w[1]);
            }
        }
        if pts.len() > 1 {
            out.push(pts[pts.len() - 1]);
        }
        Some(out)
    }

    fn at(&self, a: f64, b: f64) -> bool {
        let i = ((a - self.a0) / 0.2).floor();
        let j = ((b - self.b0) / 0.2).floor();
        i >= 0.0
            && j >= 0.0
            && (i as usize) < self.na
            && (j as usize) < self.nb
            && self.seen[j as usize * self.na + i as usize]
    }
}

fn reach_grid(
    a0: f64,
    a1: f64,
    b0: f64,
    b1: f64,
    entry: [f64; 2],
    blocked: impl Fn(f64, f64, f64) -> bool,
) -> Reach {
    let (s, r) = (0.2, 0.3);
    let na = ((a1 - a0) / s).ceil().max(1.0) as usize;
    let nb = ((b1 - b0) / s).ceil().max(1.0) as usize;
    let mut seen = vec![false; na * nb];
    let i0 = ((entry[0] - a0) / s).floor().clamp(0.0, na as f64 - 1.0) as usize;
    let j0 = ((entry[1] - b0) / s).floor().clamp(0.0, nb as f64 - 1.0) as usize;
    seen[j0 * na + i0] = true;
    let mut q = vec![(i0, j0)];
    while let Some((i, j)) = q.pop() {
        for (di, dj) in [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)] {
            let (ii, jj) = (i as i64 + di, j as i64 + dj);
            if ii < 0 || jj < 0 || ii >= na as i64 || jj >= nb as i64 {
                continue;
            }
            let (ii, jj) = (ii as usize, jj as usize);
            if seen[jj * na + ii] {
                continue;
            }
            if blocked(a0 + (ii as f64 + 0.5) * s, b0 + (jj as f64 + 0.5) * s, r) {
                continue;
            }
            seen[jj * na + ii] = true;
            q.push((ii, jj));
        }
    }
    Reach {
        a0,
        b0,
        na,
        nb,
        seen,
    }
}

/// Places fixtures on one storey where they fit: inside the walls, clear of
/// each other and of the way in. Works in the storey's own frame (centred
/// on it); [`plan_interior`] moves them into the building's.
struct Planner {
    ha: f64,
    hb: f64,
    ground: bool,
    entry: [f64; 2],
    fixtures: Vec<Block>,
    spots: Vec<Spot>,
    /// Places that must stay reachable besides the spots: a stair's foot.
    musts: Vec<[f64; 2]>,
    /// While a table and its benches go in together (checked as a whole).
    batch: bool,
    /// The floor in front of each window and its sill's height.
    windows: Vec<Win>,
    any_window: bool,
    /// The walkway kept round tables and benches by whatever comes after them.
    aisle: f64,
    ring: Vec<[f64; 2]>,
    /// Where a server picks up at the counter (an inn's).
    serve_from: Option<[f64; 2]>,
}

/// A stair found on a storey (its b in the storey's frame).
type Flight = InteriorStair;

impl Planner {
    fn new(ha: f64, hb: f64, ground: bool, entry: [f64; 2]) -> Self {
        Self {
            ha,
            hb,
            ground,
            entry,
            fixtures: vec![],
            spots: vec![],
            musts: vec![],
            batch: false,
            windows: vec![],
            any_window: false,
            aisle: 0.0,
            ring: spot_ring(),
            serve_from: None,
        }
    }

    fn push(&mut self, kind: InteriorFixtureKind, a: f64, b: f64, w: f64, d: f64, h: f64) {
        self.fixtures.push(Block {
            kind: BlockKind::Fix(kind),
            a,
            b,
            w,
            d,
            h,
        });
    }

    /// The windows of this storey (`cb` the storey's middle along b, `y0` its walls' foot under the floor).
    fn see_windows(&mut self, st: &HouseStorey, cb: f64, y0: f64) {
        for w in &st.walls {
            let len = (w.a1 - w.a0).hypot(w.b1 - w.b0);
            let (da, db) = ((w.a1 - w.a0) / len, (w.b1 - w.b0) / len);
            for q in &w.opens {
                if q.door {
                    continue;
                }
                let mut pts = vec![];
                for t in [q.s0, q.s1] {
                    for e in [0.0, 0.5] {
                        pts.push([
                            w.a0 + da * t - db * (WALL + e),
                            w.b0 + db * t + da * (WALL + e) - cb,
                        ]);
                    }
                }
                let r = Rect {
                    a0: pts.iter().map(|p| p[0]).fold(f64::MAX, f64::min),
                    a1: pts.iter().map(|p| p[0]).fold(f64::MIN, f64::max),
                    b0: pts.iter().map(|p| p[1]).fold(f64::MAX, f64::min),
                    b1: pts.iter().map(|p| p[1]).fold(f64::MIN, f64::max),
                };
                self.windows.push(Win { r, sill: q.t0 + y0 });
            }
        }
    }

    /// Whether a block (with `gap` around it) fits: inside, clear of the others and of the way in.
    #[allow(clippy::too_many_arguments)]
    fn fits(&self, a: f64, b: f64, w: f64, d: f64, gap: f64, h: f64) -> bool {
        if a.abs() + w / 2.0 > self.ha + 1e-6 || b.abs() + d / 2.0 > self.hb + 1e-6 {
            return false;
        }
        if !self.any_window
            && self.windows.iter().any(|q| {
                h > q.sill - 0.05
                    && a + w / 2.0 > q.r.a0
                    && a - w / 2.0 < q.r.a1
                    && b + d / 2.0 > q.r.b0
                    && b - d / 2.0 < q.r.b1
            })
        {
            return false;
        }
        // The way in: 1.6 m wide, 1.8 m deep from the door; or a metre round the top of the stairs.
        if self.ground && a.abs() < 0.8 + w / 2.0 && b - d / 2.0 < -self.hb + 1.8 {
            return false;
        }
        if !self.ground
            && (a - self.entry[0]).abs() < 0.5 + w / 2.0
            && (b - self.entry[1]).abs() < 0.5 + d / 2.0
        {
            return false;
        }
        self.fixtures.iter().all(|f| {
            let g = if matches!(
                f.kind,
                BlockKind::Fix(InteriorFixtureKind::Bench)
                    | BlockKind::Fix(InteriorFixtureKind::Table)
                    | BlockKind::Fix(InteriorFixtureKind::RoundTable)
                    | BlockKind::Fix(InteriorFixtureKind::Stool)
            ) {
                gap.max(self.aisle)
            } else {
                gap
            };
            (f.a - a).abs() >= (f.w + w) / 2.0 + g || (f.b - b).abs() >= (f.d + d) / 2.0 + g
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        kind: InteriorFixtureKind,
        a: f64,
        b: f64,
        w: f64,
        d: f64,
        h: f64,
        gap: f64,
    ) -> bool {
        use InteriorFixtureKind as K;
        let fire = matches!(kind, K::Hearth | K::Forge | K::Oven);
        if !self.fits(a, b, w, d, gap, if fire { 0.0 } else { h }) {
            return false;
        }
        self.push(kind, a, b, w, d, h);
        if self.batch || self.all_reachable() {
            return true;
        }
        self.fixtures.pop();
        false
    }

    fn spot(&mut self, kind: InteriorSpotKind, a: f64, b: f64, yaw: f64) {
        self.spots.push(Spot { kind, a, b, yaw });
    }

    /// The floor one can walk to from the entry.
    fn reach(&self) -> Reach {
        let (ha, hb, ground) = (self.ha, self.hb, self.ground);
        let fixtures = &self.fixtures;
        reach_grid(-ha, ha, -hb, hb, self.entry, |a, b, r| {
            let in_door = ground && a.abs() < 0.5 && b < -hb + r;
            if !in_door && (a.abs() > ha - r || b.abs() > hb - r) {
                return true;
            }
            fixtures.iter().any(|f| {
                f.kind != BlockKind::Keep
                    && (a - f.a).abs() < f.w / 2.0 + r
                    && (b - f.b).abs() < f.d / 2.0 + r
            })
        })
    }

    fn all_reachable(&self) -> bool {
        let reach = self.reach();
        self.spots.iter().all(|s| {
            self.ring
                .iter()
                .any(|[da, db]| reach.at(s.a + da, s.b + db))
        }) && self.musts.iter().all(|[a, b]| reach.at(*a, *b))
    }

    /// The hearth (or the forge, the oven) under the chimney, and on the
    /// storeys above it the chimney breast.
    fn chimney(&mut self, s: &HouseShape, b: &TownBuilding, storey: usize, cb: f64) {
        use InteriorFixtureKind as K;
        let Some(c) = s.chimney else { return };
        let (ca, cbb) = (c.a, c.b - cb);
        let to_wall = if c.wall == ChimneyWall::Back {
            self.hb - cbb
        } else {
            self.ha - ca.abs()
        };
        if storey > 0 {
            if c.wall == ChimneyWall::Back {
                let d = (to_wall + 0.35).max(0.7);
                self.push(K::Flue, ca, self.hb - d / 2.0, 0.75, d, 9.0);
            } else {
                let w = (to_wall + 0.35).max(0.7);
                let s = ca.signum();
                self.push(K::Flue, s * (self.ha - w / 2.0), cbb, w, 0.75, 9.0);
            }
            return;
        }
        let hb = self.hb;
        if b.kind == BuildingKind::Smithy {
            if self.add(K::Forge, ca, hb - 0.7, 1.4, 1.2, 0.9, 0.2) {
                self.spot(InteriorSpotKind::Stoke, ca, hb - 1.7, FACE_B);
            }
            return;
        }
        if b.kind == BuildingKind::Bakery {
            if self.add(K::Oven, ca, hb - 0.8, 2.0, 1.4, 1.5, 0.2) {
                self.spot(InteriorSpotKind::Bake, ca, hb - 2.0, FACE_B);
            }
            return;
        }
        let wide = hearth_sizes(b);
        if c.wall == ChimneyWall::Back {
            for &(w, d, h) in wide {
                if self.add(K::Hearth, ca, hb - d / 2.0, w, d, h, 0.3) {
                    self.spot(InteriorSpotKind::Warm, ca, hb - d - 1.1, FACE_B);
                    if b.kind == BuildingKind::Inn {
                        let s = if ca > 0.0 { -1.0 } else { 1.0 };
                        // Logs stacked beside it, two armchairs before it.
                        self.add(
                            K::Woodpile,
                            ca - s * (w / 2.0 + 0.45),
                            hb - 0.3,
                            0.7,
                            0.5,
                            0.8,
                            0.0,
                        );
                        for c in [-1.0, 1.0] {
                            let (a, bb) = (ca + c * 1.15, hb - d - 1.35);
                            if self.add(K::Chair, a, bb, 0.75, 0.75, 1.05, 0.1) {
                                self.spot(InteriorSpotKind::Sit, a, bb, FACE_B);
                            }
                        }
                        self.spot(
                            InteriorSpotKind::Play,
                            ca + s * (w / 2.0 + 0.5),
                            hb - 0.7,
                            FACE_NB,
                        );
                        if !self.all_reachable() {
                            self.spots.pop();
                        }
                    }
                    break;
                }
            }
        } else {
            let side = if ca < 0.0 { -1.0 } else { 1.0 };
            let Some((a, d)) = wide.iter().find_map(|&(w, d, h)| {
                let a = side * (self.ha - d / 2.0);
                self.add(K::Hearth, a, cbb, d, w, h, 0.3).then_some((a, d))
            }) else {
                return;
            };
            let a = a - side * (d / 2.0 - 0.45);
            if b.kind == BuildingKind::Inn {
                let w = wide.iter().find(|x| x.1 == d).map_or(1.5, |x| x.0);
                let s = if cbb > 0.0 { -1.0 } else { 1.0 };
                let wall = side * (self.ha - 0.3);
                self.add(
                    K::Woodpile,
                    wall,
                    cbb - s * (w / 2.0 + 0.45),
                    0.5,
                    0.7,
                    0.8,
                    0.0,
                );
                for c in [-1.0, 1.0] {
                    let (ca, cb2) = (side * (self.ha - d - 1.35), cbb + c * 1.15);
                    if self.add(K::Chair, ca, cb2, 0.75, 0.75, 1.05, 0.1) {
                        self.spot(
                            InteriorSpotKind::Sit,
                            ca,
                            cb2,
                            if side > 0.0 { FACE_A } else { FACE_NA },
                        );
                    }
                }
                self.spot(
                    InteriorSpotKind::Play,
                    side * (self.ha - 0.7),
                    cbb + s * (w / 2.0 + 0.5),
                    if side > 0.0 { FACE_NA } else { FACE_A },
                );
                if !self.all_reachable() {
                    self.spots.pop();
                }
            }
            {
                self.spot(
                    InteriorSpotKind::Warm,
                    a - side * 1.1,
                    cbb,
                    if side > 0.0 { FACE_A } else { FACE_NA },
                );
            }
        }
    }

    /// Stairs up `rise` metres along a wall, clear of what stands, with free
    /// floor at the foot and the top. `top_ok`: whether the top lies on the
    /// floor above. `sizes`: the first that fits.
    fn stair(
        &mut self,
        r: &mut Rng,
        sizes: &[[f64; 2]],
        rise: f64,
        top_ok: &dyn Fn(f64, f64) -> bool,
    ) -> Option<Flight> {
        let side = if r.chance(0.5) { -1.0 } else { 1.0 };
        for any in [false, true] {
            self.any_window = any;
            for tread in [TREAD, 0.22] {
                for &size in sizes {
                    if let Some(s) = self.flight(side, size, rise, tread, top_ok) {
                        self.any_window = false;
                        return Some(s);
                    }
                }
            }
        }
        self.any_window = false;
        None
    }

    fn flight(
        &mut self,
        side: f64,
        [w, free]: [f64; 2],
        rise: f64,
        tread: f64,
        top_ok: &dyn Fn(f64, f64) -> bool,
    ) -> Option<Flight> {
        let steps = ((rise / RISER).round() as usize).max(8);
        let riser = rise / steps as f64;
        let run = steps as f64 * tread;
        let mut tries: Vec<[f64; 4]> = vec![];
        let steps_of = |from: f64, to: f64| {
            let mut v = vec![];
            let mut x = from;
            while x <= to + 1e-9 {
                v.push(x);
                x += 0.2;
            }
            v
        };
        for s in [side, -side] {
            for db in [1.0, -1.0] {
                for b in steps_of(-self.hb, self.hb) {
                    tries.push([s * (self.ha - w / 2.0), b, 0.0, db]);
                }
            }
        }
        for da in [side, -side] {
            for a in steps_of(-self.ha, self.ha) {
                tries.push([a, self.hb - w / 2.0, da, 0.0]);
            }
        }
        if !self.ground {
            for da in [side, -side] {
                for a in steps_of(-self.ha, self.ha) {
                    tries.push([a, -self.hb + w / 2.0, da, 0.0]);
                }
            }
        }
        for [a, b, da, db] in tries {
            let (ma, mb) = (a + da * run / 2.0, b + db * run / 2.0);
            let (sw, sd) = (
                if da != 0.0 { run } else { w },
                if db != 0.0 { run } else { w },
            );
            let before = 0.05 + free / 2.0;
            let (fa, fb) = (a - da * before, b - db * before);
            let (ta, tb) = (a + da * (run + 0.5), b + db * (run + 0.5));
            let (kw, kd) = (
                if da != 0.0 { free } else { w },
                if db != 0.0 { free } else { w },
            );
            if !self.fits(ma, mb, sw, sd, 0.05, rise) || !self.fits(fa, fb, kw, kd, 0.1, 0.0) {
                continue;
            }
            if ta.abs() > self.ha - 0.3 || tb.abs() > self.hb + 2.0 || !top_ok(ta, tb) {
                continue;
            }
            let f0 = self.fixtures.len();
            self.push(InteriorFixtureKind::Stair, ma, mb, sw, sd, rise);
            self.fixtures.push(Block {
                kind: BlockKind::Keep,
                a: fa,
                b: fb,
                w: kw,
                d: kd,
                h: 0.0,
            });
            self.musts.push([fa - da * 0.2, fb - db * 0.2]);
            if self.all_reachable() {
                return Some(InteriorStair {
                    storey: 0,
                    a,
                    b,
                    da,
                    db,
                    w,
                    steps,
                    tread,
                    riser,
                });
            }
            self.fixtures.truncate(f0);
            self.musts.pop();
        }
        None
    }

    /// The hole a stair from below comes up through, the rail round its open sides.
    fn well(&mut self, s: &InteriorStair, cb: f64) {
        use InteriorFixtureKind as K;
        let run = s.steps as f64 * s.tread;
        let (a0, b0) = (s.a, s.b - cb);
        let (a1, b1) = (s.a + s.da * run, s.b - cb + s.db * run);
        let (ma, mb) = ((a0 + a1) / 2.0, (b0 + b1) / 2.0);
        let ww = if s.da != 0.0 { run } else { s.w };
        let dd = if s.db != 0.0 { run } else { s.w };
        self.push(K::Well, ma, mb, ww, dd, 0.0);
        let t = 0.08;
        if s.da != 0.0 {
            self.push(K::Rail, a0 - s.da * t / 2.0, mb, t, dd, 0.95);
            let out = if mb > 0.0 { -1.0 } else { 1.0 };
            self.push(K::Rail, ma, mb + out * (dd / 2.0 + t / 2.0), ww, t, 0.95);
        } else {
            self.push(K::Rail, ma, b0 - s.db * t / 2.0, ww, t, 0.95);
            let out = if ma > 0.0 { -1.0 } else { 1.0 };
            self.push(K::Rail, ma + out * (ww / 2.0 + t / 2.0), mb, t, dd, 0.95);
        }
    }

    /// A table (`len` long) with a bench on each long side; people sit facing it.
    fn table(
        &mut self,
        a: f64,
        b: f64,
        along_a: bool,
        sit: InteriorSpotKind,
        len: f64,
        gap: f64,
    ) -> bool {
        use InteriorFixtureKind as K;
        let tw = if along_a { len } else { 0.8 };
        let td = if along_a { 0.8 } else { len };
        let (cw, cd) = if along_a {
            (tw, td + 1.4)
        } else {
            (tw + 1.4, td)
        };
        if !self.fits(a, b, cw, cd, gap, 0.0) {
            return false;
        }
        let (f0, s0) = (self.fixtures.len(), self.spots.len());
        self.batch = true;
        self.add(K::Table, a, b, tw, td, 0.76, 0.0);
        for s in [-1.0, 1.0] {
            let (ba, bb) = if along_a {
                (a, b + s * 0.68)
            } else {
                (a + s * 0.68, b)
            };
            let (bw, bd) = if along_a { (len, 0.3) } else { (0.3, len) };
            self.add(K::Bench, ba, bb, bw, bd, 0.45, 0.0);
            let ks: &[f64] = if len > 1.3 { &[-0.45, 0.45] } else { &[0.0] };
            for &k in ks {
                let (sa, sb) = if along_a { (ba + k, bb) } else { (ba, bb + k) };
                let yaw = match (along_a, s < 0.0) {
                    (true, true) => FACE_B,
                    (true, false) => FACE_NB,
                    (false, true) => FACE_A,
                    (false, false) => FACE_NA,
                };
                self.spot(sit, sa, sb, yaw);
            }
        }
        self.batch = false;
        if self.all_reachable() {
            return true;
        }
        self.fixtures.truncate(f0);
        self.spots.truncate(s0);
        false
    }

    /// A round table with a stool on each of four sides; people sit facing it.
    fn round_table(&mut self, a: f64, b: f64, sit: InteriorSpotKind, gap: f64) -> bool {
        use InteriorFixtureKind as K;
        let (d, out) = (1.2, 0.85);
        if !self.fits(a, b, d + 1.0, d + 1.0, gap, 0.0) {
            return false;
        }
        let (f0, s0) = (self.fixtures.len(), self.spots.len());
        self.batch = true;
        self.add(K::RoundTable, a, b, d, d, 0.76, 0.0);
        for (da, db, yaw) in [
            (out, 0.0, FACE_NA),
            (-out, 0.0, FACE_A),
            (0.0, out, FACE_NB),
            (0.0, -out, FACE_B),
        ] {
            self.add(K::Stool, a + da, b + db, 0.4, 0.4, 0.46, 0.0);
            self.spot(sit, a + da, b + db, yaw);
        }
        self.batch = false;
        if self.all_reachable() {
            return true;
        }
        self.fixtures.truncate(f0);
        self.spots.truncate(s0);
        false
    }

    /// Up to `max` round tables wherever they fit, from the room's middle outwards.
    fn round_tables(&mut self, sit: InteriorSpotKind, max: usize, gap: f64) -> usize {
        let mut at: Vec<(f64, f64)> = vec![];
        let mut b = -self.hb + 1.1;
        while b < self.hb - 1.1 {
            let mut a = -self.ha + 1.1;
            while a < self.ha - 1.1 {
                at.push((a, b));
                a += 0.3;
            }
            b += 0.3;
        }
        at.sort_by(|x, y| (x.0.abs() + x.1.abs()).total_cmp(&(y.0.abs() + y.1.abs())));
        let mut n = 0;
        for (a, b) in at {
            if n < max && self.round_table(a, b, sit, gap) {
                n += 1;
            }
        }
        n
    }

    /// Up to `max` tables wherever they fit, from the room's middle outwards.
    fn tables(&mut self, sit: InteriorSpotKind, max: usize, len: f64, gap: f64) -> usize {
        let mut at: Vec<(f64, f64, bool)> = vec![];
        let mut b = -self.hb + 0.6;
        while b < self.hb - 0.6 {
            let mut a = -self.ha + 0.6;
            while a < self.ha - 0.6 {
                at.push((a, b, true));
                at.push((a, b, false));
                a += 0.3;
            }
            b += 0.3;
        }
        at.sort_by(|x, y| (x.0.abs() + x.1.abs()).total_cmp(&(y.0.abs() + y.1.abs())));
        let mut n = 0;
        for (a, b, along) in at {
            if n < max && self.table(a, b, along, sit, len, gap) {
                n += 1;
            }
        }
        n
    }
}

fn tavern(p: &mut Planner) {
    use InteriorFixtureKind as K;
    // The kitchen across the back on the side away from the fire, the
    // counter before it; else the counter across the back.
    let fire = p
        .fixtures
        .iter()
        .find(|f| f.kind == BlockKind::Fix(K::Hearth))
        .map_or(0.0, |f| f.a);
    let side = if fire > 0.3 { -1.0 } else { 1.0 };
    if !kitchen(p, side) {
        let cw = p.ha.min(3.8);
        let ca = p.ha - cw / 2.0 - 0.9;
        let hb = p.hb;
        p.add(K::Counter, ca, hb - 1.8, cw, 0.6, 1.05, 0.0);
        p.spot(InteriorSpotKind::Serve, ca, hb - 1.1, FACE_NB);
        let mut a = ca - cw / 2.0 + 0.4;
        while a < ca + cw / 2.0 {
            p.add(K::Barrel, a, hb - 0.3, 0.6, 0.6, 0.9, 0.05);
            a += 0.75;
        }
        p.spot(InteriorSpotKind::Drink, ca - cw / 4.0, hb - 2.55, FACE_B);
        p.spot(InteriorSpotKind::Drink, ca + cw / 4.0, hb - 2.55, FACE_B);
        p.serve_from = Some([ca, hb - 2.55]);
    }
}

/// An inn's tables, after its bar and its stairs: round ones in the middle
/// (cosier), long ones where they fit after.
fn tavern_tables(p: &mut Planner) {
    tables_round_and_long(p);
    // A game at the round table nearest the fire: two of its stools face each other.
    let fire = p
        .spots
        .iter()
        .find(|s| s.kind == InteriorSpotKind::Warm)
        .map(|s| [s.a, s.b]);
    if let Some([fa, fb]) = fire {
        let table = p
            .fixtures
            .iter()
            .filter(|f| f.kind == BlockKind::Fix(InteriorFixtureKind::RoundTable))
            .min_by(|x, y| {
                (x.a - fa)
                    .hypot(x.b - fb)
                    .total_cmp(&(y.a - fa).hypot(y.b - fb))
            })
            .map(|f| (f.a, f.b));
        if let Some((ta, tb)) = table {
            // round_table puts the +a and -a stools' spots first, one after the other.
            if let Some(i) = p.spots.iter().position(|s| {
                s.kind == InteriorSpotKind::Drink
                    && (s.a - ta - 0.85).abs() < 1e-6
                    && (s.b - tb).abs() < 1e-6
            }) {
                if p.spots
                    .get(i + 1)
                    .is_some_and(|s| (s.a - ta + 0.85).abs() < 1e-6)
                {
                    p.spots[i].kind = InteriorSpotKind::Game;
                    p.spots[i + 1].kind = InteriorSpotKind::Game;
                }
            }
        }
    }
    // A stool in a corner facing the room, for whoever sits apart.
    let (ha, hb) = (p.ha, p.hb);
    for [sa, sb] in [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]] {
        let (a, b) = (sa * (ha - 0.45), sb * (hb - 0.45));
        if p.add(InteriorFixtureKind::Stool, a, b, 0.4, 0.4, 0.46, 0.3) {
            p.spot(InteriorSpotKind::Lurk, a, b, (-b).atan2(-a));
            if p.all_reachable() {
                break;
            }
            p.spots.pop();
            p.fixtures.pop();
        }
    }
    tavern_stores(p);
}

/// What an inn keeps in its taproom, where the walls are still free: a row
/// of barrels and a chest along one side wall, sacks and a barrel along the
/// other, each row from the first place that takes it (from the back).
fn tavern_stores(p: &mut Planner) {
    use InteriorFixtureKind as K;
    let (ha, hb) = (p.ha, p.hb);
    // (What it is, across, deep, high.)
    type Thing = (InteriorFixtureKind, f64, f64, f64);
    let rows: [(f64, &[Thing]); 2] = [
        (
            -1.0,
            &[
                (K::Barrel, 0.7, 0.7, 0.95),
                (K::Barrel, 0.6, 0.6, 0.9),
                (K::Chest, 0.5, 0.9, 0.5),
            ],
        ),
        (
            1.0,
            &[
                (K::Sack, 0.55, 0.5, 0.75),
                (K::Sack, 0.5, 0.55, 0.7),
                (K::Barrel, 0.6, 0.6, 0.9),
            ],
        ),
    ];
    for (side, things) in rows {
        let mut b = hb - 0.45;
        let mut next = 0;
        while next < things.len() && b > -hb + 1.6 {
            let (kind, w, d, h) = things[next];
            let a = side * (ha - w / 2.0 - 0.04);
            if p.add(kind, a, b - d / 2.0, w, d, h, 0.04) {
                next += 1;
                b -= d + 0.08;
            } else if next > 0 {
                // The row ends where something else stands.
                break;
            } else {
                b -= 0.5;
            }
        }
    }
}

fn tables_round_and_long(p: &mut Planner) {
    let mut round = p.round_tables(InteriorSpotKind::Drink, 4, AISLE);
    if round < 3 {
        round += p.round_tables(InteriorSpotKind::Drink, 3 - round, 1.0);
    }
    if round + p.tables(InteriorSpotKind::Drink, 6 - round.min(3), 1.6, AISLE) == 0
        && p.tables(InteriorSpotKind::Drink, 3, 1.2, AISLE_NARROW) == 0
    {
        p.tables(InteriorSpotKind::Drink, 2, 0.8, AISLE_NARROW);
    }
    p.aisle = AISLE_NARROW;
}

/// Thickness of a wall between rooms (m).
const PARTITION: f64 = 0.2;

/// An inn's kitchen in the back corner on `side` (+1: +a), walled off with
/// a doorway behind the counter: the range against the back wall, a
/// worktable, a shelf of crocks, a barrel; the counter before its wall
/// with the kegs behind it. False (and nothing placed) where it does not fit.
fn kitchen(p: &mut Planner, side: f64) -> bool {
    use InteriorFixtureKind as K;
    let (ha, hb) = (p.ha, p.hb);
    if ha < 3.4 || hb < 4.6 {
        return false;
    }
    let kd = (hb * 0.62).clamp(3.6, 4.6);
    let pb = hb - kd;
    let t = PARTITION;
    // A box from a0..a1 (either order) and b0..b1.
    let span = |x0: f64, x1: f64| ((x0 + x1) / 2.0, (x1 - x0).abs());
    for kw in [5.4, 4.6, 3.8] {
        let kw: f64 = kw;
        if kw > ha * 2.0 - 3.0 {
            continue;
        }
        let inner = side * (ha - kw);
        let outer = side * ha;
        let (f0, s0) = (p.fixtures.len(), p.spots.len());
        let mut ok = true;
        let mut wall = |p: &mut Planner, a0: f64, a1: f64, b0: f64, b1: f64| {
            let (a, w) = span(a0, a1);
            let (b, d) = span(b0, b1);
            let (w, d) = (w - 0.002, d - 0.002);
            if p.fits(a, b, w, d, 0.0, 0.0) {
                p.push(K::Partition, a, b, w, d, 9.0);
            } else {
                ok = false;
            }
        };
        // The side wall, then the front wall with the doorway near its inner end.
        let (d0, d1) = (inner + side * 0.6, inner + side * 1.9);
        wall(
            p,
            inner - side * t / 2.0,
            inner + side * t / 2.0,
            pb - t / 2.0,
            hb,
        );
        wall(p, inner + side * t / 2.0, d0, pb - t / 2.0, pb + t / 2.0);
        wall(p, d1, outer, pb - t / 2.0, pb + t / 2.0);
        p.batch = true;
        // The counter, with room behind it for the keeper and the kegs, and
        // a way round its outer end.
        let cw = (kw - 1.0 - 1.1).min(4.2);
        let ca = outer - side * (1.1 + cw / 2.0);
        let cb = pb - t / 2.0 - 1.7 - 0.3;
        ok &= p.add(K::Counter, ca, cb, cw, 0.6, 1.05, 0.0);
        p.spot(
            InteriorSpotKind::Serve,
            ca - side * cw * 0.2,
            cb + 0.75,
            FACE_NB,
        );
        p.spot(InteriorSpotKind::Drink, ca - cw / 4.0, cb - 0.75, FACE_B);
        p.spot(InteriorSpotKind::Drink, ca + cw / 4.0, cb - 0.75, FACE_B);
        p.serve_from = Some([ca, cb - 0.75]);
        let mut a = d1 + side * 0.5;
        while (outer - a) * side > 1.5 {
            p.add(K::Barrel, a, pb - t / 2.0 - 0.3, 0.55, 0.55, 0.9, 0.02);
            a += side * 0.7;
        }
        // In the kitchen: the range, the worktable, a shelf, a barrel.
        let mid = inner + side * kw / 2.0;
        // The range: an open fire under a hood, a pot over it, pans on the beam.
        if p.add(K::Hearth, mid, hb - 0.5, 2.0, 1.0, 1.5, 0.1) {
            p.spot(InteriorSpotKind::Cook, mid, hb - 1.6, FACE_B);
        }
        let tw = (kw - 2.0).clamp(1.2, 2.4);
        let tb = (pb + t / 2.0 + hb - 1.0) / 2.0;
        if p.add(K::Worktable, mid, tb, tw, 0.85, 0.9, 0.55) {
            p.spot(InteriorSpotKind::Cook, mid + side * 0.3, tb - 0.9, FACE_B);
        }
        p.add(
            K::Shelf,
            outer - side * 0.22,
            (pb + hb) / 2.0 + 0.3,
            0.42,
            1.6,
            1.9,
            0.0,
        );
        p.add(K::Sack, outer - side * 0.4, hb - 0.35, 0.55, 0.5, 0.75, 0.0);
        p.add(
            K::Sack,
            outer - side * 0.95,
            hb - 0.32,
            0.5,
            0.45,
            0.65,
            0.0,
        );
        p.add(
            K::Barrel,
            inner + side * 0.45,
            hb - 0.4,
            0.6,
            0.6,
            0.9,
            0.02,
        );
        p.add(
            K::Tub,
            outer - side * 0.45,
            pb + t / 2.0 + 0.45,
            0.7,
            0.6,
            0.55,
            0.0,
        );
        p.batch = false;
        if ok && p.all_reachable() {
            // Sacks slumped against the counter's end, where nobody walks through them.
            let end = ca - side * (cw / 2.0 + 0.3);
            p.add(K::Sack, end, cb + 0.02, 0.55, 0.5, 0.75, 0.0);
            p.add(K::Sack, end - side * 0.1, cb - 0.5, 0.5, 0.5, 0.65, 0.0);
            p.add(K::Sack, end - side * 0.55, cb - 0.2, 0.5, 0.45, 0.6, 0.0);
            return true;
        }
        p.fixtures.truncate(f0);
        p.spots.truncate(s0);
        p.serve_from = None;
    }
    false
}

fn corner_bed(p: &mut Planner, sides: [f64; 2]) {
    use InteriorFixtureKind as K;
    for s in sides {
        let ba = s * (p.ha - 0.5);
        let hb = p.hb;
        if !p.add(K::Bed, ba, hb - 1.05, 1.0, 2.0, 0.55, 0.1) {
            continue;
        }
        p.spot(InteriorSpotKind::Sleep, ba, hb - 1.05, FACE_NB);
        p.add(K::Chest, ba, hb - 2.5, 0.9, 0.5, 0.5, 0.1);
        break;
    }
}

fn smithy(p: &mut Planner, fa: f64, bed: bool) {
    use InteriorFixtureKind as K;
    let side = if fa < 0.0 { -1.0 } else { 1.0 };
    let (ha, hb) = (p.ha, p.hb);
    p.add(K::Anvil, fa, hb - 2.6, 0.4, 0.8, 0.8, 0.2);
    p.spot(
        InteriorSpotKind::Smith,
        fa - side * 0.75,
        hb - 2.6,
        if side > 0.0 { FACE_A } else { FACE_NA },
    );
    if p.add(K::Tub, fa + side * 1.2, hb - 2.6, 0.8, 0.8, 0.6, 0.3) {
        p.spot(InteriorSpotKind::Quench, fa + side * 1.2, hb - 3.4, FACE_B);
    }
    if p.add(K::Workbench, -side * (ha - 0.35), 0.0, 0.6, 2.0, 0.9, 0.3) {
        p.spot(
            InteriorSpotKind::Craft,
            -side * (ha - 1.1),
            0.0,
            if side > 0.0 { FACE_NA } else { FACE_A },
        );
    }
    p.add(
        K::Woodpile,
        side * (ha - 0.4),
        -hb + 2.2,
        0.7,
        1.4,
        0.8,
        0.2,
    );
    if bed {
        corner_bed(p, [-side, side]);
    }
}

fn bakery(p: &mut Planner, r: &mut Rng) {
    use InteriorFixtureKind as K;
    let side = if r.chance(0.5) { -1.0 } else { 1.0 };
    let (ha, hb) = (p.ha, p.hb);
    if p.add(K::Workbench, side * (ha - 0.4), 0.0, 0.7, 2.2, 0.9, 0.3) {
        p.spot(
            InteriorSpotKind::Bake,
            side * (ha - 1.2),
            0.0,
            if side > 0.0 { FACE_A } else { FACE_NA },
        );
    }
    p.add(K::Shelf, -side * (ha - 0.25), 0.4, 0.4, 2.0, 1.8, 0.2);
    p.add(K::Barrel, -side * (ha - 0.5), -hb + 2.3, 0.6, 0.6, 0.9, 0.1);
}

/// A shop's ground floor (a trade's house): a counter across the room
/// before the shelves, wares in barrels and chests, the keeper behind it.
fn shop(p: &mut Planner, r: &mut Rng) {
    use InteriorFixtureKind as K;
    let (ha, hb) = (p.ha, p.hb);
    let cw = (2.0 * ha - 1.6).clamp(1.4, 3.6);
    let cb = (hb - 2.2).max(-hb + 2.4);
    if p.add(K::Counter, 0.0, cb, cw, 0.6, 1.0, 0.0) {
        p.spot(InteriorSpotKind::Serve, 0.0, cb + 0.75, FACE_NB);
    }
    // Shelves along the back wall behind the keeper, and the side walls.
    let mut a = -ha + 0.7;
    while a < ha - 0.6 {
        p.add(K::Shelf, a, hb - 0.22, 1.1, 0.35, 2.1, 0.05);
        a += 1.2;
    }
    // The side walls lined with shelves from the door to the counter.
    for s in [-1.0, 1.0] {
        let mut b = -hb + 1.6;
        while b < cb - 1.0 {
            p.add(K::Shelf, s * (ha - 0.2), b, 0.35, 1.1, 2.0, 0.05);
            b += 1.25;
        }
    }
    // Wares on the floor before the counter: a display table in the
    // middle, barrels on one side, chests and a rack on the other.
    let mid = (-hb + 1.2 + cb - 0.8) / 2.0;
    if cb - (-hb) > 5.5 {
        p.add(K::Table, 0.0, mid, 1.6, 0.9, 0.8, 0.1);
    }
    let side = if r.chance(0.5) { -1.0 } else { 1.0 };
    for (i, (da, db)) in [(0.0, 0.0), (0.0, 0.7), (-0.65, 0.35)]
        .into_iter()
        .enumerate()
    {
        p.add(
            K::Barrel,
            side * (ha - 1.0 + da),
            -hb + 2.2 + db,
            0.6,
            0.6,
            0.9,
            if i == 0 { 0.1 } else { 0.05 },
        );
    }
    p.add(K::Chest, -side * (ha - 1.0), -hb + 2.3, 0.9, 0.5, 0.5, 0.1);
    p.add(K::Chest, -side * (ha - 1.0), -hb + 3.0, 0.9, 0.5, 0.5, 0.1);
    p.add(K::Rack, -side * (ha - 1.0), mid + 1.0, 0.4, 1.2, 1.6, 0.1);
}

/// An upper storey: beds against the walls (the inn's guest beds in a row).
fn bedroom(p: &mut Planner, r: &mut Rng, inn: bool) {
    use InteriorFixtureKind as K;
    let n = if inn {
        4
    } else if r.chance(0.5) {
        2
    } else {
        1
    };
    let mut put = 0;
    let (ha, hb) = (p.ha, p.hb);
    for b in [hb - 1.05, -hb + 1.05, 0.0] {
        for a in [ha - 0.55, -(ha - 0.55), ha - 1.75, -(ha - 1.75)] {
            if put >= n {
                break;
            }
            if !p.add(K::Bed, a, b, 1.0, 2.0, 0.55, 0.25) {
                continue;
            }
            put += 1;
            p.spot(
                InteriorSpotKind::Sleep,
                a,
                b,
                if b < 0.0 { FACE_B } else { FACE_NB },
            );
            let sgn = if b == 0.0 { 1.0 } else { b.signum() };
            p.add(K::Chest, a, b - sgn * 1.3, 0.9, 0.5, 0.5, 0.1);
        }
    }
    if !inn {
        let a = if r.chance(0.5) {
            ha - 0.22
        } else {
            -(ha - 0.22)
        };
        p.add(K::Shelf, a, 0.0, 0.35, 1.2, 1.7, 0.2);
    }
}

fn temple(p: &mut Planner) {
    use InteriorFixtureKind as K;
    // An altar (a basin on a plinth) at the back, benches in rows facing it.
    let (ha, hb) = (p.ha, p.hb);
    let ab = (hb - 1.6).max(0.6);
    p.add(K::Basin, 0.0, ab, 1.0, 1.0, 0.95, 0.4);
    p.spot(InteriorSpotKind::Tend, 0.0, ab - 1.0, FACE_B);
    // Columns of benches each side of a wide aisle, as many as the hall
    // holds, a walkway between the columns.
    for side in [-1.0, 1.0] {
        let mut c = 0;
        loop {
            let a = side * (1.6 + 0.95 + c as f64 * 2.6);
            if c > 0 && a.abs() + 0.95 > ha - 1.2 {
                break;
            }
            let a = if c == 0 {
                side * (1.6f64 + 0.95).min(ha - 1.0)
            } else {
                a
            };
            let mut b = -hb + 2.0;
            while b <= ab - 1.6 {
                if p.add(K::Bench, a, b, 1.9, 0.35, 0.45, 0.1) {
                    p.spot(
                        InteriorSpotKind::Pray,
                        a - side * 0.5,
                        b,
                        (ab - b).atan2(side * 0.5 - a),
                    );
                }
                b += 1.3;
            }
            c += 1;
        }
    }
    corner_bed(p, [-1.0, 1.0]);
}

fn home(p: &mut Planner, r: &mut Rng, work: bool) {
    use InteriorFixtureKind as K;
    let h = p
        .fixtures
        .iter()
        .find(|f| f.kind == BlockKind::Fix(K::Hearth))
        .map(|f| f.a);
    let side = match h {
        Some(a) if a < -0.3 => -1.0,
        Some(a) if a > 0.3 => 1.0,
        _ => {
            if r.chance(0.5) {
                -1.0
            } else {
                1.0
            }
        }
    };
    let (ha, hb) = (p.ha, p.hb);
    let ba = -side * (ha - 0.5);
    if p.add(K::Bed, ba, hb - 1.05, 1.0, 2.0, 0.55, 0.1) {
        p.spot(InteriorSpotKind::Sleep, ba, hb - 1.05, FACE_NB);
        p.add(K::Chest, ba, hb - 2.5, 0.9, 0.5, 0.5, 0.1);
    }
    if p.tables(InteriorSpotKind::Sit, 1, 1.2, 0.35) == 0 {
        p.tables(InteriorSpotKind::Sit, 1, 0.8, 0.25);
    }
    if work
        && p.add(
            K::Workbench,
            side * (ha - 0.35),
            -hb + 2.4,
            0.6,
            1.6,
            0.9,
            0.3,
        )
    {
        p.spot(
            InteriorSpotKind::Craft,
            side * (ha - 1.05),
            -hb + 2.4,
            if side > 0.0 { FACE_A } else { FACE_NA },
        );
    }
    p.add(
        K::Shelf,
        -side * (ha - 0.22),
        -hb + 2.0,
        0.35,
        1.2,
        1.7,
        0.1,
    );
}

/// A hall where fighting is taught: the practice post with its master's
/// place, weapon racks on the walls, a bench by the front wall.
fn hall(p: &mut Planner, bed: bool) {
    use InteriorFixtureKind as K;
    let (ha, hb) = (p.ha, p.hb);
    let mut floor: Vec<[f64; 2]> = vec![];
    let mut b = -hb + 1.4;
    while b < hb - 0.6 {
        let mut a = -ha + 0.6;
        while a < ha - 0.5 {
            floor.push([a, b]);
            a += 0.3;
        }
        b += 0.3;
    }
    floor.sort_by(|x, y| {
        x[0].hypot(x[1] - hb * 0.15)
            .total_cmp(&y[0].hypot(y[1] - hb * 0.15))
    });
    for [a, b] in floor {
        if !p.add(K::Pell, a, b, 0.5, 0.5, 1.75, 0.7) {
            continue;
        }
        let reach = p.reach();
        let side = if a > 0.0 { -1.0 } else { 1.0 };
        let at = [
            [side * 0.9, 0.5],
            [-side * 0.9, 0.5],
            [side * 0.9, -0.2],
            [-side * 0.9, -0.2],
            [0.0, 0.8],
        ]
        .into_iter()
        .find(|[da, db]| reach.at(a + da, b + db));
        if let Some([da, db]) = at {
            p.spot(InteriorSpotKind::Drill, a + da, b + db, FACE_NB);
            break;
        }
        p.fixtures.pop();
    }
    if bed {
        corner_bed(p, [-1.0, 1.0]);
    }
    let mut walls: Vec<[f64; 4]> = vec![];
    let mut t = hb - 1.0;
    while t >= -hb + 2.0 {
        for s in [-1.0, 1.0] {
            walls.push([s * (ha - 0.2), t, 0.3, 1.5]);
        }
        t -= 0.3;
    }
    let mut t = -ha + 1.0;
    while t <= ha - 1.0 {
        walls.push([t, hb - 0.2, 1.5, 0.3]);
        t += 0.3;
    }
    let mut racks = 0;
    for &[a, b, w, d] in &walls {
        if racks < 3 && p.add(K::Rack, a, b, w, d, 1.8, 0.6) {
            racks += 1;
        }
    }
    if racks == 0 {
        for &[a, b, w, d] in &walls {
            if p.add(K::Rack, a, b, w, d, 0.85, 0.4) {
                break;
            }
        }
    }
    for s in [-1.0, 1.0] {
        let a = s * (ha - 0.95);
        if p.add(K::Bench, a, -hb + 0.25, 1.4, 0.4, 0.45, 0.2) {
            p.spot(InteriorSpotKind::Sit, a - 0.35, -hb + 0.25, FACE_B);
            p.spot(InteriorSpotKind::Sit, a + 0.35, -hb + 0.25, FACE_B);
            break;
        }
    }
}

/// How a building's ground floor is laid out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InteriorUse {
    /// By the building's kind and trade.
    #[default]
    Own,
    /// A hall where fighting is taught (a game's guild house).
    Hall,
}

/// Plans `b`'s inside, every storey.
pub fn plan_interior(b: &TownBuilding, use_as: InteriorUse) -> InteriorPlan {
    let s = house_shape(b);
    let ha = (b.hu - WALL).max(1.6);
    let door = s.storeys[0]
        .walls
        .iter()
        .find(|w| w.id == super::building::WallSide::Front)
        .and_then(|w| w.opens.iter().find(|q| q.door).copied());
    let door_w = door.map_or(0.55, |q| (q.s1 - q.s0) / 2.0);
    let door_h = door.map_or(2.05, |q| q.t1 - FLOOR);
    let mut storeys: Vec<InteriorStorey> = vec![];
    let mut stairs: Vec<InteriorStair> = vec![];
    let mut fixtures: Vec<InteriorFixture> = vec![];
    let mut spots: Vec<InteriorSpot> = vec![];
    let mut routes: Vec<InteriorRoute> = vec![];
    let ring = spot_ring();
    for (k, st) in s.storeys.iter().enumerate() {
        let hb = ((st.back - st.front) / 2.0 - WALL).max(1.6);
        let cb = (st.front + st.back) / 2.0;
        let y = st.y0 + FLOOR;
        let height = (st.y1 - CEILING - y).max(2.3);
        let up = stairs.iter().find(|x| k > 0 && x.storey == k - 1).copied();
        let entry = match up {
            Some(u) => {
                let run = u.steps as f64 * u.tread + 0.5;
                [u.a + u.da * run, u.b + u.db * run - cb]
            }
            None => [0.0, -hb + 0.5],
        };
        let next = s.storeys.get(k + 1);
        let plan = |stair_first: bool| -> (Planner, Option<Flight>) {
            let mut r = Rng::new((b.seed ^ 0x1e7e).wrapping_add((k as u32).wrapping_mul(7919)));
            let mut p = Planner::new(ha, hb, k == 0, entry);
            p.see_windows(st, cb, st.y0 - y);
            if k == 0 {
                if let Some(_q) = door {
                    let leaves: &[f64] = if door_w > 0.8 { &[-1.0, 1.0] } else { &[-1.0] };
                    let lw = 2.0 * door_w / leaves.len() as f64;
                    for &sd in leaves {
                        p.push(
                            InteriorFixtureKind::Door,
                            sd * (door_w - 0.03),
                            -hb + lw / 2.0,
                            0.06,
                            lw,
                            door_h,
                        );
                    }
                }
            }
            if let Some(u) = &up {
                p.well(u, cb);
            } else if k == 0 {
                if let Some([a0, a1, b0, b1]) = b.ground_opening() {
                    p.push(
                        InteriorFixtureKind::Well,
                        (a0 + a1) * 0.5,
                        (b0 + b1) * 0.5 - cb,
                        a1 - a0,
                        b1 - b0,
                        0.,
                    );
                }
            }
            p.chimney(&s, b, k, cb);
            let mut stair: Option<Flight> = None;
            let climb = |p: &mut Planner, r: &mut Rng| -> Option<Flight> {
                let next = next?;
                let nb = (next.back - next.front) / 2.0 - WALL;
                let ncb = (next.front + next.back) / 2.0;
                let c = s.chimney;
                let top_ok = move |ta: f64, tb: f64| {
                    (tb + cb - ncb).abs() <= nb - 0.3
                        && !c.is_some_and(|c| (ta - c.a).abs() < 1.0 && (tb + cb - c.b).abs() < 1.1)
                };
                let sizes: &[[f64; 2]] = if b.kind == BuildingKind::Inn {
                    &[STAIR_WIDE, STAIR]
                } else {
                    &[STAIR]
                };
                p.stair(r, sizes, next.y0 - st.y0, &top_ok)
            };
            if stair_first {
                stair = climb(&mut p, &mut r);
            }
            if k == 0 {
                match b.kind {
                    BuildingKind::Inn => tavern(&mut p),
                    BuildingKind::Smithy => {
                        let fa = s.chimney.map_or(1.2, |c| c.a);
                        smithy(&mut p, fa, next.is_none())
                    }
                    BuildingKind::Bakery => bakery(&mut p, &mut r),
                    BuildingKind::Temple => temple(&mut p),
                    BuildingKind::Barn | BuildingKind::Stable => {}
                    _ => {
                        if use_as == InteriorUse::Hall {
                            hall(&mut p, next.is_none())
                        } else if !b.trade.is_empty()
                            && b.kind != BuildingKind::Workshop
                            && b.kind != BuildingKind::Mill
                        {
                            shop(&mut p, &mut r)
                        } else {
                            home(
                                &mut p,
                                &mut r,
                                b.kind == BuildingKind::Workshop || b.kind == BuildingKind::Mill,
                            )
                        }
                    }
                }
            } else {
                bedroom(&mut p, &mut r, b.kind == BuildingKind::Inn);
            }
            if !stair_first {
                stair = climb(&mut p, &mut r);
            }
            if k == 0 && b.kind == BuildingKind::Inn {
                tavern_tables(&mut p);
            }
            (p, stair)
        };
        let mut tried = plan(!(k == 0 && b.kind == BuildingKind::Inn));
        if next.is_some() && tried.1.is_none() {
            tried = plan(true);
        }
        let (p, stair) = tried;
        if let Some(sf) = stair {
            stairs.push(InteriorStair {
                storey: k,
                b: sf.b + cb,
                ..sf
            });
        }
        storeys.push(InteriorStorey {
            y,
            height,
            a0: -ha,
            a1: ha,
            b0: cb - hb,
            b1: cb + hb,
            entry: [entry[0], entry[1] + cb],
        });
        let reach = p.reach();
        for f in &p.fixtures {
            if let BlockKind::Fix(kind) = f.kind {
                fixtures.push(InteriorFixture {
                    kind,
                    storey: k,
                    a: f.a,
                    b: f.b + cb,
                    w: f.w,
                    d: f.d,
                    h: f.h,
                });
            }
        }
        let first = spots.len();
        for sp in &p.spots {
            if ring.iter().any(|[da, db]| reach.at(sp.a + da, sp.b + db)) {
                spots.push(InteriorSpot {
                    kind: sp.kind,
                    storey: k,
                    a: sp.a,
                    b: sp.b + cb,
                    yaw: sp.yaw,
                    pair: None,
                });
            }
        }
        // Game seats in twos: the pair, or neither.
        let games: Vec<usize> = (first..spots.len())
            .filter(|&i| spots[i].kind == InteriorSpotKind::Game)
            .collect();
        if games.len() == 2 {
            spots[games[0]].pair = Some(games[1]);
            spots[games[1]].pair = Some(games[0]);
        } else {
            for i in games {
                spots[i].kind = InteriorSpotKind::Drink;
            }
        }
        // The server's ways from the counter to each table.
        if let Some(from) = p.serve_from {
            for f in &p.fixtures {
                if !matches!(
                    f.kind,
                    BlockKind::Fix(InteriorFixtureKind::Table)
                        | BlockKind::Fix(InteriorFixtureKind::RoundTable)
                ) {
                    continue;
                }
                if let Some(pts) = reach.route(from, [f.a, f.b], f.w.max(f.d) / 2.0 + 0.9) {
                    routes.push(InteriorRoute {
                        kind: InteriorRouteKind::Carry,
                        storey: k,
                        points: pts.into_iter().map(|[a, bb]| [a, bb + cb]).collect(),
                    });
                }
            }
        }
    }
    let g = storeys[0];
    let mut plan = InteriorPlan {
        building: b.id,
        ha,
        hb: g.b1,
        height: g.height,
        door_w,
        door_h,
        stone_floor: matches!(
            b.kind,
            BuildingKind::Smithy
                | BuildingKind::Temple
                | BuildingKind::Bakery
                | BuildingKind::Stable
                | BuildingKind::Barn
        ) || b.kind == BuildingKind::Inn,
        storeys,
        stairs,
        fixtures,
        spots,
        routes,
        ruin: None,
    };
    if let Some(r) = b.style.ruin {
        ruin::fall_in(&mut plan, r);
    }
    plan
}

// ------------------------------------------------------------------ mesh

/// Inside colours.
const LIME: Rgb = [236, 228, 210];
const SOOT: Rgb = [150, 140, 128];
/// Interior wood tints over the dark oak texture.
/// Interior wood: old oak, darkened by smoke and hands (the oak layer is
/// lifted by `oak_tint`, so these sit low).
pub(super) const TIMBER: Rgb = [92, 78, 66];
pub(super) const DARK: Rgb = [48, 40, 35];
const PANE: Rgb = [208, 220, 214];
const LIGHT_WOOD: Rgb = [150, 128, 104];
pub(super) const IRON: Rgb = [70, 70, 74];
const STEEL: Rgb = [150, 152, 158];
const SHIELD: Rgb = [150, 50, 36];
pub(super) const LINEN: Rgb = [214, 204, 180];
const ALTAR_CLOTH: Rgb = [128, 34, 30];
const BANNER: [Rgb; 3] = [[168, 44, 36], [52, 74, 140], [74, 108, 58]];
const GOLD: Rgb = [230, 186, 90];
const HERBS: [Rgb; 4] = [[92, 110, 58], [124, 116, 62], [150, 120, 70], [84, 92, 60]];
const STONE: Rgb = [196, 188, 176];
/// A blanket on a bed: madder, woad or undyed wool.
const BLANKETS: [Rgb; 3] = [[150, 64, 48], [70, 86, 120], [176, 160, 132]];

/// [`rect_minus`] for timbers: without the slivers a hole leaves beside it.
fn timber_minus(r: Rect, holes: &[Rect]) -> Vec<Rect> {
    let mut out = rect_minus(r, holes);
    out.retain(|q| q.a1 - q.a0 > 0.03 && q.b1 - q.b0 > 0.03);
    out
}

/// A rectangle less some holes in it, as rectangles.
fn rect_minus(r: Rect, holes: &[Rect]) -> Vec<Rect> {
    let mut out = vec![r];
    for h in holes {
        let mut next = vec![];
        for q in out {
            if h.a1 <= q.a0 || h.a0 >= q.a1 || h.b1 <= q.b0 || h.b0 >= q.b1 {
                next.push(q);
                continue;
            }
            let b0 = q.b0.max(h.b0);
            let b1 = q.b1.min(h.b1);
            if b0 > q.b0 {
                next.push(Rect { b1: b0, ..q });
            }
            if b1 < q.b1 {
                next.push(Rect { b0: b1, ..q });
            }
            if h.a0 > q.a0 {
                next.push(Rect {
                    a0: q.a0,
                    a1: q.a0.max(h.a0),
                    b0,
                    b1,
                });
            }
            if h.a1 < q.a1 {
                next.push(Rect {
                    a0: q.a1.min(h.a1),
                    a1: q.a1,
                    b0,
                    b1,
                });
            }
        }
        out = next;
    }
    out.retain(|q| q.a1 - q.a0 > 1e-3 && q.b1 - q.b0 > 1e-3);
    out
}

/// Render and collision plinths have different outer margins, but the
/// passage through both must line up with the well in the floor.
pub(super) fn plinth_parts(
    b: &TownBuilding,
    margin: f64,
    opening: Option<[f64; 4]>,
    mut emit: impl FnMut(f64, f64, f64, f64),
) {
    let (a, depth) = (b.hu + margin, b.hv + margin);
    if let Some([a0, a1, b0, b1]) = opening {
        let footprint = Rect {
            a0: -a,
            a1: a,
            b0: -depth,
            b1: depth,
        };
        for part in rect_minus(footprint, &[Rect { a0, a1, b0, b1 }]) {
            emit(part.a0, part.a1, part.b0, part.b1);
        }
    } else {
        emit(-a, a, -depth, depth);
    }
}

/// The holes in a storey's floor: a stair's well, or where a fallen roof broke it.
fn well_rects(plan: &InteriorPlan, storey: usize) -> Vec<Rect> {
    plan.fixtures
        .iter()
        .filter(|f| {
            matches!(
                f.kind,
                InteriorFixtureKind::Well | InteriorFixtureKind::Fallen
            ) && f.storey == storey
        })
        .map(|f| Rect {
            a0: f.a - f.w / 2.0,
            a1: f.a + f.w / 2.0,
            b0: f.b - f.d / 2.0,
            b1: f.b + f.d / 2.0,
        })
        .collect()
}

/// The holes in a storey's ceiling: the wells of the floor above, and on
/// the top storey where the roof fell in.
fn ceiling_holes(plan: &InteriorPlan, storey: usize) -> Vec<Rect> {
    let mut out = well_rects(plan, storey + 1);
    if storey + 1 == plan.storeys.len() {
        out.extend(ruin::roof_hole(plan));
    }
    out
}

/// Splits a..b at about `step` metres (and at `cuts` inside it).
fn splits(a: f64, b: f64, step: f64, cuts: &[f64]) -> Vec<f64> {
    let n = ((b - a) / step).round().max(1.0) as usize;
    let mut out = vec![a, b];
    out.extend(
        cuts.iter()
            .copied()
            .filter(|&c| c > a + 1e-3 && c < b - 1e-3),
    );
    for i in 1..n {
        out.push(a + (b - a) * i as f64 / n as f64);
    }
    let mut out: Vec<f64> = out.into_iter().map(|v| (v * 1e4).round() / 1e4).collect();
    out.sort_by(f64::total_cmp);
    out.dedup();
    out
}

/// A horizontal rectangle at height y as quads of about a metre.
#[cfg_attr(test, track_caller)]
fn grid_quad(o: &mut Out, q: Rect, y: f64, up: bool, m: BuildingMat, c: Rgb) {
    let a = splits(q.a0, q.a1, 1.2, &[]);
    let b = splits(q.b0, q.b1, 1.2, &[]);
    let n = [0.0, if up { 1.0 } else { -1.0 }, 0.0];
    for i in 0..a.len() - 1 {
        for j in 0..b.len() - 1 {
            o.quad(
                [
                    [a[i], y, b[j]],
                    [a[i + 1], y, b[j]],
                    [a[i + 1], y, b[j + 1]],
                    [a[i], y, b[j + 1]],
                ],
                n,
                [
                    [a[i], b[j]],
                    [a[i + 1], b[j]],
                    [a[i + 1], b[j + 1]],
                    [a[i], b[j + 1]],
                ],
                m,
                c,
            );
        }
    }
}

/// One wall's inner face on one storey, with holes where its openings are,
/// their reveals, sills and the panes seen from inside.
#[allow(clippy::too_many_arguments)]
fn inner_wall(
    o: &mut Out,
    w: &super::building::HouseWall,
    y0: f64,
    h: f64,
    room: Rect,
    m: BuildingMat,
    c: Rgb,
) {
    let (a0, b0, a1, b1) = (w.a0, w.b0, w.a1, w.b1);
    let len = (a1 - a0).hypot(b1 - b0);
    let (da, db) = ((a1 - a0) / len, (b1 - b0) / len);
    let (na, nb) = (db, -da);
    let p = |s: f64, t: f64, d: f64| -> V3 { [a0 + da * s + na * d, t, b0 + db * s + nb * d] };
    let n = [-na, 0.0, -nb];
    let s_of = |a: f64, b: f64| (a - a0) * da + (b - b0) * db;
    let ends = [
        s_of(room.a0, room.b0),
        s_of(room.a1, room.b0),
        s_of(room.a1, room.b1),
        s_of(room.a0, room.b1),
    ];
    let s0 = ends.iter().copied().fold(f64::MAX, f64::min).max(0.0);
    let s1 = ends.iter().copied().fold(f64::MIN, f64::max).min(len);
    struct Hole {
        s0: f64,
        s1: f64,
        t0: f64,
        t1: f64,
        door: bool,
    }
    let holes: Vec<Hole> = w
        .opens
        .iter()
        .map(|q| Hole {
            s0: q.s0,
            s1: q.s1,
            t0: (q.t0 + y0).max(0.0),
            t1: (q.t1 + y0).min(h),
            door: q.door,
        })
        .filter(|q| q.t1 > q.t0 + 0.05 && q.s1 > s0 && q.s0 < s1)
        .collect();
    let scuts: Vec<f64> = holes.iter().flat_map(|q| [q.s0, q.s1]).collect();
    let tcuts: Vec<f64> = holes.iter().flat_map(|q| [q.t0, q.t1]).collect();
    // Fine enough for the grime to show (see `grime`: it shades by vertex).
    let ss = splits(s0, s1, 0.6, &scuts);
    let ts = splits(0.0, h, 0.6, &tcuts);
    for i in 0..ss.len() - 1 {
        for j in 0..ts.len() - 1 {
            let (sm, tm) = ((ss[i] + ss[i + 1]) / 2.0, (ts[j] + ts[j + 1]) / 2.0);
            if holes
                .iter()
                .any(|q| sm > q.s0 && sm < q.s1 && tm > q.t0 && tm < q.t1)
            {
                continue;
            }
            // Smoke-dark toward the ceiling: the top band of lime wash takes soot.
            // (Each corner by its own height: one shade a strip drew bands.)
            let k = |t: f64| 1.0 - 0.45 * (t / h).powi(2);
            let tint = |t: f64| super::building::shade_rgb(c, k(t));
            let pts = [
                p(ss[i], ts[j], -WALL),
                p(ss[i + 1], ts[j], -WALL),
                p(ss[i + 1], ts[j + 1], -WALL),
                p(ss[i], ts[j + 1], -WALL),
            ];
            o.quad(
                pts,
                n,
                [
                    [ss[i], ts[j]],
                    [ss[i + 1], ts[j]],
                    [ss[i + 1], ts[j + 1]],
                    [ss[i], ts[j + 1]],
                ],
                m,
                c,
            );
            let corners = o.m.tint.len() - 4;
            let (low, high) = (tint(ts[j]), tint(ts[j + 1]));
            o.m.tint[corners..].copy_from_slice(&[low, low, high, high]);
        }
    }
    for q in &holes {
        let back = if q.door { 0.12 } else { 0.16 };
        let d = WALL - back;
        let qq = |s: f64, t: f64, e: f64| p(s, t, -WALL + e);
        o.quad(
            [
                qq(q.s0, q.t0, 0.0),
                qq(q.s0, q.t1, 0.0),
                qq(q.s0, q.t1, d),
                qq(q.s0, q.t0, d),
            ],
            [da, 0.0, db],
            [[0.0, q.t0], [0.0, q.t1], [d, q.t1], [d, q.t0]],
            m,
            c,
        );
        o.quad(
            [
                qq(q.s1, q.t0, 0.0),
                qq(q.s1, q.t1, 0.0),
                qq(q.s1, q.t1, d),
                qq(q.s1, q.t0, d),
            ],
            [-da, 0.0, -db],
            [[0.0, q.t0], [0.0, q.t1], [d, q.t1], [d, q.t0]],
            m,
            c,
        );
        o.quad(
            [
                qq(q.s0, q.t1, 0.0),
                qq(q.s1, q.t1, 0.0),
                qq(q.s1, q.t1, d),
                qq(q.s0, q.t1, d),
            ],
            [0.0, -1.0, 0.0],
            [[q.s0, 0.0], [q.s1, 0.0], [q.s1, d], [q.s0, d]],
            m,
            c,
        );
        if !q.door {
            o.quad(
                [
                    qq(q.s0, q.t0, 0.0),
                    qq(q.s1, q.t0, 0.0),
                    qq(q.s1, q.t0, d),
                    qq(q.s0, q.t0, d),
                ],
                [0.0, 1.0, 0.0],
                [[q.s0, 0.0], [q.s1, 0.0], [q.s1, d], [q.s0, d]],
                BuildingMat::Oak,
                TIMBER,
            );
            o.quad(
                [
                    qq(q.s0, q.t0, d),
                    qq(q.s1, q.t0, d),
                    qq(q.s1, q.t1, d),
                    qq(q.s0, q.t1, d),
                ],
                n,
                [[q.s0, q.t0], [q.s1, q.t0], [q.s1, q.t1], [q.s0, q.t1]],
                BuildingMat::Glass,
                PANE,
            );
            // The joinery: a frame round the pane, a mullion and a transom
            // before it, and a sill board with a nosing into the room.
            let mut bar = |sa: f64, sb: f64, ta: f64, tb: f64, ea: f64, eb: f64, c: Rgb| {
                let m = BuildingMat::Oak;
                let uv =
                    |u0: f64, u1: f64, v0: f64, v1: f64| [[u0, v0], [u1, v0], [u1, v1], [u0, v1]];
                o.quad(
                    [
                        qq(sa, ta, ea),
                        qq(sb, ta, ea),
                        qq(sb, tb, ea),
                        qq(sa, tb, ea),
                    ],
                    n,
                    uv(sa, sb, ta, tb),
                    m,
                    c,
                );
                o.quad(
                    [
                        qq(sa, ta, ea),
                        qq(sa, tb, ea),
                        qq(sa, tb, eb),
                        qq(sa, ta, eb),
                    ],
                    [-da, 0.0, -db],
                    uv(ea, eb, ta, tb),
                    m,
                    c,
                );
                o.quad(
                    [
                        qq(sb, ta, ea),
                        qq(sb, tb, ea),
                        qq(sb, tb, eb),
                        qq(sb, ta, eb),
                    ],
                    [da, 0.0, db],
                    uv(ea, eb, ta, tb),
                    m,
                    c,
                );
                o.quad(
                    [
                        qq(sa, tb, ea),
                        qq(sb, tb, ea),
                        qq(sb, tb, eb),
                        qq(sa, tb, eb),
                    ],
                    [0.0, 1.0, 0.0],
                    uv(sa, sb, ea, eb),
                    m,
                    c,
                );
                o.quad(
                    [
                        qq(sa, ta, ea),
                        qq(sb, ta, ea),
                        qq(sb, ta, eb),
                        qq(sa, ta, eb),
                    ],
                    [0.0, -1.0, 0.0],
                    uv(sa, sb, ea, eb),
                    m,
                    c,
                );
                // Its back, for who looks in from the street: the pane is
                // no hindrance there, and a bar without a back is a sliver.
                if eb >= d {
                    o.quad(
                        [
                            qq(sa, ta, eb),
                            qq(sb, ta, eb),
                            qq(sb, tb, eb),
                            qq(sa, tb, eb),
                        ],
                        n.map(|v| -v),
                        uv(sa, sb, ta, tb),
                        m,
                        c,
                    );
                }
            };
            let (fw, fd) = (0.07, 0.05);
            bar(q.s0, q.s0 + fw, q.t0, q.t1, d - fd, d, TIMBER);
            bar(q.s1 - fw, q.s1, q.t0, q.t1, d - fd, d, TIMBER);
            bar(q.s0 + fw, q.s1 - fw, q.t1 - fw, q.t1, d - fd, d, TIMBER);
            bar(q.s0 + fw, q.s1 - fw, q.t0, q.t0 + fw, d - fd, d, TIMBER);
            let (sm, tt) = ((q.s0 + q.s1) / 2.0, q.t0 + (q.t1 - q.t0) * 0.62);
            if q.s1 - q.s0 > 0.7 {
                bar(
                    sm - 0.04,
                    sm + 0.04,
                    q.t0 + fw,
                    q.t1 - fw,
                    d - 0.04,
                    d,
                    TIMBER,
                );
            }
            if q.t1 - q.t0 > 1.0 {
                bar(
                    q.s0 + fw,
                    q.s1 - fw,
                    tt - 0.025,
                    tt + 0.025,
                    d - 0.04,
                    d,
                    TIMBER,
                );
            }
            if q.t0 > 0.3 {
                bar(
                    q.s0 - 0.08,
                    q.s1 + 0.08,
                    q.t0 - 0.05,
                    q.t0 + 0.005,
                    -0.07,
                    0.01,
                    DARK,
                );
            }
        }
    }
}

/// A number in 0..1 that changes smoothly through space (blotches).
fn blotch(p: [f64; 3], seed: u32) -> f64 {
    let cell = |i: i64, j: i64, k: i64| {
        let h = (i as u32).wrapping_mul(73_856_093)
            ^ (j as u32).wrapping_mul(19_349_663)
            ^ (k as u32).wrapping_mul(83_492_791);
        super::building::wobble(h, seed) * 0.5 + 0.5
    };
    let f = p.map(f64::floor);
    let [i, j, k] = f.map(|v| v as i64);
    let t = [p[0] - f[0], p[1] - f[1], p[2] - f[2]].map(crate::ease::s_curve::<f64>);
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let mut ys = [0.0; 2];
    for (dk, y) in ys.iter_mut().enumerate() {
        let dk = dk as i64;
        let x0 = lerp(cell(i, j, k + dk), cell(i + 1, j, k + dk), t[0]);
        let x1 = lerp(cell(i, j + 1, k + dk), cell(i + 1, j + 1, k + dk), t[0]);
        *y = lerp(x0, x1, t[1]);
    }
    lerp(ys[0], ys[1], t[2])
}

/// Years of use on a storey's lime wash and ceiling: blotches, a dirty
/// foot where boots and brooms reach, and soot above and around every fire
/// (`fires`: where each burns, in the storey's frame). `amount` 1 is an inn.
fn grime(
    m: &mut BuildingMesh,
    b: &TownBuilding,
    origin: [f64; 3],
    st: &InteriorStorey,
    fires: &[[f64; 3]],
    amount: f64,
) {
    let (ux, uz) = (b.angle.cos(), b.angle.sin());
    for i in 0..m.position.len() {
        let plaster = m.mat[i] == BuildingMat::Plaster;
        let p = m.position[i];
        let y = p[1] as f64 + origin[1] - b.floor_y - st.y;
        // The boards, joists and beams overhead.
        let ceiling = m.mat[i] == BuildingMat::Oak && y > st.height - BEAM_DROP - 0.05;
        if !plaster && !ceiling {
            continue;
        }
        let dx = p[0] as f64 + origin[0] - b.cx;
        let dz = p[2] as f64 + origin[2] - b.cz;
        let a = dx * ux + dz * uz;
        let bb = dx * b.vx + dz * b.vz;
        // Soot: densest straight above the fire, spreading under the ceiling.
        let mut soot: f64 = 0.0;
        for f in fires {
            let d = flat::dist([a, bb], [f[0], f[1]]);
            let up = ((y - f[2]) / (st.height - f[2]).max(0.5)).clamp(0.0, 1.0);
            let reach = 1.6 + 3.0 * up;
            soot = soot.max((-(d / reach).powi(2)).exp() * (0.25 + 0.75 * up));
        }
        let mut k = 1.0 - 0.5 * amount * soot;
        if ceiling {
            // Years of smoke and lamp soot darken the whole ceiling.
            k *= 1.0 - 0.4 * amount;
        }
        if plaster {
            let big = blotch([a * 0.55, y * 0.7, bb * 0.55], b.seed ^ 0x9a1e);
            let small = blotch([a * 1.9, y * 2.3, bb * 1.9], b.seed ^ 0x51c3);
            // Patches, not a haze: the wash is worn through in places.
            let patch = |v: f64, lo: f64, hi: f64| crate::ease::smoothstep(lo, hi, v);
            k *= 1.0 - amount * (0.4 * patch(big, 0.35, 0.75) + 0.14 * patch(small, 0.3, 0.8));
            // A dirty foot where boots and brooms reach, a damp line above it.
            k *= 1.0 - 0.32 * amount * (1.0 - y / 0.9).clamp(0.0, 1.0).powf(0.7);
        }
        let c = super::building::shade_rgb(m.tint[i], k);
        // Soot is grey, not only dark: it takes the wash's warmth away.
        let g = (c[0] as f64 + c[1] as f64 + c[2] as f64) / 3.0;
        let w = (0.6 * amount * soot).min(0.8);
        m.tint[i] = c.map(|v| (v as f64 + (g - v as f64) * w).round() as u8);
    }
}

/// The open fireplaces that may stand in `b`: width, depth and height (m),
/// the widest first. An inn's (or a hall's) is one to stand in front of in a
/// crowd; a home's is smaller.
fn hearth_sizes(b: &TownBuilding) -> &'static [(f64, f64, f64)] {
    if matches!(b.kind, BuildingKind::Inn) || b.trade == "ruler" || b.trade == "guild" {
        &[(3.2, 1.25, 2.0), (2.6, 1.1, 1.8), (1.5, 0.9, 1.3)]
    } else {
        &[(1.6, 1.0, 1.6), (1.5, 0.9, 1.3)]
    }
}

/// How wide `b`'s fireplace may be (m): no window stands in its place.
pub(super) fn widest_hearth(b: &TownBuilding) -> f64 {
    hearth_sizes(b)[0].0
}

/// Half the width and depth of the chimney breast over a hearth, forge or oven.
fn breast_half(f: &InteriorFixture) -> [f64; 2] {
    [
        (f.w / 2.0).min(if f.w > f.d { 0.6 } else { 0.35 }),
        (f.d / 2.0).min(if f.d > f.w { 0.6 } else { 0.35 }),
    ]
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(test, track_caller)]
fn bx(o: &mut Out, a0: f64, a1: f64, y0: f64, y1: f64, b0: f64, b1: f64, m: BuildingMat, c: Rgb) {
    o.cube(a0, a1, y0, y1, b0, b1, m, c, false);
}

/// [`bx`] that ends at the ceiling: no top.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(test, track_caller)]
fn bx_to_ceiling(
    o: &mut Out,
    a0: f64,
    a1: f64,
    y0: f64,
    y1: f64,
    b0: f64,
    b1: f64,
    m: BuildingMat,
    c: Rgb,
) {
    o.cube_to_ceiling(a0, a1, y0, y1, b0, b1, m, c, false);
}

/// A turned shape round the upright axis at (a, b): rings of (radius, height
/// over `y`) from the foot up, smooth-shaded, open at both ends unless the
/// first or last radius is 0.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(test, track_caller)]
pub(super) fn lathe(
    o: &mut Out,
    a: f64,
    b: f64,
    y: f64,
    rings: &[(f64, f64)],
    sides: usize,
    m: BuildingMat,
    c: Rgb,
) {
    // How far along the outline each ring lies: turned wood has its grain
    // that way, from the foot up.
    let mut run = 0.0;
    let from = super::building::wobble(
        (a * 40.0) as i32 as u32 ^ ((b * 40.0) as i32 as u32) << 9,
        77,
    );
    for w in rings.windows(2) {
        let ((r0, y0), (r1, y1)) = (w[0], w[1]);
        // The wall's slope gives the normal's lean.
        let lean = (r0 - r1).atan2(y1 - y0);
        let (ny, nr) = (lean.sin(), lean.cos());
        let end = run + (r1 - r0).hypot(y1 - y0);
        let ring = |r: f64, yy: f64, s: f64| -> Vec<(V3, V3, [f64; 2])> {
            (0..=sides)
                .map(|i| {
                    let t = i as f64 / sides as f64 * 2.0 * PI;
                    let uv = if m == BuildingMat::Oak {
                        [from * 5.0 + s, from * 3.0 + t * r0.max(r1)]
                    } else {
                        [t * r, yy]
                    };
                    (
                        [a + t.cos() * r, y + yy, b + t.sin() * r],
                        [t.cos() * nr, ny, t.sin() * nr],
                        uv,
                    )
                })
                .collect()
        };
        o.net(&[ring(r0, y0, run), ring(r1, y1, end)], m, c);
        run = end;
    }
    // A lid on top (the rim's inside reads as the vessel's mouth).
    if let Some(&(r, yy)) = rings.last() {
        if r > 0.0 {
            let ring = |r: f64, yy: f64| -> Vec<(V3, V3, [f64; 2])> {
                (0..=sides)
                    .map(|i| {
                        let t = i as f64 / sides as f64 * 2.0 * PI;
                        let (x, z) = (t.cos() * r, t.sin() * r);
                        ([a + x, y + yy, b + z], [0.0, 1.0, 0.0], [x, z])
                    })
                    .collect()
            };
            o.net(&[ring(r, yy), ring(0.0, yy - 0.01)], m, shade_rgb(c, 0.45));
        }
    }
}

/// The material and tint of a metal: iron is dark as forged, brighter ones
/// (steel, copper, pewter) take their colour on the smooth pale layer.
pub(super) fn metal(c: Rgb) -> (BuildingMat, Rgb) {
    if c.iter().map(|&v| v as u32).sum::<u32>() < 270 {
        (BuildingMat::Iron, c)
    } else {
        (BuildingMat::Plaster, c)
    }
}

/// A bed: turned posts, boards round a straw mattress, a pillow and a
/// woollen blanket turned down at the head.
fn bed(o: &mut Out, f: &InteriorFixture, seed: u32, dress: bool) {
    let long_b = f.d > f.w;
    let (long, wide) = if long_b { (f.d, f.w) } else { (f.w, f.d) };
    // The head is against the wall it stands nearest to.
    let head = if long_b { f.b > 0.0 } else { f.a > 0.0 };
    let sign = if head { 1.0 } else { -1.0 };
    // (l: from the middle toward the head; s: across)
    let put = |o: &mut Out, l: [f64; 2], y: [f64; 2], s: [f64; 2], c: Rgb| {
        let (l0, l1) = (l[0] * sign, l[1] * sign);
        let (l0, l1) = (l0.min(l1), l0.max(l1));
        if long_b {
            bx(
                o,
                f.a + s[0],
                f.a + s[1],
                y[0],
                y[1],
                f.b + l0,
                f.b + l1,
                BuildingMat::Oak,
                c,
            );
        } else {
            bx(
                o,
                f.a + l0,
                f.a + l1,
                y[0],
                y[1],
                f.b + s[0],
                f.b + s[1],
                BuildingMat::Oak,
                c,
            );
        }
    };
    let (hl, hs) = (long / 2.0, wide / 2.0);
    let post = 0.04;
    for (l, top) in [(hl, f.h + 0.45), (-hl, f.h + 0.12)] {
        let l = if l > 0.0 {
            [l - 2.0 * post, l]
        } else {
            [l, l + 2.0 * post]
        };
        for s in [[-hs, -hs + 2.0 * post], [hs - 2.0 * post, hs]] {
            put(o, l, [0.0, top], s, DARK);
        }
        // The boards between the posts.
        let m = (l[0] + l[1]) / 2.0;
        let n = if top > f.h + 0.3 { 3 } else { 2 };
        for i in 0..n {
            let y = 0.18 + (top - 0.24) * i as f64 / n as f64;
            let y1 = 0.18 + (top - 0.24) * (i + 1) as f64 / n as f64 - 0.006;
            let tone = 1.0 + 0.12 * super::building::wobble(i as u32 + n as u32 * 5, seed);
            put(
                o,
                [m - 0.016, m + 0.016],
                [y, y1],
                [-hs + 2.0 * post, hs - 2.0 * post],
                shade_rgb(TIMBER, tone),
            );
        }
    }
    let within = [-hl + 2.0 * post, hl - 2.0 * post];
    for s in [[-hs + 0.02, -hs + 0.05], [hs - 0.05, hs - 0.02]] {
        put(o, within, [0.2, 0.36], s, TIMBER);
    }
    if !dress {
        bx(
            o,
            f.a - f.w / 2.0 + 0.05,
            f.a + f.w / 2.0 - 0.05,
            0.3,
            f.h,
            f.b - f.d / 2.0 + 0.05,
            f.b + f.d / 2.0 - 0.05,
            BuildingMat::Cloth,
            LINEN,
        );
        return;
    }
    let cloth = BuildingMat::Cloth;
    let mut lay = |l: f64, hl: f64, y: f64, hy: f64, hs: f64, sq: f64, k: u32, c: Rgb| {
        let (at, half) = if long_b {
            ([f.a, y, f.b + l * sign], [hs, hy, hl])
        } else {
            ([f.a + l * sign, y, f.b], [hl, hy, hs])
        };
        wares::soft(o, at, half, sq, 0.02, seed ^ k, cloth, c);
    };
    let (ml, ms) = (hl - 2.0 * post, hs - 0.052);
    let top = f.h;
    lay(
        0.0,
        ml,
        (0.24 + top) / 2.0,
        (top - 0.24) / 2.0,
        ms,
        0.9,
        1,
        shade_rgb(LINEN, 0.92),
    );
    lay(
        ml - 0.2,
        0.17,
        top + 0.055,
        0.075,
        ms * 0.82,
        0.55,
        2,
        LINEN,
    );
    let w = super::building::wobble(3, seed ^ (f.a * 97.0) as i32 as u32);
    let c = BLANKETS[((w + 1.0) * 1.49) as usize % 3];
    let reach = ml * 2.0 - 0.52;
    lay(
        -ml + reach / 2.0,
        reach / 2.0,
        top - 0.02,
        0.055,
        ms + 0.012,
        0.9,
        3,
        c,
    );
    // The sheet turned back over the blanket.
    lay(
        -ml + reach,
        0.09,
        top + 0.012,
        0.04,
        ms + 0.018,
        0.8,
        4,
        LINEN,
    );
}

/// What stands on a board: tankards, jugs, plates, bowls, a candle.
#[derive(Clone, Copy)]
enum Ware {
    Tankard,
    Jug,
    Plate,
    Bowl,
    Candle,
    Loaf,
}

pub(super) const CLAY: Rgb = [168, 104, 70];
const PEWTER: Rgb = [132, 130, 126];
const WAX: Rgb = [238, 228, 198];

fn ware(o: &mut Out, w: Ware, a: f64, b: f64, y: f64, c: Rgb) {
    match w {
        Ware::Tankard => {
            lathe(
                o,
                a,
                b,
                y,
                &[(0.0, 0.0), (0.048, 0.0), (0.044, 0.13), (0.047, 0.14)],
                10,
                BuildingMat::Plaster,
                c,
            );
            wares::handle(
                o,
                [a, y, b],
                a * 53.0 + b * 31.0,
                (0.044, 0.025),
                (0.044, 0.115),
                0.034,
                0.006,
                BuildingMat::Plaster,
                c,
            );
        }
        Ware::Jug => wares::jug(o, [a, y, b], 0.082, 0.26, a * 37.0 + b * 19.0, c),
        Ware::Plate => lathe(
            o,
            a,
            b,
            y,
            &[(0.0, 0.0), (0.08, 0.0), (0.12, 0.018)],
            14,
            BuildingMat::Plaster,
            c,
        ),
        Ware::Bowl => wares::bowl(o, [a, y, b], 0.088, c),
        Ware::Loaf => wares::loaf(o, [a, y, b], 0.125, (a * 91.0) as i32 as u32 ^ 0x10af),
        Ware::Candle => {
            lathe(
                o,
                a,
                b,
                y,
                &[(0.0, 0.0), (0.05, 0.0), (0.05, 0.012), (0.012, 0.02)],
                10,
                BuildingMat::Iron,
                IRON,
            );
            lathe(
                o,
                a,
                b,
                y + 0.02,
                &[(0.016, 0.0), (0.015, 0.12), (0.0, 0.13)],
                8,
                BuildingMat::Plaster,
                WAX,
            );
        }
    }
}

/// A board of planks along its long side, with thin dark gaps between and
/// each plank a little lighter or darker; `y0..y1` is its thickness.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(test, track_caller)]
pub(super) fn planks(
    o: &mut Out,
    a0: f64,
    a1: f64,
    y0: f64,
    y1: f64,
    b0: f64,
    b1: f64,
    seed: u32,
    c: Rgb,
) {
    let along = a1 - a0 >= b1 - b0;
    let span = if along { b1 - b0 } else { a1 - a0 };
    let n = ((span / 0.2).round() as usize).clamp(1, 6);
    let wd = span / n as f64;
    for i in 0..n {
        let k = 0.85 + 0.15 * (super::building::wobble(i as u32, seed) + 1.0) * 0.5 + 0.05;
        let (g0, g1) = (i as f64 * wd + 0.004, (i + 1) as f64 * wd - 0.004);
        let cc = shade_rgb(c, k);
        if along {
            o.cube(a0, a1, y0, y1, b0 + g0, b0 + g1, BuildingMat::Oak, cc, true);
        } else {
            o.cube(a0 + g0, a0 + g1, y0, y1, b0, b1, BuildingMat::Oak, cc, true);
        }
    }
}

/// A trestle under a board: an end slab with a foot at each end of the long
/// side, a stretcher between them low down.
#[allow(clippy::too_many_arguments)]
fn trestles(o: &mut Out, a0: f64, a1: f64, top: f64, b0: f64, b1: f64, inset: f64, c: Rgb) {
    let along = a1 - a0 >= b1 - b0;
    let (l0, l1, s0, s1) = if along {
        (a0, a1, b0, b1)
    } else {
        (b0, b1, a0, a1)
    };
    let (sm, sh) = ((s0 + s1) / 2.0, (s1 - s0) / 2.0);
    let put = |o: &mut Out, p0: f64, p1: f64, y0: f64, y1: f64, q0: f64, q1: f64| {
        if along {
            bx(o, p0, p1, y0, y1, q0, q1, BuildingMat::Oak, c)
        } else {
            bx(o, q0, q1, y0, y1, p0, p1, BuildingMat::Oak, c)
        }
    };
    for l in [l0 + inset, l1 - inset] {
        // The slab, narrower than the board, and its foot across the floor.
        put(
            o,
            l - 0.03,
            l + 0.03,
            0.06,
            top,
            sm - sh * 0.55,
            sm + sh * 0.55,
        );
        put(
            o,
            l - 0.05,
            l + 0.05,
            0.0,
            0.06,
            sm - sh * 0.85,
            sm + sh * 0.85,
        );
    }
    let y = (top * 0.3).max(0.1);
    put(
        o,
        l0 + inset,
        l1 - inset,
        y,
        y + 0.05,
        sm - 0.025,
        sm + 0.025,
    );
}

/// An armchair facing `face` (a unit step in a and b): seat, legs, a high
/// back and arms, a fur thrown over the seat and the back.
fn chair(o: &mut Out, f: &InteriorFixture, face: [f64; 2], seed: u32) {
    let (fa, fb) = (face[0], face[1]);
    // A box across (s) and along the facing (t, + toward what it faces).
    let put = |o: &mut Out,
               s0: f64,
               s1: f64,
               y0: f64,
               y1: f64,
               t0: f64,
               t1: f64,
               m: BuildingMat,
               c: Rgb| {
        let p0 = [f.a + fa * t0 - fb * s0, f.b + fb * t0 + fa * s0];
        let p1 = [f.a + fa * t1 - fb * s1, f.b + fb * t1 + fa * s1];
        bx(
            o,
            p0[0].min(p1[0]),
            p0[0].max(p1[0]),
            y0,
            y1,
            p0[1].min(p1[1]),
            p0[1].max(p1[1]),
            m,
            c,
        );
    };
    let hw = f.w.min(f.d) / 2.0 - 0.04;
    let own = seed ^ (f.a * 31.0) as i32 as u32 ^ ((f.b * 17.0) as i32 as u32) << 8;
    // A point of the chair: across (s), up (y), along the facing (t).
    let at = |s: f64, y: f64, t: f64| [f.a + fa * t - fb * s, y, f.b + fb * t + fa * s];
    // Turned legs; the front ones go on up as posts under the arms.
    for (s, t) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let p = at(s * (hw - 0.05), 0.0, t * (hw - 0.05));
        lathe(
            o,
            p[0],
            p[2],
            0.0,
            &[(0.03, 0.0), (0.026, 0.18), (0.04, 0.36), (0.04, 0.4)],
            8,
            BuildingMat::Oak,
            DARK,
        );
        if t > 0.0 {
            lathe(
                o,
                p[0],
                p[2],
                0.46,
                &[(0.034, 0.0), (0.024, 0.09), (0.036, 0.2), (0.03, 0.22)],
                8,
                BuildingMat::Oak,
                DARK,
            );
        }
    }
    // The seat, the back between two uprights, the arms.
    put(o, -hw, hw, 0.4, 0.46, -hw, hw, BuildingMat::Oak, TIMBER);
    put(
        o,
        -hw + 0.05,
        hw - 0.05,
        0.5,
        f.h - 0.04,
        -hw + 0.02,
        -hw + 0.06,
        BuildingMat::Oak,
        TIMBER,
    );
    for s in [-1.0, 1.0] {
        put(
            o,
            s * (hw - 0.035) - 0.035,
            s * (hw - 0.035) + 0.035,
            0.46,
            f.h,
            -hw,
            -hw + 0.08,
            BuildingMat::Oak,
            DARK,
        );
        put(
            o,
            s * (hw - 0.04) - 0.045,
            s * (hw - 0.04) + 0.045,
            0.68,
            0.72,
            -hw + 0.04,
            hw + 0.02,
            BuildingMat::Oak,
            DARK,
        );
    }
    // (The rail caps the uprights, a little wider than they are.)
    put(
        o,
        -hw - 0.01,
        hw + 0.01,
        f.h - 0.06,
        f.h + 0.01,
        -hw - 0.01,
        -hw + 0.09,
        BuildingMat::Oak,
        DARK,
    );
    // A fur thrown over it: down the back behind, over the top rail, down
    // the front of the back, across the seat and over its front edge.
    let pelt = shade_rgb(
        [168, 150, 136],
        0.9 + 0.12 * super::building::wobble(3, own),
    );
    let line = [
        (-hw - 0.035, f.h - 0.36),
        (-hw - 0.04, f.h - 0.12),
        (-hw - 0.025, f.h + 0.02),
        (-hw + 0.04, f.h + 0.045),
        (-hw + 0.105, f.h + 0.01),
        (-hw + 0.115, 0.76),
        (-hw + 0.15, 0.52),
        (-hw + 0.26, 0.49),
        (0.02, 0.485),
        (hw - 0.03, 0.49),
        (hw + 0.025, 0.465),
        (hw + 0.04, 0.37),
    ];
    let across = 7;
    let rows: Vec<Vec<V3>> = line
        .iter()
        .enumerate()
        .map(|(i, &(t, y))| {
            // Ragged sides, and a pile that swells toward the middle.
            let half = (hw - 0.085) * (0.9 + 0.1 * super::building::wobble(40 + i as u32, own));
            let lean = 0.03 * super::building::wobble(60 + i as u32, own);
            (0..across)
                .map(|j| {
                    let u = j as f64 / (across - 1) as f64 * 2.0 - 1.0;
                    let puff = 0.012 * (1.0 - u * u)
                        + 0.006 * super::building::wobble((i * across + j) as u32, own ^ 0x9e37);
                    // Out from the chair: up on the seat, forward on the back.
                    let (dt, dy) = if y > 0.5 && t < -hw + 0.2 {
                        (if t < -hw { -puff } else { puff }, 0.0)
                    } else {
                        (0.0, puff)
                    };
                    at(u * half + lean, y + dy, t + dt)
                })
                .collect()
        })
        .collect();
    fur_sheet(o, &rows, pelt, own, true);
    let n = rows.len();
    let left: Vec<V3> = rows.iter().map(|r| r[0]).collect();
    let left_in: Vec<V3> = rows.iter().map(|r| r[1]).collect();
    let right: Vec<V3> = rows.iter().map(|r| r[across - 1]).collect();
    let right_in: Vec<V3> = rows.iter().map(|r| r[across - 2]).collect();
    fur_fringe(o, &left, &left_in, pelt, own ^ 1);
    fur_fringe(o, &right, &right_in, pelt, own ^ 2);
    fur_fringe(o, &rows[0], &rows[1], pelt, own ^ 3);
    fur_fringe(o, &rows[n - 1], &rows[n - 2], pelt, own ^ 4);
}

/// What fur is drawn in: thatch's fine strands, tinted (hide is leather:
/// dark and smooth).
const FUR: BuildingMat = BuildingMat::Thatch;

/// A fur (a pelt over a chair, a hide on the floor): a soft sheet through
/// `rows` (rows of points across it, in the frame), its hair in lighter and
/// darker patches; `both_sides` when its skin side can be seen too.
fn fur_sheet(o: &mut Out, rows: &[Vec<V3>], c: Rgb, seed: u32, both_sides: bool) {
    let (nr, nc) = (rows.len(), rows[0].len());
    let sub = |p: V3, q: V3| [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
    let normal = |i: usize, j: usize| -> V3 {
        let du = sub(rows[i][(j + 1).min(nc - 1)], rows[i][j.saturating_sub(1)]);
        let dv = sub(rows[(i + 1).min(nr - 1)][j], rows[i.saturating_sub(1)][j]);
        let n = [
            dv[1] * du[2] - dv[2] * du[1],
            dv[2] * du[0] - dv[0] * du[2],
            dv[0] * du[1] - dv[1] * du[0],
        ];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if l < 1e-9 {
            [0.0, 1.0, 0.0]
        } else if !both_sides && n[1] < 0.0 {
            // One side only: the one that faces up.
            [-n[0] / l, -n[1] / l, -n[2] / l]
        } else {
            [n[0] / l, n[1] / l, n[2] / l]
        }
    };
    for i in 0..nr - 1 {
        for j in 0..nc - 1 {
            let ix = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)];
            let p = ix.map(|(i, j)| rows[i][j]);
            let n = ix.map(|(i, j)| normal(i, j));
            let uv = ix.map(|(i, j)| [j as f64 * 0.35, i as f64 * 0.35]);
            let k = 0.86 + 0.16 * super::building::wobble((i * nc + j) as u32, seed ^ 0xf00d);
            let tint = shade_rgb(c, k);
            o.quad_smooth(p, n, uv, FUR, tint);
            if !both_sides {
                continue;
            }
            // The skin side, a hair's breadth under.
            let under = [0, 1, 2, 3].map(|q| {
                [
                    p[q][0] - n[q][0] * 0.006,
                    p[q][1] - n[q][1] * 0.006,
                    p[q][2] - n[q][2] * 0.006,
                ]
            });
            let back = n.map(|q| [-q[0], -q[1], -q[2]]);
            o.quad_smooth(under, back, uv, FUR, shade_rgb(c, 0.7));
        }
    }
}

/// The ragged edge of a fur: tufts out from `edge` (away from `inner`, the
/// points one step in), a few to each stretch, hanging a little.
fn fur_fringe(o: &mut Out, edge: &[V3], inner: &[V3], c: Rgb, seed: u32) {
    for i in 0..edge.len() - 1 {
        let (p0, p1) = (edge[i], edge[i + 1]);
        let len =
            ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2) + (p1[2] - p0[2]).powi(2)).sqrt();
        let tufts = ((len / 0.028).round() as usize).clamp(1, 16);
        for k in 0..tufts {
            let w = super::building::wobble((i * 16 + k) as u32, seed);
            let (t0, t1) = (k as f64 / tufts as f64, (k + 1) as f64 / tufts as f64);
            let mix = |t: f64, a: V3, b: V3| {
                [
                    a[0] + (b[0] - a[0]) * t,
                    a[1] + (b[1] - a[1]) * t,
                    a[2] + (b[2] - a[2]) * t,
                ]
            };
            let (a, b) = (mix(t0, p0, p1), mix(t1, p0, p1));
            let (m, mi) = (
                mix((t0 + t1) / 2.0 + 0.2 * w, p0, p1),
                mix((t0 + t1) / 2.0, inner[i], inner[i + 1]),
            );
            let out = [m[0] - mi[0], m[1] - mi[1], m[2] - mi[2]];
            let l = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2])
                .sqrt()
                .max(1e-6);
            let reach = 0.016 + 0.03 * (0.5 + 0.5 * w);
            let tip = [
                m[0] + out[0] / l * reach,
                m[1] + out[1] / l * reach - 0.008,
                m[2] + out[2] / l * reach,
            ];
            // Across the tuft and along it gives its face; both sides show.
            let (e, g) = (
                [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
                [tip[0] - a[0], tip[1] - a[1], tip[2] - a[2]],
            );
            let n = [
                e[1] * g[2] - e[2] * g[1],
                e[2] * g[0] - e[0] * g[2],
                e[0] * g[1] - e[1] * g[0],
            ];
            let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if nl < 1e-9 {
                continue;
            }
            let n = [n[0] / nl, n[1] / nl, n[2] / nl];
            let uv = [[0.0, 0.0], [0.2, 0.0], [0.1, 0.2]];
            let tint = shade_rgb(c, 0.86 + 0.14 * (0.5 + 0.5 * w));
            o.tri([a, b, tip], n, uv, FUR, tint);
            let low = |p: V3| {
                [
                    p[0] - n[0] * 0.004,
                    p[1] - n[1] * 0.004,
                    p[2] - n[2] * 0.004,
                ]
            };
            o.tri(
                [low(a), low(b), low(tip)],
                [-n[0], -n[1], -n[2]],
                uv,
                FUR,
                tint,
            );
        }
    }
}

/// A kitchen worktable's load: a loaf and slices, onions and carrots, a bowl
/// of flour, a mortar, a cleaver.
fn kitchen_table(o: &mut Out, f: &InteriorFixture, seed: u32) {
    let y = f.h;
    let along = f.w >= f.d;
    let len = f.w.max(f.d);
    let at = |t: f64, u: f64| -> (f64, f64) {
        if along {
            (f.a + t * len / 2.0, f.b + u * f.d.min(f.w) / 2.0)
        } else {
            (f.a + u * f.d.min(f.w) / 2.0, f.b + t * len / 2.0)
        }
    };
    let (la, lb) = at(-0.55, 0.1);
    ware(o, Ware::Loaf, la, lb, y, BREAD);
    let (pa, pb) = at(-0.3, -0.3);
    ware(o, Ware::Plate, pa, pb, y, [150, 122, 92]);
    let (fa, fb) = at(0.05, 0.2);
    ware(o, Ware::Bowl, fa, fb, y, CLAY);
    lathe(
        o,
        fa,
        fb,
        y + 0.045,
        &[(0.0, 0.0), (0.07, 0.0), (0.0, 0.025)],
        10,
        BuildingMat::Plaster,
        [236, 230, 214],
    );
    let (ma, mb) = at(0.55, 0.25);
    lathe(
        o,
        ma,
        mb,
        y,
        &[(0.0, 0.0), (0.06, 0.0), (0.07, 0.09), (0.06, 0.1)],
        10,
        BuildingMat::Rubble,
        STONE,
    );
    for i in 0..5 {
        let w = |j: u32| super::building::wobble(i * 13 + j, seed ^ 0x0e10);
        let (oa, ob) = at(0.25 + 0.12 * w(1), -0.25 + 0.15 * w(2));
        let c = if i % 2 == 0 {
            [176, 104, 52]
        } else {
            [226, 214, 186]
        };
        lathe(
            o,
            oa,
            ob,
            y,
            &[
                (0.0, 0.0),
                (0.035, 0.012),
                (0.04, 0.04),
                (0.02, 0.07),
                (0.0, 0.08),
            ],
            8,
            BuildingMat::Plaster,
            c,
        );
    }
    // The cleaver: a blade flat on the board and a dark handle.
    let (ca, cb) = at(0.35, 0.3);
    bx(
        o,
        ca - 0.08,
        ca + 0.08,
        y,
        y + 0.006,
        cb - 0.05,
        cb + 0.05,
        BuildingMat::Plaster,
        STEEL,
    );
    let (ha, hb) = at(0.47, 0.3);
    bx(
        o,
        ha - 0.05,
        ha + 0.05,
        y,
        y + 0.02,
        hb - 0.015,
        hb + 0.015,
        BuildingMat::Oak,
        DARK,
    );
}

pub(super) const BREAD: Rgb = [176, 116, 62];
const COPPER: Rgb = [186, 104, 62];

/// Tankards, a jug, plates, a bowl and a candle on a table's board, within
/// `ra` x `rb` of its middle.
fn table_wares(o: &mut Out, f: &InteriorFixture, ra: f64, rb: f64, seed: u32) {
    let wob = |i: u32| {
        super::building::wobble(
            i,
            seed ^ ((f.a * 97.0) as i32 as u32) ^ ((f.b * 61.0) as i32 as u32),
        )
    };
    let round = f.kind == InteriorFixtureKind::RoundTable;
    let n = 4 + ((wob(1) + 1.0) * 2.0) as u32;
    let mut put: Vec<[f64; 2]> = vec![];
    for i in 0..n + 6 {
        if put.len() as u32 >= n {
            break;
        }
        let (ta, tb) = (f.a + wob(10 + i) * ra, f.b + wob(20 + i) * rb);
        if round && (ta - f.a).hypot(tb - f.b) > ra {
            continue;
        }
        if put.iter().any(|p| (p[0] - ta).hypot(p[1] - tb) < 0.2) {
            continue;
        }
        let w = match put.len() {
            0 => Ware::Jug,
            1 if wob(50) > 0.0 => Ware::Candle,
            2 | 4 => Ware::Plate,
            3 if wob(51) > -0.2 => Ware::Loaf,
            5 => Ware::Bowl,
            _ => Ware::Tankard,
        };
        let c = match w {
            Ware::Jug | Ware::Bowl => shade_rgb(CLAY, 0.9 + 0.1 * wob(60 + i)),
            Ware::Plate => [150, 122, 92],
            Ware::Loaf => BREAD,
            _ => PEWTER,
        };
        ware(o, w, ta, tb, f.h, c);
        put.push([ta, tb]);
    }
}

/// An open fireplace: a stone hearth slab out into the room, jambs, a sooty
/// firebox with firedogs, logs and embers (an inn's has a cauldron on a
/// chain), an oak mantel beam with a shelf, a stone hood and the
/// chimney breast up to the ceiling. It faces the room: away from the back
/// wall when wider than deep, else away from its side wall.
fn fireplace(o: &mut Out, f: &InteriorFixture, ceiling: f64, seed: u32, dress: bool) {
    let back = f.w >= f.d;
    let (wide, deep) = if back { (f.w, f.d) } else { (f.d, f.w) };
    let side = if f.a > 0.0 { 1.0 } else { -1.0 };
    // A box across (s) and into the wall from the room face (t), in the frame.
    let put = |o: &mut Out,
               s0: f64,
               s1: f64,
               y0: f64,
               y1: f64,
               t0: f64,
               t1: f64,
               m: BuildingMat,
               c: Rgb| {
        if back {
            let face = f.b - f.d / 2.0;
            bx(o, f.a + s0, f.a + s1, y0, y1, face + t0, face + t1, m, c);
        } else {
            let face = f.a - side * f.w / 2.0;
            let (x0, x1) = (face + side * t0, face + side * t1);
            bx(o, x0.min(x1), x0.max(x1), y0, y1, f.b + s0, f.b + s1, m, c);
        }
    };
    let at = |s: f64, y: f64, t: f64| -> [f64; 3] {
        if back {
            [f.a + s, y, f.b - f.d / 2.0 + t]
        } else {
            [f.a - side * f.w / 2.0 + side * t, y, f.b + s]
        }
    };
    let (hw, h) = (wide / 2.0, f.h);
    let jamb = (wide * 0.16).clamp(0.2, 0.45);
    let open = hw - jamb;
    let slab = 0.07;
    let sooty = [74, 64, 58];
    // Rough fieldstone from the floor to the ceiling, smoke-dark over the fire.
    let rough = shade_rgb(STONE, 0.66);
    // Hearth slab, jambs, back, the throat over the fire.
    put(
        o,
        -hw - 0.15,
        hw + 0.15,
        0.0,
        slab,
        -0.45,
        deep,
        BuildingMat::Ashlar,
        shade_rgb(STONE, 0.8),
    );
    put(
        o,
        -hw,
        -open,
        slab,
        h - 0.3,
        0.0,
        deep,
        BuildingMat::Rubble,
        rough,
    );
    put(
        o,
        open,
        hw,
        slab,
        h - 0.3,
        0.0,
        deep,
        BuildingMat::Rubble,
        rough,
    );
    put(
        o,
        -open,
        open,
        slab,
        h - 0.3,
        deep - 0.18,
        deep,
        BuildingMat::Rubble,
        sooty,
    );
    put(
        o,
        -open,
        open,
        h - 0.3,
        h,
        0.3,
        deep,
        BuildingMat::Rubble,
        sooty,
    );
    // The mantel beam and its shelf.
    put(
        o,
        -hw - 0.1,
        hw + 0.1,
        h - 0.3,
        h,
        -0.08,
        0.3,
        BuildingMat::Oak,
        DARK,
    );
    put(
        o,
        -hw - 0.2,
        hw + 0.2,
        h,
        h + 0.06,
        -0.2,
        0.25,
        BuildingMat::Oak,
        TIMBER,
    );
    // The hood, then the breast to the ceiling (as wide as the joists leave for it).
    let hood = ((ceiling - h) * 0.35).clamp(0.3, 0.9);
    put(
        o,
        -hw + 0.05,
        hw - 0.05,
        h + 0.06,
        h + 0.06 + hood,
        0.02,
        deep,
        BuildingMat::Rubble,
        shade_rgb(STONE, 0.46),
    );
    let [wa, wb] = breast_half(f);
    let bw = if back { wa } else { wb };
    let bd = (if back { wb } else { wa }) * 2.0;
    put(
        o,
        -bw,
        bw,
        h + 0.06 + hood,
        ceiling,
        deep - bd,
        deep,
        BuildingMat::Rubble,
        shade_rgb(STONE, 0.56),
    );
    // Embers, firedogs and logs.
    put(
        o,
        -open + 0.12,
        open - 0.12,
        slab,
        slab + 0.03,
        0.25,
        deep - 0.3,
        BuildingMat::Plaster,
        [168, 72, 34],
    );
    for s in [-open * 0.55, open * 0.55] {
        put(
            o,
            s - 0.02,
            s + 0.02,
            slab,
            slab + 0.34,
            0.18,
            0.22,
            BuildingMat::Iron,
            IRON,
        );
        put(
            o,
            s - 0.02,
            s + 0.02,
            slab + 0.12,
            slab + 0.16,
            0.2,
            deep - 0.25,
            BuildingMat::Iron,
            IRON,
        );
    }
    let charred = [64, 50, 42];
    for (k, (t, y)) in [(0.55, 0.22), (0.75, 0.24), (0.62, 0.36)]
        .into_iter()
        .enumerate()
    {
        let l = open * (0.75 - 0.1 * k as f64);
        o.tube(
            at(-l, slab + y, t),
            at(l, slab + y + 0.02, t + 0.05),
            0.075,
            6,
            0.1,
            seed ^ k as u32,
            BuildingMat::Oak,
            charred,
        );
    }
    if wide >= 1.8 {
        // A cauldron on a chain from the throat, to one side of the fire.
        let s = open * 0.4;
        let p = at(s, slab + 0.45, deep * 0.5);
        lathe(
            o,
            p[0],
            p[2],
            p[1],
            &[
                (0.0, 0.0),
                (0.14, 0.02),
                (0.24, 0.13),
                (0.25, 0.27),
                (0.22, 0.33),
                (0.24, 0.35),
            ],
            14,
            BuildingMat::Iron,
            [46, 44, 44],
        );
        put(
            o,
            s - 0.012,
            s + 0.012,
            slab + 0.8,
            h - 0.3,
            deep * 0.5 - 0.012,
            deep * 0.5 + 0.012,
            BuildingMat::Iron,
            IRON,
        );
    }
    if wide >= 2.4 {
        // A fur rug before the hearth: a pelt lying across it, its four legs
        // spread, the hair lying along the spine, the pile thicker there.
        let pelt = [158, 152, 150];
        let (long, rows_n, cols) = (1.45, 19, 9);
        let lobe = |x: f64, at: f64| (-((x - at) / 0.3).powi(2)).exp();
        let rows: Vec<Vec<V3>> = (0..rows_n)
            .map(|i| {
                let x = (i as f64 / (rows_n - 1) as f64 * 2.0 - 1.0) * long;
                let cap = (1.0 - (x / long).powi(4)).max(0.0).sqrt();
                let legs = lobe(x, -0.95) + lobe(x, 0.95);
                let half = (0.74
                    * cap
                    * (0.56 + 0.44 * legs)
                    * (1.0 + 0.08 * super::building::wobble(i as u32, seed ^ 0xf0f)))
                .max(0.06);
                let skew = 0.04 * super::building::wobble(40 + i as u32, seed ^ 0xf0f);
                (0..cols)
                    .map(|j| {
                        let u = j as f64 / (cols - 1) as f64 * 2.0 - 1.0;
                        at(
                            x,
                            0.03 + 0.035 * (1.0 - u * u) * cap,
                            -1.3 + skew + u * half,
                        )
                    })
                    .collect()
            })
            .collect();
        fur_sheet(o, &rows, pelt, seed ^ 0xf0f, false);
        let edge = shade_rgb(pelt, 0.92);
        let side = |j: usize| -> Vec<V3> { rows.iter().map(|r| r[j]).collect() };
        fur_fringe(o, &side(0), &side(1), edge, seed ^ 0xf1f);
        fur_fringe(o, &side(cols - 1), &side(cols - 2), edge, seed ^ 0xf2f);
        fur_fringe(o, &rows[0], &rows[1], edge, seed ^ 0xf3f);
        fur_fringe(o, &rows[rows_n - 1], &rows[rows_n - 2], edge, seed ^ 0xf4f);
    } else {
        // A kitchen's or a home's: pans and a ladle from hooks on the beam's face, a kettle on the slab.
        for (k, s) in [-0.7, -0.35, 0.35].into_iter().enumerate() {
            let s = s * open / 0.75;
            let r = 0.1 + 0.03 * k as f64;
            let y = h - 0.32 - 0.12 - r;
            o.tube(
                at(s, y, -0.115),
                at(s, y, -0.075),
                r,
                12,
                0.0,
                seed,
                BuildingMat::Plaster,
                COPPER,
            );
            put(
                o,
                s - 0.012,
                s + 0.012,
                y + r,
                h - 0.22,
                -0.105,
                -0.075,
                BuildingMat::Plaster,
                COPPER,
            );
        }
        put(
            o,
            open * 0.15 - 0.012,
            open * 0.15 + 0.012,
            h - 0.75,
            h - 0.22,
            -0.105,
            -0.075,
            BuildingMat::Iron,
            IRON,
        );
        let p = at(open * 0.15, h - 0.8, -0.09);
        lathe(
            o,
            p[0],
            p[2],
            p[1],
            &[(0.0, 0.0), (0.05, 0.02), (0.06, 0.05)],
            8,
            BuildingMat::Iron,
            IRON,
        );
        let p = at(-hw - 0.05, slab, -0.3);
        lathe(
            o,
            p[0],
            p[2],
            0.0,
            &[
                (0.0, 0.0),
                (0.1, 0.0),
                (0.13, 0.08),
                (0.11, 0.16),
                (0.04, 0.2),
                (0.05, 0.22),
            ],
            12,
            BuildingMat::Plaster,
            COPPER,
        );
    }
    if dress {
        // On the mantel shelf: candles at the ends, a jug, plates and tankards between.
        let y = h + 0.06;
        let wares = [
            (-hw + 0.05, Ware::Candle, WAX),
            (-hw * 0.55, Ware::Jug, CLAY),
            (-hw * 0.2, Ware::Tankard, PEWTER),
            (hw * 0.15, Ware::Bowl, shade_rgb(CLAY, 0.85)),
            (hw * 0.5, Ware::Tankard, PEWTER),
            (hw - 0.05, Ware::Candle, WAX),
        ];
        for (s, w, c) in wares {
            let p = at(s, y, 0.02);
            ware(o, w, p[0], p[2], y, c);
        }
    }
}

fn draw_fixture(o: &mut Out, f: &InteriorFixture, ceiling: f64, seed: u32, dress: bool) {
    use InteriorFixtureKind as K;
    let (a0, a1, b0, b1) = (
        f.a - f.w / 2.0,
        f.a + f.w / 2.0,
        f.b - f.d / 2.0,
        f.b + f.d / 2.0,
    );
    let wob = |i: u32| {
        super::building::wobble(
            i,
            seed ^ ((f.a * 97.0) as i32 as u32) ^ ((f.b * 61.0) as i32 as u32),
        )
    };
    let legs = |o: &mut Out, top: f64, t: f64, m: BuildingMat, c: Rgb| {
        for [a, b] in [
            [a0 + t, b0 + t],
            [a1 - t, b0 + t],
            [a0 + t, b1 - t],
            [a1 - t, b1 - t],
        ] {
            bx(o, a - t, a + t, 0.0, top, b - t, b + t, m, c);
        }
    };
    match f.kind {
        K::Workbench => {
            planks(o, a0, a1, f.h - 0.07, f.h, b0, b1, seed ^ 7, TIMBER);
            legs(o, f.h - 0.07, 0.05, BuildingMat::Oak, DARK);
        }
        K::Table | K::Bench => {
            let k = if f.kind == K::Table { 0.07 } else { 0.06 };
            planks(
                o,
                a0,
                a1,
                f.h - k,
                f.h,
                b0,
                b1,
                seed ^ ((f.a * 13.0) as i32 as u32),
                TIMBER,
            );
            let inset = (f.w.max(f.d) * 0.12).clamp(0.08, 0.3);
            trestles(o, a0, a1, f.h - k, b0, b1, inset, DARK);
            if dress && f.kind == K::Table {
                table_wares(o, f, f.w / 2.0 - 0.15, f.d / 2.0 - 0.15, seed);
            }
        }
        K::Bed => {
            bed(o, f, seed, dress);
        }
        K::Counter => {
            if dress {
                wares::counter_body(o, Rect { a0, a1, b0, b1 }, [0.0, f.h], seed, TIMBER);
            } else {
                bx(o, a0, a1, 0.0, f.h, b0, b1, BuildingMat::Oak, DARK);
            }
            o.cube(
                a0 - 0.05,
                a1 + 0.05,
                f.h,
                f.h + 0.05,
                b0 - 0.05,
                b1 + 0.05,
                BuildingMat::Oak,
                TIMBER,
                true,
            );
            if dress {
                for i in 0..5 {
                    let ta = f.a + wob(30 + i) * (f.w / 2.0 - 0.2);
                    let tb = f.b + wob(40 + i) * 0.15;
                    let (w, c) = if i == 0 {
                        (Ware::Jug, CLAY)
                    } else if i == 4 {
                        (Ware::Candle, WAX)
                    } else {
                        (Ware::Tankard, PEWTER)
                    };
                    ware(o, w, ta, tb, f.h + 0.05, c);
                }
            }
        }
        K::Barrel => {
            let r = f.w.min(f.d) / 2.0;
            super::pieces::barrel(o, [f.a, 0.0, f.b], [f.a, f.h, f.b], r, seed, TIMBER);
        }
        K::Shelf => {
            // Uprights, boards, and wares on the boards.
            let along = f.w > f.d;
            let len = if along { f.w } else { f.d };
            let at = |t: f64| -> [f64; 2] {
                if along {
                    [f.a + t, f.b]
                } else {
                    [f.a, f.b + t]
                }
            };
            // The uprights stand a finger proud of the boards housed in them.
            for t in [-len / 2.0 + 0.03, len / 2.0 - 0.03] {
                let [pa, pb] = at(t);
                let (ea, eb) = if along {
                    (0.03 + PROUD, f.d / 2.0 + PROUD)
                } else {
                    (f.w / 2.0 + PROUD, 0.03 + PROUD)
                };
                bx(
                    o,
                    pa - ea,
                    pa + ea,
                    0.0,
                    f.h + PROUD,
                    pb - eb,
                    pb + eb,
                    BuildingMat::Oak,
                    DARK,
                );
            }
            let boards = ((f.h / 0.45).floor() as u32).max(2);
            for k in 0..boards {
                let y = 0.12 + k as f64 * (f.h - 0.15) / (boards - 1) as f64;
                bx(o, a0, a1, y, y + 0.03, b0, b1, BuildingMat::Oak, TIMBER);
                if !dress || k + 1 == boards {
                    continue;
                }
                let tall = (f.h - 0.15) / (boards - 1) as f64 - 0.03;
                let deep = if along { f.d } else { f.w };
                wares::on_shelf(
                    o,
                    &at,
                    along,
                    len,
                    y + 0.03,
                    deep,
                    tall,
                    seed ^ (k + 1).wrapping_mul(0x517c_c1b7)
                        ^ ((f.a * 97.0) as i32 as u32)
                        ^ ((f.b * 61.0) as i32 as u32) << 5,
                );
            }
        }
        K::Chest | K::Tub => {
            wares::chest(
                o,
                Rect { a0, a1, b0, b1 },
                f.h,
                f.kind == K::Chest,
                seed ^ (f.a * 97.0) as i32 as u32,
            );
        }
        K::Woodpile => {
            // Split logs stacked along the wall.
            let along = f.d > f.w;
            let rows = (f.h / 0.16) as u32;
            let n = ((if along { f.d } else { f.w }) / 0.16) as u32;
            for row in 0..rows {
                for i in 0..n {
                    let t = -(if along { f.d } else { f.w }) / 2.0
                        + 0.08
                        + i as f64 * 0.16
                        + if row % 2 == 1 { 0.04 } else { 0.0 };
                    let y = 0.08 + row as f64 * 0.15;
                    let (p0, p1) = if along {
                        ([f.a - f.w / 2.0, y, f.b + t], [f.a + f.w / 2.0, y, f.b + t])
                    } else {
                        ([f.a + t, y, f.b - f.d / 2.0], [f.a + t, y, f.b + f.d / 2.0])
                    };
                    o.tube(
                        p0,
                        p1,
                        0.07,
                        5,
                        0.1,
                        seed ^ (row * 37 + i),
                        BuildingMat::Oak,
                        LIGHT_WOOD,
                    );
                }
            }
        }
        K::Flue => {
            bx_to_ceiling(o, a0, a1, 0.0, ceiling, b0, b1, BuildingMat::Rubble, SOOT);
        }
        K::Rail => {
            let along = f.w > f.d;
            let len = if along { f.w } else { f.d };
            let n = ((len / 1.2).ceil() as usize + 1).max(2);
            for i in 0..n {
                let t = -len / 2.0 + 0.04 + (len - 0.08) * i as f64 / (n - 1) as f64;
                let (pa, pb) = if along {
                    (f.a + t, f.b)
                } else {
                    (f.a, f.b + t)
                };
                bx(
                    o,
                    pa - 0.04,
                    pa + 0.04,
                    0.0,
                    f.h - 0.06,
                    pb - 0.04,
                    pb + 0.04,
                    BuildingMat::Oak,
                    DARK,
                );
            }
            o.cube(
                a0,
                a1,
                f.h - 0.06,
                f.h,
                b0,
                b1,
                BuildingMat::Oak,
                TIMBER,
                true,
            );
        }
        K::Door => {
            wares::leaf(o, Rect { a0, a1, b0, b1 }, f.h, seed);
        }
        K::Stair | K::Well | K::Fallen => {}
        K::Wreck => ruin::wreck(o, f, ceiling, seed),
        K::Hearth => fireplace(o, f, ceiling, seed, dress),
        K::Chair => chair(o, f, [0.0, 1.0], seed),
        K::Sack => wares::sack(o, [f.a, 0.0, f.b], f.w.min(f.d) / 2.0, f.h, seed),
        K::Worktable => {
            planks(o, a0, a1, f.h - 0.08, f.h, b0, b1, seed ^ 11, LIGHT_WOOD);
            legs(o, f.h - 0.08, 0.06, BuildingMat::Oak, DARK);
            bx(
                o,
                a0 + 0.1,
                a1 - 0.1,
                0.15,
                0.19,
                b0 + 0.1,
                b1 - 0.1,
                BuildingMat::Oak,
                DARK,
            );
            if dress {
                kitchen_table(o, f, seed);
            }
        }
        K::RoundTable => {
            let r = f.w.min(f.d) / 2.0;
            // The top: a thick disc of boards, on one turned foot with a
            // cross of feet on the floor.
            wares::round_top(
                o,
                [f.a, f.b],
                r,
                [f.h - 0.06, f.h],
                5,
                seed ^ (f.a * 31.0) as i32 as u32,
                TIMBER,
            );
            lathe(
                o,
                f.a,
                f.b,
                0.05,
                &[
                    (0.12, 0.0),
                    (0.07, 0.12),
                    (0.06, f.h * 0.5),
                    (0.08, f.h * 0.55),
                    (0.06, f.h * 0.6),
                    (0.06, f.h - 0.11),
                ],
                10,
                BuildingMat::Oak,
                DARK,
            );
            bx(
                o,
                f.a - r * 0.6,
                f.a + r * 0.6,
                0.0,
                0.06,
                f.b - 0.05,
                f.b + 0.05,
                BuildingMat::Oak,
                DARK,
            );
            bx(
                o,
                f.a - 0.05,
                f.a + 0.05,
                0.0,
                0.052,
                f.b - r * 0.6,
                f.b + r * 0.6,
                BuildingMat::Oak,
                DARK,
            );
            if dress {
                table_wares(o, f, r * 0.62, r * 0.62, seed);
            }
        }
        K::Stool => {
            let r = f.w.min(f.d) / 2.0;
            wares::round_top(
                o,
                [f.a, f.b],
                r,
                [f.h - 0.05, f.h],
                2,
                seed ^ (f.a * 31.0) as i32 as u32,
                TIMBER,
            );
            for i in 0..3 {
                let t = i as f64 * 2.0 * PI / 3.0 + wob(5);
                let (fa, fb) = (f.a + t.cos() * r * 0.75, f.b + t.sin() * r * 0.75);
                let (ta, tb) = (f.a + t.cos() * r * 0.45, f.b + t.sin() * r * 0.45);
                o.tube(
                    [fa, 0.0, fb],
                    [ta, f.h - 0.05, tb],
                    0.025,
                    5,
                    0.0,
                    seed,
                    BuildingMat::Oak,
                    DARK,
                );
            }
        }
        K::Partition => {
            // Plaster between oak posts, on an oak sill, a rail at door height.
            let along = f.w >= f.d;
            bx_to_ceiling(
                o,
                a0 + 0.01,
                a1 - 0.01,
                0.0,
                ceiling,
                b0 + 0.01,
                b1 - 0.01,
                BuildingMat::Plaster,
                LIME,
            );
            bx(o, a0, a1, 0.0, 0.14, b0, b1, BuildingMat::Oak, DARK);
            let rail = (ceiling * 0.62).min(2.7);
            bx(
                o,
                a0,
                a1,
                rail,
                rail + 0.16,
                b0,
                b1,
                BuildingMat::Oak,
                TIMBER,
            );
            let len = if along { f.w } else { f.d };
            let n = ((len / 1.4).round() as usize).max(1);
            for i in 0..=n {
                // (The end posts stand proud of the sill's and the rail's ends.)
                let x = -len / 2.0 + 0.065 + (len - 0.13) * i as f64 / n as f64;
                if along {
                    bx_to_ceiling(
                        o,
                        f.a + x - 0.07,
                        f.a + x + 0.07,
                        0.0,
                        ceiling,
                        b0 - 0.005,
                        b1 + 0.005,
                        BuildingMat::Oak,
                        TIMBER,
                    );
                } else {
                    bx_to_ceiling(
                        o,
                        a0 - 0.005,
                        a1 + 0.005,
                        0.0,
                        ceiling,
                        f.b + x - 0.07,
                        f.b + x + 0.07,
                        BuildingMat::Oak,
                        TIMBER,
                    );
                }
            }
        }
        K::Forge | K::Oven => {
            bx(o, a0, a1, 0.0, f.h, b0, b1, BuildingMat::Rubble, SOOT);
            let [wa, wb] = breast_half(f);
            bx_to_ceiling(
                o,
                f.a - wa,
                f.a + wa,
                f.h,
                ceiling,
                f.b - wb,
                f.b + wb,
                BuildingMat::Rubble,
                SOOT,
            );
            if f.kind != K::Forge {
                // A dark mouth on the side facing the room.
                let (m, y0, y1) = (0.02, 0.15, f.h * 0.6);
                let dark = [30, 24, 20];
                let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
                if f.a.abs() > f.b.abs() {
                    let x = if f.a > 0.0 { a0 - m } else { a1 + m };
                    let n = [if f.a > 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0];
                    o.quad(
                        [
                            [x, y0, f.b - 0.4],
                            [x, y0, f.b + 0.4],
                            [x, y1, f.b + 0.4],
                            [x, y1, f.b - 0.4],
                        ],
                        n,
                        uv,
                        BuildingMat::Plaster,
                        dark,
                    );
                } else if f.b > 0.0 {
                    let z = b0 - m;
                    o.quad(
                        [
                            [f.a - 0.4, y0, z],
                            [f.a + 0.4, y0, z],
                            [f.a + 0.4, y1, z],
                            [f.a - 0.4, y1, z],
                        ],
                        [0.0, 0.0, -1.0],
                        uv,
                        BuildingMat::Plaster,
                        dark,
                    );
                }
            }
        }
        K::Anvil => {
            let along = f.w >= f.d;
            let (l, s) = (f.w.max(f.d), f.w.min(f.d));
            let top = f.h.max(0.7);
            let part = |o: &mut Out,
                        l0: f64,
                        l1: f64,
                        y0: f64,
                        y1: f64,
                        sw: f64,
                        m: BuildingMat,
                        c: Rgb| {
                if along {
                    bx(o, f.a + l0, f.a + l1, y0, y1, f.b - sw, f.b + sw, m, c)
                } else {
                    bx(o, f.a - sw, f.a + sw, y0, y1, f.b + l0, f.b + l1, m, c)
                }
            };
            let stump = (s / 2.0).min(0.2);
            let face = l * 0.32;
            let y = top - 0.24;
            part(o, -stump, stump, 0.0, y, stump, BuildingMat::Oak, DARK);
            part(
                o,
                -face * 0.8,
                face * 0.8,
                y,
                y + 0.05,
                (s / 2.0).min(0.16),
                BuildingMat::Iron,
                IRON,
            );
            part(
                o,
                -face * 0.45,
                face * 0.45,
                y + 0.05,
                y + 0.13,
                0.07,
                BuildingMat::Iron,
                IRON,
            );
            part(
                o,
                -face,
                face,
                y + 0.13,
                top - 0.012,
                0.09,
                BuildingMat::Iron,
                IRON,
            );
            part(
                o,
                -face,
                face,
                top - 0.012,
                top,
                0.09,
                BuildingMat::Plaster,
                [168, 166, 160],
            );
            for i in 0..3 {
                let l0 = face + i as f64 * 0.06;
                let k = 1.0 - (i as f64 + 1.0) * 0.25;
                part(
                    o,
                    l0,
                    l0 + 0.06,
                    top - 0.1 * k - 0.02,
                    top - 0.02,
                    0.08 * k,
                    BuildingMat::Plaster,
                    [112, 110, 108],
                );
            }
        }
        K::Rack => {
            let along = f.w > f.d;
            let len = if along { f.w } else { f.d };
            let at = |t: f64| -> [f64; 2] {
                if along {
                    [f.a + t, f.b]
                } else {
                    [f.a, f.b + t]
                }
            };
            for t in [-len / 2.0 + 0.05, len / 2.0 - 0.05] {
                let [pa, pb] = at(t);
                bx(
                    o,
                    pa - 0.05,
                    pa + 0.05,
                    0.0,
                    f.h,
                    pb - 0.05,
                    pb + 0.05,
                    BuildingMat::Oak,
                    DARK,
                );
            }
            let tall = f.h > 1.5;
            for y in [0.3, if tall { 1.15 } else { f.h - 0.06 }] {
                let [p0a, p0b] = at(-len / 2.0 + 0.01);
                let [p1a, p1b] = at(len / 2.0 - 0.01);
                let (ea, eb) = if along { (0.0, 0.04) } else { (0.04, 0.0) };
                bx(
                    o,
                    p0a.min(p1a) - ea,
                    p0a.max(p1a) + ea,
                    y,
                    y + 0.06,
                    p0b.min(p1b) - eb,
                    p0b.max(p1b) + eb,
                    BuildingMat::Oak,
                    TIMBER,
                );
            }
            for i in 0..5 {
                let [pa, pb] = at(-len / 2.0 + 0.25 + i as f64 * 0.2);
                let spear = tall && i % 2 == 1;
                let top = if spear || !tall { f.h + 0.1 } else { 1.05 };
                if spear {
                    bx(
                        o,
                        pa - 0.02,
                        pa + 0.02,
                        0.0,
                        top - 0.2,
                        pb - 0.02,
                        pb + 0.02,
                        BuildingMat::Oak,
                        LIGHT_WOOD,
                    );
                }
                let e = if spear { 0.025 } else { 0.035 };
                bx(
                    o,
                    pa - 0.025,
                    pa + 0.025,
                    if spear { top - 0.2 } else { 0.1 },
                    top,
                    pb - e,
                    pb + e,
                    BuildingMat::Plaster,
                    STEEL,
                );
                if !spear {
                    bx(
                        o,
                        pa - 0.06,
                        pa + 0.06,
                        top,
                        top + 0.03,
                        pb - 0.06,
                        pb + 0.06,
                        BuildingMat::Iron,
                        IRON,
                    );
                }
            }
            // A round shield on the upper bar, facing into the room.
            let [sa, sb] = at(len / 2.0 - 0.3);
            let inward = if along {
                [0.0, if f.b > 0.0 { -1.0 } else { 1.0 }]
            } else {
                [if f.a > 0.0 { -1.0 } else { 1.0 }, 0.0]
            };
            let c = [
                sa + inward[0] * 0.06,
                if tall { 1.5 } else { f.h + 0.2 },
                sb + inward[1] * 0.06,
            ];
            wares::shield(o, c, inward, 0.28, SHIELD);
        }
        K::Pell => {
            bx(o, a0, a1, 0.0, 0.12, b0, b1, BuildingMat::Oak, DARK);
            bx(
                o,
                f.a - 0.1,
                f.a + 0.1,
                0.12,
                f.h,
                f.b - 0.1,
                f.b + 0.1,
                BuildingMat::Oak,
                LIGHT_WOOD,
            );
            bx(
                o,
                f.a - 0.12,
                f.a + 0.12,
                1.1,
                1.3,
                f.b - 0.12,
                f.b + 0.12,
                BuildingMat::Plaster,
                LINEN,
            );
        }
        K::Basin => {
            bx(
                o,
                f.a - 0.3,
                f.a + 0.3,
                0.0,
                f.h - 0.01,
                f.b - 0.3,
                f.b + 0.3,
                BuildingMat::Ashlar,
                STONE,
            );
            bx(
                o,
                a0,
                a1,
                f.h - 0.2,
                f.h,
                b0,
                b1,
                BuildingMat::Ashlar,
                STONE,
            );
            if dress {
                // A cloth over the altar hanging down its front, candles
                // along its back edge, and a tall iron candle stand each side.
                bx(
                    o,
                    a0 - 0.01,
                    a1 + 0.01,
                    f.h,
                    f.h + 0.008,
                    b0 - 0.01,
                    b1 + 0.01,
                    BuildingMat::Cloth,
                    LINEN,
                );
                bx(
                    o,
                    f.a - 0.32,
                    f.a + 0.32,
                    f.h - 0.55,
                    f.h + 0.008,
                    b0 - 0.02,
                    b0 - 0.01,
                    BuildingMat::Cloth,
                    ALTAR_CLOTH,
                );
                for i in 0..5 {
                    let t = -0.36 + i as f64 * 0.18;
                    lathe(
                        o,
                        f.a + t,
                        f.b + 0.32,
                        f.h,
                        &[
                            (0.022, 0.0),
                            (0.02, 0.12 + 0.08 * (wob(400 + i) + 1.0)),
                            (0.0, 0.14 + 0.08 * (wob(400 + i) + 1.0)),
                        ],
                        8,
                        BuildingMat::Plaster,
                        WAX,
                    );
                }
                for s in [-1.0, 1.0] {
                    let a = f.a + s * (f.w / 2.0 + 0.55);
                    lathe(
                        o,
                        a,
                        f.b,
                        0.0,
                        &[
                            (0.0, 0.0),
                            (0.2, 0.0),
                            (0.16, 0.06),
                            (0.03, 0.14),
                            (0.025, 1.5),
                            (0.18, 1.56),
                            (0.18, 1.6),
                        ],
                        10,
                        BuildingMat::Iron,
                        IRON,
                    );
                    for i in 0..3 {
                        let t = (i as f64 / 3.0 + 0.1) * 2.0 * PI;
                        lathe(
                            o,
                            a + t.cos() * 0.1,
                            f.b + t.sin() * 0.1,
                            1.6,
                            &[
                                (0.025, 0.0),
                                (0.023, 0.2 + 0.05 * i as f64),
                                (0.0, 0.22 + 0.05 * i as f64),
                            ],
                            8,
                            BuildingMat::Plaster,
                            WAX,
                        );
                    }
                }
            }
        }
    }
}

/// Where lanterns hang inside, for lamps: (storey, [a, y, b]) in the
/// building's frame, y over that storey's floor (the lantern's middle).
/// They hang from the heavy beam of every storey, one every five metres or
/// so, clear of the stair wells; [`interior_mesh`] draws them (dressed).
pub fn interior_lamps(plan: &InteriorPlan) -> Vec<(usize, [f64; 3])> {
    let mut out = vec![];
    for (k, st) in plan.storeys.iter().enumerate() {
        let up = ceiling_holes(plan, k);
        // A row under the heavy beam, and in deep halls more rows from the joists.
        let deep = st.b1 - st.b0;
        let rows = ((deep / 6.0).round() as usize).max(1);
        let rows: Vec<f64> = if rows == 1 {
            vec![(st.b0 + st.b1) / 2.0]
        } else {
            (0..rows)
                .map(|r| st.b0 + deep * (r as f64 + 0.5) / rows as f64)
                .collect()
        };
        let len = st.a1 - st.a0;
        let n = (len / 5.0).ceil().max(1.0) as usize;
        for (mid, i) in rows.iter().flat_map(|&m| (0..n).map(move |i| (m, i))) {
            let a = st.a0 + len * (i as f64 + 0.5) / n as f64;
            let near = |a: f64| {
                up.iter().any(|q| {
                    a > q.a0 - 0.4 && a < q.a1 + 0.4 && mid > q.b0 - 0.4 && mid < q.b1 + 0.4
                }) || plan.fixtures.iter().any(|f| {
                    f.storey == k
                        && f.kind == InteriorFixtureKind::Partition
                        && (a - f.a).abs() < f.w / 2.0 + 0.4
                        && (mid - f.b).abs() < f.d / 2.0 + 0.4
                })
            };
            // Slide along the beam off a stair well.
            let Some(a) = [a, a + 0.8, a - 0.8, a + 1.6, a - 1.6]
                .into_iter()
                .find(|&x| !near(x) && x > st.a0 + 0.4 && x < st.a1 - 0.4)
            else {
                continue;
            };
            out.push((k, [a, st.height - BEAM_DROP - LANTERN_HANG, mid]));
        }
    }
    out
}

/// How far the heavy beam's underside is under the ceiling.
const BEAM_DROP: f64 = 0.32;
/// How far a lantern's middle hangs under the heavy beam.
const LANTERN_HANG: f64 = 0.55;
/// A lit lantern's panes.
const LAMPLIGHT: Rgb = [255, 220, 160];

/// An iron lantern on a chain from `top`: a cage with a pointed cap, warm panes and a candle.
fn lantern(o: &mut Out, a: f64, y: f64, b: f64, top: f64) {
    bx(
        o,
        a - 0.008,
        a + 0.008,
        y + 0.22,
        top,
        b - 0.008,
        b + 0.008,
        BuildingMat::Iron,
        IRON,
    );
    lathe(
        o,
        a,
        b,
        y + 0.14,
        &[(0.0, -0.001), (0.13, 0.0), (0.02, 0.1), (0.015, 0.1)],
        4,
        BuildingMat::Iron,
        IRON,
    );
    bx(
        o,
        a - 0.1,
        a + 0.1,
        y - 0.17,
        y - 0.14,
        b - 0.1,
        b + 0.1,
        BuildingMat::Iron,
        IRON,
    );
    for [da, db] in [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]] {
        let (pa, pb) = (a + da * 0.085, b + db * 0.085);
        bx(
            o,
            pa - 0.012,
            pa + 0.012,
            y - 0.14,
            y + 0.14,
            pb - 0.012,
            pb + 0.012,
            BuildingMat::Iron,
            IRON,
        );
    }
    let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let e = 0.075;
    for (n, p) in [
        (
            [0.0, 0.0, -1.0],
            [
                [a - e, y - 0.14, b - e],
                [a + e, y - 0.14, b - e],
                [a + e, y + 0.14, b - e],
                [a - e, y + 0.14, b - e],
            ],
        ),
        (
            [0.0, 0.0, 1.0],
            [
                [a - e, y - 0.14, b + e],
                [a + e, y - 0.14, b + e],
                [a + e, y + 0.14, b + e],
                [a - e, y + 0.14, b + e],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [a - e, y - 0.14, b - e],
                [a - e, y - 0.14, b + e],
                [a - e, y + 0.14, b + e],
                [a - e, y + 0.14, b - e],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [
                [a + e, y - 0.14, b - e],
                [a + e, y - 0.14, b + e],
                [a + e, y + 0.14, b + e],
                [a + e, y + 0.14, b - e],
            ],
        ),
    ] {
        o.quad(p, n, uv, BuildingMat::Plaster, LAMPLIGHT);
    }
}

/// Bundles of herbs hung upside down from the heavy beam on strings.
fn herbs(
    o: &mut Out,
    plan: &InteriorPlan,
    k: usize,
    st: &InteriorStorey,
    lamps: &[[f64; 3]],
    seed: u32,
) {
    let up = ceiling_holes(plan, k);
    let mid = (st.b0 + st.b1) / 2.0;
    let beam = st.height - BEAM_DROP;
    let mut a = st.a0 + 0.5;
    let mut i = 0u32;
    while a < st.a1 - 0.5 {
        let ii = i;
        let w = |j: u32| super::building::wobble(ii * 7 + j, seed);
        let a_here = a + w(1) * 0.12;
        a += 0.32 + 0.2 * (w(2) + 1.0);
        i += 1;
        if w(3) < -0.1
            || lamps.iter().any(|l| (l[0] - a_here).abs() < 0.45)
            || up.iter().any(|q| {
                a_here > q.a0 - 0.3 && a_here < q.a1 + 0.3 && mid > q.b0 - 0.3 && mid < q.b1 + 0.3
            })
        {
            continue;
        }
        let side = if w(4) > 0.0 { 0.1 } else { -0.1 };
        let b = mid + side;
        let string = 0.12 + 0.15 * (w(5) + 1.0);
        let len = 0.25 + 0.12 * (w(6) + 1.0);
        let top = beam - string;
        bx(
            o,
            a_here - 0.004,
            a_here + 0.004,
            top,
            beam,
            b - 0.004,
            b + 0.004,
            BuildingMat::Plaster,
            LINEN,
        );
        if w(9) > 0.35 {
            // A braid of garlic or onions instead of herbs.
            let c = if w(10) > 0.0 {
                [228, 216, 192]
            } else {
                [172, 102, 54]
            };
            let bulbs = 5 + ((w(11) + 1.0) * 2.0) as usize;
            for j in 0..bulbs {
                let y = top - 0.1 * (j as f64 + 1.0);
                let s = if j % 2 == 0 { 0.022 } else { -0.022 };
                lathe(
                    o,
                    a_here + s,
                    b,
                    y,
                    &[
                        (0.0, 0.0),
                        (0.045, 0.018),
                        (0.052, 0.05),
                        (0.03, 0.085),
                        (0.0, 0.105),
                    ],
                    7,
                    BuildingMat::Plaster,
                    shade_rgb(c, 0.9 + 0.1 * w(20 + j as u32)),
                );
            }
            continue;
        }
        let c = HERBS[((w(7) + 1.0) * 1.99) as usize % 4];
        let r = 0.06 + 0.025 * (w(8) + 1.0);
        wares::bunch(o, [a_here, top, b], len, r, seed ^ ii, c);
    }
}

/// Straw strewn over an inn's floor: thin stalks lying every which way,
/// thicker by the walls.
fn straw(o: &mut Out, st: &InteriorStorey, seed: u32, holes: &[Rect]) {
    let mut r = Rng::new(seed ^ 0x57a3);
    let area = (st.a1 - st.a0) * (st.b1 - st.b0);
    let n = (area * 14.0) as usize;
    for _ in 0..n {
        let (mut a, mut b) = (
            r.range(st.a0 + 0.1, st.a1 - 0.1),
            r.range(st.b0 + 0.1, st.b1 - 0.1),
        );
        // Half the stalks drift to the nearest wall.
        if r.chance(0.5) {
            let to = [a - st.a0, st.a1 - a, b - st.b0, st.b1 - b];
            let m = (0..4).min_by(|&x, &y| to[x].total_cmp(&to[y])).unwrap_or(0);
            let k = r.range(0.0, 0.85);
            match m {
                0 => a = st.a0 + 0.08 + (a - st.a0) * (1.0 - k),
                1 => a = st.a1 - 0.08 - (st.a1 - a) * (1.0 - k),
                2 => b = st.b0 + 0.08 + (b - st.b0) * (1.0 - k),
                _ => b = st.b1 - 0.08 - (st.b1 - b) * (1.0 - k),
            }
        }
        let t = r.range(0.0, PI);
        let len = r.range(0.12, 0.28);
        let (da, db) = (t.cos() * len / 2.0, t.sin() * len / 2.0);
        let (wa, wb) = (-t.sin() * 0.009, t.cos() * 0.009);
        let y = 0.004 + r.range(0.0, 0.006);
        let c = shade_rgb([232, 204, 128], r.range(0.8, 1.1));
        // A stalk cannot lie on empty air. Consume its random values first
        // to keep the dressing outside the opening in the same places.
        let (ra, rb) = (da.abs() + wa.abs(), db.abs() + wb.abs());
        if holes
            .iter()
            .any(|q| a + ra > q.a0 && a - ra < q.a1 && b + rb > q.b0 && b - rb < q.b1)
        {
            continue;
        }
        let p = [
            [a - da - wa, y, b - db - wb],
            [a + da - wa, y, b + db - wb],
            [a + da + wa, y, b + db + wb],
            [a - da + wa, y, b - db + wb],
        ];
        // Facing up whichever way it lies.
        let cross =
            (p[1][0] - p[0][0]) * (p[2][2] - p[0][2]) - (p[1][2] - p[0][2]) * (p[2][0] - p[0][0]);
        let q = if cross > 0.0 {
            p
        } else {
            [p[3], p[2], p[1], p[0]]
        };
        o.quad(
            q,
            [0.0, 1.0, 0.0],
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            BuildingMat::Thatch,
            c,
        );
    }
}

/// A temple's hangings: banners down the side walls under the windows, and
/// a runner from the door up the aisle to the altar.
fn temple_hangings(o: &mut Out, plan: &InteriorPlan, st: &InteriorStorey, seed: u32) {
    let top = (st.height * 0.55).min(4.4);
    let len = (top - 1.1).min(2.8);
    let c = BANNER[(seed % 3) as usize];
    for (x, n) in [(st.a0 + 0.04, 1.0), (st.a1 - 0.04, -1.0)] {
        let mut b = st.b0 + 2.4;
        while b < st.b1 - 2.0 {
            let (b0, b1) = (b - 0.45, b + 0.45);
            // The rod, the cloth, a gold band near the top and the bottom, and a point.
            bx(
                o,
                x.min(x + n * 0.08),
                x.max(x + n * 0.08),
                top + 0.02,
                top + 0.06,
                b0 - 0.1,
                b1 + 0.1,
                BuildingMat::Iron,
                IRON,
            );
            let q = |o: &mut Out, y0: f64, y1: f64, d: f64, c: Rgb| {
                let xx = x + n * d;
                o.quad(
                    [[xx, y0, b0], [xx, y0, b1], [xx, y1, b1], [xx, y1, b0]],
                    [n, 0.0, 0.0],
                    [[b0, y0], [b1, y0], [b1, y1], [b0, y1]],
                    BuildingMat::Cloth,
                    c,
                );
            };
            q(o, top - len, top, 0.06, c);
            q(o, top - 0.3, top - 0.2, 0.065, GOLD);
            q(o, top - len + 0.15, top - len + 0.25, 0.065, GOLD);
            let xx = x + n * 0.06;
            o.tri(
                [
                    [xx, top - len, b0],
                    [xx, top - len, b1],
                    [xx, top - len - 0.35, b],
                ],
                [n, 0.0, 0.0],
                [[b0, top - len], [b1, top - len], [b, top - len - 0.35]],
                BuildingMat::Cloth,
                c,
            );
            b += 3.4;
        }
    }
    if let Some(alt) = plan
        .fixtures
        .iter()
        .find(|f| f.kind == InteriorFixtureKind::Basin && f.storey == 0)
    {
        let (b0, b1) = (st.b0 + 0.6, alt.b - alt.d / 2.0 - 0.4);
        if b1 > b0 {
            let y = 0.008;
            o.quad(
                [[-0.6, y, b0], [0.6, y, b0], [0.6, y, b1], [-0.6, y, b1]],
                [0.0, 1.0, 0.0],
                [[-0.6, b0], [0.6, b0], [0.6, b1], [-0.6, b1]],
                BuildingMat::Cloth,
                shade_rgb(ALTAR_CLOTH, 0.85),
            );
            for s in [-1.0, 1.0] {
                let a = s * 0.52;
                o.quad(
                    [
                        [a - 0.04, y + 0.008, b0],
                        [a + 0.04, y + 0.008, b0],
                        [a + 0.04, y + 0.008, b1],
                        [a - 0.04, y + 0.008, b1],
                    ],
                    [0.0, 1.0, 0.0],
                    [[0.0, b0], [0.08, b0], [0.08, b1], [0.0, b1]],
                    BuildingMat::Plaster,
                    GOLD,
                );
            }
        }
    }
}

/// Every storey's inside as a mesh (positions relative to `origin`):
/// floors and ceilings with the stairs' holes and joists, the walls' inner
/// faces with the windows and the door open through them, the stairs and
/// their rails, the chimney breast, the furniture, and the door standing
/// open. Inner faces only: merged with
/// [`open_building_mesh`](super::building::open_building_mesh) the
/// building is hollow. Faces far from the windows are darker (the daylight
/// that reaches them is baked into their tint). `dress`: tankards, wares on
/// the shelves, blankets, candles.
pub fn interior_mesh(
    plan: &InteriorPlan,
    b: &TownBuilding,
    origin: [f64; 3],
    dress: bool,
) -> BuildingMesh {
    let s = house_shape(b);
    let (ux, uz) = (b.angle.cos(), b.angle.sin());
    let mut rr = Rng::new(b.seed ^ 0x51de);
    let lime = if rr.chance(0.3) { SOOT } else { LIME };
    // Lime wash over the walls of houses and inns (stone or framed); bare
    // stone in temples and smithies.
    let stone = b.kind == BuildingKind::Temple
        || (b.kind == BuildingKind::Smithy && b.wall == WallKind::Stone);
    let wall_mat = if stone {
        BuildingMat::Rubble
    } else {
        BuildingMat::Plaster
    };
    let wall_tint = if stone { STONE } else { lime };
    let mut all = BuildingMesh::default();
    for (k, st) in plan.storeys.iter().enumerate() {
        let frame = Frame {
            cx: b.cx,
            cz: b.cz,
            ux,
            uz,
            vx: b.vx,
            vz: b.vz,
            y: b.floor_y + st.y,
            o: origin,
        };
        let mut o = Out {
            t: frame,
            m: BuildingMesh::default(),
            dress,
            open: true,
        };
        let h = st.height;
        let top = plan.storeys.get(k + 1).map_or(h + CEILING, |n| n.y - st.y);
        let room = Rect {
            a0: st.a0,
            a1: st.a1,
            b0: st.b0,
            b1: st.b1,
        };
        let flags = k == 0 && plan.stone_floor;
        let wells = well_rects(plan, k);
        let along = st.a1 - st.a0 >= st.b1 - st.b0;
        for q in rect_minus(room, &wells) {
            if flags {
                grid_quad(&mut o, q, 0.0, true, BuildingMat::Flags, STONE);
            } else {
                wares::boards(&mut o, q, along, 0.0, true, TIMBER, b.seed);
            }
        }
        let up = ceiling_holes(plan, k);
        for q in rect_minus(room, &up) {
            // Smoke-dark boards overhead.
            let c = super::building::shade_rgb(TIMBER, 0.72);
            wares::boards(&mut o, q, true, h, false, c, b.seed ^ 0xce11);
        }
        // Joists across the ceiling (dark, close: what the concepts show most), and a heavy beam.
        let stacks: Vec<f64> = plan
            .fixtures
            .iter()
            .filter(|f| f.storey == k)
            .flat_map(|f| match f.kind {
                InteriorFixtureKind::Flue => vec![f.a - f.w / 2.0, f.a + f.w / 2.0],
                InteriorFixtureKind::Hearth
                | InteriorFixtureKind::Forge
                | InteriorFixtureKind::Oven => {
                    let [wa, _] = breast_half(f);
                    vec![f.a - wa, f.a + wa]
                }
                _ => vec![],
            })
            .collect();
        // (Their ends in the walls, past what stands against those.)
        let mut a0 = st.a0 + 0.6;
        while a0 < st.a1 - 0.3 {
            let a = if stacks.iter().any(|x| ((x - a0).abs() - 0.09).abs() < 0.01) {
                a0 + 0.03
            } else {
                a0
            };
            for q in timber_minus(
                Rect {
                    a0: a - 0.09,
                    a1: a + 0.09,
                    b0: st.b0 - PROUD,
                    b1: st.b1 + PROUD,
                },
                &up,
            ) {
                o.cube_to_ceiling(
                    q.a0,
                    q.a1,
                    h - 0.2,
                    h,
                    q.b0,
                    q.b1,
                    BuildingMat::Oak,
                    DARK,
                    true,
                );
            }
            a0 += 0.75;
        }
        for q in timber_minus(
            Rect {
                a0: st.a0 - PROUD,
                a1: st.a1 + PROUD,
                b0: (st.b0 + st.b1) / 2.0 - 0.15,
                b1: (st.b0 + st.b1) / 2.0 + 0.15,
            },
            &up,
        ) {
            o.cube_to_ceiling(
                q.a0,
                q.a1,
                h - BEAM_DROP,
                h - 0.2,
                q.b0,
                q.b1,
                BuildingMat::Oak,
                DARK,
                true,
            );
        }
        // The ground floorboards sit FLOOR above the plinth. Close that
        // short reveal too, so the passage has no slit around its rim.
        let rim = wells
            .iter()
            .filter(|_| k == 0 && b.ground_opening().is_some());
        for (w, h, top) in up
            .iter()
            .map(|w| (w, h, top))
            .chain(rim.map(|w| (w, -FLOOR, 0.)))
        {
            let d = |o: &mut Out, p: [V3; 4], n: V3| {
                o.quad(
                    p,
                    n,
                    [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                    BuildingMat::Oak,
                    DARK,
                );
            };
            d(
                &mut o,
                [
                    [w.a0, h, w.b0],
                    [w.a1, h, w.b0],
                    [w.a1, top, w.b0],
                    [w.a0, top, w.b0],
                ],
                [0.0, 0.0, 1.0],
            );
            d(
                &mut o,
                [
                    [w.a0, h, w.b1],
                    [w.a1, h, w.b1],
                    [w.a1, top, w.b1],
                    [w.a0, top, w.b1],
                ],
                [0.0, 0.0, -1.0],
            );
            d(
                &mut o,
                [
                    [w.a0, h, w.b0],
                    [w.a0, h, w.b1],
                    [w.a0, top, w.b1],
                    [w.a0, top, w.b0],
                ],
                [1.0, 0.0, 0.0],
            );
            d(
                &mut o,
                [
                    [w.a1, h, w.b0],
                    [w.a1, h, w.b1],
                    [w.a1, top, w.b1],
                    [w.a1, top, w.b0],
                ],
                [-1.0, 0.0, 0.0],
            );
        }
        let sh = &s.storeys[k];
        for w in &sh.walls {
            inner_wall(&mut o, w, sh.y0 - st.y, h, room, wall_mat, wall_tint);
        }
        let wear = plan.ruin.map_or(0.0, |r| r.decay);
        for st2 in plan.stairs.iter().filter(|x| x.storey == k) {
            joinery::draw_stair(&mut o, st2, st, wear, b.seed);
        }
        for f in plan.fixtures.iter().filter(|f| f.storey == k) {
            if f.kind == InteriorFixtureKind::Rail && f.h < 1.1 {
                // A guard rail at waist height is a balustrade.
                joinery::landing_balustrade(&mut o, f, wear, b.seed);
                continue;
            }
            if f.kind == InteriorFixtureKind::Chair {
                // Toward the nearest hearth, along whichever axis is longer.
                let fire = plan
                    .fixtures
                    .iter()
                    .filter(|h| h.storey == k && h.kind == InteriorFixtureKind::Hearth)
                    .min_by(|x, y| {
                        (x.a - f.a)
                            .hypot(x.b - f.b)
                            .total_cmp(&(y.a - f.a).hypot(y.b - f.b))
                    });
                let face = fire.map_or([0.0, 1.0], |h| {
                    let (da, db) = (h.a - f.a, h.b - f.b);
                    if da.abs() > db.abs() {
                        [da.signum(), 0.0]
                    } else {
                        [0.0, db.signum()]
                    }
                });
                chair(&mut o, f, face, b.seed);
                continue;
            }
            draw_fixture(&mut o, f, h, b.seed, dress);
        }
        if dress && k == 0 && b.kind == BuildingKind::Inn {
            let holes = if b.ground_opening().is_some() {
                wells.as_slice()
            } else {
                &[]
            };
            straw(&mut o, st, b.seed, holes);
        }
        // A lintel over each doorway between two walls in line.
        let walls: Vec<&InteriorFixture> = plan
            .fixtures
            .iter()
            .filter(|f| f.storey == k && f.kind == InteriorFixtureKind::Partition)
            .collect();
        let top = plan.door_h.min(h - 0.4);
        for (i, p) in walls.iter().enumerate() {
            for q in &walls[i + 1..] {
                let along = p.w >= p.d && q.w >= q.d;
                let across = p.w < p.d && q.w < q.d;
                if along && (p.b - q.b).abs() < 0.01 {
                    let (l, r) = if p.a < q.a { (p, q) } else { (q, p) };
                    let (g0, g1) = (l.a + l.w / 2.0, r.a - r.w / 2.0);
                    if g1 - g0 > 0.5 && g1 - g0 < 2.6 {
                        let (b0, b1) = (p.b - p.d / 2.0, p.b + p.d / 2.0);
                        bx_to_ceiling(
                            &mut o,
                            g0,
                            g1,
                            top + 0.2,
                            h,
                            b0 + 0.01,
                            b1 - 0.01,
                            BuildingMat::Plaster,
                            LIME,
                        );
                        bx(
                            &mut o,
                            g0 - 0.1,
                            g1 + 0.1,
                            top,
                            top + 0.2,
                            b0 - 0.01,
                            b1 + 0.01,
                            BuildingMat::Oak,
                            DARK,
                        );
                    }
                } else if across && (p.a - q.a).abs() < 0.01 {
                    let (l, r) = if p.b < q.b { (p, q) } else { (q, p) };
                    let (g0, g1) = (l.b + l.d / 2.0, r.b - r.d / 2.0);
                    if g1 - g0 > 0.5 && g1 - g0 < 2.6 {
                        let (a0, a1) = (p.a - p.w / 2.0, p.a + p.w / 2.0);
                        bx_to_ceiling(
                            &mut o,
                            a0 + 0.01,
                            a1 - 0.01,
                            top + 0.2,
                            h,
                            g0,
                            g1,
                            BuildingMat::Plaster,
                            LIME,
                        );
                        bx(
                            &mut o,
                            a0 - 0.01,
                            a1 + 0.01,
                            top,
                            top + 0.2,
                            g0 - 0.1,
                            g1 + 0.1,
                            BuildingMat::Oak,
                            DARK,
                        );
                    }
                }
            }
        }
        let lamps: Vec<[f64; 3]> = interior_lamps(plan)
            .into_iter()
            .filter(|l| l.0 == k)
            .map(|l| l.1)
            .collect();
        for l in &lamps {
            // To the ceiling: only the middle row hangs under a beam.
            lantern(&mut o, l[0], l[1], l[2], h);
        }
        if dress {
            if b.kind == BuildingKind::Temple {
                if k == 0 {
                    temple_hangings(&mut o, plan, st, b.seed);
                }
            } else if b.kind != BuildingKind::Smithy && wear < 0.5 {
                // Long empty: the bundles have rotted off their strings.
                herbs(&mut o, plan, k, st, &lamps, b.seed ^ (k as u32 * 911));
            }
        }
        let fires: Vec<[f64; 3]> = plan
            .fixtures
            .iter()
            .filter(|f| f.storey == k)
            .filter_map(|f| match f.kind {
                InteriorFixtureKind::Hearth => Some([f.a, f.b, 1.3]),
                InteriorFixtureKind::Forge | InteriorFixtureKind::Oven => Some([f.a, f.b, f.h]),
                _ => None,
            })
            .collect();
        let used = match b.kind {
            BuildingKind::Inn | BuildingKind::Smithy => 1.0,
            BuildingKind::Temple => 0.3,
            _ => 0.6,
        };
        if let Some(r) = plan.ruin {
            ruin::dress(&mut o, plan, k, sh, r, !stone, b.seed);
        }
        let used = (used + wear * 0.9).min(1.6);
        grime(&mut o.m, b, origin, st, &fires, used);
        let sky = ruin::roof_hole(plan)
            .filter(|_| {
                plan.fixtures
                    .iter()
                    .any(|f| f.kind == InteriorFixtureKind::Wreck && f.storey <= k)
            })
            .map(|r| (r, h));
        daylight(&mut o.m, b, origin, st, sh, k == 0, sky);
        all.append(&o.m);
    }
    b.crescent().deform(b, origin, &mut all);
    all
}

/// Darkens each vertex by how little daylight reaches it from the storey's
/// openings (small area lights, plus light thrown about the room).
fn daylight(
    m: &mut BuildingMesh,
    b: &TownBuilding,
    origin: [f64; 3],
    st: &InteriorStorey,
    sh: &HouseStorey,
    door_open: bool,
    sky: Option<(Rect, f64)>,
) {
    let (ux, uz) = (b.angle.cos(), b.angle.sin());
    struct Light {
        a: f64,
        y: f64,
        b: f64,
        na: f64,
        ny: f64,
        nb: f64,
        area: f64,
    }
    let mut lights = vec![];
    for w in &sh.walls {
        let len = (w.a1 - w.a0).hypot(w.b1 - w.b0);
        let (da, db) = ((w.a1 - w.a0) / len, (w.b1 - w.b0) / len);
        for q in &w.opens {
            if q.door && !door_open {
                continue;
            }
            let s = (q.s0 + q.s1) / 2.0;
            lights.push(Light {
                a: w.a0 + da * s - db * WALL,
                y: sh.y0 + (q.t0 + q.t1) / 2.0 - st.y,
                b: w.b0 + db * s + da * WALL,
                na: -db,
                ny: 0.0,
                nb: da,
                area: (q.s1 - q.s0) * (q.t1 - q.t0) * if q.door { 1.0 } else { 0.8 },
            });
        }
    }
    // Where the roof fell in, the open sky overhead.
    if let Some((r, y)) = sky {
        lights.push(Light {
            a: (r.a0 + r.a1) / 2.0,
            y,
            b: (r.b0 + r.b1) / 2.0,
            na: 0.0,
            ny: -1.0,
            nb: 0.0,
            area: (r.a1 - r.a0) * (r.b1 - r.b0) * 1.5,
        });
    }
    let (wa, wb) = (st.a1 - st.a0, st.b1 - st.b0);
    let surface = 2.0 * (wa * wb + (wa + wb) * st.height);
    let bounce = 0.5 * lights.iter().map(|l| l.area).sum::<f64>() / surface;
    for i in 0..m.position.len() {
        let p = m.position[i];
        let n = m.normal[i];
        let dx = p[0] as f64 + origin[0] - b.cx;
        let dz = p[2] as f64 + origin[2] - b.cz;
        let a = dx * ux + dz * uz;
        let bb = dx * b.vx + dz * b.vz;
        let y = p[1] as f64 + origin[1] - b.floor_y - st.y;
        let (nx, ny, nz) = (n[0] as f64, n[1] as f64, n[2] as f64);
        let (n_a, n_b) = (nx * ux + nz * uz, nx * b.vx + nz * b.vz);
        let mut f = bounce;
        for l in &lights {
            let (ea, ey, eb) = (a - l.a, y - l.y, bb - l.b);
            let d2 = (ea * ea + ey * ey + eb * eb).max(0.25);
            let d = d2.sqrt();
            let cw = (ea * l.na + ey * l.ny + eb * l.nb) / d;
            let cv = -(ea * n_a + ey * ny + eb * n_b) / d;
            if cw > 0.0 && cv > 0.0 {
                f += l.area * cw * cv / (PI * d2);
            }
        }
        if m.mat[i] == BuildingMat::Glass {
            continue;
        }
        let k = 0.3 + 0.7 * f.min(1.0).sqrt();
        m.tint[i] = super::building::shade_rgb(m.tint[i], k);
    }
}

/// The inside as boxes a body is walled in by (in the building's frame):
/// every storey's floor and the top ceiling (open over the stairs), the
/// walls (open at the door; the windows count as shut), the steps (a little
/// under their treads: the slope one walks on lies over them), the rails, the
/// hearth and the chimney breast.
pub fn interior_solids(plan: &InteriorPlan) -> Vec<InteriorBox> {
    let mut out = vec![];
    let t = 0.4;
    for (k, st) in plan.storeys.iter().enumerate() {
        let room = Rect {
            a0: st.a0,
            a1: st.a1,
            b0: st.b0,
            b1: st.b1,
        };
        let below = if k > 0 {
            plan.storeys[k - 1].y + plan.storeys[k - 1].height
        } else {
            st.y - 1.0
        };
        for q in rect_minus(room, &well_rects(plan, k)) {
            out.push(InteriorBox {
                a0: q.a0,
                a1: q.a1,
                y0: below,
                y1: st.y,
                b0: q.b0,
                b1: q.b1,
            });
        }
        let (y0, y1) = (below - 0.05, st.y + st.height + 0.05);
        out.push(InteriorBox {
            a0: st.a0 - t,
            a1: st.a0,
            y0,
            y1,
            b0: st.b0 - t,
            b1: st.b1 + t,
        });
        out.push(InteriorBox {
            a0: st.a1,
            a1: st.a1 + t,
            y0,
            y1,
            b0: st.b0 - t,
            b1: st.b1 + t,
        });
        out.push(InteriorBox {
            a0: st.a0 - t,
            a1: st.a1 + t,
            y0,
            y1,
            b0: st.b1,
            b1: st.b1 + t,
        });
        if k == 0 {
            let (w, h) = (plan.door_w, st.y + plan.door_h);
            out.push(InteriorBox {
                a0: st.a0 - t,
                a1: -w,
                y0,
                y1,
                b0: st.b0 - t,
                b1: st.b0,
            });
            out.push(InteriorBox {
                a0: w,
                a1: st.a1 + t,
                y0,
                y1,
                b0: st.b0 - t,
                b1: st.b0,
            });
            out.push(InteriorBox {
                a0: -w,
                a1: w,
                y0: h,
                y1,
                b0: st.b0 - t,
                b1: st.b0,
            });
            out.push(InteriorBox {
                a0: -w,
                a1: w,
                y0: below,
                y1: st.y,
                b0: st.b0 - t,
                b1: st.b0,
            });
        } else {
            out.push(InteriorBox {
                a0: st.a0 - t,
                a1: st.a1 + t,
                y0,
                y1,
                b0: st.b0 - t,
                b1: st.b0,
            });
        }
        if k + 1 == plan.storeys.len() {
            for q in rect_minus(room, &ceiling_holes(plan, k)) {
                out.push(InteriorBox {
                    a0: q.a0,
                    a1: q.a1,
                    y0: st.y + st.height,
                    y1: st.y + st.height + t,
                    b0: q.b0,
                    b1: q.b1,
                });
            }
        }
        for f in plan.fixtures.iter().filter(|f| f.storey == k) {
            use InteriorFixtureKind as K;
            if !matches!(
                f.kind,
                K::Rail | K::Hearth | K::Flue | K::Forge | K::Oven | K::Partition
            ) {
                continue;
            }
            out.push(InteriorBox {
                a0: f.a - f.w / 2.0,
                a1: f.a + f.w / 2.0,
                y0: st.y,
                y1: st.y + f.h.min(st.height),
                b0: f.b - f.d / 2.0,
                b1: f.b + f.d / 2.0,
            });
        }
        for s in plan.stairs.iter().filter(|s| s.storey == k) {
            /// A step's edge must not catch who walks on the slope (m).
            const UNDER_SLOPE: f64 = 0.03;
            let (pa, pb) = (s.db.abs(), s.da.abs());
            for i in 0..s.steps {
                // (The last one is the landing at the slope's head.)
                let under = if i + 1 < s.steps { UNDER_SLOPE } else { 0.0 };
                let (x0, x1) = (i as f64 * s.tread, (i + 1) as f64 * s.tread);
                let (ea0, ea1) = (s.a + s.da * x0, s.a + s.da * x1);
                let (eb0, eb1) = (s.b + s.db * x0, s.b + s.db * x1);
                out.push(InteriorBox {
                    a0: ea0.min(ea1) - pa * s.w / 2.0,
                    a1: ea0.max(ea1) + pa * s.w / 2.0,
                    y0: st.y - 0.1,
                    y1: st.y + (i + 1) as f64 * s.riser - under,
                    b0: eb0.min(eb1) - pb * s.w / 2.0,
                    b1: eb0.max(eb1) + pb * s.w / 2.0,
                });
            }
        }
    }
    out
}

/// Whether a body of radius `r` at (a, b) on `storey` touches a wall or a
/// fixture. The doorway is open. The stairs and their hole are walked on,
/// unless `stand` (where a person could stand still).
pub fn interior_blocked(
    plan: &InteriorPlan,
    a: f64,
    b: f64,
    r: f64,
    storey: usize,
    stand: bool,
) -> bool {
    let s = &plan.storeys[storey];
    let in_door = storey == 0 && a.abs() < plan.door_w - r * 0.5 && b < s.b0 + r;
    if !in_door && (a < s.a0 + r || a > s.a1 - r || b < s.b0 + r) {
        return true;
    }
    if b > s.b1 - r {
        return true;
    }
    plan.fixtures.iter().any(|f| {
        f.storey == storey
            && (stand
                || (f.kind != InteriorFixtureKind::Stair && f.kind != InteriorFixtureKind::Well))
            && (a - f.a).abs() < f.w / 2.0 + r
            && (b - f.b).abs() < f.d / 2.0 + r
    })
}

/// One storey's floor as someone on foot finds it: where a body can stand,
/// and the ways across it between any two places (a seat, the counter's
/// back, the door).
#[derive(Clone, Debug)]
pub struct InteriorFloor {
    reach: Reach,
}

impl InteriorFloor {
    /// The floor of `storey` that can be walked to from where one first
    /// stands on it (inside the door, off the top of the stairs).
    pub fn new(plan: &InteriorPlan, storey: usize) -> InteriorFloor {
        let s = &plan.storeys[storey];
        // From the threshold in: the doorway's own floor is walked too.
        let reach = reach_grid(s.a0, s.a1, s.b0 - 0.4, s.b1, s.entry, |a, b, r| {
            interior_blocked(plan, a, b, r, storey, true)
        });
        InteriorFloor { reach }
    }

    /// Whether a body can stand at (a, b).
    pub fn free(&self, a: f64, b: f64) -> bool {
        self.reach.at(a, b)
    }

    /// The free place nearest to (a, b), within `within` metres.
    pub fn nearest_free(&self, a: f64, b: f64, within: f64) -> Option<[f64; 2]> {
        if self.free(a, b) {
            return Some([a, b]);
        }
        let mut d = 0.2;
        while d <= within + 1e-9 {
            let n = ((2.0 * PI * d / 0.2).ceil() as usize).max(8);
            let hit = (0..n)
                .map(|k| {
                    let t = k as f64 * 2.0 * PI / n as f64;
                    [a + d * t.cos(), b + d * t.sin()]
                })
                .find(|p| self.free(p[0], p[1]));
            if hit.is_some() {
                return hit;
            }
            d += 0.2;
        }
        None
    }

    fn clear(&self, p: [f64; 2], q: [f64; 2]) -> bool {
        let len = flat::dist(q, p);
        let n = (len / 0.1).ceil().max(1.0) as usize;
        (0..=n).all(|k| {
            let t = k as f64 / n as f64;
            self.free(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
        })
    }

    /// The way from `from` to `to` over free floor, in straight legs. The
    /// ends may be places one cannot stand on but reaches from beside them
    /// (a stool, a bench): the way starts and ends with the step onto them.
    /// None when no free floor lies within 1.4 m of an end, or none joins them.
    pub fn route(&self, from: [f64; 2], to: [f64; 2]) -> Option<Vec<[f64; 2]>> {
        let s = self.nearest_free(from[0], from[1], 1.4)?;
        let e = self.nearest_free(to[0], to[1], 1.4)?;
        let cells = self.reach.route(s, e, 0.15)?;
        // Straight legs: from each point to the farthest one in clear sight.
        let mut pts = vec![s];
        pts.extend(cells.into_iter().skip(1));
        pts.push(e);
        let mut out = vec![from];
        let mut i = 0;
        while i + 1 < pts.len() {
            let j = (i + 1..pts.len())
                .rev()
                .find(|&j| j == i + 1 || self.clear(pts[i], pts[j]))
                .expect("the next point is always taken");
            out.push(pts[i]);
            i = j;
        }
        out.push(pts[pts.len() - 1]);
        out.push(to);
        out.dedup_by(|x, y| flat::dist(*x, *y) < 1e-6);
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settlement::town::{plan_town, TownSite};

    fn town() -> crate::settlement::town::TownPlan {
        let flat = |_: f64, _: f64| 0.0;
        plan_town(&TownSite::new(7, 0.0, 0.0, 3.0, &flat))
    }

    /// Lime wash takes soot towards the ceiling, and the wall is drawn in
    /// strips: where two of them meet they have one shade, or the wall
    /// shows level bands with hard edges.
    #[test]
    #[ignore = "full"]
    fn strips_of_a_wall_meet_in_one_shade() {
        use crate::settlement::building::{HouseWall, WallOpening, WallSide};
        let window = WallOpening {
            s0: 2.0,
            s1: 3.3,
            t0: 0.9,
            t1: 2.3,
            door: false,
        };
        let wall = HouseWall {
            id: WallSide::Front,
            a0: 0.0,
            b0: 0.0,
            a1: 6.0,
            b1: 0.0,
            opens: vec![window],
        };
        let room = Rect {
            a0: 0.0,
            a1: 6.0,
            b0: 0.0,
            b1: 5.0,
        };
        let mut o = Out {
            t: Frame {
                cx: 0.0,
                cz: 0.0,
                ux: 1.0,
                uz: 0.0,
                vx: 0.0,
                vz: 1.0,
                y: 0.0,
                o: [0.0; 3],
            },
            m: BuildingMesh::default(),
            dress: false,
            open: true,
        };
        inner_wall(&mut o, &wall, 0.0, 3.6, room, BuildingMat::Plaster, LIME);
        // The wall itself: what lies in the plane of its first corner (the
        // window's reveals stand across it).
        let (m, plane) = (&o.m, o.m.position[0][2]);
        let mut shades = std::collections::BTreeMap::new();
        for i in (0..m.position.len())
            .filter(|&i| m.normal[i] == m.normal[0] && m.position[i][2] == plane)
        {
            let y = (m.position[i][1] * 1000.0).round() as i32;
            let shade: &mut Rgb = shades.entry(y).or_insert(m.tint[i]);
            assert_eq!(*shade, m.tint[i], "two shades meet {y} mm up the wall");
        }
        assert!(shades.len() > 5, "strips up the wall: {}", shades.len());
        let (foot, top) = (shades[&0], shades[&3600]);
        assert!(top[0] < foot[0], "no soot under the ceiling");
    }

    /// A fireplace, up to an inn's of 3.2 m, never stands over a window.
    #[test]
    #[ignore = "full"]
    fn no_window_is_walled_up_by_a_fireplace() {
        use crate::settlement::building::WallSide;
        let mut seen = 0;
        for b in &town().buildings {
            if b.form != crate::settlement::town::BuildingForm::Framed || !enterable(b) {
                continue;
            }
            let (s, p) = (house_shape(b), plan_interior(b, InteriorUse::Own));
            let Some(c) = s.chimney else { continue };
            let side = match c.wall {
                ChimneyWall::Back => WallSide::Back,
                ChimneyWall::Right => WallSide::Right,
                ChimneyWall::Left => WallSide::Left,
            };
            let wall = s.storeys[0].walls.iter().find(|w| w.id == side).unwrap();
            // Along the wall from its first corner, as its windows are kept.
            let at = flat::dist(
                [wall.a0, wall.b0],
                match side {
                    WallSide::Back => [c.a, wall.b0],
                    _ => [wall.a0, c.b],
                },
            );
            for f in &p.fixtures {
                if f.kind != InteriorFixtureKind::Hearth || f.storey != 0 {
                    continue;
                }
                seen += 1;
                let half = f.w.max(f.d) / 2.0;
                for q in &wall.opens {
                    assert!(
                        q.s1 < at - half || q.s0 > at + half,
                        "{:?} {}: a window at {:.1}..{:.1} m behind the fire at {at:.1} m",
                        b.kind,
                        b.id,
                        q.s0,
                        q.s1
                    );
                }
            }
        }
        assert!(seen > 3, "{seen} fireplaces looked at");
    }

    /// Every storey has a solid over its head (the floor above or the top
    /// ceiling), except under a stair well: a ray up from inside a room
    /// hits it, which is how a game tells indoors from outdoors.
    #[test]
    #[ignore = "full"]
    fn every_storey_has_a_solid_ceiling() {
        let plan = town();
        for b in &plan.buildings {
            if b.form != crate::settlement::town::BuildingForm::Framed || !enterable(b) {
                continue;
            }
            let p = plan_interior(b, InteriorUse::Own);
            let solids = interior_solids(&p);
            for (k, st) in p.storeys.iter().enumerate() {
                let [a, bb] = st.entry;
                let top = st.y + st.height;
                let over = solids.iter().any(|q| {
                    a > q.a0
                        && a < q.a1
                        && bb > q.b0
                        && bb < q.b1
                        && q.y0 > top - 0.05
                        && q.y0 < top + 0.5
                        && q.y1 > q.y0 + 0.01
                });
                assert!(
                    over,
                    "{:?} {}: nothing solid over storey {k}'s entry (top {top}, next floor {:?})",
                    b.kind,
                    b.id,
                    p.storeys.get(k + 1).map(|s| s.y)
                );
            }
        }
    }

    #[test]
    #[ignore = "full"]
    fn every_building_plans_an_inside_one_can_walk() {
        let plan = town();
        let mut inns = 0;
        for b in &plan.buildings {
            if b.form != crate::settlement::town::BuildingForm::Framed {
                continue;
            }
            let p = plan_interior(b, InteriorUse::Own);
            assert!(!p.storeys.is_empty());
            // Every storey but the top has its stairs up.
            assert_eq!(
                p.stairs.len(),
                p.storeys.len() - 1,
                "building {} ({:?})",
                b.id,
                b.kind
            );
            // Nothing stands in the way in.
            let st = p.storeys[0];
            assert!(
                !interior_blocked(&p, 0.0, st.b0 + 0.5, 0.3, 0, true),
                "building {} door blocked",
                b.id
            );
            if b.kind == BuildingKind::Inn {
                inns += 1;
                let tables = p
                    .fixtures
                    .iter()
                    .filter(|f| f.kind == InteriorFixtureKind::Table)
                    .count();
                let round = p
                    .fixtures
                    .iter()
                    .filter(|f| f.kind == InteriorFixtureKind::RoundTable)
                    .count();
                assert!(tables + round >= 1, "an inn without tables");
                assert!(p
                    .fixtures
                    .iter()
                    .any(|f| f.kind == InteriorFixtureKind::Counter));
                assert!(p.spots.iter().any(|s| s.kind == InteriorSpotKind::Serve));
                for (i, s) in p.spots.iter().enumerate() {
                    if s.kind == InteriorSpotKind::Game {
                        let j = s.pair.expect("a game seat has its partner");
                        assert_eq!(p.spots[j].pair, Some(i));
                    }
                }
                assert!(
                    p.routes.len() >= tables.min(1) + round.min(1),
                    "the server's ways to the tables"
                );
                for r in &p.routes {
                    for pt in &r.points {
                        assert!(
                            !interior_blocked(&p, pt[0], pt[1], 0.25, r.storey, true),
                            "a route through something at {pt:?}"
                        );
                    }
                }
                let kinds = |k: InteriorSpotKind| p.spots.iter().filter(|s| s.kind == k).count();
                eprintln!(
                    "inn {}: play {} game {} lurk {} cook {} routes {}",
                    b.id,
                    kinds(InteriorSpotKind::Play),
                    kinds(InteriorSpotKind::Game),
                    kinds(InteriorSpotKind::Lurk),
                    kinds(InteriorSpotKind::Cook),
                    p.routes.len()
                );
                eprintln!(
                    "inn {}: {} long and {} round tables, kitchen {}, hearth {:?}",
                    b.id,
                    tables,
                    round,
                    p.fixtures
                        .iter()
                        .any(|f| f.kind == InteriorFixtureKind::Partition),
                    p.fixtures
                        .iter()
                        .find(|f| f.kind == InteriorFixtureKind::Hearth)
                        .map(|f| (f.w, f.d))
                );
            }
            let m = interior_mesh(&p, b, [b.cx, 0.0, b.cz], true);
            assert!(m.triangle_count() > 100);
            assert!(!interior_solids(&p).is_empty());
        }
        assert!(inns >= 1);
    }
}
