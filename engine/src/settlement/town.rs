//! A medieval settlement, planned from a seed and the ground it stands on: a
//! market place, the roads that leave it (they follow the land), an organic
//! outline that grows along the roads, crooked lanes between, plots that face
//! the streets, houses by trade and zone (tall timber-framed houses round the
//! market, cottages with gardens at the edge), a temple with its burial
//! ground, a moot hall and an inn on the market, a smithy on a road out, and
//! the fixtures people use (well, stalls, anvil, woodpiles, gardens). One
//! planner makes every size, from a waystation to a capital and past it
//! ([`size_rules`]).
//!
//! Round it, if the site asks ([`TownSite::farmland`]): the fields,
//! farmsteads and paddocks that feed it ([`super::farmland`]).

use std::f64::consts::PI;

use super::building::{house_shape, Rgb};
use super::clip::{
    difference, intersection, shape_area, shapes_to_polys, stroke_polylines, union, Cap, Join,
    Shape,
};
use super::farmland::{farmland_reach, plan_farmland, Farmland, FarmlandInput};
use super::fixtures::{fixture_clear, fixture_solid};
use super::geom2::{
    chaikin, dist_sq_point_seg, ensure_ccw, min_area_rect, point_in_poly, poly_area, poly_bounds,
    poly_centroid, Poly,
};
use super::harbour::{plan_harbour, HarbourPlan, HarbourSite};
use super::lots::{perimeter_lots, Lot, LotRules};
use super::rng::{angle_diff, derive_seed, Noise, Part, Rng};
use super::streets::organic_cuts;
use super::town_wall::{lane_clear, town_wall, Rampart, TownWall};
use super::wet::{edge_wets, poly_wet, wet_near};

/// The named sizes of settlement, each a whole number on the size scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettlementSize {
    /// An inn and a stable by the road (0).
    Waystation,
    /// A few farms round a green (1).
    Hamlet,
    /// A village with its temple and inn (2).
    Village,
    /// A market town (3).
    Town,
    /// A capital (4).
    Capital,
}

impl SettlementSize {
    /// Its place on the size scale.
    pub fn scale(self) -> f64 {
        self as u8 as f64
    }
}

/// A town wall's rules (a capital's).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WallRules {
    /// How far outside the edge it stands (m).
    pub out: f64,
    /// Its height (m).
    pub height: f64,
    /// A tower every this many metres.
    pub every: f64,
}

/// Storeys and frontage for a tall core.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tall {
    /// Storeys round the market.
    pub core: (i64, i64),
    /// Storeys between the market and the edge.
    pub mid: (i64, i64),
    /// The width of a house round the market (m).
    pub front: f64,
}

const TALL_DEFAULT: Tall = Tall {
    core: (2, 3),
    mid: (1, 2),
    front: 11.0,
};

/// What a size of settlement has.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SizeRules {
    /// Typical outline radius, m (rolled between the two).
    pub radius: (f64, f64),
    /// How many roads leave it (one or the other, by seed).
    pub roads: (i64, i64),
    /// The market place's size against a town's.
    pub market: f64,
    /// Stalls on the market.
    pub stalls: bool,
    /// Lanes between the roads: the spacing of the cuts, m.
    pub lanes: Option<(f64, f64)>,
    /// Houses are planned as if this far out at least.
    pub inner: f64,
    /// Distance from the middle counts this much.
    pub spread: f64,
    /// A temple and its burial ground.
    pub temple: bool,
    /// Graves in the burial ground, at most.
    pub graves: usize,
    /// An inn.
    pub inn: bool,
    /// A moot hall.
    pub hall: bool,
    /// A bakery.
    pub bakery: bool,
    /// A smithy.
    pub smithy: bool,
    /// A stable (a carter).
    pub stable: bool,
    /// How many crafts.
    pub crafts: usize,
    /// No plots: its few buildings stand by the road through it (a waystation).
    pub by_road: bool,
    /// A wall round it (not planned yet).
    pub wall: Option<WallRules>,
    /// A seat of rule.
    pub seat: bool,
    /// How many inns, smithies and bakeries.
    pub inns: usize,
    /// Smithies.
    pub smithies: usize,
    /// Bakeries.
    pub bakeries: usize,
    /// Quarters.
    pub quarters: bool,
    /// Taller and closer (a capital's).
    pub tall: Option<Tall>,
}

/// How big the houses are against real ones (and with them plots, lanes and
/// radius): a game's rooms want more floor than real ones, room for the
/// player to turn and for the camera behind them.
pub const HOUSE_SCALE: f64 = 1.5;
const K: f64 = HOUSE_SCALE;

const BASE: SizeRules = SizeRules {
    radius: (115.0, 160.0),
    roads: (3, 4),
    market: 1.0,
    stalls: true,
    lanes: None,
    inner: 0.0,
    spread: 1.0,
    temple: false,
    graves: 0,
    inn: false,
    hall: false,
    bakery: false,
    smithy: false,
    stable: false,
    crafts: 0,
    by_road: false,
    wall: None,
    seat: false,
    inns: 1,
    smithies: 1,
    bakeries: 1,
    quarters: false,
    tall: None,
};

/// The rules of a named size.
pub fn named_rules(size: SettlementSize) -> SizeRules {
    match size {
        SettlementSize::Waystation => SizeRules {
            radius: (20.0, 26.0),
            roads: (2, 2),
            market: 0.3,
            stalls: false,
            inner: 0.78,
            inn: true,
            stable: true,
            by_road: true,
            ..BASE
        },
        SettlementSize::Hamlet => SizeRules {
            radius: (38.0, 52.0),
            roads: (1, 2),
            market: 0.55,
            stalls: false,
            inner: 0.78,
            ..BASE
        },
        SettlementSize::Village => SizeRules {
            radius: (62.0, 85.0),
            roads: (2, 3),
            market: 0.75,
            lanes: Some((70.0, 120.0)),
            inner: 0.42,
            temple: true,
            graves: 10,
            inn: true,
            smithy: true,
            crafts: 2,
            ..BASE
        },
        SettlementSize::Town => SizeRules {
            lanes: Some((48.0, 90.0)),
            temple: true,
            graves: 18,
            inn: true,
            hall: true,
            bakery: true,
            smithy: true,
            stable: true,
            crafts: 8,
            ..BASE
        },
        SettlementSize::Capital => SizeRules {
            radius: (240.0, 300.0),
            roads: (5, 6),
            market: 1.5,
            lanes: Some((44.0, 80.0)),
            spread: 0.65,
            temple: true,
            graves: 30,
            inn: true,
            hall: true,
            bakery: true,
            smithy: true,
            stable: true,
            crafts: 16,
            wall: Some(WallRules {
                out: 10.0,
                height: 8.0,
                every: 55.0,
            }),
            seat: true,
            inns: 3,
            smithies: 3,
            bakeries: 3,
            quarters: true,
            tall: Some(Tall {
                core: (4, 5),
                mid: (2, 4),
                front: 7.5,
            }),
            ..BASE
        },
    }
}

const SIZE_SCALE: [SettlementSize; 5] = [
    SettlementSize::Waystation,
    SettlementSize::Hamlet,
    SettlementSize::Village,
    SettlementSize::Town,
    SettlementSize::Capital,
];

fn mix(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}
fn js_round(x: f64) -> f64 {
    (x + 0.5).floor()
}

/// What a settlement of any size has (0 waystation .. 4 capital; past 4 it
/// grows on). At a whole number it is that named size's rules; between two,
/// each rule is blended.
pub fn size_rules(x: f64) -> SizeRules {
    let x = x.max(0.0);
    let top = (SIZE_SCALE.len() - 1) as f64;
    let lo = x.floor().min(top);
    let t = (x - lo).min(1.0);
    let a = named_rules(SIZE_SCALE[lo as usize]);
    if x > top {
        return beyond(&named_rules(SettlementSize::Capital), x - top);
    }
    if t == 0.0 {
        return a;
    }
    blend(&a, &named_rules(SIZE_SCALE[lo as usize + 1]), t)
}

fn blend(a: &SizeRules, b: &SizeRules, t: f64) -> SizeRules {
    fn near<T: Copy>(a: T, b: T, t: f64) -> T {
        if t < 0.5 {
            a
        } else {
            b
        }
    }
    let pair = |a: (f64, f64), b: (f64, f64)| (mix(a.0, b.0, t), mix(a.1, b.1, t));
    let pair_i = |a: (i64, i64), b: (i64, i64)| {
        (
            js_round(mix(a.0 as f64, b.0 as f64, t)) as i64,
            js_round(mix(a.1 as f64, b.1 as f64, t)) as i64,
        )
    };
    let round_u = |a: usize, b: usize| js_round(mix(a as f64, b as f64, t)) as usize;
    let (ta, tb) = (
        a.tall.unwrap_or(TALL_DEFAULT),
        b.tall.unwrap_or(TALL_DEFAULT),
    );
    SizeRules {
        radius: pair(a.radius, b.radius),
        roads: pair_i(a.roads, b.roads),
        market: mix(a.market, b.market, t),
        stalls: near(a.stalls, b.stalls, t),
        lanes: match (a.lanes, b.lanes) {
            (Some(x), Some(y)) => Some(pair(x, y)),
            (x, y) => near(x, y, t),
        },
        inner: mix(a.inner, b.inner, t),
        spread: mix(a.spread, b.spread, t),
        temple: near(a.temple, b.temple, t),
        graves: round_u(a.graves, b.graves),
        inn: near(a.inn, b.inn, t),
        hall: near(a.hall, b.hall, t),
        bakery: near(a.bakery, b.bakery, t),
        smithy: near(a.smithy, b.smithy, t),
        stable: near(a.stable, b.stable, t),
        crafts: round_u(a.crafts, b.crafts),
        by_road: near(a.by_road, b.by_road, t),
        wall: near(a.wall, b.wall, t),
        seat: near(a.seat, b.seat, t),
        quarters: near(a.quarters, b.quarters, t),
        inns: round_u(a.inns, b.inns),
        smithies: round_u(a.smithies, b.smithies),
        bakeries: round_u(a.bakeries, b.bakeries),
        tall: if a.tall.is_some() || b.tall.is_some() {
            Some(Tall {
                core: pair_i(ta.core, tb.core),
                mid: pair_i(ta.mid, tb.mid),
                front: mix(ta.front, tb.front, t),
            })
        } else {
            None
        },
    }
}

/// A capital grown `e` steps on.
fn beyond(c: &SizeRules, e: f64) -> SizeRules {
    let grow = 1.0 + 0.5 * e;
    let tall = c.tall.unwrap_or(TALL_DEFAULT);
    let up = js_round(e) as i64;
    let g = |n: usize| js_round(n as f64 * grow) as usize;
    SizeRules {
        radius: (c.radius.0 * grow, c.radius.1 * grow),
        roads: (c.roads.0 + up, c.roads.1 + up),
        market: c.market * (1.0 + 0.35 * e),
        graves: g(c.graves),
        inns: g(c.inns),
        smithies: g(c.smithies),
        bakeries: g(c.bakeries),
        tall: Some(Tall {
            core: ((tall.core.0 + up).min(5), (tall.core.1 + up).min(6)),
            mid: ((tall.mid.0 + up).min(4), (tall.mid.1 + up).min(5)),
            front: (tall.front - e).max(6.5),
        }),
        ..*c
    }
}

/// A ground function: height or water depth at (x, z).
pub type GroundFn<'a> = &'a (dyn Fn(f64, f64) -> f64 + Sync);

/// Where a town goes and what the land there is like.
#[derive(Clone)]
pub struct TownSite<'a> {
    /// The seed.
    pub seed: u32,
    /// The market place's middle, world metres.
    pub x: f64,
    /// The market place's middle, world metres.
    pub z: f64,
    /// How big, on the size scale ([`SettlementSize::scale`]).
    pub size: f64,
    /// Typical outline radius, m (default: rolled for the size).
    pub radius: Option<f64>,
    /// Ground height.
    pub height: GroundFn<'a>,
    /// Water depth (> 0: water). Streets and plots keep out of it.
    pub water: Option<GroundFn<'a>>,
    /// Directions (radians, atan2(z, x)) the roads leave in. Default by seed.
    pub roads: Option<Vec<f64>>,
    /// Kinds drawn bigger than the house their plot gave them, by this much
    /// (the ones a game opens to walk in).
    pub grow: Vec<(BuildingKind, f64)>,
    /// The widest and deepest (m) a grown kind may become.
    pub grow_most: Vec<(BuildingKind, f64)>,
    /// Storey height (m) of a grown kind's rooms, if higher than its house's.
    pub grow_height: Vec<(BuildingKind, f64)>,
    /// How its people build.
    pub culture: Culture,
    /// A town by the sea: the shore near it. It gets a quay, piers and the
    /// harbour's trades (tavern, harbour master, warehouses, fisherfolk).
    pub harbour: Option<HarbourSite>,
    /// Quarters of other peoples (see [`District`]); the rest of the town
    /// is `culture`'s.
    pub districts: Vec<District>,
    /// A wall round the town in place of its size's (a capital has one);
    /// what it is built of is the culture's [`Culture::rampart`].
    pub wall: Option<WallRules>,
    /// Plan the fields, farmsteads and paddocks round it
    /// ([`super::farmland`]): its roads then run on out through the fields.
    /// Off by default.
    pub farmland: bool,
}

/// A quarter where another people lives, inside a town: the buildings in
/// a wedge round the market, from `from` times the town's radius outward,
/// build in `culture`'s way.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct District {
    /// How its people build.
    pub culture: Culture,
    /// The wedge's middle (radians, atan2(z, x), from the market).
    pub dir: f64,
    /// Half its angle (radians).
    pub spread: f64,
    /// Where it starts, as a share of the town's radius.
    pub from: f64,
}

impl District {
    /// Whether (x, z) of a town round (cx, cz) with radius `r` lies in it.
    pub fn holds(&self, cx: f64, cz: f64, r: f64, x: f64, z: f64) -> bool {
        let (dx, dz) = (x - cx, z - cz);
        if dx.hypot(dz) < self.from * r {
            return false;
        }
        let d = dz.atan2(dx) - self.dir;
        let d = (d + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
        d.abs() <= self.spread
    }
}

impl<'a> TownSite<'a> {
    /// A site of a named or any size on flat dry ground.
    pub fn new(seed: u32, x: f64, z: f64, size: f64, height: GroundFn<'a>) -> Self {
        TownSite {
            seed,
            x,
            z,
            size,
            radius: None,
            height,
            water: None,
            roads: None,
            grow: Vec::new(),
            grow_most: Vec::new(),
            grow_height: Vec::new(),
            culture: Culture::human(),
            harbour: None,
            districts: Vec::new(),
            wall: None,
            farmland: false,
        }
    }
}

/// What kind of street.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreetKind {
    /// A road out (6 m).
    Road,
    /// A lane between (4 m, or a full road width down to a quay).
    Lane,
    /// The town's edge (3 m).
    Track,
    /// A farm track out in the fields.
    Path,
}

/// A street.
#[derive(Clone, Debug, PartialEq)]
pub struct TownStreet {
    /// What kind.
    pub kind: StreetKind,
    /// Centre line (x, z, ...).
    pub pts: Vec<f64>,
    /// Width, m.
    pub width: f64,
    /// A closed loop (the edge track).
    pub closed: bool,
}

/// What a building is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuildingKind {
    /// A town house.
    House,
    /// A cottage at the edge.
    Cottage,
    /// An inn.
    Inn,
    /// A smithy.
    Smithy,
    /// A bakery.
    Bakery,
    /// A craft's workshop.
    Workshop,
    /// The temple.
    Temple,
    /// A hall (moot hall, seat of rule, harbour master's).
    Hall,
    /// A stable.
    Stable,
    /// A mill.
    Mill,
    /// A farmhouse.
    Farmhouse,
    /// A barn.
    Barn,
}

/// What the walls are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WallKind {
    /// Timber framing.
    Timber,
    /// Stone.
    Stone,
    /// Lime plaster.
    Plaster,
}

/// What covers the roof.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoofCover {
    /// Thatch.
    Thatch,
    /// Clay tile.
    Tile,
    /// Wood shingle.
    Shingle,
    /// Slate.
    Slate,
    /// Turf: grass on a bed of earth over boards.
    Turf,
    /// Copper sheet gone green, with standing seams.
    Copper,
    /// Flat: packed earth and stone slabs on heavy beams behind a parapet,
    /// the beams' ends jutting out of the walls under it (orc fortresses).
    Flat,
}

/// How a building is built.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuildingForm {
    /// Walls and a roof on them: timber, plaster or stone.
    #[default]
    Framed,
    /// A hill home: dug into a turf mound, its front a curved wall with a
    /// round door and round windows.
    Burrow,
}

/// How a people builds: the forms and covers of its buildings. Data, so a
/// game can load one per people (`serde`); [`Culture::human`] is the
/// default, [`Culture::halfling`] digs its homes into the hills.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Culture {
    /// Its name (a key, such as "halfling").
    pub name: String,
    /// How homes (houses and cottages) are built.
    pub homes: BuildingForm,
    /// Roof covers and how often each is chosen; empty keeps the planner's
    /// own mix (tile round the market, thatch at the edge).
    pub covers: Vec<(RoofCover, f64)>,
    /// How many storeys a framed building has at most (0: no limit).
    pub max_floors: i64,
    /// Yards are bounded by hedges (else by split-rail fences).
    pub hedges: bool,
    /// Wall kinds and how often each is chosen (framed buildings but the
    /// temple, smithy and seat of rule); empty keeps the planner's mix.
    pub walls: Vec<(WallKind, f64)>,
    /// Roof pitch (rise per run) for tile, slate and shingle roofs, from
    /// and to; `None` keeps the planner's steep northern roofs.
    pub pitch: Option<(f64, f64)>,
    /// Plaster washes to choose from; empty keeps the built-in ones.
    pub washes: Vec<Rgb>,
    /// Paints for shutters and doors; empty keeps the built-in ones.
    pub paints: Vec<Rgb>,
    /// Timber colours; empty keeps the built-in ones.
    pub timbers: Vec<Rgb>,
    /// How many windows have shutters (0..1); `None` rolls it per building.
    pub shutters: Option<f64>,
    /// Upper storeys may jut out over the street.
    pub jetties: bool,
    /// Chance that a building of two or more storeys stands on a stone ground floor.
    pub stone_base: f64,
    /// Chance that a town house, inn or workshop of two or more storeys
    /// opens its ground floor to the street in round stone arches.
    pub arcades: f64,
    /// Chance that a building of two or more storeys has a timber balcony
    /// on its first upper floor.
    pub balconies: f64,
    /// Tall door steps keep to the house: a flight of five risers or more
    /// runs along the front wall up to a landing before the door, where it
    /// would otherwise run straight out into the street.
    pub wall_stairs: bool,
    /// Street life on dressed buildings: lanterns on iron brackets by doors
    /// and arches, pots of plants at the wall's foot, rain and salt
    /// streaks under the sills.
    pub street_life: bool,
    /// Its people's building stones to pick from (none: the common ones).
    pub stones: Vec<Rgb>,
    /// Stone walls of cut blocks, never rubble.
    pub ashlar: bool,
    /// Iron grilles over windows.
    pub grilles: bool,
    /// Heavy stone door frames and massive chimneys.
    pub heavy: bool,
    /// Pointed hood mouldings over doors and windows.
    pub pointed: bool,
    /// How many buildings carry spire finials on their roofs (0..1).
    pub spires: f64,
    /// Give pitched houses scale tiles, swept ridge fins and two masonry traditions.
    /// Apply only via the town planner's style_of.
    pub crested: bool,
    /// What its town walls are built of.
    pub rampart: Rampart,
    /// Courses of a second stone laid through its stone walls, banding them
    /// (one picked per building); empty: none.
    pub bands: Vec<Rgb>,
    /// How many buildings have a ragged hide awning on poles over the door (0..1).
    pub awnings: f64,
    /// Hide colours for awnings and banners.
    pub hides: Vec<Rgb>,
    /// A war town ([`super::fortress`]): a keep on the high ground in any town
    /// of village size or more, a duelling arena in the market in place of
    /// the well and stalls, braziers, banners, chained standing stones at the
    /// gates and skulls on stakes along the streets; every building (temple
    /// and keep too) in its people's stone under its people's roofs.
    pub fortress: bool,
}

/// How one building looks beyond its plan: rolled from its seed by its
/// people's [`Culture`] at the end of planning. The default (every human
/// building) changes nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Style {
    /// Forward sweep at each wing in metres. Set through TownBuilding::bend.
    pub bow_m: f64,
    /// Its plaster's wash.
    pub wash: Option<Rgb>,
    /// Its shutters' and door's paint.
    pub paint: Option<Rgb>,
    /// Its timbers.
    pub timber: Option<Rgb>,
    /// How many of its windows have shutters.
    pub shutters: Option<f64>,
    /// No upper storey juts out.
    pub no_jetty: bool,
    /// Its ground floor is stone.
    pub stone_base: bool,
    /// Its ground floor opens to the street in round arches.
    pub arcade: bool,
    /// A timber balcony on its first upper floor.
    pub balcony: bool,
    /// Its door steps run along its front wall up to a landing before the
    /// door: 1 from its +u side, -1 from its -u side, 0 straight out (see
    /// [`Culture::wall_stairs`]). Set only by the planner, which keeps the
    /// flight on the house's own front.
    pub side_steps: i8,
    /// Lanterns, pots and streaks when dressed (see [`Culture::street_life`]).
    pub street_life: bool,
    /// A warehouse's front: loading doors one over another under a hoist beam.
    pub hoist: bool,
    /// Its stone.
    pub stone: Option<Rgb>,
    /// Stone walls of cut blocks, never rubble.
    pub ashlar: bool,
    /// Iron grilles over its windows.
    pub grilles: bool,
    /// Heavy stone door frames and a massive chimney.
    pub heavy: bool,
    /// Pointed hood mouldings over its doors and windows.
    pub pointed: bool,
    /// The roof and facade chosen together by the planner. Set only via style_of.
    pub crest: Option<Crest>,
    /// Spire finials on its roof.
    pub spires: bool,
    /// Whose quarter it stands in: 0 the town's own people, `i` the site's
    /// `districts[i - 1]`.
    pub people: usize,
    /// Courses of this second stone through its stone walls.
    pub band: Option<Rgb>,
    /// A ragged hide awning of this colour on poles over its door.
    pub awning: Option<Rgb>,
    /// Left to ruin: worn, littered and perhaps fallen in (none for a lived-in building).
    pub ruin: Option<Ruin>,
    /// A game lays a front of its own over its outer walls: nothing here may
    /// stand out through it (a temple's buttresses stay away).
    pub clad: bool,
}

/// A building long abandoned. Its inside ([`super::interior`]) gathers damp,
/// loses plaster and boards and is littered with what fell; where its roof
/// fell in ([`RoofFall`]) the hole goes through the roof and down through
/// the floors it broke, with the wreck heaped on the floor that held.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ruin {
    /// How far gone it is, 0..1.
    pub decay: f64,
    /// Where the roof fell in, if it did.
    pub fall: Option<RoofFall>,
}

/// A hole where the roof fell in: a rectangle in the building's frame (a
/// along the front, b into the plot, from the footprint's middle).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoofFall {
    /// Its middle.
    pub a: f64,
    pub b: f64,
    /// Half its size along a and along b.
    pub ha: f64,
    pub hb: f64,
    /// How many floors under the roof it broke through as well (0: the
    /// roof and the top storey's ceiling only).
    pub floors: usize,
}

/// A crested building's stonework and ornament.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Crest {
    /// Dark masonry with deep window reveals.
    Basalt,
    /// Red stone and pierced golden screens.
    Sunstone,
}

impl Default for Culture {
    fn default() -> Self {
        Culture::human()
    }
}

impl Culture {
    /// Human villages and towns: timber, plaster and stone houses.
    pub fn human() -> Self {
        Culture {
            name: "human".into(),
            homes: BuildingForm::Framed,
            covers: Vec::new(),
            max_floors: 0,
            hedges: false,
            walls: Vec::new(),
            pitch: None,
            washes: Vec::new(),
            paints: Vec::new(),
            timbers: Vec::new(),
            shutters: None,
            jetties: true,
            stone_base: 0.0,
            arcades: 0.0,
            balconies: 0.0,
            wall_stairs: false,
            street_life: false,
            stones: Vec::new(),
            ashlar: false,
            grilles: false,
            heavy: false,
            pointed: false,
            spires: 0.0,
            crested: false,
            rampart: Rampart::Stone,
            bands: Vec::new(),
            awnings: 0.0,
            hides: Vec::new(),
            fortress: false,
        }
    }

    /// Orc war towns (Grom-Vash): low, thick-walled blocks of dark basalt
    /// banded with courses of red sandstone under flat roofs behind
    /// parapets, beam ends jutting from the walls, ragged dark-red hide
    /// awnings over the doors; a stepped keep, a duelling arena in the
    /// market, braziers, banners and chained standing stones
    /// ([`Culture::fortress`]); a stone wall when walled.
    pub fn orc_fortress() -> Self {
        Culture {
            name: "orc_fortress".into(),
            covers: vec![(RoofCover::Flat, 1.0)],
            max_floors: 2,
            walls: vec![(WallKind::Stone, 1.0)],
            paints: vec![[70, 52, 42], [58, 46, 40], [84, 60, 44]],
            timbers: vec![[70, 54, 42], [62, 48, 38], [78, 58, 44]],
            shutters: Some(0.0),
            jetties: false,
            stones: vec![[78, 72, 70], [70, 66, 66], [86, 78, 74], [64, 60, 60]],
            ashlar: true,
            heavy: true,
            bands: vec![[170, 92, 66], [156, 84, 62], [182, 104, 74]],
            awnings: 0.7,
            hides: vec![[122, 38, 32], [104, 34, 30], [136, 52, 38], [92, 40, 34]],
            fortress: true,
            ..Culture::human()
        }
    }

    /// Dwarves: low, thick-walled houses of dark basalt under low slate
    /// roofs, iron grilles on small windows, heavy carved door frames and
    /// massive chimneys; two storeys at most.
    pub fn dwarf() -> Self {
        Culture {
            name: "dwarf".into(),
            covers: vec![(RoofCover::Slate, 1.0)],
            max_floors: 2,
            walls: vec![(WallKind::Stone, 1.0)],
            pitch: Some((0.22, 0.32)),
            paints: vec![[88, 70, 56], [72, 62, 54], [104, 84, 62]],
            timbers: vec![[92, 74, 58], [80, 66, 54]],
            shutters: Some(0.0),
            jetties: false,
            street_life: true,
            stones: vec![[92, 104, 108], [86, 98, 104], [100, 108, 108], [80, 92, 98]],
            grilles: true,
            heavy: true,
            ..Culture::human()
        }
    }

    /// Elves: slender houses of pale cut limestone under steep green copper
    /// roofs with spire finials, pointed hoods over doors and windows,
    /// light balconies; up to three storeys.
    pub fn elf() -> Self {
        Culture {
            name: "elf".into(),
            covers: vec![(RoofCover::Copper, 1.0)],
            max_floors: 3,
            walls: vec![(WallKind::Stone, 1.0)],
            pitch: Some((0.95, 1.3)),
            paints: vec![[132, 150, 120], [120, 140, 150], [150, 160, 136]],
            timbers: vec![[176, 150, 116], [160, 136, 104]],
            shutters: Some(0.3),
            jetties: false,
            balconies: 0.5,
            street_life: true,
            stones: vec![
                [240, 232, 212],
                [234, 226, 206],
                [244, 238, 222],
                [230, 222, 204],
            ],
            ashlar: true,
            pointed: true,
            spires: 0.8,
            ..Culture::human()
        }
    }

    /// Halfling hamlets: homes dug into turf mounds; the inn, mill and
    /// crafts framed, one storey, under turf or thatch.
    pub fn halfling() -> Self {
        Culture {
            name: "halfling".into(),
            homes: BuildingForm::Burrow,
            covers: vec![(RoofCover::Turf, 0.6), (RoofCover::Thatch, 0.4)],
            max_floors: 1,
            hedges: true,
            ..Culture::human()
        }
    }

    /// Frontier humans (Oakhaven): dark resin-stained pine frames over
    /// mortared fieldstone, steep snow-shedding shingle roofs, shutters, and
    /// a palisade of sharpened logs with timber towers and beacons when the
    /// town is walled.
    pub fn frontier() -> Self {
        Culture {
            name: "frontier".into(),
            covers: vec![(RoofCover::Shingle, 1.0)],
            walls: vec![(WallKind::Timber, 0.7), (WallKind::Stone, 0.3)],
            pitch: Some((1.0, 1.35)),
            washes: vec![
                [198, 186, 162],
                [190, 182, 166],
                [206, 194, 170],
                [184, 176, 160],
            ],
            paints: vec![[96, 62, 50], [70, 82, 64], [86, 74, 60], [104, 84, 58]],
            timbers: vec![[64, 50, 40], [72, 56, 44], [58, 46, 38], [80, 62, 48]],
            shutters: Some(0.85),
            jetties: false,
            stone_base: 0.55,
            stones: vec![
                [150, 144, 132],
                [140, 134, 124],
                [160, 152, 138],
                [134, 128, 120],
            ],
            rampart: Rampart::Palisade,
            ..Culture::human()
        }
    }

    /// Coastal humans (Valenport): lime-washed houses over rubble limestone,
    /// low tile and slate roofs, shutters on every window, bleached timber
    /// balconies, and ground floors opened in round arches for shops.
    pub fn coastal() -> Self {
        Culture {
            name: "coastal".into(),
            covers: vec![(RoofCover::Tile, 0.65), (RoofCover::Slate, 0.35)],
            walls: vec![(WallKind::Plaster, 0.75), (WallKind::Stone, 0.25)],
            pitch: Some((0.36, 0.5)),
            washes: vec![
                [246, 242, 232],
                [240, 236, 226],
                [236, 230, 216],
                [244, 238, 222],
                [232, 226, 214],
                [238, 228, 210],
                [228, 222, 212],
                [236, 222, 200],
            ],
            paints: vec![
                [118, 148, 160],
                [100, 132, 150],
                [136, 166, 160],
                [160, 178, 170],
                [186, 176, 152],
                [120, 152, 136],
            ],
            timbers: vec![
                [206, 196, 180],
                [194, 182, 164],
                [182, 170, 152],
                [214, 206, 192],
            ],
            shutters: Some(0.9),
            jetties: false,
            stone_base: 0.75,
            arcades: 0.4,
            balconies: 0.45,
            street_life: true,
            ..Culture::human()
        }
    }
}

/// The roof's form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoofKind {
    /// Two slopes and two gables.
    Gable,
    /// Four slopes.
    Hip,
}

/// A temple's sanctuary: a round drum in the middle of its hall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sanctuary {
    /// Centre.
    pub cx: f64,
    /// Centre.
    pub cz: f64,
    /// Radius.
    pub r: f64,
    /// Wall height.
    pub h: f64,
}

/// One planned building.
#[derive(Clone, Debug, PartialEq)]
pub struct TownBuilding {
    /// Its place in the plan's list.
    pub id: usize,
    /// What it is.
    pub kind: BuildingKind,
    /// The trade practised here ("smith", "baker", a craft); "" for a home.
    pub trade: String,
    /// Footprint centre.
    pub cx: f64,
    /// Footprint centre.
    pub cz: f64,
    /// Half width along u (the street front), m.
    pub hu: f64,
    /// Half depth along v (into the plot), m.
    pub hv: f64,
    /// Direction of u (radians, atan2).
    pub angle: f64,
    /// v's direction (unit), away from the street.
    pub vx: f64,
    /// v's direction (unit), away from the street.
    pub vz: f64,
    /// The footprint boundary, counter-clockwise.
    pub poly: Poly,
    /// Storeys.
    pub floors: i64,
    /// Storey height, m.
    pub floor_h: f64,
    /// Wall kind.
    pub wall: WallKind,
    /// Roof form.
    pub roof: RoofKind,
    /// The ridge runs along u (eaves to the street) or along v (gable to the street).
    pub ridge_along_u: bool,
    /// Roof cover.
    pub cover: RoofCover,
    /// Roof pitch, rise per run.
    pub pitch: f64,
    /// Ground floor level.
    pub floor_y: f64,
    /// Optional opening through a walk-in building's floor and foundation.
    /// Local `[a_min, a_max, b_min, b_max]` in metres, along and away from the street.
    /// Set before planning. See [`TownBuilding::ground_opening`] for supported sites.
    pub floor_opening: Option<[f64; 4]>,
    /// Lowest ground under the footprint.
    pub ground_y: f64,
    /// The ground before the door, where its steps start.
    pub door_ground_y: f64,
    /// A paved landing this deep (m) before the door.
    pub door_landing: Option<f64>,
    /// Shares a side wall with a neighbour.
    pub attached: bool,
    /// Where one stands outside the door: x, z, and the yaw facing out.
    pub door: [f64; 3],
    /// People living here.
    pub household: i64,
    /// A temple's sanctuary.
    pub sanctuary: Option<Sanctuary>,
    /// Seed of its look.
    pub seed: u32,
    /// How it is built (from the site's [`Culture`]).
    pub form: BuildingForm,
    /// How it looks beyond its plan (from the site's [`Culture`]).
    pub style: Style,
}

/// Things in the town that offer people something to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(missing_docs)]
pub enum FixtureKind {
    Well,
    Stall,
    Bench,
    Table,
    Barrel,
    Forge,
    Anvil,
    Quench,
    Oven,
    Workbench,
    Trough,
    Woodpile,
    Chopblock,
    Garden,
    Washline,
    Chickens,
    Grave,
    Offering,
    Field,
    Paddock,
    Hayrack,
    Crane,
    Cargo,
    Nets,
    Fishstall,
}

/// A fixture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fixture {
    /// Its place in the list.
    pub id: usize,
    /// What it is.
    pub kind: FixtureKind,
    /// Where.
    pub x: f64,
    /// Where.
    pub z: f64,
    /// Facing (radians): where someone using it looks.
    pub yaw: f64,
    /// The building it belongs to; None for the town's (well, stalls).
    pub building: Option<usize>,
}

/// What a quarter of a capital is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuarterKind {
    /// Round the seat of rule.
    Seat,
    /// Round the temple.
    Temple,
    /// The crafts.
    Crafts,
    /// Homes.
    Common,
}

/// One stretch of a capital between two roads out.
#[derive(Clone, Debug, PartialEq)]
pub struct Quarter {
    /// What it is.
    pub kind: QuarterKind,
    /// Its outline.
    pub outline: Poly,
}

/// A planned town.
#[derive(Clone, Debug)]
pub struct TownPlan {
    /// Its seed.
    pub seed: u32,
    /// The market's middle.
    pub centre: [f64; 2],
    /// Typical radius.
    pub radius: f64,
    /// The market place.
    pub market: Poly,
    /// The outline (fields begin beyond it).
    pub outline: Poly,
    /// Roads, lanes and the edge track.
    pub streets: Vec<TownStreet>,
    /// Ground between the streets.
    pub blocks: Vec<Shape>,
    /// Building plots.
    pub lots: Vec<Lot>,
    /// Back yards and gardens.
    pub yards: Vec<Shape>,
    /// The temple's grounds and burial ground.
    pub temple_grounds: Option<Shape>,
    /// The seat of rule's walled grounds.
    pub seat_grounds: Option<Shape>,
    /// Quarters (a capital's).
    pub quarters: Vec<Quarter>,
    /// The buildings.
    pub buildings: Vec<TownBuilding>,
    /// The fixtures.
    pub fixtures: Vec<Fixture>,
    /// How its people build (the site's).
    pub culture: Culture,
    /// Quarters of other peoples (the site's).
    pub districts: Vec<District>,
    /// Its harbour (a town by the sea): quay, piers and berths.
    pub harbour: Option<HarbourPlan>,
    /// Its wall, gates and towers, if it has one.
    pub wall: Option<TownWall>,
    /// The fields, farmsteads, paddocks, fences and haystacks round it
    /// (empty unless [`TownSite::farmland`]); the farms' buildings are in
    /// `buildings`, their tracks in `streets`, their fixtures in `fixtures`.
    pub farmland: Farmland,
    /// A war town's arena and dressing ([`Culture::fortress`]).
    pub fortress: Option<super::fortress::FortressPlan>,
}

/// A yard forge's half width along the wall and its flue's top (m).
const FORGE_HALF: f64 = 0.6;
const FORGE_TOP: f64 = 2.7;
/// The quench tub keeps this far along the front from the door's middle (m).
const QUENCH_DOOR: f64 = 1.8;

impl TownPlan {
    /// From the market to the quay, including its ramp. This is the actual
    /// reserved street used to cut plots and gates, in the outward direction.
    pub fn harbour_way(&self) -> Option<&TownStreet> {
        let approach = self.harbour.as_ref()?.approach();
        self.streets
            .iter()
            .find(|s| s.kind == StreetKind::Lane && s.pts.ends_with(approach.as_flattened()))
    }
}

/// Road, lane and edge-track widths (m).
pub const ROAD_W: f64 = 6.0;
/// Lane width (m).
pub const LANE_W: f64 = 4.0;
/// Edge track width (m).
pub const TRACK_W: f64 = 3.0;

const NUDGE_MAX: f64 = 2.5;
const NUDGE_STEP: f64 = 0.25;
const NUDGE_TURNS: [f64; 5] = [0.0, PI / 4.0, -PI / 4.0, PI / 2.0, -PI / 2.0];
/// A fixture keeps this far from water (m).
const FIXTURE_REACH: f64 = 1.8;

fn forge_house(b: &mut TownBuilding) {
    b.wall = WallKind::Stone;
    if b.cover == RoofCover::Thatch {
        b.cover = RoofCover::Slate;
    }
}

fn sum_area(s: &[Shape]) -> f64 {
    s.iter().map(shape_area).sum()
}

/// The index of the first item with the least key (as a stable sort's first).
fn first_min<T, K: PartialOrd>(
    items: impl IntoIterator<Item = T>,
    key: impl Fn(&T) -> K,
) -> Option<T> {
    let mut best: Option<(T, K)> = None;
    for it in items {
        let k = key(&it);
        if best.as_ref().is_none_or(|(_, bk)| k < *bk) {
            best = Some((it, k));
        }
    }
    best.map(|(t, _)| t)
}

/// Collects fixtures, each nudged off the walls as little as will do.
struct Fixer<'w> {
    list: Vec<Fixture>,
    wet: &'w dyn Fn(f64, f64) -> bool,
    /// The quay and its reserved market street. Mutate only via Fixer::add.
    quay: Option<(&'w HarbourPlan, &'w [f64])>,
}

impl Fixer<'_> {
    fn wet_at(&self, x: f64, z: f64) -> bool {
        wet_near(self.wet, x, z, FIXTURE_REACH)
            && !self.quay.is_some_and(|(h, _)| point_in_poly(&h.quay, x, z))
    }
    fn add(
        &mut self,
        buildings: &[TownBuilding],
        kind: FixtureKind,
        x: f64,
        z: f64,
        yaw: f64,
        building: Option<usize>,
    ) {
        if self.wet_at(x, z) {
            return;
        }
        if buildings.iter().any(|b| point_in_poly(&b.poly, x, z)) {
            return;
        }
        let polys: Vec<&Poly> = buildings
            .iter()
            .filter(|b| (b.cx - x).hypot(b.cz - z) < b.hu.hypot(b.hv) + 6.0)
            .map(|b| &b.poly)
            .collect();
        let mut f = Fixture {
            id: self.list.len(),
            kind,
            x,
            z,
            yaw,
            building,
        };
        let mut near: Option<&Poly> = None;
        let mut nd = f64::INFINITY;
        for p in &polys {
            let d = dist_to_poly(p, x, z);
            if d < nd {
                nd = d;
                near = Some(p);
            }
        }
        let (mut ox, mut oz) = (1.0, 0.0);
        if let Some(p) = near {
            let e = 0.05;
            let gx = dist_to_poly(p, x + e, z) - dist_to_poly(p, x - e, z);
            let gz = dist_to_poly(p, x, z + e) - dist_to_poly(p, x, z - e);
            let g = gx.hypot(gz);
            if g > 1e-6 {
                ox = gx / g;
                oz = gz / g;
            }
        }
        let mut d = 0.0;
        while d <= NUDGE_MAX + 1e-6 {
            let turns: &[f64] = if d != 0.0 { &NUDGE_TURNS } else { &[0.0] };
            for &turn in turns {
                let (c, s) = (turn.cos(), turn.sin());
                f.x = x + (ox * c - oz * s) * d;
                f.z = z + (ox * s + oz * c) * d;
                if self.wet_at(f.x, f.z) || !fixture_clear(&f, &polys, point_in_poly, dist_to_poly)
                {
                    continue;
                }
                // Keep a continuous walking lane down the middle, including
                // the mouths of the street in the market and on the quay.
                // Try another nudge before giving up this fixture's place.
                if let Some((h, way)) = self.quay {
                    if let Some((a, b)) = fixture_solid(kind) {
                        let reach = if kind == FixtureKind::Washline {
                            FIXTURE_REACH
                        } else {
                            a.hypot(b)
                        };
                        if h.blocks_approach(f.x, f.z) || dist_to_line(way, f.x, f.z) < 1.15 + reach
                        {
                            continue;
                        }
                    }
                }
                self.list.push(f);
                return;
            }
            d += NUDGE_STEP;
        }
    }
}

/// A house this near the quay (its door, m) fronts it: the harbour's trades take such houses.
const QUAY_FRONT: f64 = 6.0;
/// A door this near the quay (m, its doorstep) opens onto its paving.
const QUAY_DOOR: f64 = 0.5;
/// Where none fronts it, the harbour's trades take the nearest houses within this of the quay (m).
const QUAY_NEAR: f64 = 30.0;

/// The way from the market down to the quay: from the market's middle to the quay's middle, a little bent.
fn harbour_way(market: &[f64], h: &HarbourPlan, bend_m: f64) -> Poly {
    let [mx, mz] = poly_centroid(market);
    // Aim at the foot of the ramp, then walk squarely up its centre.
    let [[qx, qz], end] = h.approach();
    let l = (qx - mx).hypot(qz - mz).max(1e-6);
    let k = ((l / 14.0).round() as usize).max(2);
    let mut pts = Vec::new();
    for j in 0..k {
        let t = j as f64 / k as f64;
        let bend = (t * PI).sin() * bend_m.clamp(-l * 0.2, l * 0.2);
        pts.push(mx + (qx - mx) * t - ((qz - mz) / l) * bend);
        pts.push(mz + (qz - mz) * t + ((qx - mx) / l) * bend);
    }
    pts.extend([qx, qz]);
    pts.extend(end);
    pts
}

/// The harbour's fixtures on the quay: a crane by each pier's root, cargo
/// stacked by it, nets drying along the quay and a few fish stalls in a row,
/// all a little in from the water's edge.
fn harbour_fixtures(h: &HarbourPlan, fx: &mut Fixer, r: &mut Rng, buildings: &[TownBuilding]) {
    let n = h.edge.len() / 2;
    // Cranes and cargo are the warehouses' work, nets the fisherfolk's; else the harbour master's people's.
    let nearest_of = |trade: &str, x: f64, z: f64| {
        first_min(buildings.iter().filter(|b| b.trade == trade), |b| {
            (b.cx - x).hypot(b.cz - z)
        })
        .map(|b| b.id)
    };
    let owner = |trade: &str, x: f64, z: f64| {
        nearest_of(trade, x, z).or_else(|| nearest_of("harbourmaster", x, z))
    };
    let at = |i: i64, inland: f64, along: f64| -> (f64, f64, f64) {
        let k = i.clamp(0, n as i64 - 1) as usize;
        let (ox, oz) = (h.out[k * 2], h.out[k * 2 + 1]);
        (
            h.edge[k * 2] - ox * inland - oz * along,
            h.edge[k * 2 + 1] - oz * inland + ox * along,
            oz.atan2(ox),
        )
    };
    let nearest = |x: f64, z: f64| {
        first_min(0..n, |&i| (h.edge[i * 2] - x).hypot(h.edge[i * 2 + 1] - z)).unwrap_or(0)
    };
    let mut used: Vec<usize> = Vec::new();
    for p in &h.piers {
        let i = nearest(p.x0, p.z0);
        used.push(i);
        let side = if r.chance(0.5) { 1.0 } else { -1.0 };
        // The crane faces the water; the cargo waits behind it.
        let (x, z, yaw) = at(i as i64, 3.2, side * (p.half + 3.5));
        let o = owner("warehouse", x, z);
        fx.add(buildings, FixtureKind::Crane, x, z, yaw, o);
        let (cx, cz, _) = at(i as i64, 7.5, side * (p.half + 4.5));
        let t = r.range(-0.3, 0.3);
        let o = owner("warehouse", cx, cz);
        fx.add(buildings, FixtureKind::Cargo, cx, cz, yaw + t, o);
        let (dx, dz, _) = at(i as i64, 7.5, -side * (p.half + 5.0));
        let t = r.range(-0.3, 0.3);
        let o = owner("warehouse", dx, dz);
        fx.add(buildings, FixtureKind::Cargo, dx, dz, yaw + t, o);
    }
    // Along the rest of the quay: nets and fish stalls, clear of the piers' roots.
    let free = |i: usize| {
        used.iter()
            .all(|&u| (u as f64 - i as f64).abs() * 4.0 > 14.0)
    };
    let mut stalls = 0;
    let mut i = 2;
    while i + 2 < n {
        if free(i) {
            let roll = r.float();
            if roll < 0.3 && stalls < 4 {
                let (x, z, yaw) = at(i as i64, 6.0, 0.0);
                fx.add(buildings, FixtureKind::Fishstall, x, z, yaw, None);
                stalls += 1;
            } else if roll < 0.55 {
                let (x, z, yaw) = at(i as i64, 4.5, 0.0);
                let o = owner("fisher", x, z);
                fx.add(buildings, FixtureKind::Nets, x, z, yaw, o);
            }
        }
        i += 3;
    }
}

/// Plans a town on `site`. The same site gives the same town.
pub fn plan_town(site: &TownSite) -> TownPlan {
    let seed = derive_seed(site.seed, &[Part::S("town")]);
    let mut rng = Rng::new(seed);
    let s = size_rules(site.size);
    let radius = match site.radius {
        Some(r) => r,
        None => rng.range(s.radius.0, s.radius.1) * K,
    };
    let (cx, cz) = (site.x, site.z);
    let water = site.water;
    let wet_fn = move |x: f64, z: f64| water.is_some_and(|w| w(x, z) > 0.0);
    let wet: &dyn Fn(f64, f64) -> bool = &wet_fn;
    let height = site.height;

    // 1. The market place: an irregular triangle or quadrangle.
    let market = market_place(&mut rng.fork(&["market".into()]), cx, cz, s.market);

    // 2. The roads out, following the land.
    let dirs = match &site.roads {
        Some(d) => d.clone(),
        None if s.by_road => through_road(&mut rng.fork(&["roads".into()])),
        None => road_directions(&mut rng.fork(&["roads".into()]), s.roads),
    };
    // Out through the town and on through the fields.
    let road_length = radius * 1.5
        + if site.farmland {
            farmland_reach(radius) * 1.25 + 20.0
        } else {
            0.0
        };
    let mut roads: Vec<Poly> = dirs
        .iter()
        .enumerate()
        .map(|(i, &d)| {
            trace_road(
                site,
                &mut rng.fork(&["road".into(), i.into()]),
                cx,
                cz,
                d,
                road_length,
            )
        })
        .collect();

    // 3. The outline: round, but grown along the roads, and stopping short of water.
    let mut outline = town_outline(
        &Noise::new(derive_seed(seed, &["outline".into()])),
        cx,
        cz,
        radius,
        &dirs,
        wet,
        height,
    );
    // A town by the sea: its quay along the waterline, piers out over the water, and a way down from the market to it.
    let depth = |x: f64, z: f64| site.water.map_or(0.0, |w| w(x, z));
    let harbour = site
        .harbour
        .as_ref()
        .and_then(|h| plan_harbour(h, cx, cz, radius, height, &depth, 1.15, 30.0));
    // Every approach through the wall belongs in this list before the
    // ring is placed. Only the country roads continue through the fields.
    let through = roads.len();
    if let Some(h) = &harbour {
        roads.push(harbour_way(&market, h, 6.));
    }
    // A wall (a capital's, or the site's), a little outside the edge, a gate
    // on each road. Edge, wall, towers and gates stand dry: where a brook
    // between two rays still crosses them, the town draws back from it.
    let wall = match site.wall.or(s.wall) {
        Some(rules) => {
            let kind = site.culture.rampart;
            let build = |o: &Poly| town_wall(o, &roads, rules, ROAD_W, height, kind);
            // A dry stone quay can itself cut through the curtain wall.
            // Draw the wall and flanking towers inland of its paving and
            // ramp so the gate opens onto the approach, never on a pier.
            let keep_clear = |x, z| {
                wet(x, z)
                    || harbour
                        .as_ref()
                        .is_some_and(|h| point_in_poly(&h.quay, x, z) || h.blocks_approach(x, z))
            };
            let mut wall = keep_dry(&mut outline, cx, cz, &keep_clear, Some(&build), rules.out);
            // At a glancing crossing the street can hit the wall either
            // side of an open gate. Try alternate bends before cutting
            // plots. Retain the dry outline, and move gate and lane together.
            if let (Some(h), Some(w)) = (&harbour, &wall) {
                if !lane_clear(w, &roads[through], 1.3) {
                    let mut trial = roads.clone();
                    for bend in [0., -6., -12., -18., -24., -30., -36., 12., 18., 24.] {
                        trial[through] = harbour_way(&market, h, bend);
                        let next = town_wall(&outline, &trial, rules, ROAD_W, height, kind);
                        if lane_clear(&next, &trial[through], 1.3)
                            && wet_spots(&outline, &keep_clear, Some(&next), rules.out).is_empty()
                        {
                            roads = trial;
                            wall = Some(next);
                            break;
                        }
                    }
                }
            }
            wall
        }
        None => keep_dry(&mut outline, cx, cz, wet, None, 0.0),
    };
    // The town comes down to its quay (the outline keeps short of the water, the quay runs along it).
    if let Some(h) = &harbour {
        let joined = union(&[outline.clone(), h.quay.clone()]);
        if let Some(big) = joined
            .iter()
            .max_by(|a, b| shape_area(a).total_cmp(&shape_area(b)))
        {
            outline = ensure_ccw(big.outer.clone());
        }
    }

    // 4. The ground between: the outline less roads, market and edge track, split by lanes.
    let mut streets: Vec<TownStreet> = roads
        .iter()
        .enumerate()
        .map(|(i, pts)| TownStreet {
            kind: if i == through {
                StreetKind::Lane
            } else {
                StreetKind::Road
            },
            pts: pts.clone(),
            width: ROAD_W,
            closed: false,
        })
        .collect();
    streets.push(TownStreet {
        kind: StreetKind::Track,
        pts: outline.clone(),
        width: TRACK_W,
        closed: true,
    });
    let mut open_polys = shapes_to_polys(&stroke_polylines(
        &roads,
        ROAD_W / 2.0,
        Join::Round,
        Cap::Round,
    ));
    open_polys.push(market.clone());
    if let Some(h) = &harbour {
        open_polys.push(h.quay.clone());
    }
    let open = union(&open_polys);
    let sectors = difference(std::slice::from_ref(&outline), &shapes_to_polys(&open));
    let mut lanes: Vec<Poly> = Vec::new();
    let mut lr = rng.fork(&["lanes".into()]);
    if let Some(lanes_rule) = s.lanes {
        for sec in &sectors {
            if shape_area(sec) < 400.0 * K * K {
                continue;
            }
            for ch in organic_cuts(
                &sec.outer,
                (lanes_rule.0 * K, lanes_rule.1 * K),
                &mut lr,
                14.0 * K,
            )
            .cuts
            {
                lanes.push(crooked(&ch, &mut lr));
            }
        }
    }
    for pts in &lanes {
        streets.push(TownStreet {
            kind: StreetKind::Lane,
            pts: pts.clone(),
            width: LANE_W,
            closed: false,
        });
    }
    let mut ring = outline.clone();
    ring.push(outline[0]);
    ring.push(outline[1]);
    let mut cut_polys = shapes_to_polys(&stroke_polylines(
        &lanes,
        LANE_W / 2.0,
        Join::Round,
        Cap::Round,
    ));
    cut_polys.extend(shapes_to_polys(&stroke_polylines(
        &[ring],
        TRACK_W / 2.0,
        Join::Round,
        Cap::Butt,
    )));
    let cut = union(&cut_polys);
    let cut_p = shapes_to_polys(&cut);
    let mut blocks: Vec<Shape> = Vec::new();
    for sec in &sectors {
        for b in difference(std::slice::from_ref(&sec.outer), &cut_p) {
            if shape_area(&b) > 150.0 * K * K {
                blocks.push(b);
            }
        }
    }

    // 5. The temple takes a walled plot near the market; the rest is cut into plots.
    let mut lots: Vec<Lot> = Vec::new();
    let mut yards: Vec<Shape> = Vec::new();
    let mut buildings: Vec<TownBuilding> = Vec::new();
    let mut fx = Fixer {
        list: Vec::new(),
        wet,
        quay: harbour.as_ref().map(|h| (h, roads[through].as_slice())),
    };
    let dist = |x: f64, z: f64| s.inner.max((x - cx).hypot(z - cz) / radius * s.spread);
    let near = |b: &Shape| {
        let mut m = f64::INFINITY;
        for i in (0..b.outer.len()).step_by(2) {
            m = m.min(dist(b.outer[i], b.outer[i + 1]));
        }
        m
    };
    let mut temple_grounds: Option<Shape> = None;
    let mut plots: Vec<Shape> = if s.by_road {
        Vec::new()
    } else {
        blocks.clone()
    };
    let mut crr = rng.fork(&["temple".into()]);
    let mut cands: Vec<&Shape> = blocks
        .iter()
        .filter(|b| {
            s.temple && near(b) < (s.inner + 0.15).max(0.4) && shape_area(b) > 900.0 * K * K
        })
        .collect();
    cands.sort_by(|a, b| near(a).total_cmp(&near(b)));
    for blk in cands {
        let Some(yard) = grounds_in(blk, cx, cz, &mut crr, K) else {
            continue;
        };
        let Some(b) = temple_on(&yard, buildings.len(), site, &mut crr) else {
            continue;
        };
        buildings.push(b);
        splice_plot(&mut plots, blk, &yard);
        temple_grounds = Some(yard);
        break;
    }
    // A capital's seat of rule takes walled grounds of its own near the market too.
    let mut seat_grounds: Option<Shape> = None;
    let mut srr = rng.fork(&["seat".into()]);
    if s.seat || (site.culture.fortress && site.size >= 2.0) {
        let mut cands: Vec<Shape> = plots
            .iter()
            .filter(|b| near(b) < 0.45 && shape_area(b) > 1600.0 * K * K)
            .cloned()
            .collect();
        cands.sort_by(|a, b| near(a).total_cmp(&near(b)));
        for blk in &cands {
            let Some(yard) = grounds_in(blk, cx, cz, &mut srr, 1.3 * K) else {
                continue;
            };
            let Some(b) = seat_on(&yard, buildings.len(), site, &mut srr) else {
                continue;
            };
            buildings.push(b);
            splice_plot(&mut plots, blk, &yard);
            seat_grounds = Some(yard);
            break;
        }
    }
    let zone_rules = |d: f64| {
        let (w, dp) = if d < 0.42 {
            ((6.0, 10.0), (12.0, 17.0))
        } else if d < 0.78 {
            ((8.0, 13.0), (13.0, 19.0))
        } else {
            ((12.0, 19.0), (16.0, 25.0))
        };
        LotRules {
            width: (w.0 * K, w.1 * K),
            depth: (dp.0 * K, dp.1 * K),
        }
    };
    let mut lot_rng = rng.fork(&["lots".into()]);
    for blk in &plots {
        let c = poly_centroid(&blk.outer);
        let got = perimeter_lots(blk, &zone_rules(dist(c[0], c[1])), &mut lot_rng);
        for l in got.lots {
            if !poly_wet(&l.poly, wet) {
                lots.push(l);
            }
        }
        yards.extend(got.yards);
    }

    // 6. A house on every plot that holds one (by the road: one on each side of it, facing it).
    let mut br = rng.fork(&["houses".into()]);
    for (li, lot) in lots.iter().enumerate() {
        if let Some(b) = house_on(
            lot,
            li as i64,
            buildings.len(),
            &dist,
            site,
            &mut br,
            &buildings,
        ) {
            buildings.push(b);
        }
    }
    if s.by_road {
        let more = by_the_road(&roads[0], buildings.len(), site, &mut br);
        buildings.extend(more);
    }

    // 7. Trades.
    let mut tr = rng.fork(&["trades".into()]);
    let near_market = |b: &TownBuilding| dist_to_poly(&market, b.door[0], b.door[1]);
    let on_road = |b: &TownBuilding| {
        roads[..through]
            .iter()
            .map(|r| dist_to_line(r, b.door[0], b.door[1]))
            .fold(f64::INFINITY, f64::min)
    };
    let is_home = |b: &TownBuilding| matches!(b.kind, BuildingKind::House | BuildingKind::Cottage);
    let homes = |bs: &[TownBuilding]| -> Vec<usize> {
        (0..bs.len()).filter(|&i| is_home(&bs[i])).collect()
    };
    let area = |b: &TownBuilding| b.hu * b.hv;
    fn take(
        bs: &mut [TownBuilding],
        i: Option<usize>,
        kind: BuildingKind,
        trade: &str,
    ) -> Option<usize> {
        let i = i?;
        bs[i].kind = kind;
        bs[i].trade = trade.to_string();
        // A taproom is a hall: higher than a home's rooms.
        if kind == BuildingKind::Inn {
            bs[i].floor_h += 0.6;
        }
        Some(i)
    }
    // By the sea the inn is the sailors' tavern on the quay, the harbour master keeps a hall there and cargo waits in warehouses.
    let on_quay = |b: &TownBuilding| {
        harbour.as_ref().map_or(f64::INFINITY, |h| {
            dist_to_poly(&h.quay, b.door[0], b.door[1])
        })
    };
    // The houses fronting the quay, biggest first; where too few front it, the nearest to it after them.
    let quay_front = |bs: &[TownBuilding]| -> Option<usize> {
        let h = homes(bs);
        first_min(
            h.iter().copied().filter(|&i| on_quay(&bs[i]) < QUAY_FRONT),
            |&i| -area(&bs[i]),
        )
        .or_else(|| {
            first_min(
                h.iter().copied().filter(|&i| on_quay(&bs[i]) < QUAY_NEAR),
                |&i| on_quay(&bs[i]),
            )
        })
    };
    let mut tavern = None;
    if harbour.is_some() {
        if s.inn {
            let pick = quay_front(&buildings);
            tavern = take(&mut buildings, pick, BuildingKind::Inn, "innkeeper");
            if let Some(i) = tavern {
                buildings[i].floors = buildings[i].floors.max(2);
                buildings[i].household = 4;
            }
        }
        let pick = quay_front(&buildings);
        if let Some(i) = take(&mut buildings, pick, BuildingKind::Hall, "harbourmaster") {
            buildings[i].floors = buildings[i].floors.max(2);
            buildings[i].wall = WallKind::Stone;
            buildings[i].household = 2;
        }
        let piers = harbour.as_ref().map_or(0, |h| h.piers.len());
        for _ in 0..3.min(piers + 1) {
            let pick = quay_front(&buildings);
            if let Some(i) = take(&mut buildings, pick, BuildingKind::Workshop, "warehouse") {
                buildings[i].floors = buildings[i].floors.max(3);
            }
        }
        // Fisherfolk mend their nets on the quay; beside them the herbalist brews for the harbour.
        for trade in ["fisher", "herbalist"] {
            let pick = quay_front(&buildings);
            take(&mut buildings, pick, BuildingKind::Workshop, trade);
        }
    }
    if s.inn && tavern.is_none() {
        let h = homes(&buildings);
        let pick = first_min(
            h.iter()
                .copied()
                .filter(|&i| near_market(&buildings[i]) < 8.0),
            |&i| -area(&buildings[i]),
        )
        .or_else(|| {
            first_min(h.iter().copied(), |&i| {
                dist(buildings[i].cx, buildings[i].cz)
            })
        });
        if let Some(i) = take(&mut buildings, pick, BuildingKind::Inn, "innkeeper") {
            let extra = if tr.chance(0.4) { 1 } else { 0 };
            buildings[i].floors = buildings[i].floors.max(2) + extra;
            buildings[i].household = 4;
        }
    }
    if s.hall {
        let h = homes(&buildings);
        let pick = first_min(
            h.iter()
                .copied()
                .filter(|&i| near_market(&buildings[i]) < 8.0),
            |&i| -area(&buildings[i]),
        )
        .or_else(|| first_min(h.iter().copied(), |&i| near_market(&buildings[i])));
        if let Some(i) = take(&mut buildings, pick, BuildingKind::Hall, "reeve") {
            buildings[i].floors = 2;
            buildings[i].wall = WallKind::Timber;
            buildings[i].household = 2;
        }
    }
    if s.bakery {
        let mut h: Vec<usize> = homes(&buildings)
            .into_iter()
            .filter(|&i| dist(buildings[i].cx, buildings[i].cz) < 0.5)
            .collect();
        h.sort_by(|&a, &b| near_market(&buildings[a]).total_cmp(&near_market(&buildings[b])));
        take(
            &mut buildings,
            h.get(1).copied(),
            BuildingKind::Bakery,
            "baker",
        );
    }
    // A town that has a smith always has the smithy: on a road out if a house stands there, else the house nearest a road, farthest out.
    if s.smithy {
        let h = homes(&buildings);
        let pick = first_min(
            h.iter().copied().filter(|&i| {
                on_road(&buildings[i]) < 6.0 && dist(buildings[i].cx, buildings[i].cz) > 0.45
            }),
            |&i| -dist(buildings[i].cx, buildings[i].cz),
        )
        .or_else(|| {
            first_min(h.iter().copied(), |&i| {
                (
                    js_round(on_road(&buildings[i]) / 6.0),
                    -dist(buildings[i].cx, buildings[i].cz),
                )
            })
        });
        if let Some(i) = take(&mut buildings, pick, BuildingKind::Smithy, "smith") {
            forge_house(&mut buildings[i]);
        }
    }
    // A capital has more of each, spread over the town: the next, apart from those there are.
    let apart = |bs: &[TownBuilding], kind: BuildingKind, m: f64, b: &TownBuilding| {
        bs.iter()
            .all(|o| o.kind != kind || (o.cx - b.cx).hypot(o.cz - b.cz) >= m)
    };
    for _ in 1..s.inns {
        let h = homes(&buildings);
        let pick = first_min(
            h.into_iter().filter(|&i| {
                on_road(&buildings[i]) < 6.0
                    && dist(buildings[i].cx, buildings[i].cz) < 0.8
                    && apart(&buildings, BuildingKind::Inn, 90.0, &buildings[i])
            }),
            |&i| -area(&buildings[i]),
        );
        if let Some(i) = take(&mut buildings, pick, BuildingKind::Inn, "innkeeper") {
            buildings[i].floors = buildings[i].floors.max(2);
            buildings[i].household = 4;
        }
    }
    for _ in 1..s.bakeries {
        let h = homes(&buildings);
        let pick = first_min(
            h.into_iter().filter(|&i| {
                dist(buildings[i].cx, buildings[i].cz) < 0.7
                    && apart(&buildings, BuildingKind::Bakery, 80.0, &buildings[i])
            }),
            |&i| near_market(&buildings[i]),
        );
        take(&mut buildings, pick, BuildingKind::Bakery, "baker");
    }
    for _ in 1..s.smithies {
        let h = homes(&buildings);
        let pick = first_min(
            h.into_iter().filter(|&i| {
                on_road(&buildings[i]) < 6.0
                    && dist(buildings[i].cx, buildings[i].cz) > 0.45
                    && apart(&buildings, BuildingKind::Smithy, 120.0, &buildings[i])
            }),
            |&i| -dist(buildings[i].cx, buildings[i].cz),
        );
        if let Some(i) = take(&mut buildings, pick, BuildingKind::Smithy, "smith") {
            forge_house(&mut buildings[i]);
        }
    }
    if s.stable {
        let h = homes(&buildings);
        let pick = first_min(
            h.into_iter().filter(|&i| {
                on_road(&buildings[i]) < 6.0 && dist(buildings[i].cx, buildings[i].cz) > 0.6
            }),
            |&i| -area(&buildings[i]),
        );
        take(&mut buildings, pick, BuildingKind::Stable, "carter");
    }
    {
        let h = homes(&buildings);
        let pick = first_min(
            h.into_iter()
                .filter(|&i| water_near(&buildings[i], wet, 22.0)),
            |&i| -dist(buildings[i].cx, buildings[i].cz),
        );
        take(&mut buildings, pick, BuildingKind::Mill, "miller");
    }
    let mut crafts: Vec<&str> = [
        "weaver",
        "cobbler",
        "carpenter",
        "cooper",
        "potter",
        "tailor",
        "chandler",
        "butcher",
        "tanner",
        "dyer",
        "glazier",
        "fletcher",
        "bowyer",
        "armourer",
        "jeweller",
        "bookbinder",
    ]
    .into_iter()
    .take(s.crafts)
    .collect();
    // Quarters (a capital's): the crafts take the crafts quarter first.
    let quarters = if s.quarters {
        quarters_of(&sectors, &buildings)
    } else {
        Vec::new()
    };
    let crafts_q = quarters.iter().find(|q| q.kind == QuarterKind::Crafts);
    let in_crafts =
        |b: &TownBuilding| crafts_q.is_some_and(|q| point_in_poly(&q.outline, b.cx, b.cz));
    let mut shops: Vec<usize> = homes(&buildings)
        .into_iter()
        .filter(|&i| {
            on_road(&buildings[i]) < 6.0
                || near_market(&buildings[i]) < 8.0
                || in_crafts(&buildings[i])
        })
        .collect();
    tr.shuffle(&mut shops);
    if crafts_q.is_some() {
        shops.sort_by_key(|&i| !in_crafts(&buildings[i]));
    }
    if !crafts.is_empty() {
        for i in shops {
            if crafts.is_empty() || !tr.chance(0.55) {
                continue;
            }
            let c = crafts.remove(0);
            take(&mut buildings, Some(i), BuildingKind::Workshop, c);
        }
    }

    // 7b. The kinds a game walks into grow: plain houses in their way give way to them.
    if !site.grow.is_empty() {
        let mut keep: Vec<Poly> = shapes_to_polys(&open);
        keep.extend(shapes_to_polys(&cut));
        if let Some(t) = &temple_grounds {
            keep.push(t.outer.clone());
        }
        if let Some(t) = &seat_grounds {
            keep.push(t.outer.clone());
        }
        let keep_out = union(&keep);
        let lookup = |v: &[(BuildingKind, f64)], k: BuildingKind| {
            v.iter().find(|(kk, _)| *kk == k).map(|(_, f)| *f)
        };
        let order: Vec<(usize, BuildingKind)> = buildings.iter().map(|b| (b.id, b.kind)).collect();
        for (id, kind) in order {
            let Some(f) = lookup(&site.grow, kind) else {
                continue;
            };
            if f <= 1.0 {
                continue;
            }
            let Some(at) = buildings.iter().position(|b| b.id == id) else {
                continue;
            };
            let most = lookup(&site.grow_most, kind).unwrap_or(f64::INFINITY);
            let b = &buildings[at];
            let factor = f.min(most / (2.0 * b.hu)).min(most / (2.0 * b.hv)).max(1.0);
            let gone = grow_building(&mut buildings, at, factor, &outline, &keep_out, site, wet);
            buildings.retain(|b| !gone.contains(&b.id));
            let at = buildings.iter().position(|b| b.id == id).unwrap();
            if let Some(h) = lookup(&site.grow_height, kind) {
                if h > buildings[at].floor_h {
                    buildings[at].floor_h = h;
                }
            }
        }
        // Ids are places in the list.
        for (i, b) in buildings.iter_mut().enumerate() {
            b.id = i;
        }
    }

    // A door that opens onto the quay is walked up to from its paving: a landing at the paving's height reaches over
    // to it from the wall, and its steps (if any) start there.
    if let Some(h) = &harbour {
        for b in &mut buildings {
            let on = point_in_poly(&h.quay, b.door[0], b.door[1])
                || dist_to_poly(&h.quay, b.door[0], b.door[1]) < QUAY_DOOR;
            if !on || h.quay_y <= b.door_ground_y {
                continue;
            }
            let mut d = 0.0;
            while d < 3.0
                && !point_in_poly(&h.quay, b.cx - b.vx * (b.hv + d), b.cz - b.vz * (b.hv + d))
            {
                d += 0.05;
            }
            b.door_ground_y = h.quay_y;
            b.door_landing = Some(d + 0.1);
        }
    }

    // 8. The fixtures.
    let mut fr = rng.fork(&["fixtures".into()]);
    if let Some(h) = &harbour {
        harbour_fixtures(h, &mut fx, &mut fr, &buildings);
    }
    let [mx, mz] = poly_centroid(&market);
    let (a, b, c) = (fr.range(-3.0, 3.0), fr.range(-3.0, 3.0), fr.range(-PI, PI));
    // A war town's market is its duelling arena (planned last, over the whole plan).
    let war = site.culture.fortress;
    if !war {
        fx.add(&buildings, FixtureKind::Well, mx + a, mz + b, c, None);
    }
    let mn = market.len() / 2;
    if s.stalls && !war {
        for i in 0..mn {
            let (ax, az) = (market[i * 2], market[i * 2 + 1]);
            let (bx, bz) = (market[((i + 1) % mn) * 2], market[((i + 1) % mn) * 2 + 1]);
            let l = (bx - ax).hypot(bz - az);
            let (ux, uz) = ((bx - ax) / l, (bz - az) / l);
            let (in_x, in_z) = (-uz, ux); // the market is counter-clockwise: inward is to the left
            let n = (l / 7.0).floor() as usize;
            for k in 0..n {
                if !fr.chance(0.6) {
                    continue;
                }
                let t = (k as f64 + 0.5) * (l / n as f64);
                let (sx, sz) = (ax + ux * t + in_x * 3.2, az + uz * t + in_z * 3.2);
                if fx
                    .list
                    .iter()
                    .any(|f| f.kind == FixtureKind::Stall && (f.x - sx).hypot(f.z - sz) < 3.4)
                {
                    continue;
                }
                fx.add(
                    &buildings,
                    FixtureKind::Stall,
                    sx,
                    sz,
                    in_z.atan2(in_x),
                    None,
                );
            }
        }
    }
    let (a, b, c) = (fr.range(-6.0, 6.0), fr.range(-6.0, 6.0), fr.range(-PI, PI));
    if !war {
        fx.add(&buildings, FixtureKind::Bench, mx + a, mz + b, c, None);
    }
    for bi in 0..buildings.len() {
        let bd = &buildings[bi];
        let [dx, dz, yaw] = bd.door;
        let (ux, uz) = (bd.angle.cos(), bd.angle.sin());
        let mut side = if fr.chance(0.5) { 1.0 } else { -1.0 };
        let (back_x, back_z) = (bd.cx + bd.vx * (bd.hv + 1.2), bd.cz + bd.vz * (bd.hv + 1.2));
        let id = Some(bd.id);
        let bs = &buildings;
        match bd.kind {
            BuildingKind::Temple => {}
            BuildingKind::Smithy => {
                // The yard work before the front, seen from the street: a forge with its back to the wall, the anvil
                // out before it, the smith between them, the quench tub by his hand.
                let (ox, oz) = (-bd.vx, -bd.vz);
                let at = |u: f64, o: f64, side: f64| -> (f64, f64) {
                    (
                        bd.cx - bd.vx * (bd.hv + o) + ux * u * side,
                        bd.cz - bd.vz * (bd.hv + o) + uz * u * side,
                    )
                };
                // Along the front where no window or door is behind the forge's hood and flue.
                let shape = house_shape(bd);
                let mut front: Vec<(f64, f64)> = Vec::new();
                for st in shape.storeys.iter().filter(|st| st.y0 < FORGE_TOP) {
                    for w in st
                        .walls
                        .iter()
                        .filter(|w| w.id == super::building::WallSide::Front)
                    {
                        let len = (w.a1 - w.a0).hypot(w.b1 - w.b0);
                        let da = (w.a1 - w.a0) / len;
                        for q in &w.opens {
                            let (p0, p1) = (w.a0 + da * q.s0, w.a0 + da * q.s1);
                            front.push((p0.min(p1), p0.max(p1)));
                        }
                    }
                }
                let free = |a: f64| {
                    !front
                        .iter()
                        .any(|&(a0, a1)| a + FORGE_HALF > a0 - 0.1 && a - FORGE_HALF < a1 + 0.1)
                };
                let mut u = bd.hu + 1.1;
                'found: for sd in [side, -side] {
                    let mut k = 1.9;
                    while k <= bd.hu - FORGE_HALF + 1e-6 {
                        if free(sd * k) {
                            u = k;
                            side = sd;
                            break 'found;
                        }
                        k += 0.1;
                    }
                }
                let mut room = 0.75;
                while room < 3.1
                    && !streets.iter().any(|st| {
                        let (px, pz) = at(u, room + 0.1, side);
                        !st.closed && dist_to_line(&st.pts, px, pz) < st.width / 2.0 + 0.2
                    })
                {
                    room += 0.1;
                }
                let (px, pz) = at(u, 0.75, side);
                fx.add(bs, FixtureKind::Forge, px, pz, yaw + PI, id);
                // Room for the smith between the forge (maybe nudged off the wall) and the anvil.
                let forge_out = match fx.list.last() {
                    Some(f) if f.kind == FixtureKind::Forge && f.building == id => {
                        (f.x - bd.cx) * ox + (f.z - bd.cz) * oz - bd.hv
                    }
                    _ => 0.75,
                };
                let o = (forge_out + 1.45).max((room - 0.4).min(2.6));
                let (px, pz) = at(u, o, side);
                fx.add(bs, FixtureKind::Anvil, px, pz, yaw, id);
                let qu = if u - 1.1 < QUENCH_DOOR {
                    u + 1.1
                } else {
                    u - 1.1
                };
                let (px, pz) = at(qu, o - 0.5, side);
                fx.add(bs, FixtureKind::Quench, px, pz, yaw, id);
                fx.add(bs, FixtureKind::Woodpile, back_x, back_z, yaw, id);
            }
            BuildingKind::Inn => {
                fx.add(
                    bs,
                    FixtureKind::Table,
                    dx + ux * 2.2,
                    dz + uz * 2.2,
                    yaw,
                    id,
                );
                fx.add(
                    bs,
                    FixtureKind::Table,
                    dx - ux * 2.2,
                    dz - uz * 2.2,
                    yaw,
                    id,
                );
                fx.add(
                    bs,
                    FixtureKind::Barrel,
                    dx + ux * (bd.hu - 0.6),
                    dz + uz * (bd.hu - 0.6),
                    yaw,
                    id,
                );
                fx.add(bs, FixtureKind::Woodpile, back_x, back_z, yaw, id);
            }
            BuildingKind::Bakery => {
                fx.add(bs, FixtureKind::Oven, back_x, back_z, yaw, id);
                fx.add(
                    bs,
                    FixtureKind::Woodpile,
                    back_x + ux * 2.0,
                    back_z + uz * 2.0,
                    yaw,
                    id,
                );
            }
            BuildingKind::Hall => fx.add(
                bs,
                FixtureKind::Bench,
                dx + ux * 2.0,
                dz + uz * 2.0,
                yaw,
                id,
            ),
            BuildingKind::Stable => fx.add(
                bs,
                FixtureKind::Trough,
                dx + ux * 2.0 * side,
                dz + uz * 2.0 * side,
                yaw + PI / 2.0,
                id,
            ),
            BuildingKind::Workshop => fx.add(
                bs,
                FixtureKind::Workbench,
                dx + ux * 1.8 * side,
                dz + uz * 1.8 * side,
                yaw + PI,
                id,
            ),
            _ => {
                if fr.chance(0.35) {
                    fx.add(
                        bs,
                        FixtureKind::Bench,
                        dx + ux * 2.0 * side,
                        dz + uz * 2.0 * side,
                        yaw,
                        id,
                    );
                }
            }
        }
        if bd.kind == BuildingKind::Temple || bd.household == 0 {
            continue;
        }
        // The back: a woodpile against the wall, and where there is room a garden, a washing line, hens.
        if !matches!(
            bd.kind,
            BuildingKind::Smithy | BuildingKind::Bakery | BuildingKind::Inn
        ) {
            fx.add(
                bs,
                FixtureKind::Woodpile,
                back_x - ux * (bd.hu - 1.0) * side,
                back_z - uz * (bd.hu - 1.0) * side,
                yaw,
                id,
            );
        }
        let (gx, gz) = (bd.cx + bd.vx * (bd.hv + 4.0), bd.cz + bd.vz * (bd.hv + 4.0));
        if in_yard(&yards, &lots, gx, gz) {
            if !fx
                .list
                .iter()
                .any(|f| f.kind == FixtureKind::Garden && (f.x - gx).hypot(f.z - gz) < 3.0)
            {
                fx.add(bs, FixtureKind::Garden, gx, gz, yaw + PI, id);
            }
            if fr.chance(0.4) {
                fx.add(
                    bs,
                    FixtureKind::Washline,
                    gx + ux * 3.0 * side,
                    gz + uz * 3.0 * side,
                    bd.angle,
                    id,
                );
            }
            if bd.kind == BuildingKind::Cottage && fr.chance(0.5) {
                fx.add(
                    bs,
                    FixtureKind::Chickens,
                    gx - ux * 3.0 * side,
                    gz - uz * 3.0 * side,
                    yaw,
                    id,
                );
            }
            if fr.chance(0.3) {
                fx.add(
                    bs,
                    FixtureKind::Chopblock,
                    back_x + ux * 1.5 * side,
                    back_z + uz * 1.5 * side,
                    yaw,
                    id,
                );
            }
        }
    }
    if let Some(tg) = &temple_grounds {
        let ch = buildings
            .iter()
            .find(|b| b.kind == BuildingKind::Temple)
            .expect("temple grounds have a temple");
        let mut cr = rng.fork(&["graves".into()]);
        let [x0, z0, x1, z1] = poly_bounds(&tg.outer);
        let mut k = 0;
        while k < 140
            && fx
                .list
                .iter()
                .filter(|f| f.kind == FixtureKind::Grave)
                .count()
                < s.graves
        {
            k += 1;
            let (x, z) = (cr.range(x0, x1), cr.range(z0, z1));
            if !point_in_poly(&tg.outer, x, z) || dist_to_poly(&tg.outer, x, z) < 2.5 {
                continue;
            }
            if fx
                .list
                .iter()
                .any(|f| f.kind == FixtureKind::Grave && (f.x - x).hypot(f.z - z) < 2.4)
            {
                continue;
            }
            fx.add(
                &buildings,
                FixtureKind::Grave,
                x,
                z,
                ch.angle + PI / 2.0,
                Some(ch.id),
            );
        }
        fx.add(
            &buildings,
            FixtureKind::Offering,
            ch.door[0] + ch.door[2].cos() * 3.0,
            ch.door[1] + ch.door[2].sin() * 3.0,
            ch.door[2] + PI,
            Some(ch.id),
        );
    }

    // 9. The fields, farmsteads and paddocks round it.
    let farmland = if site.farmland {
        let people: i64 = buildings.iter().map(|b| b.household).sum();
        let ring = wall.as_ref().map_or(&outline, |w| &w.ring);
        let mut fix = |bs: &[TownBuilding], k: FixtureKind, x: f64, z: f64, yaw: f64, b: usize| {
            fx.add(bs, k, x, z, yaw, Some(b))
        };
        let land = plan_farmland(FarmlandInput {
            site,
            rng: rng.fork(&["farmland".into()]),
            cx,
            cz,
            outline: ring,
            wall: wall.as_ref(),
            quay: harbour.as_ref().map(|h| &h.quay),
            roads: &roads,
            radius,
            people,
            buildings: &mut buildings,
            streets: &mut streets,
            fix: &mut fix,
            wet,
            road_width: ROAD_W,
        });
        // The roads end a little beyond the fields (the world's road network takes over from there).
        for st in streets.iter_mut().filter(|st| st.kind == StreetKind::Road) {
            let mut k = 2;
            while k < st.pts.len() && point_in_poly(&land.edge, st.pts[k], st.pts[k + 1]) {
                k += 2;
            }
            st.pts.truncate(st.pts.len().min(k + 12));
        }
        land
    } else {
        Farmland {
            edge: outline.clone(),
            ..Default::default()
        }
    };

    // The people's way of building, once every building has its trade:
    // homes in their form, no storey over the most it builds.
    // A quarter of another people re-rolls its covers from its own seed.
    for b in &mut buildings {
        let people = site
            .districts
            .iter()
            .position(|d| d.holds(cx, cz, radius, b.cx, b.cz))
            .filter(|_| b.kind != BuildingKind::Temple && b.trade != "ruler")
            .map_or(0, |i| i + 1);
        let culture = if people == 0 {
            &site.culture
        } else {
            &site.districts[people - 1].culture
        };
        if people > 0 && !culture.covers.is_empty() {
            let mut r = Rng::new(b.seed ^ 0xd157_71c7);
            let w: Vec<f64> = culture.covers.iter().map(|c| c.1).collect();
            b.cover = culture.covers[r.weighted_index(&w)].0;
        }
        b.form = if matches!(b.kind, BuildingKind::House | BuildingKind::Cottage) {
            culture.homes
        } else {
            BuildingForm::Framed
        };
        if b.form == BuildingForm::Burrow {
            b.floors = 1;
        }
        if culture.max_floors > 0 && b.trade != "ruler" {
            b.floors = b.floors.min(culture.max_floors);
        }
        if culture.fortress {
            // Every building in the people's stone under the people's roofs, temple and keep too.
            b.wall = WallKind::Stone;
            if let Some(&(c, _)) = culture.covers.first() {
                b.cover = c;
            }
        }
        b.style = style_of(b, culture);
        b.style.people = people;
        if culture.wall_stairs {
            b.style.side_steps = wall_flight_side(b, &mut fx.list);
        }
        if b.cover == RoofCover::Flat {
            b.pitch = 0.0;
        }
    }

    let mut plan = TownPlan {
        seed,
        centre: [cx, cz],
        radius,
        market,
        outline,
        streets,
        blocks,
        lots,
        yards,
        temple_grounds,
        seat_grounds,
        quarters,
        buildings,
        fixtures: fx.list,
        culture: site.culture.clone(),
        districts: site.districts.clone(),
        harbour,
        wall,
        farmland,
        fortress: None,
    };
    if plan.culture.fortress {
        plan.fortress = Some(super::fortress::plan_fortress(&plan, site.height));
    }
    plan
}

/// Replaces `blk` in `plots` with what is left of it outside `yard`.
fn splice_plot(plots: &mut Vec<Shape>, blk: &Shape, yard: &Shape) {
    let rest: Vec<Shape> = difference(
        std::slice::from_ref(&blk.outer),
        std::slice::from_ref(&yard.outer),
    )
    .into_iter()
    .filter(|s| shape_area(s) > 150.0 * K * K)
    .collect();
    if let Some(at) = plots.iter().position(|p| p == blk) {
        plots.splice(at..=at, rest);
    }
}

// ---------------------------------------------------------------- the layout

fn market_place(r: &mut Rng, cx: f64, cz: f64, scale: f64) -> Poly {
    let n = if r.chance(0.35) { 3 } else { 4 };
    let rad = r.range(15.0, 21.0) * if n == 3 { 1.3 } else { 1.0 } * scale;
    let rot = r.range(0.0, PI * 2.0);
    let mut out = Vec::new();
    for i in 0..n {
        let a = rot + (i as f64 / n as f64) * PI * 2.0 + r.range(-0.22, 0.22);
        let rr = rad * r.range(0.85, 1.15);
        out.push(cx + a.cos() * rr);
        out.push(cz + a.sin() * rr);
    }
    ensure_ccw(out)
}

/// One road through: out both ways, nearly straight.
fn through_road(r: &mut Rng) -> Vec<f64> {
    let d = r.range(0.0, PI * 2.0);
    vec![d, d + PI + r.range(-0.2, 0.2)]
}

/// Buildings by the road through a waystation: the inn on one side, the stable across from it a little along.
fn by_the_road(road: &[f64], id: usize, site: &TownSite, r: &mut Rng) -> Vec<TownBuilding> {
    let (ax, az) = (road[0], road[1]);
    let k = (road.len() - 2).min(4);
    let l = {
        let l = (road[k] - ax).hypot(road[k + 1] - az);
        if l == 0.0 {
            1.0
        } else {
            l
        }
    };
    let (ux, uz) = ((road[k] - ax) / l, (road[k + 1] - az) / l);
    let sides = if r.chance(0.5) {
        [1.0, -1.0]
    } else {
        [-1.0, 1.0]
    };
    let s0 = (
        r.range(6.0, 7.5) * K,
        r.range(4.5, 5.5) * K,
        r.range(-2.0, 2.0) * K,
    );
    let s1 = (
        r.range(6.5, 8.0) * K,
        r.range(3.5, 4.2) * K,
        r.range(4.0, 8.0) * K,
    );
    let mut out = Vec::new();
    for (i, (hu, hv, along)) in [s0, s1].into_iter().enumerate() {
        let (vx, vz) = (-uz * sides[i], ux * sides[i]);
        let off = ROAD_W / 2.0 + r.range(1.5, 2.5) + hv;
        let (bcx, bcz) = (ax + ux * along + vx * off, az + uz * along + vz * off);
        let mut b = make_building(
            id + i,
            BuildingKind::House,
            bcx,
            bcz,
            ux,
            uz,
            vx,
            vz,
            hu,
            hv,
            false,
            false,
            false,
            i as i64,
            site,
            r,
        );
        b.floors = if i == 0 { 2 } else { 1 };
        out.push(b);
    }
    out
}

fn road_directions(r: &mut Rng, (few, more): (i64, i64)) -> Vec<f64> {
    let n = if r.chance(0.5) { few } else { more };
    let rot = r.range(0.0, PI * 2.0);
    (0..n)
        .map(|i| rot + (i as f64 / n as f64) * PI * 2.0 + r.range(-0.3, 0.3))
        .collect()
}

/// A road from the middle outwards: each 6 m step turns towards the gentlest, driest way that keeps the heading.
fn trace_road(site: &TownSite, r: &mut Rng, cx: f64, cz: f64, dir: f64, length: f64) -> Poly {
    let step = 6.0;
    let water = |x: f64, z: f64| site.water.map_or(0.0, |w| w(x, z));
    let mut pts = vec![cx, cz];
    let (mut x, mut z, mut h) = (cx, cz, dir);
    let wiggle = r.range(0.4, 0.9);
    let mut s = 0.0;
    while s * step < length {
        let (mut best, mut best_cost) = (h, f64::INFINITY);
        for turn in [-0.32, -0.16, 0.0, 0.16, 0.32] {
            let a = h + turn;
            let (nx, nz) = (x + a.cos() * step, z + a.sin() * step);
            let slope = ((site.height)(nx, nz) - (site.height)(x, z)).abs() / step;
            let wet = if water(nx, nz) > 0.0 { 6.0 } else { 0.0 };
            let cost = slope * 30.0
                + angle_diff(a, dir).abs() * 1.2
                + wet
                + turn.abs() * wiggle
                + r.range(0.0, 0.15);
            if cost < best_cost {
                best_cost = cost;
                best = a;
            }
        }
        h = best;
        x += h.cos() * step;
        z += h.sin() * step;
        pts.push(x);
        pts.push(z);
        s += 1.0;
    }
    chaikin(&pts, 2)
}

/// Ground steeper than this (rise per metre, over CLIFF_RUN m) ends the town.
const CLIFF: f64 = 0.45;
const CLIFF_RUN: f64 = 8.0;

fn steep_at(height: GroundFn, x: f64, z: f64) -> bool {
    let h = CLIFF_RUN / 2.0;
    let gx = height(x + h, z) - height(x - h, z);
    let gz = height(x, z + h) - height(x, z - h);
    gx.hypot(gz) > CLIFF * CLIFF_RUN
}

/// The town's outline: 64 rays, round with noise, longer along the roads, cut short before water and steep ground.
fn town_outline(
    n: &Noise,
    cx: f64,
    cz: f64,
    rad: f64,
    dirs: &[f64],
    wet: &dyn Fn(f64, f64) -> bool,
    height: GroundFn,
) -> Poly {
    let mut out = Vec::with_capacity(128);
    for i in 0..64 {
        let a = (i as f64 / 64.0) * PI * 2.0;
        let mut along: f64 = 0.0;
        for &d in dirs {
            along = along.max(angle_diff(a, d).cos().max(0.0).powi(10));
        }
        let (ca, sa) = (a.cos(), a.sin());
        let mut rr = rad * (0.82 + 0.22 * n.fbm2(ca * 1.4, sa * 1.4, 3)) + rad * 0.45 * along;
        let mut t = 20.0;
        while t < rr {
            let (x, z) = (cx + ca * t, cz + sa * t);
            if wet(x, z) || steep_at(height, x + ca * CLIFF_RUN, z + sa * CLIFF_RUN) {
                rr = (t - 8.0).max(20.0);
                break;
            }
            t += 4.0;
        }
        out.push(cx + ca * rr);
        out.push(cz + sa * rr);
    }
    ensure_ccw(out)
}

/// A lane: the straight cut bent a little, and reaching past both ends so it meets the streets.
fn crooked(ch: &[f64; 4], r: &mut Rng) -> Poly {
    let [ax, az, bx, bz] = *ch;
    let l = (bx - ax).hypot(bz - az);
    let (ux, uz) = ((bx - ax) / l, (bz - az) / l);
    let mut pts = vec![ax - ux * 2.0, az - uz * 2.0];
    let k = (js_round(l / 16.0) as i64).max(1);
    for i in 1..k {
        let t = (i as f64 / k as f64) * l;
        let off = r.range(-1.0, 1.0) * 4f64.min(l * 0.06);
        pts.push(ax + ux * t - uz * off);
        pts.push(az + uz * t + ux * off);
    }
    pts.push(bx + ux * 2.0);
    pts.push(bz + uz * 2.0);
    if k > 1 {
        chaikin(&pts, 1)
    } else {
        pts
    }
}

// ---------------------------------------------------------------- buildings

#[allow(clippy::too_many_arguments)]
fn house_on(
    lot: &Lot,
    li: i64,
    id: usize,
    dist: &dyn Fn(f64, f64) -> f64,
    site: &TownSite,
    r: &mut Rng,
    placed: &[TownBuilding],
) -> Option<TownBuilding> {
    let [ax, az, bx, bz] = lot.front;
    let l = (bx - ax).hypot(bz - az);
    if l < 4.5 * K {
        return None;
    }
    let (ux, uz) = ((bx - ax) / l, (bz - az) / l);
    // v: into the plot (towards its middle).
    let [lcx, lcz] = poly_centroid(&lot.poly);
    let (mut vx, mut vz) = (-uz, ux);
    if (lcx - ax) * vx + (lcz - az) * vz < 0.0 {
        vx = -vx;
        vz = -vz;
    }
    let d = dist((ax + bx) / 2.0, (az + bz) / 2.0);
    let core = d < 0.42;
    let edge = d >= 0.78;
    let attached = if core {
        r.chance(0.85)
    } else {
        !edge && r.chance(0.4)
    };
    let gap = if attached {
        0.05
    } else if edge {
        r.range(1.5, 3.5)
    } else {
        r.range(0.8, 1.8)
    };
    let setback = if core {
        0.3
    } else if edge {
        r.range(1.5, 4.0)
    } else {
        r.range(0.4, 1.5)
    };
    let tall = size_rules(site.size).tall;
    let wf = if edge {
        r.range(8.0, 12.0)
    } else if core {
        tall.map_or(11.0, |t| t.front)
    } else {
        r.range(8.0, 12.0)
    };
    let mut w = (l - 2.0 * gap).min(K * wf);
    let mut dep = K * if edge {
        r.range(6.0, 8.0)
    } else if core {
        r.range(9.0, 12.0)
    } else {
        r.range(7.5, 10.0)
    };
    let lot_area = poly_area(&lot.poly).abs();
    for tries in 0..5 {
        if w < 4.5 * K || dep < 5.0 * K {
            return None;
        }
        let t0 = (l - w) / 2.0;
        let poly = rect(
            ax + ux * t0 + vx * setback,
            az + uz * t0 + vz * setback,
            ux,
            uz,
            vx,
            vz,
            w,
            dep,
        );
        let inside = sum_area(&intersection(
            std::slice::from_ref(&poly),
            std::slice::from_ref(&lot.poly),
        ));
        let clash = placed.iter().any(|o| {
            (o.cx - poly[0]).abs() < 30.0
                && (o.cz - poly[1]).abs() < 30.0
                && intersection(std::slice::from_ref(&poly), std::slice::from_ref(&o.poly))
                    .iter()
                    .any(|x| shape_area(x) > 0.02)
        });
        if inside >= w * dep * 0.99 && w * dep < lot_area * 0.9 && !clash {
            // A hillside or a cliff foot under it: the plot stays empty.
            if too_steep(&poly, site.height) {
                return None;
            }
            let ccx = ax + ux * (t0 + w / 2.0) + vx * (setback + dep / 2.0);
            let ccz = az + uz * (t0 + w / 2.0) + vz * (setback + dep / 2.0);
            let kind = if edge {
                BuildingKind::Cottage
            } else {
                BuildingKind::House
            };
            return Some(make_building(
                id,
                kind,
                ccx,
                ccz,
                ux,
                uz,
                vx,
                vz,
                w / 2.0,
                dep / 2.0,
                attached,
                core,
                edge,
                li,
                site,
                r,
            ));
        }
        if tries % 2 == 0 {
            dep *= 0.85;
        } else {
            w *= 0.88;
        }
    }
    None
}

/// How many plain houses a growing building may take the place of, and how much higher its floor may come (m).
const GROW_TAKES: usize = 4;
const GROW_RISE: f64 = 0.25;

/// Grows building `at` to `f` times its width and depth, or as near as there
/// is room; returns the ids of the houses it took the place of.
fn grow_building(
    buildings: &mut [TownBuilding],
    at: usize,
    f: f64,
    outline: &Poly,
    keep_out: &[Shape],
    site: &TownSite,
    wet: &dyn Fn(f64, f64) -> bool,
) -> Vec<usize> {
    let b = buildings[at].clone();
    let (ux, uz) = (b.angle.cos(), b.angle.sin());
    let (fx, fz) = (b.cx - b.vx * b.hv, b.cz - b.vz * b.hv);
    let keep_p = shapes_to_polys(keep_out);
    let fit = |hu: f64, hv: f64, shift: f64| -> Option<(Poly, f64, f64, Vec<usize>)> {
        let (cx, cz) = (fx + ux * shift + b.vx * hv, fz + uz * shift + b.vz * hv);
        let poly = ensure_ccw(rect(
            cx - ux * hu - b.vx * hv,
            cz - uz * hu - b.vz * hv,
            ux,
            uz,
            b.vx,
            b.vz,
            hu * 2.0,
            hv * 2.0,
        ));
        let area = hu * hv * 4.0;
        if sum_area(&intersection(
            std::slice::from_ref(&poly),
            std::slice::from_ref(outline),
        )) < area * 0.995
        {
            return None;
        }
        if intersection(std::slice::from_ref(&poly), &keep_p)
            .iter()
            .any(|x| shape_area(x) > 0.05)
        {
            return None;
        }
        if poly_wet(&poly, wet) || too_steep(&poly, site.height) {
            return None;
        }
        if ground_under(&poly, site.height).1 + 0.15 > b.floor_y + GROW_RISE {
            return None;
        }
        let mut gone = Vec::new();
        for o in buildings.iter() {
            if o.id == b.id || (o.cx - cx).hypot(o.cz - cz) > hu + hv + o.hu + o.hv + 1.0 {
                continue;
            }
            if !intersection(std::slice::from_ref(&poly), std::slice::from_ref(&o.poly))
                .iter()
                .any(|x| shape_area(x) > 0.05)
            {
                continue;
            }
            if !matches!(o.kind, BuildingKind::House | BuildingKind::Cottage) {
                return None;
            }
            gone.push(o.id);
        }
        if gone.len() <= GROW_TAKES {
            Some((poly, cx, cz, gone))
        } else {
            None
        }
    };
    // The biggest that fits: a twentieth of the way at a time, the width given up last.
    for k in (1..=20).rev() {
        let s = 1.0 + ((f - 1.0) * k as f64) / 20.0;
        for (su, sv) in [
            (s, s),
            (s, 1.0 + (s - 1.0) * 0.6),
            (1.0 + (s - 1.0) * 0.6, s),
        ] {
            let (hu, hv) = (b.hu * su, b.hv * sv);
            let spare = hu - b.hu;
            for shift in [0.0, spare, -spare] {
                let Some((poly, gcx, gcz, gone)) = fit(hu, hv, shift) else {
                    continue;
                };
                let (lo, hi) = ground_under(&poly, site.height);
                let (dx, dz) = (gcx - b.vx * (hv + 0.9), gcz - b.vz * (hv + 0.9));
                let attached = buildings.iter().any(|o| {
                    o.id != b.id
                        && !gone.contains(&o.id)
                        && (o.cx - gcx).hypot(o.cz - gcz) < hu + hv + o.hu + o.hv
                        && polys_touch(&o.poly, &poly)
                });
                let g = &mut buildings[at];
                g.cx = gcx;
                g.cz = gcz;
                g.hu = hu;
                g.hv = hv;
                g.poly = poly;
                g.floor_y = hi + 0.15;
                g.ground_y = lo;
                g.door_ground_y = (site.height)(dx, dz);
                g.door = [dx, dz, b.door[2]];
                g.attached = attached;
                return gone;
            }
        }
    }
    Vec::new()
}

/// Do two footprints touch (within 0.2 m) anywhere?
fn polys_touch(a: &[f64], b: &[f64]) -> bool {
    (0..a.len())
        .step_by(2)
        .any(|i| dist_to_poly(b, a[i], a[i + 1]) < 0.2)
        || (0..b.len())
            .step_by(2)
            .any(|i| dist_to_poly(a, b[i], b[i + 1]) < 0.2)
}

/// A building on a rectangle (u along its front, v away from the door), its look rolled from `r`.
#[allow(clippy::too_many_arguments)]
pub fn make_building(
    id: usize,
    kind: BuildingKind,
    cx: f64,
    cz: f64,
    ux: f64,
    uz: f64,
    vx: f64,
    vz: f64,
    hu: f64,
    hv: f64,
    attached: bool,
    core: bool,
    edge: bool,
    li: i64,
    site: &TownSite,
    r: &mut Rng,
) -> TownBuilding {
    let poly = ensure_ccw(rect(
        cx - ux * hu - vx * hv,
        cz - uz * hu - vz * hv,
        ux,
        uz,
        vx,
        vz,
        hu * 2.0,
        hv * 2.0,
    ));
    let (lo, hi) = ground_under(&poly, site.height);
    let wall = if edge {
        [WallKind::Plaster, WallKind::Stone, WallKind::Timber][r.weighted_index(&[3.0, 1.5, 1.0])]
    } else {
        [WallKind::Timber, WallKind::Plaster, WallKind::Stone][r.weighted_index(&[
            if core { 4.0 } else { 2.5 },
            1.5,
            if core { 1.0 } else { 0.6 },
        ])]
    };
    let cover = if edge {
        if r.chance(0.8) {
            RoofCover::Thatch
        } else {
            RoofCover::Shingle
        }
    } else if core {
        [RoofCover::Tile, RoofCover::Shingle, RoofCover::Slate][r.weighted_index(&[3.0, 1.5, 1.0])]
    } else {
        [RoofCover::Shingle, RoofCover::Thatch, RoofCover::Tile][r.weighted_index(&[2.0, 1.5, 1.5])]
    };
    let culture = &site.culture;
    let cover = if culture.covers.is_empty() {
        cover
    } else {
        let w: Vec<f64> = culture.covers.iter().map(|c| c.1).collect();
        culture.covers[r.weighted_index(&w)].0
    };
    let form = if matches!(kind, BuildingKind::House | BuildingKind::Cottage) {
        culture.homes
    } else {
        BuildingForm::Framed
    };
    let tall = size_rules(site.size).tall.unwrap_or(TALL_DEFAULT);
    // Hill homes have one floor, dug in.
    let floors = if form == BuildingForm::Burrow || edge {
        1
    } else if core {
        r.int(tall.core.0, tall.core.1)
    } else {
        r.int(tall.mid.0, tall.mid.1)
    };
    let floors = if culture.max_floors > 0 {
        floors.min(culture.max_floors)
    } else {
        floors
    };
    // Storeys a game can play in: a 2.1 m hero and a camera above and
    // behind them fit under the beams (real ones are 2.6 to 2.9 m).
    let floor_h = r.range(3.5, 3.8);
    let roof = if edge && r.chance(0.5) {
        RoofKind::Hip
    } else {
        RoofKind::Gable
    };
    // Round the market the gables face the street; in the rest of the town the eaves often do.
    let ridge_along_u = if core { r.chance(0.25) } else { r.chance(0.6) };
    let pitch = if matches!(cover, RoofCover::Thatch | RoofCover::Turf) {
        r.range(1.1, 1.4)
    } else {
        r.range(0.8, 1.15)
    };
    let (dx, dz) = (cx - vx * (hv + 0.9), cz - vz * (hv + 0.9));
    let household = if edge { r.int(2, 5) } else { r.int(2, 6) };
    TownBuilding {
        id,
        kind,
        trade: String::new(),
        cx,
        cz,
        hu,
        hv,
        angle: uz.atan2(ux),
        vx,
        vz,
        poly,
        floors,
        floor_h,
        wall,
        roof,
        ridge_along_u,
        cover,
        pitch,
        floor_y: hi + 0.15,
        floor_opening: None,
        ground_y: lo,
        door_ground_y: (site.height)(dx, dz),
        door_landing: None,
        attached,
        door: [dx, dz, (-vz).atan2(-vx)],
        household,
        sanctuary: None,
        seed: derive_seed(site.seed, &["building".into(), Part::N(li)]),
        form,
        style: Style::default(),
    }
}

/// Which way a building's tall door steps run under [`Culture::wall_stairs`]:
/// along its front from the side its own fixtures (a bench, a trough) leave
/// free, by its seed where both sides are alike. 0 where they run straight
/// out as ever: a short flight (it stands out no farther than a landing
/// would), one that would pass the house's corner, and a front that is
/// taken (a temple's porch, the seat's stair, a landing on the quay, a
/// smithy with its yard work on both sides of the door: a forge stays at
/// its wall). Any other fixture left in the flight's way moves out before it.
fn wall_flight_side(b: &TownBuilding, fixtures: &mut [Fixture]) -> i8 {
    use super::building::{door_risers, wall_flight_run, STEP_TREAD, WALL_FLIGHT_OUT};
    const LEAST_RISERS: usize = 5;
    let risers = door_risers(b);
    let run = wall_flight_run(risers);
    if b.form != BuildingForm::Framed
        || b.kind == BuildingKind::Temple
        || b.trade == "ruler"
        || b.door_landing.is_some()
        || risers < LEAST_RISERS
        || run > b.hu - 0.05
    {
        return 0;
    }
    let (ux, uz) = (b.angle.cos(), b.angle.sin());
    let reach = run + STEP_TREAD + 0.7;
    let in_way = |f: &Fixture, side: f64| {
        let (dx, dz) = (f.x - b.cx, f.z - b.cz);
        let (u, v) = ((dx * ux + dz * uz) * side, dx * b.vx + dz * b.vz);
        f.building == Some(b.id)
            && u > 0.2
            && u < reach
            && v < -b.hv + 0.2
            && v > -b.hv - WALL_FLIGHT_OUT - 0.7
    };
    let taken = |side: f64| fixtures.iter().filter(|f| in_way(f, side)).count();
    let side = match (taken(1.0), taken(-1.0)) {
        (0, n) if n > 0 => 1.0,
        (n, 0) if n > 0 => -1.0,
        (n, m) if n > 0 && m > 0 && b.kind == BuildingKind::Smithy => return 0,
        _ if (b.seed >> 4) & 1 == 0 => 1.0,
        _ => -1.0,
    };
    for f in fixtures.iter_mut().filter(|f| in_way(f, side)) {
        f.x -= b.vx * WALL_FLIGHT_OUT;
        f.z -= b.vz * WALL_FLIGHT_OUT;
    }
    side as i8
}

/// Rolls `b`'s [`Style`] from its own stream, and the wall and pitch its
/// people choose. A smithy keeps its walls: its forge was set along them.
fn style_of(b: &mut TownBuilding, culture: &Culture) -> Style {
    let mut st = Style::default();
    let own_way = b.kind == BuildingKind::Temple || b.trade == "ruler";
    if b.form != BuildingForm::Framed || (own_way && !culture.fortress) {
        return st;
    }
    let mut r = Rng::new(b.seed ^ 0xc0a5_7a1e);
    if !culture.walls.is_empty() && b.kind != BuildingKind::Smithy {
        let w: Vec<f64> = culture.walls.iter().map(|c| c.1).collect();
        b.wall = culture.walls[r.weighted_index(&w)].0;
    }
    if let Some((lo, hi)) = culture.pitch {
        if !matches!(b.cover, RoofCover::Thatch | RoofCover::Turf) {
            b.pitch = r.range(lo, hi);
        }
    }
    let mut pick = |list: &[Rgb]| -> Option<Rgb> {
        if list.is_empty() {
            None
        } else {
            Some(list[(r.float() * list.len() as f64).floor() as usize % list.len()])
        }
    };
    st.wash = pick(&culture.washes);
    st.paint = pick(&culture.paints);
    st.timber = pick(&culture.timbers);
    st.shutters = culture.shutters;
    st.no_jetty = !culture.jetties;
    let tall = b.floors > 1;
    st.stone_base = tall && r.chance(culture.stone_base);
    st.arcade =
        tall && matches!(
            b.kind,
            BuildingKind::House | BuildingKind::Inn | BuildingKind::Workshop | BuildingKind::Bakery
        ) && r.chance(culture.arcades);
    st.balcony = tall && r.chance(culture.balconies);
    st.street_life = culture.street_life;
    st.stone = if culture.stones.is_empty() {
        None
    } else {
        Some(
            culture.stones
                [(r.float() * culture.stones.len() as f64) as usize % culture.stones.len()],
        )
    };
    st.ashlar = culture.ashlar;
    st.grilles = culture.grilles;
    st.heavy = culture.heavy;
    st.pointed = culture.pointed;
    st.spires = r.chance(culture.spires);
    // (Rolled last, from their own stream, so other peoples' buildings roll as before.)
    let mut rb = Rng::new(b.seed ^ 0xba4d_ed01);
    if !culture.bands.is_empty() {
        st.band = Some(
            culture.bands[(rb.float() * culture.bands.len() as f64) as usize % culture.bands.len()],
        );
    }
    if !culture.hides.is_empty() && rb.chance(culture.awnings) {
        st.awning = Some(
            culture.hides[(rb.float() * culture.hides.len() as f64) as usize % culture.hides.len()],
        );
    }
    // A warehouse hauls its goods up its front, whoever built it.
    if b.trade == "warehouse" {
        // Its gable to the quay, steep enough for the hoist beam under its peak.
        b.ridge_along_u = false;
        b.roof = RoofKind::Gable;
        if !matches!(b.cover, RoofCover::Thatch | RoofCover::Turf) {
            b.pitch = b.pitch.max(0.55);
        }
        st.hoist = true;
        st.arcade = false;
        st.balcony = false;
    }
    // Decide after the ordinary rolls, with no draws from the town stream.
    // Keep hip-roofed sanctuary drums and special flat roofs in their own style.
    if culture.crested && !own_way && !matches!(b.cover, RoofCover::Flat | RoofCover::Turf) {
        b.roof = RoofKind::Gable;
        b.cover = RoofCover::Tile;
        st.spires = false;
        st.shutters = Some(0.0);
        let sun = st.arcade
            || matches!(
                b.kind,
                BuildingKind::Inn | BuildingKind::Workshop | BuildingKind::Bakery
            )
            || (b.kind != BuildingKind::Smithy && (b.seed & 3 == 0 || (tall && b.ridge_along_u)));
        let (crest, stone) = if sun {
            (Crest::Sunstone, [219, 114, 77])
        } else {
            (Crest::Basalt, [99, 99, 116])
        };
        st.crest = Some(crest);
        st.paint = Some([197, 117, 41]);
        st.timber = Some([105, 61, 38]);
        st.stone = Some(stone);
        st.wash = st.stone;
    }
    st
}

/// The temple grounds: a walled plot of about 40 × 28 m (times `scale`) in the block's corner nearest the market.
fn grounds_in(blk: &Shape, cx: f64, cz: f64, r: &mut Rng, scale: f64) -> Option<Shape> {
    let (mut ax, mut az, mut best) = (0.0, 0.0, f64::INFINITY);
    for i in (0..blk.outer.len()).step_by(2) {
        let d = (blk.outer[i] - cx).hypot(blk.outer[i + 1] - cz);
        if d < best {
            best = d;
            ax = blk.outer[i];
            az = blk.outer[i + 1];
        }
    }
    let [bx, bz] = poly_centroid(&blk.outer);
    let l = {
        let l = (bx - ax).hypot(bz - az);
        if l == 0.0 {
            1.0
        } else {
            l
        }
    };
    let o = min_area_rect(&blk.outer);
    let long = r.range(36.0, 44.0) * scale;
    let short = r.range(26.0, 30.0) * scale;
    let (px, pz) = (
        ax + ((bx - ax) / l) * l.min(long * 0.55),
        az + ((bz - az) / l) * l.min(long * 0.55),
    );
    let (ux, uz) = (o.ux, o.uz);
    let (vx, vz) = (-uz, ux);
    let (hu, hv) = if o.hu >= o.hv {
        (long / 2.0, short / 2.0)
    } else {
        (short / 2.0, long / 2.0)
    };
    let sq = rect(
        px - ux * hu - vx * hv,
        pz - uz * hu - vz * hv,
        ux,
        uz,
        vx,
        vz,
        hu * 2.0,
        hv * 2.0,
    );
    let mut pieces = intersection(&[ensure_ccw(sq)], std::slice::from_ref(&blk.outer));
    pieces.sort_by(|a, b| shape_area(b).total_cmp(&shape_area(a)));
    pieces
        .into_iter()
        .next()
        .filter(|p| shape_area(p) > 600.0 * scale * scale)
}

/// The seat of rule (a capital's): a great hall of stone in the middle of its grounds.
fn seat_on(blk: &Shape, id: usize, site: &TownSite, r: &mut Rng) -> Option<TownBuilding> {
    let o = min_area_rect(&blk.outer);
    let long_u = o.hu >= o.hv;
    let (lx, lz) = if long_u { (o.ux, o.uz) } else { (-o.uz, o.ux) };
    let half_long = o.hu.max(o.hv);
    let half_short = o.hu.min(o.hv);
    let hu = (11.0 * K).min(half_long * 0.55);
    let hv = (7.5 * K).min(half_short * 0.5);
    if hv < 5.0 * K || hu < 7.0 * K {
        return None;
    }
    let (ux, uz) = (lx, lz);
    let (vx, vz) = (-uz, ux);
    let mut b = make_building(
        id,
        BuildingKind::Hall,
        o.cx,
        o.cz,
        ux,
        uz,
        vx,
        vz,
        hu,
        hv,
        false,
        true,
        false,
        -1,
        site,
        r,
    );
    let area = sum_area(&intersection(
        std::slice::from_ref(&b.poly),
        std::slice::from_ref(&blk.outer),
    ));
    if area < hu * hv * 4.0 * 0.95 || too_steep(&b.poly, site.height) {
        return None;
    }
    b.trade = "ruler".into();
    b.floors = 3;
    b.floor_h = r.range(4.3, 4.7);
    b.wall = WallKind::Stone;
    b.cover = RoofCover::Slate;
    b.roof = RoofKind::Hip;
    b.ridge_along_u = true;
    b.pitch = r.range(0.7, 0.85);
    b.household = 6;
    b.seed = derive_seed(site.seed, &["seat".into()]);
    Some(b)
}

/// The quarters (a capital's): each stretch between two roads out is one.
fn quarters_of(sectors: &[Shape], buildings: &[TownBuilding]) -> Vec<Quarter> {
    let holds = |s: &Shape, kind: BuildingKind, trade: Option<&str>| {
        buildings.iter().any(|b| {
            b.kind == kind
                && trade.is_none_or(|t| b.trade == t)
                && point_in_poly(&s.outer, b.cx, b.cz)
        })
    };
    let mut out: Vec<(Quarter, f64)> = sectors
        .iter()
        .filter(|s| shape_area(s) > 2000.0)
        .map(|s| {
            let kind = if holds(s, BuildingKind::Hall, Some("ruler")) {
                QuarterKind::Seat
            } else if holds(s, BuildingKind::Temple, None) {
                QuarterKind::Temple
            } else {
                QuarterKind::Common
            };
            (
                Quarter {
                    kind,
                    outline: s.outer.clone(),
                },
                shape_area(s),
            )
        })
        .collect();
    let crafts = first_min(0..out.len(), |&i| {
        if out[i].0.kind == QuarterKind::Common {
            -out[i].1
        } else {
            f64::INFINITY
        }
    });
    if let Some(i) = crafts {
        if out[i].0.kind == QuarterKind::Common {
            out[i].0.kind = QuarterKind::Crafts;
        }
    }
    out.into_iter().map(|(q, _)| q).collect()
}

/// The temple: a low stone hall with a porch at the front and a round, domed sanctuary rising from its middle.
fn temple_on(blk: &Shape, id: usize, site: &TownSite, r: &mut Rng) -> Option<TownBuilding> {
    let o = min_area_rect(&blk.outer);
    let long_u = o.hu >= o.hv;
    let (lx, lz) = if long_u { (o.ux, o.uz) } else { (-o.uz, o.ux) };
    let half_long = o.hu.max(o.hv);
    let half_short = o.hu.min(o.hv);
    let hu = (6.0 * K).min(half_short * 0.42);
    let hv = (hu * 1.15).min(half_long * 0.5 - 1.5 * K);
    if hv < 4.0 * K || hu < 4.0 * K {
        return None;
    }
    // u runs across the hall, v along it; the door is at the -v end, the sanctuary in the middle.
    let (vx, vz) = (lx, lz);
    let (ux, uz) = (vz, -vx);
    let (ccx, ccz) = (o.cx + vx * 1.2 * K, o.cz + vz * 1.2 * K);
    let mut b = make_building(
        id,
        BuildingKind::Temple,
        ccx,
        ccz,
        ux,
        uz,
        vx,
        vz,
        hu,
        hv,
        false,
        false,
        false,
        -1,
        site,
        r,
    );
    let area = sum_area(&intersection(
        std::slice::from_ref(&b.poly),
        std::slice::from_ref(&blk.outer),
    ));
    if area < hu * hv * 4.0 * 0.95 || too_steep(&b.poly, site.height) {
        return None;
    }
    b.trade = "keeper".into();
    b.floors = 1;
    b.floor_h = r.range(7.0, 8.0);
    b.wall = WallKind::Stone;
    b.cover = if r.chance(0.6) {
        RoofCover::Slate
    } else {
        RoofCover::Tile
    };
    b.roof = RoofKind::Hip;
    b.ridge_along_u = false;
    b.pitch = r.range(0.45, 0.55);
    b.household = 0;
    let sr = hu * 0.72;
    let h = b.floor_h + hu * b.pitch + r.range(3.6, 4.6);
    b.sanctuary = Some(Sanctuary {
        cx: ccx,
        cz: ccz,
        r: sr,
        h,
    });
    b.door = [
        ccx - vx * (hv + 3.0),
        ccz - vz * (hv + 3.0),
        (-vz).atan2(-vx),
    ];
    b.seed = derive_seed(site.seed, &["temple".into()]);
    Some(b)
}

// ---------------------------------------------------------------- helpers

/// A rectangle from corner (ax, az), `w` along u and `d` along v.
#[allow(clippy::too_many_arguments)]
pub fn rect(ax: f64, az: f64, ux: f64, uz: f64, vx: f64, vz: f64, w: f64, d: f64) -> Poly {
    vec![
        ax,
        az,
        ax + ux * w,
        az + uz * w,
        ax + ux * w + vx * d,
        az + uz * w + vz * d,
        ax + vx * d,
        az + vz * d,
    ]
}

/// How much the ground rises under a footprint (m).
pub fn rise_under(poly: &[f64], height: GroundFn) -> f64 {
    let [cx, cz] = poly_centroid(poly);
    let n = poly.len() / 2;
    let mut lo = height(cx, cz);
    let mut hi = lo;
    let mut at = |x: f64, z: f64| {
        let h = height(x, z);
        lo = lo.min(h);
        hi = hi.max(h);
    };
    for i in 0..n {
        let (x, z) = (poly[i * 2], poly[i * 2 + 1]);
        let j = (i + 1) % n;
        let (mx, mz) = ((x + poly[j * 2]) / 2.0, (z + poly[j * 2 + 1]) / 2.0);
        at(x, z);
        at(mx, mz);
        at((x + cx) / 2.0, (z + cz) / 2.0);
        at((mx + cx) / 2.0, (mz + cz) / 2.0);
    }
    hi - lo
}

/// The most the ground may rise under a building (m): a metre in five across it, never less than 2.5 m.
pub fn steep_for(poly: &[f64]) -> f64 {
    let n = poly.len() / 2;
    let mut d: f64 = 0.0;
    for i in 0..n {
        for j in i + 1..n {
            d = d.max((poly[i * 2] - poly[j * 2]).hypot(poly[i * 2 + 1] - poly[j * 2 + 1]));
        }
    }
    (d * 0.2).max(2.5)
}

/// Too steep to build on.
pub fn too_steep(poly: &[f64], height: GroundFn) -> bool {
    rise_under(poly, height) > steep_for(poly)
}

const UNDER_STEP: f64 = 1.0;

/// The lowest and highest ground under a footprint (m).
pub fn ground_under(poly: &[f64], height: GroundFn) -> (f64, f64) {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut at = |x: f64, z: f64| {
        let h = height(x, z);
        lo = lo.min(h);
        hi = hi.max(h);
    };
    let n = poly.len() / 2;
    let (mut x0, mut x1, mut z0, mut z1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for i in 0..n {
        let (ax, az) = (poly[i * 2], poly[i * 2 + 1]);
        let j = (i + 1) % n;
        let (bx, bz) = (poly[j * 2], poly[j * 2 + 1]);
        let k = ((bx - ax).hypot(bz - az) / UNDER_STEP).ceil().max(1.0) as usize;
        for t in 0..k {
            at(
                ax + ((bx - ax) * t as f64) / k as f64,
                az + ((bz - az) * t as f64) / k as f64,
            );
        }
        x0 = x0.min(ax);
        x1 = x1.max(ax);
        z0 = z0.min(az);
        z1 = z1.max(az);
    }
    let mut x = x0 + UNDER_STEP / 2.0;
    while x < x1 {
        let mut z = z0 + UNDER_STEP / 2.0;
        while z < z1 {
            if point_in_poly(poly, x, z) {
                at(x, z);
            }
            z += UNDER_STEP;
        }
        x += UNDER_STEP;
    }
    (lo, hi)
}

/// How far (m) the edge draws back from water it crosses.
const DRY_BACK: f64 = 8.0;
const DRY_MORE: f64 = 4.0;
const DRY_ROUNDS: usize = 24;

/// Keeps a town's edge off the water: wherever water is found on it, the
/// points of the outline round that way are drawn back short of it.
/// A gate's way through: water this far (m) before or behind its middle,
/// along the road, floods it.
const GATE_REACH: f64 = 6.0;

/// Keeps a town's edge, and its wall if it has one (`build` makes it from
/// the edge, `out` m outside), off the water: the outline draws back from
/// each wet spot until none is left. Returns the wall.
fn keep_dry(
    outline: &mut Poly,
    cx: f64,
    cz: f64,
    wet: &dyn Fn(f64, f64) -> bool,
    build: Option<&dyn Fn(&Poly) -> TownWall>,
    out: f64,
) -> Option<TownWall> {
    let mut wall = build.map(|b| b(outline));
    for round in 0..DRY_ROUNDS {
        let spots = wet_spots(outline, wet, wall.as_ref(), out);
        if spots.is_empty() {
            break;
        }
        for (x, z, back) in spots {
            draw_back(outline, cx, cz, x, z, back + round as f64 * DRY_MORE);
        }
        if let Some(b) = build {
            wall = Some(b(outline));
        }
    }
    wall
}

/// Where the edge, or the wall, its towers or its gates, stand in water, and
/// how far the edge must draw back from each.
fn wet_spots(
    outline: &Poly,
    wet: &dyn Fn(f64, f64) -> bool,
    wall: Option<&TownWall>,
    out: f64,
) -> Vec<(f64, f64, f64)> {
    let mut spots: Vec<(f64, f64, f64)> = edge_wets(outline, wet, super::wet::WET_STEP, 12.0)
        .into_iter()
        .map(|[x, z]| (x, z, DRY_BACK))
        .collect();
    let Some(w) = wall else { return spots };
    let mut add = |x: f64, z: f64, back: f64| {
        if let Some(s) = spots.iter_mut().find(|s| (s.0 - x).hypot(s.1 - z) < 12.0) {
            s.2 = s.2.max(back);
        } else {
            spots.push((x, z, back));
        }
    };
    // The wall's foot: its ring walked, its half thickness and a metre round each step.
    let rr = &w.ring;
    let n = rr.len() / 2;
    let reach = w.thick / 2.0 + 1.0;
    for i in 0..n {
        let j = (i + 1) % n;
        let (ax, az, bx, bz) = (rr[i * 2], rr[i * 2 + 1], rr[j * 2], rr[j * 2 + 1]);
        let k = (((bx - ax).hypot(bz - az) / (1.5 * reach)).ceil() as usize).max(1);
        for st in 0..k {
            let x = ax + (bx - ax) * st as f64 / k as f64;
            let z = az + (bz - az) * st as f64 / k as f64;
            if wet_near(wet, x, z, reach) {
                add(x, z, out + DRY_BACK);
            }
        }
    }
    for t in &w.towers {
        if wet_near(wet, t.x, t.z, w.tower_half * 1.5) {
            add(t.x, t.z, out + w.tower_half + DRY_BACK);
        }
    }
    for g in &w.gates {
        let (ux, uz, r) = (g.angle.cos(), g.angle.sin(), GATE_REACH);
        if wet_near(wet, g.x, g.z, g.half)
            || wet_near(wet, g.x + ux * r, g.z + uz * r, g.half)
            || wet_near(wet, g.x - ux * r, g.z - uz * r, g.half)
        {
            add(g.x, g.z, out + r + DRY_BACK);
        }
    }
    spots
}

fn draw_back(outline: &mut Poly, cx: f64, cz: f64, x: f64, z: f64, back: f64) {
    let d = (x - cx).hypot(z - cz);
    let a = (z - cz).atan2(x - cx);
    let width = ((2.0 * PI) / 32.0).max(30f64.atan2(d.max(1.0)));
    let to = (d - back).max(20.0);
    for i in (0..outline.len()).step_by(2) {
        let (px, pz) = (outline[i] - cx, outline[i + 1] - cz);
        let r = px.hypot(pz);
        if r <= to || angle_diff(pz.atan2(px), a).abs() > width {
            continue;
        }
        outline[i] = cx + (px / r) * to;
        outline[i + 1] = cz + (pz / r) * to;
    }
}

fn water_near(b: &TownBuilding, wet: &dyn Fn(f64, f64) -> bool, reach: f64) -> bool {
    (0..8).any(|a| {
        let t = a as f64 * PI / 4.0;
        wet(b.cx + t.cos() * reach, b.cz + t.sin() * reach)
    })
}

fn in_yard(yards: &[Shape], lots: &[Lot], x: f64, z: f64) -> bool {
    lots.iter().any(|l| point_in_poly(&l.poly, x, z)) || yards.iter().any(|y| y.contains(x, z))
}

/// Distance from a point to a polygon's outline.
pub fn dist_to_poly(p: &[f64], x: f64, z: f64) -> f64 {
    let n = p.len() / 2;
    let mut best = f64::INFINITY;
    for i in 0..n {
        let j = (i + 1) % n;
        best = best.min(dist_sq_point_seg(
            x,
            z,
            p[i * 2],
            p[i * 2 + 1],
            p[j * 2],
            p[j * 2 + 1],
        ));
    }
    best.sqrt()
}

/// Distance from a point to a polyline.
pub fn dist_to_line(pts: &[f64], x: f64, z: f64) -> f64 {
    let mut best = f64::INFINITY;
    let mut i = 0;
    while i + 3 < pts.len() {
        best = best.min(dist_sq_point_seg(
            x,
            z,
            pts[i],
            pts[i + 1],
            pts[i + 2],
            pts[i + 3],
        ));
        i += 2;
    }
    best.sqrt()
}

#[cfg(test)]
mod invariants {
    use super::*;

    /// Tall door steps ran 3 m straight out into Valenport's lanes (Arnd,
    /// 2026-12-17): under wall stairs they keep to the house, on the side
    /// its bench leaves free, and what is left in their way moves out.
    #[test]
    fn tall_door_steps_take_the_free_side_of_the_house_front() {
        use super::super::building::{door_risers, WALL_FLIGHT_OUT};
        let flat = |_: f64, _: f64| 0.0;
        let site = TownSite::new(7, 0.0, 0.0, 3.0, &flat);
        let house = |rise: f64, hu: f64| {
            let mut b = make_building(
                4,
                BuildingKind::House,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                1.0,
                hu,
                4.0,
                false,
                false,
                false,
                1,
                &site,
                &mut Rng::new(3),
            );
            b.floor_y = b.door_ground_y + rise;
            b
        };
        let bench = |u: f64| Fixture {
            id: 0,
            kind: FixtureKind::Bench,
            x: u,
            z: -4.9,
            yaw: 0.0,
            building: Some(4),
        };
        let tall = house(1.26, 5.0);
        assert_eq!(door_risers(&tall), 7);
        // The bench's side stays the bench's.
        let mut fx = [bench(2.0)];
        assert_eq!(wall_flight_side(&tall, &mut fx), -1);
        assert_eq!(fx[0], bench(2.0));
        let mut fx = [bench(-2.0)];
        assert_eq!(wall_flight_side(&tall, &mut fx), 1);
        // A table either side of the door: the one in the way stands out before the flight.
        let mut fx = [bench(2.0), bench(-2.0)];
        let side = wall_flight_side(&tall, &mut fx) as f64;
        assert!(side != 0.0);
        let moved = fx.iter().filter(|f| f.z == -4.9 - WALL_FLIGHT_OUT).count();
        assert_eq!(moved, 1);
        assert!(fx.iter().all(|f| (f.z < -4.9) == (f.x * side > 0.0)));
        // Another house's bench is none of its business.
        let mut other = [Fixture {
            building: Some(5),
            ..bench(2.0)
        }];
        wall_flight_side(&tall, &mut other);
        assert_eq!(other[0].z, -4.9);
        // Short flights, flights longer than the front, and fronts that are taken stay as they were.
        assert_eq!(wall_flight_side(&house(0.6, 5.0), &mut []), 0);
        assert_eq!(wall_flight_side(&house(1.26, 2.6), &mut []), 0);
        let mut quay = house(1.26, 5.0);
        quay.door_landing = Some(1.0);
        assert_eq!(wall_flight_side(&quay, &mut []), 0);
        let mut seat = house(1.26, 5.0);
        seat.trade = "ruler".into();
        assert_eq!(wall_flight_side(&seat, &mut []), 0);
        // A smithy's forge keeps its wall: the flight takes the other side, or none.
        let mut smithy = house(1.26, 5.0);
        smithy.kind = BuildingKind::Smithy;
        assert_eq!(wall_flight_side(&smithy, &mut [bench(2.0)]), -1);
        let mut fx = [bench(2.0), bench(-2.0)];
        assert_eq!(wall_flight_side(&smithy, &mut fx), 0);
        assert_eq!(fx, [bench(2.0), bench(-2.0)]);
    }

    /// The market street used to be cut after the ring, behind a solid wall.
    #[test]
    #[ignore = "full"]
    fn the_market_street_reaches_the_quay_through_an_open_gate() {
        use super::super::{
            fixtures::fixture_blocks,
            town_wall::{inside_wall, wall_blocks},
        };

        let height = |_: f64, z: f64| (82.0 - z) * if z > 82.0 { 0.4 } else { 0.05 };
        let depth = |x, z| -height(x, z);
        let mut site = TownSite::new(3, 0.0, 0.0, 2.0, &height);
        site.radius = Some(90.0);
        site.roads = Some(vec![0.0, PI]);
        site.water = Some(&depth);
        site.harbour = Some(HarbourSite {
            x: 0.0,
            z: 82.0,
            dx: 0.0,
            dz: 1.0,
        });
        site.wall = Some(WallRules {
            out: 6.0,
            height: 5.0,
            every: 38.0,
        });
        let plan = plan_town(&site);
        let w = plan.wall.as_ref().unwrap();
        let way = plan.harbour_way().expect("a street to the quay");
        assert!(w
            .gates
            .iter()
            .any(|g| std::ptr::eq(&plan.streets[g.road], way)));
        let pts = &way.pts;
        assert!(inside_wall(w, pts[0], pts[1]));
        assert!(!inside_wall(w, pts[pts.len() - 2], pts[pts.len() - 1]));
        for a in pts.windows(4).step_by(2) {
            let (dx, dz) = (a[2] - a[0], a[3] - a[1]);
            let n = (dx.hypot(dz) * 2.0).ceil().max(1.0) as usize;
            for k in 0..=n {
                let t = k as f64 / n as f64;
                let (x, z) = (a[0] + t * dx, a[1] + t * dz);
                assert!(!wall_blocks(w, x, z, 0.4), "wall at {x},{z}");
                assert!(
                    !plan.fixtures.iter().any(|f| fixture_blocks(f, x, z, 0.4)),
                    "fixture at {x},{z}"
                );
            }
        }
    }

    /// No two buildings overlap, and none stands on a road or lane; a
    /// village has its temple, inn and smithy.
    #[test]
    #[ignore = "full"]
    fn buildings_keep_off_streets_and_each_other() {
        let height = |x: f64, z: f64| 2.5 * (x / 45.0).sin() + 1.8 * (z / 60.0).cos();
        for seed in 1..=4u32 {
            let p = plan_town(&TownSite::new(seed, 0.0, 0.0, 2.0, &height));
            for (i, a) in p.buildings.iter().enumerate() {
                for b in &p.buildings[i + 1..] {
                    let o: f64 =
                        intersection(std::slice::from_ref(&a.poly), std::slice::from_ref(&b.poly))
                            .iter()
                            .map(shape_area)
                            .sum();
                    assert!(
                        o < 0.05,
                        "seed {seed}: buildings {} and {} overlap by {o} m²",
                        a.id,
                        b.id
                    );
                }
                for st in p
                    .streets
                    .iter()
                    .filter(|s| matches!(s.kind, StreetKind::Road | StreetKind::Lane))
                {
                    let [cx, cz] = poly_centroid(&a.poly);
                    assert!(
                        dist_to_line(&st.pts, cx, cz) > st.width / 2.0,
                        "seed {seed}: building {} stands on a street",
                        a.id
                    );
                }
            }
            for kind in [
                BuildingKind::Temple,
                BuildingKind::Inn,
                BuildingKind::Smithy,
            ] {
                assert!(
                    p.buildings.iter().any(|b| b.kind == kind),
                    "seed {seed}: no {kind:?}"
                );
            }
        }
    }
}
