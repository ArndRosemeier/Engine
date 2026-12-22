//! Life in a planned town: who lives there, what each of them does over a
//! day, where, and the way along the streets between.
//!
//! Pure and seeded, like the rest of the planner: the same plan, seed, day
//! and hour give the same person in the same place doing the same thing on
//! every machine, so a co-op guest sees the host's town without a word sent,
//! and a person is where the clock says whether the town was drawn all
//! afternoon or just now. [`crate::townsfolk::Townsfolk`] draws them.
//!
//! - [`plan_residents`]: people from each building's household and trade:
//!   the smith works the forge and anvil, the baker the oven, the innkeeper
//!   the inn, crafters their workbench, merchants the market stalls, farmers
//!   the fields and paddocks, fishers the nets, a priest the temple, guards
//!   the gates (or the market of an open town), and the rest keep house:
//!   garden, washing, wood, the well, the market.
//! - [`TownLife::day`]: a person's day as [`Stint`]s from midnight to
//!   midnight: asleep at home, up at dawn, work rotating round the
//!   workplace's fixtures with a meal at noon, an evening at the inn, on a
//!   bench or chatting at the well, home to bed. Each person's hours shift by
//!   their own seed and day; guards keep watches round the clock in turns.
//! - [`Ways`]: the streets as a graph; [`Ways::route`] walks from door to
//!   stall along them, round the house to a back-yard fixture.
//! - [`TownLife::open_rooms`]: the buildings whose insides are drawn. People
//!   who go into one are no longer out of sight: an inn's guests take its
//!   seats (the game table in twos, the tables nearest the fire first, the
//!   corner stool, the counter, the armchairs), its keeper serves behind
//!   the counter and carries to the tables, the household cooks; a temple's
//!   visitors kneel at its pews; a shop's keeper stands at the counter.
//!   [`TownLife::walk_spots`] is the way in through the door to the seat.

use super::building::{building_entrance, Entrance};
use super::interior::{
    enterable, plan_interior, InteriorFixtureKind, InteriorFloor, InteriorPlan, InteriorRouteKind,
    InteriorSpotKind, InteriorUse,
};
use super::rng::{derive_seed, hash32, hash_combine, hash_to_float, Part};
use super::town::{BuildingForm, BuildingKind, FixtureKind, StreetKind, TownBuilding, TownPlan};
use crate::fast_map::HashMap;
use std::collections::BinaryHeap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex};

/// What a person does for a living.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Job {
    Smith,
    Baker,
    Innkeeper,
    Crafter,
    Merchant,
    Farmer,
    Fisher,
    Priest,
    Guard,
    Homemaker,
    Elder,
}

impl Job {
    /// Every job.
    pub const ALL: [Job; 11] = [
        Job::Smith,
        Job::Baker,
        Job::Innkeeper,
        Job::Crafter,
        Job::Merchant,
        Job::Farmer,
        Job::Fisher,
        Job::Priest,
        Job::Guard,
        Job::Homemaker,
        Job::Elder,
    ];

    /// Its name in data ("smith", "guard", ...).
    pub fn key(self) -> &'static str {
        match self {
            Job::Smith => "smith",
            Job::Baker => "baker",
            Job::Innkeeper => "innkeeper",
            Job::Crafter => "crafter",
            Job::Merchant => "merchant",
            Job::Farmer => "farmer",
            Job::Fisher => "fisher",
            Job::Priest => "priest",
            Job::Guard => "guard",
            Job::Homemaker => "homemaker",
            Job::Elder => "elder",
        }
    }
}

/// One person of the town.
#[derive(Clone, Debug, PartialEq)]
pub struct Resident {
    /// Their place in the town's list.
    pub id: usize,
    /// The building they live in (index into the plan's buildings).
    pub home: usize,
    pub job: Job,
    /// The building they work in, if not at home (index into the plan's buildings).
    pub workplace: Option<usize>,
    /// The fixtures they work at (indices into the plan's fixtures).
    pub work: Vec<usize>,
    pub female: bool,
    /// Their own seed (looks, hours, habits).
    pub seed: u32,
}

/// What a person is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Doing {
    /// In bed at home (indoors).
    Sleep,
    /// Indoors at home: a meal, chores.
    Home,
    /// At their work.
    Work,
    /// At a market stall, buying.
    Market,
    /// At the well.
    Well,
    /// In the inn (indoors) or on its bench.
    Inn,
    /// At the temple.
    Temple,
    /// On a bench.
    Sit,
    /// Keeping house outdoors: garden, washing, wood.
    Chores,
    /// A guard's watch at a gate or the market.
    Watch,
    /// A guard walking the streets.
    Patrol,
}

/// What a person's body does at a spot: the game names a clip for each.
/// `idle` for standing about, `walk` on the way.
pub mod pose {
    pub const IDLE: &str = "idle";
    pub const TALK: &str = "talk";
    pub const SIT: &str = "sit";
    pub const DRINK: &str = "drink";
    pub const PRAY: &str = "pray";
    pub const KNEEL: &str = "kneel";
    pub const GUARD: &str = "guard";
    pub const FORGE: &str = "forge";
    pub const ANVIL: &str = "anvil";
    pub const QUENCH: &str = "quench";
    pub const OVEN: &str = "oven";
    pub const BENCH_WORK: &str = "workbench";
    pub const SELL: &str = "sell";
    pub const BROWSE: &str = "browse";
    pub const DRAW_WATER: &str = "draw_water";
    pub const GARDEN: &str = "garden";
    pub const WASH: &str = "wash";
    pub const CHOP: &str = "chop";
    pub const CARRY: &str = "carry";
    pub const FEED: &str = "feed";
    pub const FIELD: &str = "field";
    pub const NETS: &str = "nets";
    pub const SWEEP: &str = "sweep";

    /// Every pose a day may ask for.
    pub const ALL: [&str; 23] = [
        IDLE, TALK, SIT, DRINK, PRAY, KNEEL, GUARD, FORGE, ANVIL, QUENCH, OVEN, BENCH_WORK, SELL,
        BROWSE, DRAW_WATER, GARDEN, WASH, CHOP, CARRY, FEED, FIELD, NETS, SWEEP,
    ];
}

/// Where a person is while doing something.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spot {
    pub x: f64,
    pub z: f64,
    /// The way they face (radians, atan2 of the plan's x and z, like the planner's yaws).
    pub yaw: f64,
    /// Inside this building: index into the plan's buildings. Out of sight
    /// there unless `floor` says where they stand.
    pub inside: Option<usize>,
    pub pose: &'static str,
    /// In an open room ([`TownLife::open_rooms`]): the height of the floor
    /// they stand or sit on. They are seen.
    pub floor: Option<f64>,
}

impl Spot {
    /// Indoors where nobody sees them (the room is not open).
    pub fn hidden(&self) -> bool {
        self.inside.is_some() && self.floor.is_none()
    }
}

/// A stretch of a person's day: from `from_h` (hours after midnight) they
/// go to `spot` and do `doing` until the next stint starts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stint {
    pub from_h: f64,
    pub doing: Doing,
    pub spot: Spot,
}

/// How many people per household member walk the town (1: everyone).
pub const DEFAULT_SHARE: f64 = 1.0;

fn unit(seed: u32, parts: &[Part]) -> f64 {
    hash_to_float(derive_seed(seed, parts))
}

/// The people of a planned town. `share` (0..1] of each household is
/// planned (every workplace keeps at least its worker); `seed` varies who
/// they are.
pub fn plan_residents(plan: &TownPlan, seed: u32, share: f64) -> Vec<Resident> {
    let share = share.clamp(0.01, 1.0);
    let mut out: Vec<Resident> = vec![];
    let fixtures_of = |b: usize, kinds: &[FixtureKind]| -> Vec<usize> {
        (plan.fixtures.iter())
            .filter(|f| f.building == Some(b) && kinds.contains(&f.kind))
            .map(|f| f.id)
            .collect()
    };
    let push = |home: usize,
                job: Job,
                workplace: Option<usize>,
                work: Vec<usize>,
                out: &mut Vec<Resident>| {
        let id = out.len();
        let s = derive_seed(
            seed,
            &[
                Part::S("resident"),
                Part::N(id as i64),
                Part::N(home as i64),
            ],
        );
        out.push(Resident {
            id,
            home,
            job,
            workplace,
            work,
            female: hash_to_float(hash32(s ^ 0x5bd1)) < 0.5,
            seed: s,
        });
    };
    let mut keepers: Vec<usize> = vec![];
    for b in &plan.buildings {
        if b.household <= 0 {
            continue;
        }
        let n = ((b.household as f64 * share).round() as usize).max(1);
        let trade = match b.kind {
            BuildingKind::Smithy => Some((
                Job::Smith,
                vec![FixtureKind::Forge, FixtureKind::Anvil, FixtureKind::Quench],
            )),
            BuildingKind::Bakery => {
                Some((Job::Baker, vec![FixtureKind::Oven, FixtureKind::Woodpile]))
            }
            BuildingKind::Inn => Some((
                Job::Innkeeper,
                vec![FixtureKind::Bench, FixtureKind::Table, FixtureKind::Barrel],
            )),
            BuildingKind::Workshop | BuildingKind::Mill => Some((
                Job::Crafter,
                vec![
                    FixtureKind::Workbench,
                    FixtureKind::Woodpile,
                    FixtureKind::Chopblock,
                ],
            )),
            BuildingKind::Temple => {
                Some((Job::Priest, vec![FixtureKind::Offering, FixtureKind::Grave]))
            }
            BuildingKind::Farmhouse | BuildingKind::Barn => Some((
                Job::Farmer,
                vec![
                    FixtureKind::Field,
                    FixtureKind::Paddock,
                    FixtureKind::Hayrack,
                    FixtureKind::Trough,
                    FixtureKind::Chickens,
                ],
            )),
            BuildingKind::Stable => Some((
                Job::Farmer,
                vec![
                    FixtureKind::Trough,
                    FixtureKind::Hayrack,
                    FixtureKind::Paddock,
                ],
            )),
            _ => None,
        };
        for k in 0..n {
            match &trade {
                Some((job, kinds)) if k == 0 || (*job == Job::Farmer && k == 1) => {
                    let mut work = fixtures_of(b.id, kinds);
                    if *job == Job::Farmer {
                        // Farmers also work the fields nearest their farm.
                        work.extend(nearest(
                            plan,
                            b,
                            &[FixtureKind::Field, FixtureKind::Paddock],
                            3,
                        ));
                        work.sort();
                        work.dedup();
                    }
                    push(b.id, *job, Some(b.id), work, &mut out);
                }
                _ => {
                    let u = unit(
                        seed,
                        &[Part::S("role"), Part::N(b.id as i64), Part::N(k as i64)],
                    );
                    let job = if u < 0.18 { Job::Elder } else { Job::Homemaker };
                    if job == Job::Homemaker {
                        keepers.push(out.len());
                    }
                    let work = fixtures_of(
                        b.id,
                        &[
                            FixtureKind::Garden,
                            FixtureKind::Washline,
                            FixtureKind::Woodpile,
                            FixtureKind::Chopblock,
                            FixtureKind::Chickens,
                        ],
                    );
                    push(b.id, job, None, work, &mut out);
                }
            }
        }
    }
    // Stalls and fish stalls want merchants, nets and cranes fishers and
    // dockers: taken from the homemakers, nearest first.
    let mut take_keeper = |x: f64, z: f64, out: &mut Vec<Resident>| -> Option<usize> {
        let best = (keepers.iter().enumerate())
            .filter(|(_, &r)| out[r].job == Job::Homemaker)
            .min_by(|a, b| {
                let da = dist_home(plan, &out[*a.1], x, z);
                let db = dist_home(plan, &out[*b.1], x, z);
                da.total_cmp(&db)
            })
            .map(|(i, &r)| (i, r))?;
        keepers.remove(best.0);
        Some(best.1)
    };
    for f in &plan.fixtures {
        let job = match f.kind {
            FixtureKind::Stall | FixtureKind::Fishstall if f.building.is_none() => Job::Merchant,
            FixtureKind::Nets | FixtureKind::Crane | FixtureKind::Cargo => Job::Fisher,
            _ => continue,
        };
        if job == Job::Fisher && f.building.is_some() {
            continue;
        }
        if let Some(r) = take_keeper(f.x, f.z, &mut out) {
            out[r].job = job;
            out[r].work = vec![f.id];
        }
    }
    // Guards: two per gate, or four in an open town, from the keepers too.
    let posts: Vec<(f64, f64)> = match &plan.wall {
        Some(w) if !w.gates.is_empty() => w.gates.iter().map(|g| (g.x, g.z)).collect(),
        _ => vec![(plan.centre[0], plan.centre[1])],
    };
    let want = if plan.wall.as_ref().is_some_and(|w| !w.gates.is_empty()) {
        posts.len() * 2
    } else {
        4.min(1 + plan.buildings.len() / 12)
    };
    for k in 0..want {
        let (x, z) = posts[k % posts.len()];
        if let Some(r) = take_keeper(x, z, &mut out) {
            out[r].job = Job::Guard;
            out[r].work = vec![];
        }
    }
    out
}

fn dist_home(plan: &TownPlan, r: &Resident, x: f64, z: f64) -> f64 {
    let b = &plan.buildings[r.home];
    (b.cx - x).hypot(b.cz - z)
}

fn nearest(plan: &TownPlan, b: &TownBuilding, kinds: &[FixtureKind], n: usize) -> Vec<usize> {
    let mut v: Vec<(f64, usize)> = (plan.fixtures.iter())
        .filter(|f| kinds.contains(&f.kind) && f.building.is_none())
        .map(|f| ((f.x - b.cx).hypot(f.z - b.cz), f.id))
        .filter(|(d, _)| *d < 160.0)
        .collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    v.into_iter().take(n).map(|(_, i)| i).collect()
}

/// The streets as a walkable graph.
#[derive(Clone, Debug, Default)]
pub struct Ways {
    nodes: Vec<[f64; 2]>,
    edges: Vec<Vec<(u32, f64)>>,
    grid: HashMap<(i32, i32), Vec<u32>>,
}

const WAY_STEP: f64 = 4.0;
const WAY_CELL: f64 = 8.0;
const WAY_JOIN: f64 = 3.2;

impl Ways {
    /// The plan's streets (not the farm paths) sampled every few metres and
    /// joined where they meet.
    pub fn new(plan: &TownPlan) -> Ways {
        let mut w = Ways::default();
        for s in &plan.streets {
            if s.kind == StreetKind::Path {
                continue;
            }
            let pts: Vec<[f64; 2]> = s.pts.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
            if pts.len() < 2 {
                continue;
            }
            let mut ring: Vec<[f64; 2]> = pts.clone();
            if s.closed {
                ring.push(pts[0]);
            }
            let mut last: Option<u32> = None;
            let first = w.nodes.len() as u32;
            for seg in ring.windows(2) {
                let (a, b) = (seg[0], seg[1]);
                let len = (b[0] - a[0]).hypot(b[1] - a[1]);
                let n = (len / WAY_STEP).ceil().max(1.0) as usize;
                for i in 0..n {
                    let t = i as f64 / n as f64;
                    let p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
                    let id = w.add(p);
                    if let Some(l) = last {
                        w.link(l, id);
                    }
                    last = Some(id);
                }
            }
            let end = *ring.last().unwrap();
            if s.closed {
                if let Some(l) = last {
                    w.link(l, first);
                }
            } else {
                let id = w.add(end);
                if let Some(l) = last {
                    w.link(l, id);
                }
            }
        }
        // Join streets where they meet.
        for i in 0..w.nodes.len() as u32 {
            let p = w.nodes[i as usize];
            for j in w.near(p, WAY_JOIN) {
                if j > i && !w.edges[i as usize].iter().any(|e| e.0 == j) {
                    w.link(i, j);
                }
            }
        }
        w
    }

    fn cell(p: [f64; 2]) -> (i32, i32) {
        (
            (p[0] / WAY_CELL).floor() as i32,
            (p[1] / WAY_CELL).floor() as i32,
        )
    }

    fn add(&mut self, p: [f64; 2]) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(p);
        self.edges.push(vec![]);
        self.grid.entry(Self::cell(p)).or_default().push(id);
        id
    }

    fn link(&mut self, a: u32, b: u32) {
        let (pa, pb) = (self.nodes[a as usize], self.nodes[b as usize]);
        let d = (pa[0] - pb[0]).hypot(pa[1] - pb[1]);
        self.edges[a as usize].push((b, d));
        self.edges[b as usize].push((a, d));
    }

    fn near(&self, p: [f64; 2], r: f64) -> Vec<u32> {
        let (cx, cz) = Self::cell(p);
        let k = (r / WAY_CELL).ceil() as i32;
        let mut out = vec![];
        for dx in -k..=k {
            for dz in -k..=k {
                for &i in self.grid.get(&(cx + dx, cz + dz)).into_iter().flatten() {
                    let q = self.nodes[i as usize];
                    if (q[0] - p[0]).hypot(q[1] - p[1]) <= r {
                        out.push(i);
                    }
                }
            }
        }
        out
    }

    /// The node nearest `p` (searching outward).
    fn closest(&self, p: [f64; 2]) -> Option<u32> {
        let mut r = WAY_CELL;
        while r < 2000.0 {
            let best = (self.near(p, r).into_iter()).min_by(|&a, &b| {
                let (qa, qb) = (self.nodes[a as usize], self.nodes[b as usize]);
                ((qa[0] - p[0]).hypot(qa[1] - p[1])).total_cmp(&(qb[0] - p[0]).hypot(qb[1] - p[1]))
            });
            if best.is_some() {
                return best;
            }
            r *= 2.0;
        }
        None
    }

    /// How many points the graph has.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// True for a town without streets.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// A walk from `a` to `b` along the streets: onto the nearest street,
    /// the shortest way, off to `b`. Straight when the streets are no shorter.
    pub fn route(&self, a: [f64; 2], b: [f64; 2]) -> Vec<[f64; 2]> {
        let straight = (a[0] - b[0]).hypot(a[1] - b[1]);
        let (Some(s), Some(t)) = (self.closest(a), self.closest(b)) else {
            return vec![a, b];
        };
        if s == t || straight < 6.0 {
            return vec![a, b];
        }
        // Dijkstra over the street graph.
        let n = self.nodes.len();
        let mut dist = vec![f64::INFINITY; n];
        let mut prev = vec![u32::MAX; n];
        let mut heap = BinaryHeap::new();
        dist[s as usize] = 0.0;
        heap.push(Near(0.0, s));
        while let Some(Near(d, u)) = heap.pop() {
            if u == t {
                break;
            }
            if d > dist[u as usize] {
                continue;
            }
            for &(v, w) in &self.edges[u as usize] {
                let nd = d + w;
                if nd < dist[v as usize] {
                    dist[v as usize] = nd;
                    prev[v as usize] = u;
                    heap.push(Near(nd, v));
                }
            }
        }
        if !dist[t as usize].is_finite() {
            return vec![a, b];
        }
        let mut chain = vec![t];
        while let Some(&last) = chain.last() {
            let p = prev[last as usize];
            if p == u32::MAX {
                break;
            }
            chain.push(p);
        }
        chain.reverse();
        let mut out = vec![a];
        out.extend(chain.iter().map(|&i| self.nodes[i as usize]));
        out.push(b);
        simplify(&out)
    }
}

#[derive(PartialEq)]
struct Near(f64, u32);
impl Eq for Near {}
impl PartialOrd for Near {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Near {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
    }
}

/// Drops points that lie on a straight line between their neighbours.
fn simplify(pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    if pts.len() < 3 {
        return pts.to_vec();
    }
    let mut out = vec![pts[0]];
    for i in 1..pts.len() - 1 {
        let (a, b, c) = (*out.last().unwrap(), pts[i], pts[i + 1]);
        let (ux, uz) = (b[0] - a[0], b[1] - a[1]);
        let (vx, vz) = (c[0] - b[0], c[1] - b[1]);
        let cross = (ux * vz - uz * vx).abs();
        let lens = ux.hypot(uz) * vx.hypot(vz);
        if lens < 1e-9 || cross / lens > 0.05 {
            out.push(b);
        }
    }
    out.push(*pts.last().unwrap());
    out
}

/// Length of a polyline.
pub fn path_len(p: &[[f64; 2]]) -> f64 {
    p.windows(2)
        .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
        .sum()
}

/// The point `d` metres along a polyline, and the way it heads there (radians, atan2(z, x)).
pub fn along(p: &[[f64; 2]], d: f64) -> ([f64; 2], f64) {
    let mut left = d.max(0.0);
    for w in p.windows(2) {
        let (dx, dz) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
        let l = dx.hypot(dz);
        if left <= l && l > 1e-9 {
            let t = left / l;
            return ([w[0][0] + dx * t, w[0][1] + dz * t], dz.atan2(dx));
        }
        left -= l;
    }
    let n = p.len();
    let heading = if n >= 2 {
        (p[n - 1][1] - p[n - 2][1]).atan2(p[n - 1][0] - p[n - 2][0])
    } else {
        0.0
    };
    (p[n - 1], heading)
}

/// A town's people, their streets and the spots their days use.
#[derive(Clone, Debug)]
pub struct TownLife {
    pub residents: Vec<Resident>,
    pub ways: Ways,
    seed: u32,
    /// Front door spot (just outside) of each building.
    doors: Vec<[f64; 3]>,
    wells: Vec<usize>,
    stalls: Vec<usize>,
    benches: Vec<(usize, f64, f64, f64)>,
    inns: Vec<usize>,
    temple: Option<usize>,
    gates: Vec<(f64, f64, f64)>,
    market: [f64; 2],
    fixtures: Vec<(FixtureKind, f64, f64, f64, Option<usize>)>,
    building_polys: Vec<Vec<f64>>,
    /// The buildings whose insides are drawn ([`TownLife::open_rooms`]).
    rooms: Vec<Room>,
    comers: Memo,
    /// Chances a home-keeper's errand goes to a well, a stall, a bench
    /// (by day) and, of an evening, to a well or a bench: what keeps each
    /// to about the people it holds (four at a well, two at a stall, two on
    /// a bench, three on an inn's bench).
    load: Load,
}

#[derive(Clone, Copy, Debug)]
struct Load {
    well: f64,
    market: f64,
    bench: f64,
    eve_inn_bench: f64,
    eve_bench: f64,
    eve_well: f64,
}

/// How far in front of a door people stand (m).
const DOOR_OUT: f64 = 1.4;

/// The way between two spots ([`TownLife::walk_spots`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Way {
    pub points: Vec<[f64; 2]>,
    /// How much of its start lies in a room and its doorway (m): walked
    /// exactly, where the street is walked a little to one side.
    pub head_m: f64,
    /// The same at its end.
    pub tail_m: f64,
}

/// Who comes to the open rooms on one day: each inn's indoor guests in the
/// order they come, and those at the temple at dawn (residents' ids).
#[derive(Debug, Default)]
struct Comers {
    inns: HashMap<usize, Vec<usize>>,
    prayers: Vec<usize>,
}

/// The last day's [`Comers`], kept between the residents' day plans.
#[derive(Debug, Default)]
struct Memo(Mutex<Option<(u32, Arc<Comers>)>>);

impl Clone for Memo {
    fn clone(&self) -> Self {
        Memo::default()
    }
}

/// Where a person spends the evening.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Evening {
    /// At inn `inn`: on its bench outside, or indoors.
    Inn {
        inn: usize,
        bench: bool,
    },
    Bench,
    Well,
    Home,
}

/// A place in an open room: where (in the world), facing where, doing what.
#[derive(Clone, Copy, Debug)]
struct RoomSpot {
    x: f64,
    z: f64,
    yaw: f64,
    pose: &'static str,
}

/// A building that stands open: its ground floor and the places on it.
#[derive(Clone, Debug)]
struct Room {
    curve: super::crescent::Crescent,
    building: usize,
    kind: BuildingKind,
    /// The building's frame: its middle, the way along its front, the way in.
    c: [f64; 2],
    u: [f64; 2],
    v: [f64; 2],
    /// The ground floor's height in the world.
    y: f64,
    /// The building's own zero height (what its entrance is measured from).
    floor_y: f64,
    /// The house's outline in its frame (the inner walls and their thickness).
    a: [f64; 2],
    b: [f64; 2],
    door_w: f64,
    entrance: Entrance,
    floor: InteriorFloor,
    spots: Vec<RoomSpot>,
    /// Guests' places, in the order they fill.
    guests: Vec<usize>,
    /// Where the house's own work is done (counter, altar, bench, oven).
    work: Vec<usize>,
    /// Behind the counter.
    serve: Option<usize>,
    /// At the altar.
    tend: Option<usize>,
    /// At the range and the worktable.
    cook: Vec<usize>,
    /// The pews.
    pray: Vec<usize>,
    /// Beside each table, where the keeper stops with what was asked for.
    carry: Vec<usize>,
}

impl Room {
    fn new(b: &TownBuilding) -> Room {
        use InteriorFixtureKind as F;
        use InteriorSpotKind as K;
        let plan: InteriorPlan = plan_interior(b, InteriorUse::Own);
        let g = plan.storeys[0];
        let (c, u, v) = ([b.cx, b.cz], [b.angle.cos(), b.angle.sin()], [b.vx, b.vz]);
        let curve = b.crescent();
        let at = |a: f64, bb: f64| {
            let bb = curve.map(a, bb);
            [c[0] + u[0] * a + v[0] * bb, c[1] + u[1] * a + v[1] * bb]
        };
        let yaw = |t: f64| {
            let (ct, st) = (t.cos(), t.sin());
            (u[1] * ct + v[1] * st).atan2(u[0] * ct + v[0] * st)
        };
        let ground: Vec<_> = plan.fixtures.iter().filter(|f| f.storey == 0).collect();
        let on = |a: f64, bb: f64, kinds: &[F]| {
            ground.iter().any(|f| {
                kinds.contains(&f.kind)
                    && (a - f.a).abs() <= f.w / 2.0 + 0.05
                    && (bb - f.b).abs() <= f.d / 2.0 + 0.05
            })
        };
        let seats = [F::Stool, F::Bench, F::Chair];
        let mut spots: Vec<RoomSpot> = vec![];
        // The plan's spots on the ground floor, by kind: (kind, index into `spots`, a, b).
        let mut by: Vec<(K, usize, f64, f64)> = vec![];
        for sp in plan.spots.iter().filter(|s| s.storey == 0) {
            let seated = on(sp.a, sp.b, &seats);
            let pose = match sp.kind {
                K::Drink if seated => pose::DRINK,
                K::Drink => pose::TALK,
                K::Lurk => pose::DRINK,
                K::Game | K::Sit => pose::SIT,
                K::Pray if seated => pose::SIT,
                K::Pray => pose::PRAY,
                K::Serve => pose::SELL,
                K::Cook | K::Bake => pose::OVEN,
                K::Craft => pose::BENCH_WORK,
                K::Smith => pose::ANVIL,
                K::Stoke => pose::FORGE,
                K::Quench => pose::QUENCH,
                _ => pose::IDLE,
            };
            let [x, z] = at(sp.a, sp.b);
            by.push((sp.kind, spots.len(), sp.a, sp.b));
            spots.push(RoomSpot {
                x,
                z,
                yaw: yaw(sp.yaw),
                pose,
            });
        }
        let of = |k: K| -> Vec<usize> {
            (by.iter())
                .filter(|s| s.0 == k)
                .map(|s| s.1)
                .collect::<Vec<_>>()
        };
        // Guests: the game in twos, then the tables from the fire outwards,
        // two to a table before the next thing fills, with the corner stool,
        // the counter, the armchairs and the fire between.
        let fire = (by.iter().find(|s| s.0 == K::Warm)).map_or(g.entry, |s| [s.2, s.3]);
        let mut tables: Vec<(f64, f64)> = (ground.iter())
            .filter(|f| matches!(f.kind, F::Table | F::RoundTable))
            .map(|f| (f.a, f.b))
            .collect();
        tables.sort_by(|p, q| {
            (p.0 - fire[0])
                .hypot(p.1 - fire[1])
                .total_cmp(&(q.0 - fire[0]).hypot(q.1 - fire[1]))
        });
        let table_of = |a: f64, bb: f64| {
            (0..tables.len()).min_by(|&i, &j| {
                (tables[i].0 - a)
                    .hypot(tables[i].1 - bb)
                    .total_cmp(&(tables[j].0 - a).hypot(tables[j].1 - bb))
            })
        };
        let mut at_table: Vec<Vec<usize>> = vec![vec![]; tables.len()];
        let mut standing: Vec<usize> = vec![];
        for s in by.iter().filter(|s| s.0 == K::Drink) {
            match table_of(s.2, s.3) {
                Some(t) if on(s.2, s.3, &seats) => at_table[t].push(s.1),
                _ => standing.push(s.1),
            }
        }
        let mut singles: Vec<usize> = of(K::Lurk);
        let (chairs, warm) = (of(K::Sit), of(K::Warm));
        for k in 0..2 {
            singles.extend(standing.get(k));
            singles.extend(chairs.get(k));
            if k == 0 {
                singles.extend(warm.first());
            }
        }
        singles.extend(standing.iter().skip(2));
        singles.extend(chairs.iter().skip(2));
        let mut guests: Vec<usize> = of(K::Game);
        let mut singles = singles.into_iter();
        for round in 0..3 {
            for t in at_table.iter() {
                // Two to a table first, then the rest of it.
                let take: &[usize] = match round {
                    0 => &t[..t.len().min(2)],
                    1 => &t[t.len().min(2)..t.len().min(3)],
                    _ => &t[t.len().min(3)..],
                };
                guests.extend(take);
                guests.extend(singles.next());
            }
        }
        guests.extend(singles);
        // Where the keeper stops at each table: the end of the way there,
        // facing the table.
        let mut carry = vec![];
        for r in
            (plan.routes.iter()).filter(|r| r.storey == 0 && r.kind == InteriorRouteKind::Carry)
        {
            let Some(&[a, bb]) = r.points.last() else {
                continue;
            };
            let Some(t) = table_of(a, bb) else { continue };
            let [x, z] = at(a, bb);
            carry.push(spots.len());
            spots.push(RoomSpot {
                x,
                z,
                yaw: yaw((tables[t].1 - bb).atan2(tables[t].0 - a)),
                pose: pose::TALK,
            });
        }
        let mut work = vec![];
        for k in [
            K::Serve,
            K::Craft,
            K::Smith,
            K::Bake,
            K::Stoke,
            K::Quench,
            K::Tend,
        ] {
            work.extend(of(k));
        }
        Room {
            curve,
            building: b.id,
            kind: b.kind,
            c,
            u,
            v,
            y: b.floor_y + g.y,
            floor_y: b.floor_y,
            a: [g.a0 - WALL_OUT, g.a1 + WALL_OUT],
            b: [g.b0 - WALL_OUT, g.b1 + WALL_OUT],
            door_w: plan.door_w,
            entrance: building_entrance(b),
            floor: InteriorFloor::new(&plan, 0),
            guests,
            work,
            serve: of(K::Serve).first().copied(),
            tend: of(K::Tend).first().copied(),
            cook: of(K::Cook),
            pray: of(K::Pray),
            carry,
            spots,
        }
    }

    /// A world point in the building's frame.
    fn frame(&self, x: f64, z: f64) -> [f64; 2] {
        let (dx, dz) = (x - self.c[0], z - self.c[1]);
        let a = dx * self.u[0] + dz * self.u[1];
        [a, self.curve.inverse(a, dx * self.v[0] + dz * self.v[1])]
    }

    fn world(&self, p: [f64; 2]) -> [f64; 2] {
        let p = [p[0], self.curve.map(p[0], p[1])];
        [
            self.c[0] + self.u[0] * p[0] + self.v[0] * p[1],
            self.c[1] + self.u[1] * p[0] + self.v[1] * p[1],
        ]
    }

    /// On the doorstep, in the middle of the doorway.
    fn threshold(&self) -> [f64; 2] {
        self.world([0.0, self.b[0] + WALL_OUT - 0.3])
    }

    /// Where a walker turns between the street and the doorstep, from the
    /// street in: round to the foot of door steps that run along the wall.
    fn way_in(&self) -> Vec<[f64; 2]> {
        self.entrance.way.iter().map(|&p| self.world(p)).collect()
    }

    /// The way across the floor between two world points of this room.
    fn route(&self, from: [f64; 2], to: [f64; 2]) -> Vec<[f64; 2]> {
        let (f, t) = (self.frame(from[0], from[1]), self.frame(to[0], to[1]));
        match self.floor.route(f, t) {
            Some(p) => p.into_iter().map(|q| self.world(q)).collect(),
            None => vec![from, to],
        }
    }

    /// The floor's height at a world point in the house, on its landing or its steps.
    fn height(&self, x: f64, z: f64) -> Option<f64> {
        let [a, b] = self.frame(x, z);
        if a >= self.a[0] && a <= self.a[1] && b >= self.b[0] && b <= self.b[1] {
            return Some(self.y);
        }
        let e = &self.entrance;
        if let Some(f) = (e.floors.iter())
            .filter(|f| a >= f.u0 && a <= f.u1 && b >= f.v0 && b <= f.v1)
            .max_by(|p, q| p.top.total_cmp(&q.top))
        {
            return Some(self.floor_y + f.top);
        }
        // Up the steps (and on the doorstep where no landing lies).
        if let Some(top) = e.ramp.and_then(|r| r.top_at(a, b)) {
            return Some(self.floor_y + top);
        }
        (a.abs() <= self.door_w && b >= self.b[0] - 0.5 && b <= self.b[0]).then_some(self.y)
    }
}

/// From a room's inner wall face to the house's outside.
const WALL_OUT: f64 = super::building::WALL_THICK;

impl TownLife {
    /// The life of a planned town: [`plan_residents`] with `share`, and its streets.
    pub fn new(plan: &TownPlan, seed: u32, share: f64) -> TownLife {
        let residents = plan_residents(plan, seed, share);
        let doors = (plan.buildings.iter())
            .map(|b| {
                let (c, s) = (b.door[2].cos(), b.door[2].sin());
                [
                    b.door[0] + c * DOOR_OUT,
                    b.door[1] + s * DOOR_OUT,
                    b.door[2],
                ]
            })
            .collect();
        let of = |k: FixtureKind| -> Vec<usize> {
            plan.fixtures
                .iter()
                .filter(|f| f.kind == k)
                .map(|f| f.id)
                .collect()
        };
        let benches = (plan.fixtures.iter())
            .filter(|f| f.kind == FixtureKind::Bench)
            .map(|f| (f.id, f.x, f.z, f.yaw))
            .collect();
        let gates = match &plan.wall {
            Some(w) => (w.gates.iter())
                .map(|g| {
                    // Inside the gate, facing out along the road.
                    let (c, s) = (g.angle.cos(), g.angle.sin());
                    (g.x - c * 4.0, g.z - s * 4.0, g.angle)
                })
                .collect(),
            None => vec![],
        };
        let keepers = (residents.iter())
            .filter(|r| matches!(r.job, Job::Homemaker | Job::Elder))
            .count()
            .max(1) as f64;
        let everyone = residents.len().max(1) as f64;
        let count = |k: &[FixtureKind], free: bool| {
            (plan.fixtures.iter())
                .filter(|f| k.contains(&f.kind) && (!free || f.building.is_none()))
                .count() as f64
        };
        let (wells, stalls) = (
            count(&[FixtureKind::Well], false),
            count(&[FixtureKind::Stall, FixtureKind::Fishstall], true),
        );
        let benches_n = count(&[FixtureKind::Bench], false);
        let inn_benches = (plan.fixtures.iter())
            .filter(|f| {
                f.kind == FixtureKind::Bench
                    && f.building
                        .is_some_and(|b| plan.buildings[b].kind == BuildingKind::Inn)
            })
            .count() as f64;
        // A day's errand lasts about an hour and a quarter of the ten or so
        // hours of work: a share p of the keepers' turns there puts about
        // keepers * p people there at once.
        let load = Load {
            well: (wells * 3.0 / keepers).min(0.2),
            market: (stalls * 2.0 / keepers).min(0.2),
            bench: (benches_n * 2.0 / keepers).min(0.1),
            eve_inn_bench: (inn_benches * 3.0 / (everyone * 0.4)).min(0.35),
            eve_bench: (benches_n * 2.0 / everyone).min(0.2),
            eve_well: (wells * 3.0 / everyone).min(0.2),
        };
        TownLife {
            load,
            ways: Ways::new(plan),
            seed,
            doors,
            wells: of(FixtureKind::Well),
            stalls: (plan.fixtures.iter())
                .filter(|f| {
                    matches!(f.kind, FixtureKind::Stall | FixtureKind::Fishstall)
                        && f.building.is_none()
                })
                .map(|f| f.id)
                .collect(),
            benches,
            inns: (plan.buildings.iter())
                .filter(|b| b.kind == BuildingKind::Inn)
                .map(|b| b.id)
                .collect(),
            temple: plan
                .buildings
                .iter()
                .find(|b| b.kind == BuildingKind::Temple)
                .map(|b| b.id),
            gates,
            market: plan.centre,
            fixtures: plan
                .fixtures
                .iter()
                .map(|f| (f.kind, f.x, f.z, f.yaw, f.building))
                .collect(),
            building_polys: plan.buildings.iter().map(|b| b.poly.clone()).collect(),
            rooms: vec![],
            comers: Memo::default(),
            residents,
        }
    }

    /// Opens every building whose inside the town is drawn with (framed and
    /// [`enterable`], as [`super::draw::TownLook::interiors`] draws them):
    /// from now on the people who go into one are planned to a place in it
    /// and seen there. Call it before the first [`TownLife::day`].
    pub fn open_rooms(&mut self, plan: &TownPlan) {
        self.comers = Memo::default();
        self.rooms = (plan.buildings.iter())
            .filter(|b| b.form == BuildingForm::Framed && enterable(b))
            .map(Room::new)
            .collect();
    }

    /// The buildings that stand open (indices into the plan's buildings).
    pub fn open(&self) -> impl Iterator<Item = usize> + '_ {
        self.rooms.iter().map(|r| r.building)
    }

    fn room(&self, b: usize) -> Option<&Room> {
        self.rooms.iter().find(|r| r.building == b)
    }

    /// The height of the floor at (x, z) where the town's own floors are
    /// walked instead of the land: inside an open room, on its landing and
    /// up its steps.
    pub fn floor_at(&self, x: f64, z: f64) -> Option<f64> {
        self.rooms.iter().find_map(|r| r.height(x, z))
    }

    /// The way from one spot to the next: [`TownLife::walk`] between the
    /// two, with the way out of an open room before it and the way in
    /// through the door to the place after it.
    pub fn walk_spots(&self, a: &Spot, b: &Spot) -> Way {
        let room_of = |s: &Spot| s.floor.and(s.inside).and_then(|i| self.room(i));
        let (ra, rb) = (room_of(a), room_of(b));
        let join = |out: &mut Vec<[f64; 2]>, more: Vec<[f64; 2]>| {
            for p in more {
                if out
                    .last()
                    .is_none_or(|q| (p[0] - q[0]).hypot(p[1] - q[1]) > 1e-6)
                {
                    out.push(p);
                }
            }
        };
        let mut points: Vec<[f64; 2]> = vec![];
        let (mut head_m, mut tail_m) = (0.0, 0.0);
        match (ra, rb) {
            (Some(x), Some(y)) if x.building == y.building => {
                join(&mut points, x.route([a.x, a.z], [b.x, b.z]));
                head_m = path_len(&points);
            }
            _ => {
                let mut start = [a.x, a.z];
                if let Some(r) = ra {
                    let d = self.doors[r.building];
                    start = [d[0], d[1]];
                    join(&mut points, r.route([a.x, a.z], r.threshold()));
                    join(&mut points, r.way_in().into_iter().rev().collect());
                    join(&mut points, vec![start]);
                    head_m = path_len(&points);
                }
                let end = match rb {
                    Some(r) => [self.doors[r.building][0], self.doors[r.building][1]],
                    None => [b.x, b.z],
                };
                join(&mut points, self.walk(start, end));
                if let Some(r) = rb {
                    let before = path_len(&points);
                    join(&mut points, r.way_in());
                    join(&mut points, r.route(r.threshold(), [b.x, b.z]));
                    tail_m = path_len(&points) - before;
                }
            }
        }
        if points.len() < 2 {
            points = vec![[a.x, a.z], [b.x, b.z]];
        }
        Way {
            points,
            head_m,
            tail_m,
        }
    }

    /// A place in open room `b` as a spot.
    fn in_room(&self, room: &Room, i: usize, pose: Option<&'static str>) -> Spot {
        let p = &room.spots[i];
        Spot {
            x: p.x,
            z: p.z,
            yaw: p.yaw,
            inside: Some(room.building),
            pose: pose.unwrap_or(p.pose),
            floor: Some(room.y),
        }
    }

    /// What `r` does of an evening on `day`, and from when.
    fn evening(&self, r: &Resident, day: u32) -> (f64, Evening) {
        let d = |parts: &[Part]| -> f64 {
            let mut p = vec![Part::N(day as i64)];
            p.extend_from_slice(parts);
            unit(r.seed, &p)
        };
        let evening = 17.5 + d(&[Part::S("evening")]) * 1.5;
        let e = evening + 0.8 + d(&[Part::S("supper")]) * 0.4;
        if r.job == Job::Guard || self.inn_hand(r).is_some() {
            return (e, Evening::Home);
        }
        let u = d(&[Part::S("evening out")]);
        let l = self.load;
        let inn_share = if self.inns.is_empty() { 0.0 } else { 0.4 };
        let out = if u < inn_share {
            let inn = self.inns
                [(d(&[Part::S("which inn")]) * self.inns.len() as f64) as usize % self.inns.len()];
            let has_bench = (self.benches.iter()).any(|b| self.fixtures[b.0].4 == Some(inn));
            Evening::Inn {
                inn,
                bench: has_bench && d(&[Part::S("bench")]) < l.eve_inn_bench,
            }
        } else if u < inn_share + l.eve_bench && !self.benches.is_empty() {
            Evening::Bench
        } else if u < inn_share + l.eve_bench + l.eve_well && !self.wells.is_empty() {
            Evening::Well
        } else {
            Evening::Home
        };
        (e, out)
    }

    /// The open inn `r` lives in and works at of an evening (its keeper,
    /// the others of its house who keep it).
    fn inn_hand(&self, r: &Resident) -> Option<&Room> {
        matches!(r.job, Job::Innkeeper | Job::Homemaker)
            .then(|| self.room(r.home))
            .flatten()
            .filter(|room| room.kind == BuildingKind::Inn)
    }

    /// Who goes where in the open rooms on `day` (worked out once per day).
    fn comers(&self, day: u32) -> Arc<Comers> {
        let mut memo = self.comers.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((d, c)) = memo.as_ref() {
            if *d == day {
                return c.clone();
            }
        }
        let mut inns: HashMap<usize, Vec<(f64, usize)>> = HashMap::default();
        let mut prayers = vec![];
        for o in &self.residents {
            if let (e, Evening::Inn { inn, bench: false }) = self.evening(o, day) {
                inns.entry(inn).or_default().push((e, o.id));
            }
            if self.dawn_prayer(o, day) {
                prayers.push(o.id);
            }
        }
        let inns = (inns.into_iter())
            .map(|(inn, mut came)| {
                came.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                (inn, came.into_iter().map(|c| c.1).collect())
            })
            .collect();
        let c = Arc::new(Comers { inns, prayers });
        *memo = Some((day, c.clone()));
        c
    }

    /// The place `r` takes in open inn `inn` on the evening of `day`: the
    /// guests fill its places in the order they come, each their own.
    fn guest_place(&self, room: &Room, r: &Resident, day: u32) -> Option<usize> {
        let c = self.comers(day);
        let k = (c.inns.get(&room.building)?.iter()).position(|&id| id == r.id)?;
        room.guests.get(k).copied()
    }

    /// Whether `r` goes to the temple at dawn on `day`.
    fn dawn_prayer(&self, r: &Resident, day: u32) -> bool {
        self.temple.is_some()
            && r.job != Job::Guard
            && unit(r.seed, &[Part::N(day as i64), Part::S("dawn prayer")])
                < if r.job == Job::Elder { 0.4 } else { 0.12 }
    }

    /// The pew `r` sits in in the open temple at dawn on `day`.
    fn pew(&self, room: &Room, r: &Resident, day: u32) -> Option<usize> {
        let k = (self.comers(day).prayers.iter()).position(|&id| id == r.id)?;
        room.pray.get(k).copied()
    }

    /// The place `r` works at in their open workplace on work turn `turn`:
    /// each worker of a house has their own share of its places.
    fn work_place(&self, room: &Room, r: &Resident, turn: i64) -> Option<usize> {
        let b = room.building;
        let at = |o: &Resident| o.workplace.unwrap_or(o.home) == b && o.work.is_empty();
        let (rank, all) = (
            self.residents
                .iter()
                .filter(|o| o.id < r.id && at(o))
                .count(),
            self.residents.iter().filter(|o| at(o)).count().max(1),
        );
        let own: Vec<usize> = (room.work.iter().enumerate())
            .filter(|(i, _)| i % all == rank)
            .map(|(_, &w)| w)
            .collect();
        (!own.is_empty()).then(|| own[turn.unsigned_abs() as usize % own.len()])
    }

    /// An evening's work in the open inn `r` lives in, from `from` to `to`:
    /// the keeper behind the counter and out to the tables with what was
    /// asked for, the others of the house at the range and the worktable.
    fn inn_evening(
        &self,
        room: &Room,
        r: &Resident,
        day: u32,
        plan: &mut Vec<(f64, Doing, Spot)>,
        from: f64,
        to: f64,
    ) {
        let d = |k: i64, what: &'static str| {
            unit(r.seed, &[Part::N(day as i64), Part::S(what), Part::N(k)])
        };
        let mut h = from;
        let mut k = 0i64;
        if r.job == Job::Innkeeper {
            let Some(serve) = room.serve else { return };
            while h < to {
                plan.push((h, Doing::Work, self.in_room(room, serve, None)));
                h += 0.2 + d(k, "at the counter") * 0.3;
                if !room.carry.is_empty() && h < to {
                    let t =
                        (d(k, "which table") * room.carry.len() as f64) as usize % room.carry.len();
                    plan.push((h, Doing::Work, self.in_room(room, room.carry[t], None)));
                    h += 0.08 + d(k, "at the table") * 0.06;
                }
                k += 1;
            }
        } else {
            // Each of the house their own place in the kitchen.
            let rank = (self.residents.iter())
                .filter(|o| o.id < r.id && o.home == r.home && o.job == Job::Homemaker)
                .count();
            let own: Vec<usize> = (room.cook.iter().enumerate())
                .filter(|(i, _)| i % 2 == rank % 2)
                .map(|(_, &c)| c)
                .collect();
            if own.is_empty() || rank >= 2 {
                return;
            }
            while h < to {
                let c = own[k as usize % own.len()];
                plan.push((h, Doing::Work, self.in_room(room, c, None)));
                h += 0.5 + d(k, "cooking") * 0.5;
                k += 1;
            }
        }
    }

    /// Where `b`'s door is (just outside it): x, z, and the yaw facing out.
    pub fn door(&self, b: usize) -> [f64; 3] {
        self.doors[b]
    }

    fn inside(&self, b: usize, doing: Doing, pose: &'static str) -> (Doing, Spot) {
        let d = self.doors[b];
        (
            doing,
            Spot {
                x: d[0],
                z: d[1],
                yaw: d[2] + PI,
                inside: Some(b),
                pose,
                floor: None,
            },
        )
    }

    /// Someone using fixture `f`: where they stand and what they do.
    fn at_fixture(&self, f: usize, slot: u32, doing: Doing) -> Spot {
        let (kind, x, z, yaw, _) = self.fixtures[f];
        let (c, s) = (yaw.cos(), yaw.sin());
        // The fixture's yaw is where a user looks: they stand behind it.
        let (back, pose) = match kind {
            FixtureKind::Forge => (1.2, pose::FORGE),
            FixtureKind::Anvil => (0.9, pose::ANVIL),
            FixtureKind::Quench => (0.8, pose::QUENCH),
            FixtureKind::Oven => (1.3, pose::OVEN),
            FixtureKind::Workbench => (0.8, pose::BENCH_WORK),
            FixtureKind::Woodpile => (1.2, pose::CARRY),
            FixtureKind::Chopblock => (0.9, pose::CHOP),
            FixtureKind::Garden => (0.0, pose::GARDEN),
            FixtureKind::Washline => (0.8, pose::WASH),
            FixtureKind::Chickens => (1.5, pose::FEED),
            FixtureKind::Trough | FixtureKind::Hayrack => (1.0, pose::FEED),
            FixtureKind::Field | FixtureKind::Paddock => (0.0, pose::FIELD),
            FixtureKind::Nets | FixtureKind::Cargo | FixtureKind::Crane => (1.0, pose::NETS),
            FixtureKind::Offering | FixtureKind::Grave => (1.2, pose::PRAY),
            FixtureKind::Stall | FixtureKind::Fishstall => (1.0, pose::SELL),
            FixtureKind::Bench | FixtureKind::Table => (0.0, pose::SIT),
            FixtureKind::Well => (1.6, pose::DRAW_WATER),
            FixtureKind::Barrel => (0.8, pose::IDLE),
        };
        let (mut px, mut pz, mut face) = (x - c * back, z - s * back, yaw);
        if matches!(kind, FixtureKind::Well) {
            // Round the well, facing in: up to four people.
            let a = yaw + PI + slot as f64 * PI / 2.0;
            px = x + a.cos() * back;
            pz = z + a.sin() * back;
            face = a + PI;
        }
        if matches!(
            kind,
            FixtureKind::Field | FixtureKind::Paddock | FixtureKind::Garden
        ) {
            let a = unit(
                self.seed,
                &[Part::S("spot"), Part::N(f as i64), Part::N(slot as i64)],
            ) * 2.0
                * PI;
            let r = if kind == FixtureKind::Garden {
                1.0
            } else {
                5.0
            };
            px += a.cos() * r;
            pz += a.sin() * r;
        }
        let pose = match (doing, kind) {
            (Doing::Market, _) => pose::BROWSE,
            (Doing::Well, FixtureKind::Well) if slot > 0 => pose::TALK,
            (Doing::Sit, _) | (Doing::Inn, FixtureKind::Bench | FixtureKind::Table) => {
                if doing == Doing::Inn {
                    pose::DRINK
                } else {
                    pose::SIT
                }
            }
            _ => pose,
        };
        // A buyer stands in front of the stall, facing it.
        if doing == Doing::Market {
            let a = yaw + PI;
            let side = (slot as f64 - 0.5) * 0.9;
            px = x + c * 1.1 - s * side;
            pz = z + s * 1.1 + c * side;
            face = a;
        }
        Spot {
            x: px,
            z: pz,
            yaw: face,
            inside: None,
            pose,
            floor: None,
        }
    }

    /// A seat on bench `b` (two or three along it, by `slot`).
    fn bench_seat(&self, b: (usize, f64, f64, f64), slot: u32) -> Spot {
        let mut s = self.at_fixture(b.0, 0, Doing::Sit);
        let side = (slot % 3) as f64 * 0.65 - 0.65;
        s.x += -b.3.sin() * side;
        s.z += b.3.cos() * side;
        s
    }

    /// `r`'s day `day`: stints from midnight, the first one in force at
    /// 0:00. `walk_h` says how many hours a walk between two points takes
    /// (the game's clock against walking speed): a stint too short for the
    /// walk there is left out, so nobody hurries or jumps.
    pub fn day(
        &self,
        r: &Resident,
        day: u32,
        walk_h: &dyn Fn([f64; 2], [f64; 2]) -> f64,
    ) -> Vec<Stint> {
        let d = |parts: &[Part]| -> f64 {
            let mut p = vec![Part::N(day as i64)];
            p.extend_from_slice(parts);
            unit(r.seed, &p)
        };
        // Personal hours: up between 5:00 and 7:00, bed between 21:00 and 23:30.
        let wake = 5.0 + d(&[Part::S("wake")]) * 2.0 + if r.job == Job::Elder { 0.5 } else { 0.0 };
        let bed = 21.0 + d(&[Part::S("bed")]) * 2.5;
        let mut plan: Vec<(f64, Doing, Spot)> = vec![];
        let home = |doing: Doing, pose: &'static str| self.inside(r.home, doing, pose);
        let push_home = |plan: &mut Vec<(f64, Doing, Spot)>, h: f64, doing: Doing| {
            let (dg, s) = home(doing, pose::IDLE);
            plan.push((h, dg, s));
        };
        if r.job == Job::Guard {
            return self.guard_day(r, day, walk_h);
        }
        push_home(&mut plan, 0.0, Doing::Sleep);
        push_home(&mut plan, wake, Doing::Home);
        let mut h = wake + 0.6 + d(&[Part::S("breakfast")]) * 0.5;
        // Some go to the temple at dawn.
        if let Some(t) = self.temple {
            if self.dawn_prayer(r, day) {
                let pew = self
                    .room(t)
                    .and_then(|room| Some((room, self.pew(room, r, day)?)));
                let spot = match pew {
                    Some((room, i)) => self.in_room(room, i, None),
                    None => self.inside(t, Doing::Temple, pose::PRAY).1,
                };
                plan.push((h, Doing::Temple, spot));
                h += 1.0;
            }
        }
        let noon = 12.0 + d(&[Part::S("noon")]) * 0.75;
        let evening = 17.5 + d(&[Part::S("evening")]) * 1.5;
        self.work_block(r, day, &mut plan, h, noon, Part::S("am"));
        push_home(&mut plan, noon, Doing::Home);
        self.work_block(r, day, &mut plan, noon + 1.0, evening, Part::S("pm"));
        push_home(&mut plan, evening, Doing::Home);
        // The evening: the inn, a bench, the well, or home.
        let (e, out) = self.evening(r, day);
        let slot = r.id as u32 + day;
        // An inn's own people stay up until the last guest has gone.
        let to_bed = if self.inn_hand(r).is_some() {
            23.85
        } else {
            bed.max(e + 1.0).min(23.8)
        };
        match out {
            Evening::Inn { inn, bench: true } => {
                // Outside on the inn's bench.
                let benches: Vec<_> = (self.benches.iter())
                    .filter(|b| self.fixtures[b.0].4 == Some(inn))
                    .collect();
                let b = *benches[slot as usize % benches.len()];
                let mut s = self.bench_seat(b, slot);
                s.pose = pose::DRINK;
                plan.push((e, Doing::Inn, s));
            }
            Evening::Inn { inn, bench: false } => {
                // Indoors: at their place when the inn stands open.
                let place =
                    (self.room(inn)).and_then(|room| Some((room, self.guest_place(room, r, day)?)));
                let s = match place {
                    Some((room, i)) => self.in_room(room, i, None),
                    None => self.inside(inn, Doing::Inn, pose::DRINK).1,
                };
                plan.push((e, Doing::Inn, s));
            }
            Evening::Bench => {
                let b = self.benches[(d(&[Part::S("which bench")]) * self.benches.len() as f64)
                    as usize
                    % self.benches.len()];
                plan.push((e, Doing::Sit, self.bench_seat(b, slot)));
            }
            Evening::Well => {
                let w = self.wells[(d(&[Part::S("which well")]) * self.wells.len() as f64)
                    as usize
                    % self.wells.len()];
                plan.push((
                    e,
                    Doing::Well,
                    self.at_fixture(w, 1 + slot % 3, Doing::Well),
                ));
            }
            Evening::Home => {
                // The inn's own people work through the evening, from
                // when the first guests come.
                if let Some(room) = self.inn_hand(r) {
                    self.inn_evening(room, r, day, &mut plan, evening + 0.05, to_bed);
                }
            }
        }
        push_home(&mut plan, to_bed, Doing::Sleep);
        self.finish(plan, walk_h)
    }

    /// Work from `from` to `to`: turns at the workplace's fixtures (an hour
    /// or so each), or a home-keeper's chores, errands to the well and the market.
    fn work_block(
        &self,
        r: &Resident,
        day: u32,
        plan: &mut Vec<(f64, Doing, Spot)>,
        from: f64,
        to: f64,
        half: Part,
    ) {
        let mut h = from;
        let mut turn = 0i64;
        while h < to - 0.3 {
            let u = unit(r.seed, &[Part::N(day as i64), half, Part::N(turn)]);
            let len = 0.75
                + unit(
                    r.seed,
                    &[Part::N(day as i64), half, Part::S("len"), Part::N(turn)],
                ) * 1.0;
            let (doing, spot) = match r.job {
                Job::Homemaker | Job::Elder => {
                    let l = self.load;
                    let (w1, w2) = (l.well, l.well + l.market);
                    let w3 = w2
                        + if r.job == Job::Elder {
                            l.bench * 3.0
                        } else {
                            l.bench
                        };
                    let pick = |n: usize| ((u * 7919.0) as usize + r.id) % n;
                    let slot = (r.id as u32).wrapping_add(turn as u32);
                    if u < w1 && !self.wells.is_empty() {
                        let w = self.wells[pick(self.wells.len())];
                        (Doing::Well, self.at_fixture(w, slot % 4, Doing::Well))
                    } else if u < w2 && !self.stalls.is_empty() {
                        let s = self.stalls[pick(self.stalls.len())];
                        (Doing::Market, self.at_fixture(s, slot % 2, Doing::Market))
                    } else if u < w3 && !self.benches.is_empty() {
                        let b = self.benches[pick(self.benches.len())];
                        (Doing::Sit, self.bench_seat(b, slot))
                    } else if u < w3 + 0.45 && !r.work.is_empty() {
                        let f = r.work[(u * 1e3) as usize % r.work.len()];
                        (
                            Doing::Chores,
                            self.at_fixture(f, turn as u32, Doing::Chores),
                        )
                    } else {
                        let (_, s) = self.inside(r.home, Doing::Home, pose::IDLE);
                        (Doing::Home, s)
                    }
                }
                Job::Innkeeper | Job::Priest if u < 0.6 => {
                    let b = r.workplace.unwrap_or(r.home);
                    let (_, mut s) = self.inside(b, Doing::Work, pose::IDLE);
                    if r.job == Job::Priest && u < 0.25 {
                        // The priest at the temple door, greeting.
                        s.inside = None;
                        s.yaw = self.doors[b][2];
                        s.pose = pose::IDLE;
                    } else if let Some(room) = self.room(b) {
                        // In an open house: behind the counter, at the altar.
                        let at = match r.job {
                            Job::Innkeeper => room.serve,
                            _ => room.tend,
                        };
                        if let Some(i) = at {
                            s = self.in_room(room, i, None);
                        }
                    }
                    (Doing::Work, s)
                }
                _ if r.work.is_empty() => {
                    let b = r.workplace.unwrap_or(r.home);
                    let (_, mut s) = self.inside(b, Doing::Work, pose::IDLE);
                    if let Some(room) = self.room(b) {
                        if let Some(i) = self.work_place(room, r, turn) {
                            s = self.in_room(room, i, None);
                        }
                    }
                    (Doing::Work, s)
                }
                _ => {
                    let f = r.work[(u * 1e3) as usize % r.work.len()];
                    (Doing::Work, self.at_fixture(f, 0, Doing::Work))
                }
            };
            plan.push((h, doing, spot));
            h += len;
            turn += 1;
        }
    }

    /// A guard's day: two watches of about five hours at their post (a gate
    /// or the market), a patrol between, the rest at home; guards are spread
    /// over the clock so every post is kept day and night.
    fn guard_day(
        &self,
        r: &Resident,
        day: u32,
        walk_h: &dyn Fn([f64; 2], [f64; 2]) -> f64,
    ) -> Vec<Stint> {
        let k = r.id as u64;
        let posts: Vec<(f64, f64, f64)> = if self.gates.is_empty() {
            vec![(
                self.market[0],
                self.market[1],
                unit(self.seed, &[Part::S("market watch")]) * 2.0 * PI,
            )]
        } else {
            self.gates.clone()
        };
        let post = posts[(k as usize / 2) % posts.len()];
        // Two guards per post: one has the day watch (6..18), one the night.
        let day_watch = k.is_multiple_of(2);
        let (on, off) = if day_watch { (6.0, 18.0) } else { (18.0, 6.0) };
        let side = if k % 4 < 2 { 1.6 } else { -1.6 };
        let (c, s) = (post.2.cos(), post.2.sin());
        let stand = Spot {
            x: post.0 - s * side,
            z: post.1 + c * side,
            yaw: post.2,
            inside: None,
            pose: pose::GUARD,
            floor: None,
        };
        let (_, bed) = self.inside(r.home, Doing::Sleep, pose::IDLE);
        let mut plan: Vec<(f64, Doing, Spot)> = vec![];
        let patrol = |plan: &mut Vec<(f64, Doing, Spot)>, h: f64, i: i64| {
            // Out to a stall, the well or a door and back: a loop through the town.
            let u = unit(
                r.seed,
                &[Part::N(day as i64), Part::S("patrol"), Part::N(i)],
            );
            let (x, z) = if !self.stalls.is_empty() && u < 0.5 {
                let f = self.fixtures[self.stalls[(u * 1e3) as usize % self.stalls.len()]];
                (f.1, f.2)
            } else if !self.wells.is_empty() {
                let f = self.fixtures[self.wells[(u * 1e3) as usize % self.wells.len()]];
                (f.1 + 3.0, f.2)
            } else {
                (self.market[0], self.market[1])
            };
            plan.push((
                h,
                Doing::Patrol,
                Spot {
                    x,
                    z,
                    yaw: u * 2.0 * PI,
                    inside: None,
                    pose: pose::GUARD,
                    floor: None,
                },
            ));
        };
        if day_watch {
            plan.push((0.0, Doing::Sleep, bed));
            plan.push((on, Doing::Watch, stand));
            patrol(&mut plan, 11.0, 0);
            plan.push((12.0, Doing::Watch, stand));
            patrol(&mut plan, 15.0, 1);
            plan.push((16.0, Doing::Watch, stand));
            plan.push((
                off,
                Doing::Home,
                self.inside(r.home, Doing::Home, pose::IDLE).1,
            ));
            plan.push((22.0, Doing::Sleep, bed));
        } else {
            plan.push((0.0, Doing::Watch, stand));
            patrol(&mut plan, 2.0, 0);
            plan.push((3.0, Doing::Watch, stand));
            plan.push((
                off,
                Doing::Home,
                self.inside(r.home, Doing::Home, pose::IDLE).1,
            ));
            plan.push((7.0, Doing::Sleep, bed));
            plan.push((
                15.0,
                Doing::Home,
                self.inside(r.home, Doing::Home, pose::IDLE).1,
            ));
            plan.push((on, Doing::Watch, stand));
            patrol(&mut plan, 21.0, 1);
            plan.push((22.0, Doing::Watch, stand));
        }
        self.finish(plan, walk_h)
    }

    /// Sorted stints, each long enough for its walk (or dropped).
    fn finish(
        &self,
        mut plan: Vec<(f64, Doing, Spot)>,
        walk_h: &dyn Fn([f64; 2], [f64; 2]) -> f64,
    ) -> Vec<Stint> {
        plan.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut out: Vec<Stint> = vec![];
        for (i, (h, doing, spot)) in plan.iter().enumerate() {
            let next = plan.get(i + 1).map_or(24.0, |n| n.0);
            if let Some(prev) = out.last() {
                let walk = walk_h([prev.spot.x, prev.spot.z], [spot.x, spot.z]);
                // Time there worth the walk: at least a quarter hour once
                // arrived (a few minutes from place to place in one room).
                let same_room = spot.floor.is_some()
                    && prev.spot.floor.is_some()
                    && spot.inside == prev.spot.inside;
                let least = if same_room { 0.04 } else { 0.25 };
                if next - h < walk + least && i + 1 < plan.len() {
                    continue;
                }
            }
            out.push(Stint {
                from_h: *h,
                doing: *doing,
                spot: *spot,
            });
        }
        out
    }

    /// The walk between two spots: along the streets, and round a building
    /// that stands between a door and its back-yard fixture.
    pub fn walk(&self, a: [f64; 2], b: [f64; 2]) -> Vec<[f64; 2]> {
        let mut p = self.ways.route(a, b);
        // Each leg that cuts through a footprint goes round it.
        let mut out: Vec<[f64; 2]> = vec![p[0]];
        for w in p.windows(2) {
            let (s, e) = (w[0], w[1]);
            if let Some(poly) = self.building_polys.iter().find(|poly| crosses(poly, s, e)) {
                out.extend(round(poly, s, e));
            }
            out.push(e);
        }
        p = out;
        p
    }
}

fn seg_hits(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let o = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| {
        (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    };
    let (d1, d2, d3, d4) = (o(c, d, a), o(c, d, b), o(a, b, c), o(a, b, d));
    (d1 > 0.0) != (d2 > 0.0) && (d3 > 0.0) != (d4 > 0.0)
}

fn corners(poly: &[f64]) -> Vec<[f64; 2]> {
    poly.chunks_exact(2).map(|c| [c[0], c[1]]).collect()
}

/// Whether the leg a..b passes through the footprint (crosses two of its sides).
fn crosses(poly: &[f64], a: [f64; 2], b: [f64; 2]) -> bool {
    let c = corners(poly);
    let n = c.len();
    if n < 3 {
        return false;
    }
    (0..n)
        .filter(|&i| seg_hits(a, b, c[i], c[(i + 1) % n]))
        .count()
        >= 2
}

/// The corners (pushed out 1.2 m) to walk round a footprint from a to b,
/// the shorter way.
fn round(poly: &[f64], a: [f64; 2], b: [f64; 2]) -> Vec<[f64; 2]> {
    let c = corners(poly);
    let n = c.len();
    let (mx, mz) = (
        c.iter().map(|p| p[0]).sum::<f64>() / n as f64,
        c.iter().map(|p| p[1]).sum::<f64>() / n as f64,
    );
    let out: Vec<[f64; 2]> = (c.iter())
        .map(|p| {
            let (dx, dz) = (p[0] - mx, p[1] - mz);
            let l = dx.hypot(dz).max(1e-6);
            [p[0] + dx / l * 1.7, p[1] + dz / l * 1.7]
        })
        .collect();
    let nearest = |q: [f64; 2]| {
        (0..n)
            .min_by(|&i, &j| {
                ((out[i][0] - q[0]).hypot(out[i][1] - q[1]))
                    .total_cmp(&(out[j][0] - q[0]).hypot(out[j][1] - q[1]))
            })
            .unwrap()
    };
    let (s, e) = (nearest(a), nearest(b));
    let fwd: Vec<[f64; 2]> = (0..=((e + n - s) % n)).map(|k| out[(s + k) % n]).collect();
    let back: Vec<[f64; 2]> = (0..=((s + n - e) % n))
        .map(|k| out[(s + n - k) % n])
        .collect();
    if path_len(&fwd) <= path_len(&back) {
        fwd
    } else {
        back
    }
}

/// The stint in force at `hour` and the one before it (its spot is where
/// the walk to the current one starts).
pub fn stint_at(day: &[Stint], hour: f64) -> (usize, usize) {
    let i = day.iter().rposition(|s| s.from_h <= hour).unwrap_or(0);
    let prev = if i == 0 { day.len() - 1 } else { i - 1 };
    (i, prev)
}

/// A stable hash of a resident and day (for game-side variety).
pub fn person_hash(r: &Resident, salt: u32) -> u32 {
    hash_combine(r.seed, hash32(salt))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settlement::town::{plan_town, Culture, TownSite};

    fn town() -> TownPlan {
        let flat = |_x: f64, _z: f64| 0.0;
        let mut site = TownSite::new(7, 0.0, 0.0, 3.0, &flat);
        site.culture = Culture::human();
        plan_town(&site)
    }

    #[test]
    #[ignore = "full"]
    fn people_in_an_open_inn_have_their_own_places_and_walk_in_to_them() {
        let plan = town();
        let mut life = TownLife::new(&plan, 1, 1.0);
        life.open_rooms(&plan);
        let inn = (plan.buildings.iter())
            .find(|b| b.kind == BuildingKind::Inn)
            .expect("the town has an inn")
            .id;
        assert!(life.open().any(|b| b == inn), "the inn stands open");
        let walk_h = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) / 1.3 / 60.0;
        let mut most = 0;
        for day in 0..4 {
            let days: Vec<Vec<Stint>> = (life.residents.iter())
                .map(|r| life.day(r, day, &walk_h))
                .collect();
            for hour in [9.0, 12.5, 19.5, 20.5, 21.25] {
                // Everyone seen indoors, anywhere in the town, at this hour.
                let seen: Vec<(usize, Spot)> = (days.iter().enumerate())
                    .map(|(i, d)| (i, d[stint_at(d, hour).0].spot))
                    .filter(|(_, s)| s.floor.is_some())
                    .collect();
                for (i, a) in &seen {
                    assert!(a.inside.is_some_and(|b| life.open().any(|o| o == b)));
                    for (j, b) in &seen {
                        assert!(
                            i == j || (a.x - b.x).hypot(a.z - b.z) > 0.3,
                            "day {day} {hour}: {i} and {j} share a place"
                        );
                    }
                }
                let here = seen.iter().filter(|(_, s)| s.inside == Some(inn)).count();
                if hour >= 19.0 {
                    let keeper = (seen.iter()).any(|(i, s)| {
                        life.residents[*i].job == Job::Innkeeper && s.inside == Some(inn)
                    });
                    assert!(keeper, "day {day} {hour}: the keeper keeps the inn");
                    most = most.max(here);
                }
            }
            // The ways in and out: through the door, over the room's floor.
            for d in &days {
                for w in d.windows(2) {
                    let (from, to) = (w[0].spot, w[1].spot);
                    if from.floor.is_none() && to.floor.is_none() {
                        continue;
                    }
                    let way = life.walk_spots(&from, &to);
                    let len = path_len(&way.points);
                    assert!(len.is_finite() && way.points.len() >= 2);
                    assert!((way.head_m > 0.0) == from.floor.is_some() || len < 1e-6);
                    if to.floor.is_some() && from.inside != to.inside {
                        assert!(way.tail_m > 1.0, "a way in from the door");
                        // (The tail's first leg is from before the door to the doorstep.)
                        let mut walked = 0.0;
                        while walked <= way.tail_m - DOOR_OUT - 0.4 {
                            let (p, _) = along(&way.points, len - walked);
                            assert!(
                                life.floor_at(p[0], p[1]).is_some(),
                                "the way in keeps to the house's floors"
                            );
                            walked += 0.25;
                        }
                    }
                }
            }
        }
        assert!(most >= 4, "an evening in the inn: {most} people");
    }

    /// Door steps along the wall (`Style::side_steps`): someone coming in
    /// goes round to the foot of the flight, up it and across the landing,
    /// on the town's floors from the foot on, with no step up they could not take;
    /// someone leaving walks the same way back.
    #[test]
    #[ignore = "full"]
    fn people_climb_door_steps_that_run_along_the_wall() {
        let mut plan = town();
        let inn = (plan.buildings.iter())
            .position(|b| b.kind == BuildingKind::Inn)
            .expect("the town has an inn");
        for side in [1i8, -1] {
            let b = &mut plan.buildings[inn];
            b.floor_y = b.door_ground_y + 1.26;
            b.style.side_steps = side;
            let (ground, floor) = (b.door_ground_y, b.floor_y);
            let mut life = TownLife::new(&plan, 1, 1.0);
            life.open_rooms(&plan);
            let room = life.room(inn).expect("the inn stands open");
            let turns = room.way_in();
            assert_eq!(turns.len(), 3);
            let indoors = life.in_room(room, 0, None);
            let market = Spot {
                x: plan.market[0],
                z: plan.market[1],
                yaw: 0.0,
                inside: None,
                pose: "stand",
                floor: None,
            };
            let way = life.walk_spots(&market, &indoors);
            let len = path_len(&way.points);
            // From the foot of the flight in: the way's last stretch.
            let foot = (way.points.iter())
                .position(|p| (p[0] - turns[1][0]).hypot(p[1] - turns[1][1]) < 1e-9)
                .expect("the way in passes the foot of the flight");
            let from_foot = path_len(&way.points[foot..]);
            assert!(way.tail_m > from_foot, "the turns are walked exactly");
            // (A hair past the foot: on the slope's very edge rounding decides.)
            let (mut walked, mut last) = (from_foot - 0.01, None::<f64>);
            while walked >= 0.0 {
                let (p, _) = along(&way.points, len - walked);
                let y = (life.floor_at(p[0], p[1]))
                    .unwrap_or_else(|| panic!("side {side}: no floor {walked} m before the end"));
                if let Some(l) = last {
                    assert!((y - l).abs() < 0.12, "side {side}: a step of {} m", y - l);
                } else {
                    assert!((y - ground).abs() < 0.01, "the flight starts on the ground");
                }
                last = Some(y);
                walked -= 0.1;
            }
            assert!((last.unwrap() - room.y).abs() < 1e-6 && room.y >= floor);
            // And out again the same way.
            let out = life.walk_spots(&indoors, &market);
            let at = |t: [f64; 2]| {
                (out.points.iter())
                    .position(|p| (p[0] - t[0]).hypot(p[1] - t[1]) < 1e-9)
                    .expect("the way out passes every turn")
            };
            assert!(at(turns[2]) < at(turns[1]) && at(turns[1]) < at(turns[0]));
            assert!(out.head_m > from_foot);
        }
    }

    #[test]
    #[ignore = "full"]
    fn a_town_has_workers_merchants_guards_and_homemakers() {
        let plan = town();
        let life = TownLife::new(&plan, 1, 1.0);
        let jobs = |j: Job| life.residents.iter().filter(|r| r.job == j).count();
        assert!(life.residents.len() > 20, "{} people", life.residents.len());
        assert!(jobs(Job::Guard) >= 2);
        assert!(jobs(Job::Homemaker) > 0);
        let stalls = plan
            .fixtures
            .iter()
            .filter(|f| f.kind == FixtureKind::Stall && f.building.is_none())
            .count();
        assert_eq!(jobs(Job::Merchant), stalls.min(life.residents.len()));
        assert!(!life.ways.is_empty());
    }

    #[test]
    #[ignore = "full"]
    fn days_are_the_same_every_time_and_cover_the_clock() {
        let plan = town();
        let life = TownLife::new(&plan, 1, 1.0);
        let walk = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) / 1.3 / 180.0;
        for r in &life.residents {
            let d = life.day(r, 3, &walk);
            assert_eq!(d, life.day(r, 3, &walk));
            assert_eq!(d[0].from_h, 0.0, "{:?} has no stint at midnight", r.job);
            assert!(d.windows(2).all(|w| w[0].from_h <= w[1].from_h));
            if r.job != Job::Guard {
                // Asleep at home at 3 in the morning.
                let (i, _) = stint_at(&d, 3.0);
                assert_eq!(d[i].doing, Doing::Sleep);
                assert_eq!(d[i].spot.inside, Some(r.home));
            }
        }
        // At mid-morning most people are out and about.
        let out = (life.residents.iter())
            .filter(|r| {
                let d = life.day(r, 3, &walk);
                d[stint_at(&d, 10.0).0].spot.inside.is_none()
            })
            .count();
        assert!(
            out * 3 >= life.residents.len(),
            "{out} of {} outdoors at 10:00",
            life.residents.len()
        );
    }

    #[test]
    #[ignore = "full"]
    fn print_a_day() {
        let plan = town();
        let life = TownLife::new(&plan, 1, 1.0);
        let walk = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) * 1.4 / 1.3 / 180.0;
        let mut jobs: std::collections::BTreeMap<&str, usize> = Default::default();
        for r in &life.residents {
            *jobs.entry(r.job.key()).or_default() += 1;
        }
        println!(
            "{} people {jobs:?}, {} way points",
            life.residents.len(),
            life.ways.len()
        );
        for h in [3.0, 7.0, 10.0, 12.5, 15.0, 19.0, 21.0] {
            let mut doing: std::collections::BTreeMap<String, usize> = Default::default();
            for r in &life.residents {
                let d = life.day(r, 1, &walk);
                let s = d[stint_at(&d, h).0];
                *doing
                    .entry(format!(
                        "{:?}{}",
                        s.doing,
                        if s.spot.inside.is_some() { "(in)" } else { "" }
                    ))
                    .or_default() += 1;
            }
            println!("{h:5}: {doing:?}");
        }
        for r in life
            .residents
            .iter()
            .filter(|r| r.job == Job::Smith)
            .take(1)
        {
            for s in life.day(r, 1, &walk) {
                println!(
                    "smith {:5.2} {:?} {} {:?}",
                    s.from_h, s.doing, s.spot.pose, s.spot.inside
                );
            }
        }
    }

    #[test]
    #[ignore = "full"]
    fn routes_follow_the_streets_and_end_where_asked() {
        let plan = town();
        let life = TownLife::new(&plan, 1, 1.0);
        let (a, b) = (life.door(0), life.door(plan.buildings.len() - 1));
        let p = life.walk([a[0], a[1]], [b[0], b[1]]);
        assert_eq!(p[0], [a[0], a[1]]);
        assert_eq!(*p.last().unwrap(), [b[0], b[1]]);
        assert!(path_len(&p) >= (a[0] - b[0]).hypot(a[1] - b[1]) - 1e-6);
        let (mid, _) = along(&p, path_len(&p) / 2.0);
        assert!(mid[0].is_finite() && mid[1].is_finite());
    }
}
