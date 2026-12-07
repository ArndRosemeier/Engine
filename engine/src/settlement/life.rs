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

use super::rng::{derive_seed, hash32, hash_combine, hash_to_float, Part};
use super::town::{BuildingKind, FixtureKind, StreetKind, TownBuilding, TownPlan};
use std::collections::{BinaryHeap, HashMap};
use std::f64::consts::PI;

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
    /// Inside this building (hidden until doors open): index into the plan's buildings.
    pub inside: Option<usize>,
    pub pose: &'static str,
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
            residents,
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
            if d(&[Part::S("dawn prayer")]) < if r.job == Job::Elder { 0.4 } else { 0.12 } {
                let door = self.doors[t];
                plan.push((
                    h,
                    Doing::Temple,
                    Spot {
                        x: door[0],
                        z: door[1],
                        yaw: door[2] + PI,
                        inside: Some(t),
                        pose: pose::PRAY,
                    },
                ));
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
        let e = evening + 0.8 + d(&[Part::S("supper")]) * 0.4;
        let u = d(&[Part::S("evening out")]);
        let l = self.load;
        let inn_share = if self.inns.is_empty() { 0.0 } else { 0.4 };
        let slot = r.id as u32 + day;
        if u < inn_share {
            let inn = self.inns
                [(d(&[Part::S("which inn")]) * self.inns.len() as f64) as usize % self.inns.len()];
            // Outside on the inn's bench, else indoors.
            let benches: Vec<_> = (self.benches.iter())
                .filter(|b| self.fixtures[b.0].4 == Some(inn))
                .collect();
            if !benches.is_empty() && d(&[Part::S("bench")]) < l.eve_inn_bench {
                let b = *benches[slot as usize % benches.len()];
                let mut s = self.bench_seat(b, slot);
                s.pose = pose::DRINK;
                plan.push((e, Doing::Inn, s));
            } else {
                let (dg, s) = self.inside(inn, Doing::Inn, pose::DRINK);
                plan.push((e, dg, s));
            }
        } else if u < inn_share + l.eve_bench && !self.benches.is_empty() {
            let b = self.benches[(d(&[Part::S("which bench")]) * self.benches.len() as f64)
                as usize
                % self.benches.len()];
            plan.push((e, Doing::Sit, self.bench_seat(b, slot)));
        } else if u < inn_share + l.eve_bench + l.eve_well && !self.wells.is_empty() {
            let w = self.wells[(d(&[Part::S("which well")]) * self.wells.len() as f64) as usize
                % self.wells.len()];
            plan.push((
                e,
                Doing::Well,
                self.at_fixture(w, 1 + slot % 3, Doing::Well),
            ));
        }
        push_home(&mut plan, bed.max(e + 1.0).min(23.8), Doing::Sleep);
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
                    }
                    (Doing::Work, s)
                }
                _ if r.work.is_empty() => {
                    let b = r.workplace.unwrap_or(r.home);
                    let (_, s) = self.inside(b, Doing::Work, pose::IDLE);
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
                // Time there worth the walk: at least a quarter hour once arrived.
                if next - h < walk + 0.25 && i + 1 < plan.len() {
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
