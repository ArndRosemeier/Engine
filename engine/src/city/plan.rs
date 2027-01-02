//! Where everything in a city lies.
//!
//! The city is laid out with straight cuts in a flat plan of its own, and
//! then the whole plan is bent a little ([`CityPlan::bend`]): the river
//! winds, and every street near it winds along.
use super::blocks::{self, Mass};
use super::landmarks;
use super::shape::{self, Ring};
use crate::fast_map::HashMap;
use crate::proc::Noise;
use crate::rng::{hash2i, smoothstep, SplitMix64};
use glam::{IVec2, Vec2, Vec3};

/// What a city is like. Everything else follows from the seed.
/// How far a shrub's leaves reach.
const SHRUB_M: f32 = 1.3;

#[derive(Clone, Debug, PartialEq)]
pub struct CitySpec {
    pub seed: u32,
    /// From the middle to where the last houses stand, metres (600 to 8000).
    /// Under 400 it is a village: houses along one street that runs along X.
    pub radius_m: f32,
    /// How far the high-rise middle reaches.
    pub core_m: f32,
    /// How far the old town reaches from its own middle; 0: none (a young
    /// town).
    pub old_m: f32,
    /// Height of the tallest towers.
    pub skyline_m: f32,
    /// Width of a river through it, near the middle; 0: none.
    pub river_m: f32,
    /// How far from the middle the sea begins, towards +X. `None`: inland.
    pub coast_m: Option<f32>,
    /// The share of the blocks that are parks.
    pub parks: f32,
    /// How far its buildings leave the box behind: 0 calm, with round corners and a bow front
    /// now and then; 1 swept terraces, towers that turn, lean and open like chalices.
    pub bold: f32,
    /// The height of its streets above the water (y = 0) in the middle.
    pub level_m: f32,
    /// Areas that belong to something else, as rings of corners in the
    /// city's own metres, each convex: no block, street, tree or vehicle
    /// there.
    pub keep_out: Vec<Vec<Vec2>>,
    /// Avenues that run out of the city to something else: lines of places
    /// in the city's own metres. Inside the city its own streets go on.
    pub roads: Vec<Vec<Vec2>>,
}

impl Default for CitySpec {
    fn default() -> Self {
        Self {
            seed: 1,
            radius_m: 3200.0,
            core_m: 750.0,
            old_m: 420.0,
            skyline_m: 330.0,
            river_m: 110.0,
            coast_m: Some(2100.0),
            parks: 0.09,
            bold: 0.35,
            level_m: 9.0,
            keep_out: Vec::new(),
            roads: Vec::new(),
        }
    }
}

/// What kind of quarter a block is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Zone {
    /// High-rise.
    Core,
    /// Narrow houses with pitched roofs.
    Old,
    /// Courtyard blocks of five to eight storeys.
    Homes,
    /// Houses in gardens.
    Gardens,
    /// Small houses and barns along a village's street.
    Village,
    /// Halls and yards.
    Works,
    Park,
    /// A paved square.
    Square,
}

/// A block between streets.
#[derive(Clone, Debug)]
pub struct Block {
    pub zone: Zone,
    pub seed: u64,
    /// Middle, in the world.
    pub middle: Vec2,
    /// Edges on the streets' middles, in the straight plan.
    pub(super) ring: Ring,
    /// Where the kerb and where the buildings begin, in the straight plan.
    pub(super) kerb: Vec<Vec2>,
    pub(super) front: Vec<Vec2>,
    /// Metres from the middle, as the plan is laid out.
    pub(super) far: f32,
}

/// A street's middle line and its width from house to house.
#[derive(Clone, Debug)]
pub struct Street {
    pub path: Vec<Vec2>,
    pub width: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlantKind {
    StreetTree,
    ParkTree,
    Shrub,
    /// Flowers and grasses in the beds along the streets.
    Bed,
}

/// Something that grows in the city: in a street, a park or on a terrace.
#[derive(Clone, Copy, Debug)]
pub struct Plant {
    pub kind: PlantKind,
    pub at: Vec3,
    pub scale: f32,
    pub yaw_deg: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct StreetLamp {
    /// Its foot.
    pub at: Vec3,
    /// Towards the street's middle.
    pub over: Vec2,
}

/// A raised bed of plants along a street, in the world: its middle line, and
/// half its width.
#[derive(Clone, Copy, Debug)]
pub struct Bed {
    pub from: Vec2,
    pub to: Vec2,
    pub half: f32,
    pub seed: u64,
}

/// A round basin of water in the middle of a square.
#[derive(Clone, Copy, Debug)]
pub struct Basin {
    /// Its middle, on the ground.
    pub at: Vec3,
    pub radius: f32,
    pub seed: u64,
}

/// Something one sits on or leaves something at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeatKind {
    Bench,
    Cafe,
}

/// Furniture of a street.
#[derive(Clone, Copy, Debug)]
pub struct Seat {
    pub kind: SeatKind,
    pub at: Vec3,
    /// Which way one looks who sits there.
    pub ahead: Vec2,
    pub seed: u64,
}

/// What the ground is at a place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CityGround {
    /// Outside the city.
    Land,
    /// Under the river or the sea.
    Bed,
    Street,
    /// The middle of a street, where vehicles go.
    Lane,
    /// Courts, gardens and parks.
    Green,
    /// Paved yards and squares.
    Paved,
    /// Paths through a park.
    Path,
}

/// Cells in which things are looked up, metres.
const CELL: f32 = 64.0;

pub(super) fn cell(p: Vec2) -> IVec2 {
    (p / CELL).floor().as_ivec2()
}

fn cells(lo: Vec2, hi: Vec2) -> impl Iterator<Item = IVec2> {
    let (a, b) = (cell(lo), cell(hi));
    (a.y..=b.y).flat_map(move |z| (a.x..=b.x).map(move |x| IVec2::new(x, z)))
}

/// Things by the cell their middles lie in.
#[derive(Default)]
pub(super) struct Shelf(HashMap<IVec2, Vec<u32>>);

impl Shelf {
    fn put(&mut self, at: IVec2, i: usize) {
        self.0.entry(at).or_default().push(i as u32);
    }
    pub fn at(&self, c: IVec2) -> &[u32] {
        self.0.get(&c).map_or(&[], Vec::as_slice)
    }
    pub fn between(&self, lo: Vec2, hi: Vec2) -> impl Iterator<Item = usize> + '_ {
        cells(lo, hi).flat_map(|c| self.at(c)).map(|i| *i as usize)
    }
}

/// A whole city, laid out.
pub struct CityPlan {
    spec: CitySpec,
    noise: Noise,
    /// The middle of the river in the straight plan.
    river_z: f32,
    old_at: Vec2,
    blocks: Vec<Block>,
    /// Blocks by the cells of the straight plan they touch.
    block_cells: Shelf,
    streets: Vec<Street>,
    bridges: Vec<(Vec2, Vec2, f32)>,
    pub(super) masses: Vec<Mass>,
    /// What it is known by.
    pub(super) works: Vec<landmarks::Work>,
    /// The block of its great church, by its seed.
    pub(super) church: Option<u64>,
    /// Masses by the cell of the world their middle lies in.
    pub(super) mass_cells: Shelf,
    /// The farthest a mass reaches from its middle.
    pub(super) reach: f32,
    plants: Vec<Plant>,
    plant_cells: Shelf,
    lamps: Vec<StreetLamp>,
    lamp_cells: Shelf,
    pub(super) beds: Vec<Bed>,
    pub(super) bed_cells: Shelf,
    pub(super) seats: Vec<Seat>,
    pub(super) seat_cells: Shelf,
    top: f32,
    /// The avenues out of the city ([`CitySpec::roads`]), in steps of 8 m.
    pub(super) avenues: Vec<Vec<Vec2>>,
}

/// How wide such an avenue is.
pub(super) const AVENUE_M: f32 = 34.0;

/// Streets by what they cut: width from house to house.
fn street_width(long: f32) -> f32 {
    match long {
        l if l > 620.0 => 32.0,
        l if l > 300.0 => 23.0,
        _ => 16.0,
    }
}

/// The pavement's part of half a street.
pub(super) fn pavement(half: f32) -> f32 {
    (half * 0.55).clamp(1.6, 9.0)
}

/// Towns smaller than this are villages.
pub(super) const VILLAGE_M: f32 = 400.0;

/// How far inland of a city by the sea its river begins, metres.
const SPRING_M: f32 = 6500.0;

fn old_middle(spec: &CitySpec, river_z: f32, rng: &mut SplitMix64) -> Vec2 {
    Vec2::new(
        spec.core_m * rng.range(0.2, 0.7),
        river_z - spec.river_m * 0.5 - spec.old_m * 0.8 - 30.0,
    )
}

impl CityPlan {
    pub fn new(spec: CitySpec) -> Self {
        let mut plan = Self::sketch(spec);
        let mut rng = SplitMix64::new(u64::from(plan.spec.seed) ^ 0xC17F);
        plan.old_at = old_middle(&plan.spec, plan.river_z, &mut rng);
        plan.lay_blocks(&mut rng);
        plan.build();
        let (works, plants) = landmarks::all(&plan);
        plan.works = works;
        plan.top = (plan.works.iter()).fold(plan.top, |t, w| t.max(w.hi.y + 1.0));
        plan.plants = plants;
        plan.plant();
        plan
    }

    /// Whether it is no more than a village.
    pub fn is_village(&self) -> bool {
        self.spec.radius_m < VILLAGE_M
    }

    /// Its heights and waters alone, without a street or a house: cheap.
    pub(super) fn sketch(spec: CitySpec) -> Self {
        let mut rng = SplitMix64::new(u64::from(spec.seed) ^ 0xC17F);
        let river_z = -(spec.core_m * 0.55 + spec.river_m * 0.5 + 60.0);
        let old_at = old_middle(&spec, river_z, &mut rng);
        Self {
            avenues: Vec::new(),
            noise: Noise::new(spec.seed ^ 0x51),
            river_z,
            old_at,
            blocks: Vec::new(),
            block_cells: Shelf::default(),
            streets: Vec::new(),
            bridges: Vec::new(),
            masses: Vec::new(),
            works: Vec::new(),
            church: None,
            mass_cells: Shelf::default(),
            reach: 0.0,
            plants: Vec::new(),
            plant_cells: Shelf::default(),
            lamps: Vec::new(),
            lamp_cells: Shelf::default(),
            beds: Vec::new(),
            bed_cells: Shelf::default(),
            seats: Vec::new(),
            seat_cells: Shelf::default(),
            top: 0.0,
            spec,
        }
    }

    /// The middle of the old town in the world.
    pub(super) fn old_middle(&self) -> Vec2 {
        self.bend(self.old_at)
    }

    /// Quarters that differ, about `wide` metres across: -0.5 to 0.5.
    pub(super) fn patchy(&self, p: Vec2, wide: f32) -> f32 {
        self.noise.fbm2(p.x / wide, p.y / wide, 3, 2.0, 0.5)
    }

    /// Where the river's middle runs: straight between its quays, in bends
    /// farther inland.
    fn river_line(&self, x: f32) -> f32 {
        let up = -x - self.spec.radius_m;
        if self.spec.coast_m.is_none() || up <= 50.0 {
            return self.river_z;
        }
        let bend = self.noise.fbm2(x / 1700.0, 47.0, 3, 2.0, 0.5);
        self.river_z + bend * 1500.0 * smoothstep(50.0, 2200.0, up)
    }

    /// A river that runs to the sea is narrower the farther inland: its share
    /// of the width it has in the city.
    fn river_width(&self, x: f32) -> f32 {
        let r = self.spec.radius_m;
        match self.spec.coast_m {
            Some(_) => 1.0 - smoothstep(r + 50.0, r + SPRING_M, -x),
            None => 1.0,
        }
    }

    /// The floor of the valley its river comes down in from inland: nothing
    /// lies higher there.
    pub(super) fn valley(&self, p: Vec2) -> Option<f32> {
        let u = self.straighten(p);
        let up = -u.x - self.spec.radius_m;
        if self.spec.river_m <= 0.0 || self.spec.coast_m.is_none() || !(0.0..SPRING_M).contains(&up)
        {
            return None;
        }
        let w =
            (u.y - self.river_line(u.x)).abs() - self.spec.river_m * 0.5 * self.river_width(u.x);
        let bank = match w < 0.0 {
            true => (w * 0.4).max(-4.0),
            false => w * 0.16 + (w / 90.0).powi(2) * 4.0,
        };
        Some(bank + 40.0 * smoothstep(SPRING_M * 0.75, SPRING_M, up))
    }

    /// Metres to the sea; below 0 in it.
    pub(super) fn to_coast(&self, p: Vec2) -> f32 {
        (self.spec.coast_m).map_or(f32::MAX, |c| c - self.straighten(p).x)
    }

    pub fn spec(&self) -> &CitySpec {
        &self.spec
    }
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }
    pub fn streets(&self) -> &[Street] {
        &self.streets
    }
    /// How many bodies its buildings are made of.
    pub fn building_parts(&self) -> usize {
        self.masses.len()
    }
    /// The highest roof, metres above the water.
    pub fn top(&self) -> f32 {
        self.top
    }

    /// From the straight plan into the world.
    pub fn bend(&self, u: Vec2) -> Vec2 {
        if self.is_village() {
            // A bend or two, and straight on where the street leaves it.
            let (r, s) = (self.spec.radius_m, self.spec.seed as f32);
            let wave = (u.x / (r * 1.9) * std::f32::consts::TAU + s).sin() - s.sin();
            let inside = (1.0 - (u.x / r).powi(2)).max(0.0);
            return u + Vec2::new(0.0, r * 0.05 * wave * inside);
        }
        let s = self.spec.seed as f32;
        let w = |x: f32, len: f32, at: f32| (x / len * std::f32::consts::TAU + at + s).sin();
        u + Vec2::new(
            34.0 * w(u.y, 2300.0, 1.3) + 11.0 * w(u.y + u.x * 0.4, 760.0, 4.0),
            88.0 * w(u.x, 3900.0, 0.4) + 15.0 * w(u.x - u.y * 0.3, 900.0, 2.0),
        )
    }

    /// From the world into the straight plan.
    pub fn straighten(&self, p: Vec2) -> Vec2 {
        let mut u = p;
        for _ in 0..6 {
            u += p - self.bend(u);
        }
        u
    }

    /// Metres from the water at a place of the straight plan; below 0 in it.
    fn to_water(&self, u: Vec2) -> f32 {
        let river = if self.spec.river_m > 0.0 {
            (u.y - self.river_line(u.x)).abs() - self.spec.river_m * 0.5 * self.river_width(u.x)
        } else {
            f32::MAX
        };
        river.min(self.spec.coast_m.map_or(f32::MAX, |c| c - u.x))
    }

    /// How built-up the land is: 1 in the city, 0 well outside.
    pub fn share(&self, p: Vec2) -> f32 {
        let r = self.spec.radius_m;
        let inside = 1.0 - smoothstep(r + 40.0, r + 420.0, p.length());
        if inside >= 1.0 || self.spec.roads.is_empty() {
            return inside;
        }
        inside.max(1.0 - smoothstep(AVENUE_M * 0.7, 190.0, self.to_road(p)))
    }

    /// How far a place is from the nearest avenue out of the city.
    fn to_road(&self, p: Vec2) -> f32 {
        let each = self.spec.roads.iter().flat_map(|r| r.windows(2));
        each.map(|w| crate::flat::to_line(p, w[0], w[1]).0)
            .fold(f32::INFINITY, f32::min)
    }

    /// The avenues out of the city, with their trees and lamps.
    fn lay_roads(&mut self, plants: &mut Vec<Plant>, lamps: &mut Vec<StreetLamp>) {
        let mut rng = SplitMix64::new(u64::from(self.spec.seed) ^ 0x20AD);
        for road in self.spec.roads.clone() {
            let mut line: Vec<Vec2> = Vec::new();
            for w in road.windows(2) {
                let many = (w[0].distance(w[1]) / 8.0).ceil().max(1.0);
                line.extend((0..many as u32).map(|k| w[0].lerp(w[1], k as f32 / many)));
            }
            line.extend(road.last());
            // Where the city's own streets begin, they take over.
            line.retain(|p| self.block_at(*p).is_none());
            if line.len() < 2 {
                continue;
            }
            for (i, w) in line.windows(2).enumerate() {
                if w[0].distance(w[1]) > 12.0 || self.kept_out(w[0]) {
                    continue;
                }
                let side = (w[1] - w[0]).normalize_or(Vec2::X).perp();
                for s in [-1.0f32, 1.0] {
                    let p = w[0] + side * s * (AVENUE_M * 0.5 - 6.5);
                    let at = Vec3::new(p.x, self.height(p), p.y);
                    if i % 4 == 1 {
                        lamps.push(StreetLamp {
                            at,
                            over: -side * s,
                        });
                    } else {
                        let (scale, yaw_deg) = (rng.range(0.85, 1.15), rng.range(0.0, 360.0));
                        plants.push(Plant {
                            kind: PlantKind::StreetTree,
                            at,
                            scale,
                            yaw_deg,
                        });
                    }
                }
            }
            self.streets.push(Street {
                path: line.clone(),
                width: AVENUE_M,
            });
            self.avenues.push(line);
        }
    }

    /// The level of its streets, or of the bed under its waters, metres above
    /// the water. Goes on outside it: blend it with the land by
    /// [`Self::share`].
    pub fn height(&self, p: Vec2) -> f32 {
        self.height_in(self.straighten(p))
    }

    /// The level of the land for a generator: as [`Self::height`], and a
    /// little under the pavements, which the city lays itself.
    pub fn land_height(&self, p: Vec2) -> f32 {
        let u = self.straighten(p);
        let laid = self.block_in(u).map_or_else(
            || !self.is_village() && self.is_left_over(p),
            |b| {
                !shape::holds(&b.front, u)
                    || matches!(b.zone, Zone::Core | Zone::Square | Zone::Works)
            },
        );
        let laid = laid || (!self.spec.roads.is_empty() && self.to_road(p) < AVENUE_M * 0.5 + 1.0);
        self.height_in(u) - if laid { 0.25 } else { 0.0 }
    }

    fn height_in(&self, u: Vec2) -> f32 {
        let w = self.to_water(u);
        let quay = 2.8;
        if w < 0.0 {
            // The quay wall hides the step.
            return quay + (-5.5 - quay) * smoothstep(0.0, 2.2, -w);
        }
        let up = smoothstep(25.0, 700.0, w);
        let hills = self.noise.fbm2(u.x / 1900.0, u.y / 1900.0, 2, 2.0, 0.4);
        quay + up * ((self.spec.level_m - quay).max(0.0) + hills * 9.0 + 2.0)
    }

    /// A place of the straight plan on its ground in the world.
    pub(super) fn stand(&self, u: Vec2) -> Vec3 {
        let p = self.bend(u);
        Vec3::new(p.x, self.height_in(u), p.y)
    }

    fn zone(&self, c: Vec2, size: f32, rng: &mut SplitMix64) -> Zone {
        let s = &self.spec;
        let r = c.length() * (1.0 + 0.25 * self.noise.fbm2(c.x / 700.0, c.y / 700.0, 2, 2.0, 0.5));
        if c.length() < 90.0 {
            return Zone::Square;
        }
        if s.old_m > 0.0 && c.distance(self.old_at) < s.old_m {
            return if rng.chance(0.04) {
                Zone::Square
            } else {
                Zone::Old
            };
        }
        if self.by_harbour(c) {
            return Zone::Homes;
        }
        if size > 190.0 || rng.chance(s.parks * 0.6) {
            return Zone::Park;
        }
        if r < s.core_m {
            return if rng.chance(0.05) {
                Zone::Square
            } else {
                Zone::Core
            };
        }
        let works = self
            .noise
            .fbm2(c.x / 900.0 + 31.0, c.y / 900.0 - 7.0, 2, 2.0, 0.5);
        if works > 0.27 && r > s.radius_m * 0.55 {
            Zone::Works
        } else if r > s.radius_m * 0.68 {
            Zone::Gardens
        } else {
            Zone::Homes
        }
    }

    /// A village: one street along X, yards on both sides of it, lanes
    /// between them, and a second row round the middle.
    fn lay_village(&mut self, rng: &mut SplitMix64) {
        let r = self.spec.radius_m;
        let (main, lane, back) = (6.5, 4.0, 3.2);
        let mut cuts = vec![-r];
        while cuts[cuts.len() - 1] < r - 50.0 {
            let next = cuts[cuts.len() - 1] + rng.range(56.0, 92.0);
            cuts.push(if next > r - 40.0 { r } else { next });
        }
        self.street(Vec2::new(-r, 0.0), Vec2::new(r, 0.0), main * 2.0);
        let rows = [-1.0f32, 1.0].map(|side| (side, rng.range(50.0, 64.0)));
        for w in cuts.windows(2) {
            let (x0, x1) = (w[0], w[1]);
            let middle = x0 <= 0.0 && x1 > 0.0;
            let out = x0.abs().min(x1.abs()) / r;
            for (side, deep) in rows {
                let second = !middle && out < 0.45 && rng.chance(0.75);
                let far = if second { lane } else { back };
                let row = |from: f32, to: f32, half: [f32; 2]| {
                    // All blocks go round the same way.
                    let (p, q) = if side < 0.0 { (x0, x1) } else { (x1, x0) };
                    Ring {
                        at: vec![
                            Vec2::new(p, side * from),
                            Vec2::new(q, side * from),
                            Vec2::new(q, side * to),
                            Vec2::new(p, side * to),
                        ],
                        half: vec![half[0], lane, half[1], lane],
                    }
                };
                let first = row(0.0, deep, [main, far]);
                let zone = match () {
                    () if middle && side < 0.0 => Zone::Square,
                    () if out > 0.5 && rng.chance(0.16) => Zone::Works,
                    () if rng.chance(0.06) => Zone::Park,
                    () => Zone::Village,
                };
                // Towards its ends some yards are still fields.
                if out < 0.5 || rng.chance(0.8) {
                    self.add_plot(zone, first, rng);
                }
                if second {
                    self.add_plot(Zone::Village, row(deep, deep * 1.9, [lane, back]), rng);
                }
            }
        }
    }

    fn add_plot(&mut self, zone: Zone, ring: Ring, rng: &mut SplitMix64) {
        let (front, kerb) = (ring.inset(|h| h), ring.inset(|h| h - pavement(h)));
        if let (Some(front), Some(kerb)) = (front, kerb) {
            self.push_block(zone, ring, kerb, front, rng);
        }
    }

    fn lay_blocks(&mut self, rng: &mut SplitMix64) {
        if self.is_village() {
            return self.lay_village(rng);
        }
        let s = self.spec.clone();
        let quay = 21.0;
        // The ring roads, and avenues out from the middle.
        let ways = if s.radius_m < 1200.0 {
            5
        } else {
            7 + rng.int(0, 3) as usize
        };
        let turn = rng.range(0.0, 1.0);
        let step = std::f32::consts::TAU / ways as f32;
        let spoke: Vec<Vec2> = (0..ways)
            .map(|i| {
                let a = (i as f32 + turn + rng.range(-0.13, 0.13)) * step;
                Vec2::new(a.cos(), -a.sin())
            })
            .collect();
        let mut rings = vec![95.0, (s.core_m * 1.05).max(260.0)];
        while rings[rings.len() - 1] * 1.75 < s.radius_m {
            rings.push(rings[rings.len() - 1] * 1.75);
        }
        let last = rings.len() - 1;
        rings[last] = s.radius_m;
        let mut parts = vec![Ring {
            at: spoke.iter().map(|d| *d * rings[0]).collect(),
            half: vec![13.0; ways],
        }];
        for w in rings.windows(2) {
            for i in 0..ways {
                let (d, e) = (spoke[i], spoke[(i + 1) % ways]);
                let outer = if w[1] >= s.radius_m { 8.0 } else { 17.0 };
                parts.push(Ring {
                    at: vec![d * w[0], d * w[1], e * w[1], e * w[0]],
                    half: vec![17.0, outer, 17.0, if w[0] < 100.0 { 13.0 } else { 17.0 }],
                });
                self.street(d * w[0], d * w[1], 34.0);
                self.street(d * w[1], e * w[1], 34.0);
            }
        }
        if s.river_m > 0.0 {
            let near = self.river_z + s.river_m * 0.5;
            let far = self.river_z - s.river_m * 0.5;
            let east = s.coast_m.unwrap_or(s.radius_m).min(s.radius_m) - 60.0;
            for d in spoke.iter().filter(|d| d.y < -0.35) {
                let (a, b) = (*d * (near / d.y), *d * (far / d.y));
                if a.x.max(b.x) < east && b.length() < s.radius_m {
                    self.bridges.push((a, b, 22.0));
                }
            }
        }
        // The water takes its part.
        let mut dry = Vec::new();
        for p in parts {
            let p = match s.coast_m {
                Some(c) => p.cut(Vec2::X, c, 26.0).0,
                None => p,
            };
            if s.river_m > 0.0 {
                let w = s.river_m * 0.5;
                dry.push(p.cut(Vec2::Y, self.river_z - w, quay).0);
                dry.push(p.cut(-Vec2::Y, -(self.river_z + w), quay).0);
            } else {
                dry.push(p);
            }
        }
        for p in dry {
            self.divide(p, rng, 0);
        }
    }

    /// Whether a place belongs to something else ([`CitySpec::keep_out`]).
    pub fn kept_out(&self, p: Vec2) -> bool {
        self.spec.keep_out.iter().any(|ring| {
            // Either way round will do.
            let turn = shape::area(ring).signum();
            ring.len() > 2
                && (0..ring.len()).all(|i| {
                    let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
                    shape::out(b - a).dot(p - a) * turn <= 0.0
                })
        })
    }

    fn street(&mut self, a: Vec2, b: Vec2, width: f32) {
        let n = (a.distance(b) / 24.0).ceil().max(1.0) as usize;
        // Where it meets the water it is cut, or goes over it as a bridge.
        let mut run: Vec<Vec2> = Vec::new();
        for i in 0..=n {
            let u = a.lerp(b, i as f32 / n as f32);
            if self.to_water(u) > 2.0 && !self.kept_out(self.bend(u)) {
                run.push(self.bend(u));
            } else if run.len() > 1 {
                let path = std::mem::take(&mut run);
                self.streets.push(Street { path, width });
            } else {
                run.clear();
            }
        }
        if run.len() > 1 {
            self.streets.push(Street { path: run, width });
        }
    }

    /// Cuts a piece of the city across its long side until it is a block.
    fn divide(&mut self, ring: Ring, rng: &mut SplitMix64, depth: u32) {
        if ring.at.len() < 3 || shape::area(&ring.at) < 500.0 {
            self.add_island(ring, rng);
            return;
        }
        let (way, long, wide) = ring.long_way();
        let c = shape::middle(&ring.at);
        let old = self.spec.old_m > 0.0 && c.distance(self.old_at) < self.spec.old_m * 1.05;
        let core = c.length() < self.spec.core_m;
        let (tl, tw) = match () {
            () if old => (78.0, 52.0),
            () if core => (128.0, 100.0),
            () if c.length() > self.spec.radius_m * 0.68 => (185.0, 105.0),
            () => (140.0, 92.0),
        };
        let park = (200.0..420.0).contains(&long) && !old && rng.chance(self.spec.parks * 0.5);
        // The old town's great church has a block to itself.
        if old && self.church.is_none() && long < 150.0 && wide > 58.0 && self.spec.old_m > 250.0 {
            let near = c.distance(self.old_at) < 75.0;
            let many = self.blocks.len();
            if near {
                self.add_plot(Zone::Square, ring.clone(), rng);
            }
            if self.blocks.len() > many {
                self.church = self.blocks.last().map(|b| b.seed);
                return;
            }
        }
        // The middle of the city stays one great square.
        let heart = c.length() < 30.0 && long < 230.0;
        if (long < tl * 1.3 && wide < tw * 1.5) || depth > 16 || park || heart {
            self.add_block(ring, long, rng);
            return;
        }
        let lean = rng.range(-0.11, 0.11) * if depth < 5 { 1.0 } else { 0.5 };
        let n = Vec2::from_angle(lean).rotate(way);
        let at = n.dot(c) + long * rng.range(-0.1, 0.1);
        let width = if old {
            if long > 200.0 {
                12.0
            } else {
                8.5
            }
        } else {
            street_width(long)
        };
        let (a, line) = ring.cut(n, at, width * 0.5);
        let (b, _) = ring.cut(-n, -at, width * 0.5);
        if let Some((p, q)) = line {
            self.street(p, q, width);
        }
        self.divide(a, rng, depth + 1);
        self.divide(b, rng, depth + 1);
    }

    /// A corner between streets too small to build on: a paved island.
    fn add_island(&mut self, ring: Ring, rng: &mut SplitMix64) {
        if ring.at.len() < 3 || shape::area(&ring.at) < 20.0 {
            return;
        }
        let c = shape::middle(&ring.at);
        let to = |k: f32| ring.at.iter().map(|p| p.lerp(c, k)).collect::<Vec<_>>();
        let (kerb, front) = (to(0.45), to(0.75));
        self.push_block(Zone::Square, ring, kerb, front, rng);
    }

    fn add_block(&mut self, ring: Ring, long: f32, rng: &mut SplitMix64) {
        let (front, kerb) = (ring.inset(|h| h), ring.inset(|h| h - pavement(h)));
        let (Some(front), Some(kerb)) = (front, kerb) else {
            return self.add_island(ring, rng);
        };
        if shape::area(&front) < 260.0 {
            return self.add_island(ring, rng);
        }
        let c = shape::middle(&front);
        // The edge of the city is no line: some blocks there are still fields.
        let out = (c.length() / self.spec.radius_m - 0.72) / 0.28;
        if out > 0.0 && !self.by_harbour(c) && rng.unit() < out * out * 0.9 + 0.1 * out {
            return;
        }
        let zone = self.zone(c, long, rng);
        self.push_block(zone, ring, kerb, front, rng);
    }

    fn push_block(
        &mut self,
        zone: Zone,
        ring: Ring,
        kerb: Vec<Vec2>,
        front: Vec<Vec2>,
        rng: &mut SplitMix64,
    ) {
        let n = ring.at.len();
        let taken = (0..n).any(|i| {
            let (p, q) = (ring.at[i], ring.at[(i + 1) % n]);
            let many = (p.distance(q) / 12.0).ceil().max(1.0);
            (0..many as u32).any(|k| self.kept_out(self.bend(p.lerp(q, k as f32 / many))))
        });
        let around = self
            .spec
            .keep_out
            .iter()
            .flatten()
            .any(|p| shape::holds(&ring.at, self.straighten(*p)));
        if taken || around {
            return;
        }
        let c = shape::middle(&front);
        let i = self.blocks.len();
        let lo = ring.at.iter().copied().fold(Vec2::MAX, Vec2::min);
        let hi = ring.at.iter().copied().fold(Vec2::MIN, Vec2::max);
        for cell in cells(lo, hi) {
            self.block_cells.put(cell, i);
        }
        self.blocks.push(Block {
            zone,
            seed: rng.next_u64(),
            middle: self.bend(c),
            far: c.length(),
            ring,
            kerb,
            front,
        });
    }

    fn build(&mut self) {
        let mut masses = Vec::new();
        for b in &self.blocks {
            blocks::fill(self, b, &mut masses);
        }
        // What stands on another's roof sinks into it by its own few
        // centimetres: in one plane its floor and that roof would flicker.
        // (The green of a roof lies half a step off all of these.)
        // They stand in order from the ground up, so no two that meet sink alike.
        for (i, m) in masses.iter_mut().enumerate() {
            if m.base > self.height(m.middle) + 2.5 {
                m.base -= 0.0125 * (1 + i % 6) as f32;
            }
        }
        for (i, m) in masses.iter().enumerate() {
            self.mass_cells.put(cell(m.middle), i);
            self.reach = self.reach.max(m.reach);
            self.top = self.top.max(m.top() + 8.0);
        }
        self.masses = masses;
    }

    /// Trees in rows along the streets, in courts and parks, shrubs on the
    /// terraces, and the lamps between them.
    fn plant(&mut self) {
        let mut plants = std::mem::take(&mut self.plants);
        let mut lamps = Vec::new();
        let (mut beds, mut seats) = (Vec::new(), Vec::new());
        for b in &self.blocks {
            let mut rng = SplitMix64::new(b.seed ^ 0x7EE5);
            let n = b.kerb.len();
            for i in 0..n {
                let (a, e) = (b.kerb[i], b.kerb[(i + 1) % n]);
                let long = a.distance(e);
                let t = (e - a) / long.max(0.01);
                let wide = pavement(b.ring.half[i]);
                let inward = -shape::out(t);
                // Lamps and trees take turns in one row.
                let every = 11.0;
                let count = ((long - 10.0) / every).floor().max(0.0) as i32;
                for k in 0..=count {
                    let s = (long - count as f32 * every) * 0.5 + k as f32 * every;
                    let u = a + t * s + inward * 1.25;
                    if k % 3 == 1 || wide < 3.0 {
                        if k % 3 == 1 {
                            let v = a + t * s + inward * 0.55;
                            let at = self.stand(v);
                            let over = self.bend(v - inward) - self.bend(v);
                            lamps.push(StreetLamp {
                                at,
                                over: over.normalize_or_zero(),
                            });
                        }
                    } else if b.zone != Zone::Old && rng.chance(0.9) {
                        plants.push(Plant {
                            kind: PlantKind::StreetTree,
                            at: self.stand(u),
                            scale: rng.range(0.75, 1.1),
                            yaw_deg: rng.range(0.0, 360.0),
                        });
                    }
                    if wide < 4.5 || b.zone == Zone::Works || k == count {
                        continue;
                    }
                    let green = match b.zone {
                        Zone::Old => 0.15,
                        Zone::Village => 0.25,
                        _ => 0.5,
                    };
                    if rng.chance(green) {
                        let end = |s: f32| a + t * s + inward * 1.35;
                        beds.push(Bed {
                            from: self.bend(end(s + 1.7)),
                            to: self.bend(end(s + every - 1.7)),
                            half: 0.8,
                            seed: rng.next_u64(),
                        });
                    } else if rng.chance(0.55) {
                        let u = a + t * (s + every * 0.5) + inward * 1.5;
                        seats.push(Seat {
                            kind: SeatKind::Bench,
                            at: self.stand(u),
                            ahead: (self.bend(u + inward) - self.bend(u)).normalize_or(Vec2::X),
                            seed: rng.next_u64(),
                        });
                    }
                }
                // Tables before some of the houses.
                let (fa, fe) = (b.front[i], b.front[(i + 1) % n]);
                let shops = matches!(b.zone, Zone::Core | Zone::Homes | Zone::Old);
                let mut s = 6.0;
                while shops && wide > 3.5 && s < fa.distance(fe) - 8.0 {
                    if rng.chance(0.16) {
                        for q in 0..rng.int(2, 4) {
                            let u = fa + (fe - fa).normalize_or_zero() * (s + q as f32 * 2.5)
                                - inward * 1.7;
                            seats.push(Seat {
                                kind: SeatKind::Cafe,
                                at: self.stand(u),
                                ahead: Vec2::from_angle(rng.range(0.0, std::f32::consts::TAU)),
                                seed: rng.next_u64(),
                            });
                        }
                        s += 12.0;
                    }
                    s += 8.0;
                }
            }
            self.plant_court(b, &mut rng, &mut plants);
            self.plant_square(b, &mut rng, &mut plants, &mut beds, &mut seats);
        }
        for m in &self.masses {
            m.plants(&mut plants);
        }
        self.plant_squares(&mut plants);
        self.lay_roads(&mut plants, &mut lamps);
        for (i, b) in beds.iter().enumerate() {
            self.bed_cells.put(cell((b.from + b.to) * 0.5), i);
            let mut rng = SplitMix64::new(b.seed);
            let long = b.from.distance(b.to);
            let side = (b.to - b.from).perp() / long.max(0.01);
            let mut s = 0.45;
            while s < long - 0.3 {
                for o in [-0.36, 0.3] {
                    let p = b.from.lerp(b.to, s / long) + side * (o + rng.range(-0.1, 0.1));
                    plants.push(Plant {
                        kind: if rng.chance(0.2) {
                            PlantKind::Shrub
                        } else {
                            PlantKind::Bed
                        },
                        at: Vec3::new(p.x, self.height(p) + 0.5, p.y),
                        scale: rng.range(0.55, 0.95),
                        yaw_deg: rng.range(0.0, 360.0),
                    });
                }
                s += rng.range(0.55, 0.95);
            }
        }
        for (i, q) in seats.iter().enumerate() {
            self.seat_cells.put(cell(Vec2::new(q.at.x, q.at.z)), i);
        }
        for (i, p) in plants.iter().enumerate() {
            self.plant_cells.put(cell(Vec2::new(p.at.x, p.at.z)), i);
        }
        for (i, l) in lamps.iter().enumerate() {
            self.lamp_cells.put(cell(Vec2::new(l.at.x, l.at.z)), i);
        }
        self.plants = plants;
        self.lamps = lamps;
        self.beds = beds;
        self.seats = seats;
    }

    /// The basin of a square, if it has room for one.
    pub fn basin(&self, b: &Block) -> Option<Basin> {
        if b.zone != Zone::Square || self.church == Some(b.seed) {
            return None;
        }
        let c = shape::middle(&b.front);
        let room = (0..b.front.len())
            .map(|i| {
                let (p, q) = (b.front[i], b.front[(i + 1) % b.front.len()]);
                shape::out((q - p).normalize_or(Vec2::X)).dot(p - c)
            })
            .fold(f32::MAX, f32::min);
        (room > 12.0).then(|| Basin {
            at: self.stand(c),
            radius: (room * 0.3).min(13.0),
            seed: b.seed,
        })
    }

    /// Rings of trees, beds and benches about the water of a square.
    fn plant_square(
        &self,
        b: &Block,
        rng: &mut SplitMix64,
        plants: &mut Vec<Plant>,
        beds: &mut Vec<Bed>,
        seats: &mut Vec<Seat>,
    ) {
        let Some(basin) = self.basin(b) else {
            return;
        };
        let c = shape::middle(&b.front);
        let mut r = basin.radius + 4.5;
        let mut ring = 0;
        while r < 110.0 {
            let many = (std::f32::consts::TAU * r / 11.0).floor().max(6.0);
            for i in 0..many as u32 {
                let a = (i as f32 + 0.5 * (ring % 2) as f32) / many * std::f32::consts::TAU;
                let d = Vec2::from_angle(a);
                // Ways in from all sides stay open.
                let way = (a / std::f32::consts::TAU * 6.0).fract();
                if !(0.16..0.84).contains(&way) || !shape::holds(&b.front, c + d * (r + 5.0)) {
                    continue;
                }
                let t = d.perp();
                if ring == 0 {
                    seats.push(Seat {
                        kind: SeatKind::Bench,
                        at: self.stand(c + d * (r - 1.4)),
                        ahead: (self.bend(c) - self.bend(c + d)).normalize_or(Vec2::X),
                        seed: rng.next_u64(),
                    });
                }
                if ring % 2 == 0 {
                    beds.push(Bed {
                        from: self.bend(c + d * r - t * 3.4),
                        to: self.bend(c + d * r + t * 3.4),
                        half: 1.1,
                        seed: rng.next_u64(),
                    });
                }
                let scale = rng.range(0.8, 1.15);
                let at = self.stand(c + d * (r + if ring % 2 == 0 { 2.6 } else { 0.0 }));
                plants.push(Plant {
                    kind: PlantKind::StreetTree,
                    at,
                    scale,
                    yaw_deg: rng.range(0.0, 360.0),
                });
            }
            r += 9.5;
            ring += 1;
        }
    }

    /// Whether a place is what the streets leave over between them: paved, but no block's and
    /// nobody else's.
    pub(super) fn is_left_over(&self, p: Vec2) -> bool {
        let u = self.straighten(p);
        self.block_in(u).is_none()
            && !self.kept_out(p)
            && self.ground_in(u, p) == CityGround::Street
    }

    /// Trees in rows on the wide places the streets leave over, clear of what drives there.
    fn plant_squares(&self, plants: &mut Vec<Plant>) {
        const APART: f32 = 12.0;
        let mut rng = SplitMix64::new(u64::from(self.spec.seed) ^ 0x59A2);
        if self.is_village() {
            return;
        }
        let many = (self.spec.radius_m * 0.7 / APART) as i32;
        let clear = |p: Vec2| {
            (0..8).all(|i| {
                let way = Vec2::from_angle(i as f32 * std::f32::consts::FRAC_PI_4);
                self.is_left_over(p + way * 11.0) && self.is_left_over(p + way * 21.0)
            })
        };
        for (i, k) in (-many..=many).flat_map(|i| (-many..=many).map(move |k| (i, k))) {
            let p = Vec2::new(i as f32, k as f32) * APART;
            // Every third row stays open.
            if k % 3 != 0 && self.is_left_over(p) && self.to_road(p) > AVENUE_M && clear(p) {
                plants.push(Plant {
                    kind: PlantKind::StreetTree,
                    at: self.stand(self.straighten(p)),
                    scale: rng.range(0.75, 1.1),
                    yaw_deg: rng.range(0.0, 360.0),
                });
            }
        }
    }

    fn plant_court(&self, b: &Block, rng: &mut SplitMix64, plants: &mut Vec<Plant>) {
        let (inner, gap, share) = match b.zone {
            Zone::Park => (4.0, 9.0, 0.62),
            Zone::Homes => (18.5, 7.5, 0.5),
            Zone::Old => (14.5, 7.0, 0.3),
            Zone::Gardens | Zone::Village => (3.0, 9.5, 0.5),
            Zone::Square | Zone::Core | Zone::Works => return,
        };
        let Some(ring) = b.ring.inset(|h| h + inner) else {
            return;
        };
        let lo = ring.iter().copied().fold(Vec2::MAX, Vec2::min);
        let hi = ring.iter().copied().fold(Vec2::MIN, Vec2::max);
        let many = ((hi - lo) / gap).ceil().as_ivec2();
        for j in 0..many.y {
            for i in 0..many.x {
                let jitter = Vec2::new(rng.range(0.1, 0.9), rng.range(0.1, 0.9));
                let u = lo + (Vec2::new(i as f32, j as f32) + jitter) * gap;
                let free = shape::holds(&ring, u)
                    && rng.chance(share)
                    && self.ground_in(u, self.bend(u)) != CityGround::Path
                    && !self.built_at(self.bend(u), 1.6);
                if free {
                    let shrub = rng.chance(0.3);
                    // A paved court has trees in pits, as a street has, and no shrubs.
                    let green =
                        |by: Vec2| self.ground_in(u + by, self.bend(u + by)) == CityGround::Green;
                    let paved = !green(Vec2::ZERO);
                    let round = [Vec2::X, Vec2::Y, Vec2::NEG_X, Vec2::NEG_Y];
                    if shrub && !round.iter().all(|by| green(*by * SHRUB_M)) {
                        continue;
                    }
                    plants.push(Plant {
                        kind: if shrub {
                            PlantKind::Shrub
                        } else if paved {
                            PlantKind::StreetTree
                        } else {
                            PlantKind::ParkTree
                        },
                        at: self.stand(u),
                        scale: if shrub {
                            rng.range(0.7, 1.3)
                        } else {
                            rng.range(0.65, 1.15)
                        },
                        yaw_deg: rng.range(0.0, 360.0),
                    });
                }
            }
        }
    }

    /// Whether a building stands within `near` metres of a place.
    pub fn built_at(&self, p: Vec2, near: f32) -> bool {
        let r = Vec2::splat(self.reach.min(90.0) + near);
        self.mass_cells.between(p - r, p + r).any(|i| {
            let m = &self.masses[i];
            p.distance(m.middle) < m.reach + near && m.low() && m.near(p, near)
        })
    }

    /// How high the highest building within `near` metres of a place goes up,
    /// its roof's pitch included; `None` under open sky.
    pub fn roof(&self, p: Vec2, near: f32) -> Option<f32> {
        let r = Vec2::splat(self.reach.min(90.0) + near);
        let houses = self.mass_cells.between(p - r, p + r).filter_map(|i| {
            let m = &self.masses[i];
            let here = p.distance(m.middle) < m.reach + near && m.near(p, near);
            here.then(|| m.ridge())
        });
        let box_at = |by: f32, y: f32| Vec3::new(p.x + by, y, p.y + by);
        let works = (self.works.iter())
            .filter(|w| w.near(box_at(-near, f32::MIN), box_at(near, f32::MAX)))
            .map(|w| w.hi.y);
        houses.chain(works).max_by(f32::total_cmp)
    }

    fn block_in(&self, u: Vec2) -> Option<&Block> {
        let mut all = self
            .block_cells
            .at(cell(u))
            .iter()
            .map(|i| &self.blocks[*i as usize]);
        all.find(|b| shape::holds(&b.ring.at, u))
    }

    /// The block whose streets or houses a place belongs to.
    pub fn block_at(&self, p: Vec2) -> Option<&Block> {
        self.block_in(self.straighten(p))
    }

    /// What the ground is at a place.
    pub fn ground(&self, p: Vec2) -> CityGround {
        self.ground_in(self.straighten(p), p)
    }

    fn ground_in(&self, u: Vec2, p: Vec2) -> CityGround {
        if !self.spec.roads.is_empty()
            && self.to_road(p) < AVENUE_M * 0.5
            && self.block_in(u).is_none()
        {
            return CityGround::Street;
        }
        let w = self.to_water(u);
        if w < 0.0 {
            return if u.length() < self.spec.radius_m * 1.6 {
                CityGround::Bed
            } else {
                CityGround::Land
            };
        }
        if u.length() > self.spec.radius_m + 30.0 {
            return CityGround::Land;
        }
        let Some(b) = self.block_in(u) else {
            return if u.length() < self.spec.radius_m * 0.7 && !self.is_village() {
                CityGround::Street
            } else {
                CityGround::Land
            };
        };
        if !shape::holds(&b.front, u) && shape::holds(&b.kerb, u) {
            return CityGround::Paved;
        }
        if !shape::holds(&b.kerb, u) {
            let n = b.ring.at.len();
            let lane = (0..n).any(|i| {
                let (p, q) = (b.ring.at[i], b.ring.at[(i + 1) % n]);
                let d = shape::out((q - p).normalize_or_zero()).dot(p - u);
                b.ring.half[i] > 5.0 && d < (b.ring.half[i] - pavement(b.ring.half[i])) * 0.62
            });
            return if lane {
                CityGround::Lane
            } else {
                CityGround::Street
            };
        }
        match b.zone {
            Zone::Core | Zone::Square | Zone::Works => CityGround::Paved,
            Zone::Park => {
                let v = self.noise.fbm2(p.x / 95.0, p.y / 95.0, 2, 2.0, 0.5);
                if v.abs() < 0.035 {
                    CityGround::Path
                } else {
                    CityGround::Green
                }
            }
            Zone::Old if hash2i(b.seed as u32, 1, 1).is_multiple_of(2) => CityGround::Paved,
            _ => CityGround::Green,
        }
    }

    /// What grows between two corners `(x, z)`, the upper ones left out.
    pub fn plants_in(&self, lo: Vec2, hi: Vec2) -> impl Iterator<Item = &Plant> {
        let inside = move |p: &&Plant| {
            let q = Vec2::new(p.at.x, p.at.z);
            q.cmpge(lo).all() && q.cmplt(hi).all()
        };
        self.plant_cells
            .between(lo, hi)
            .map(|i| &self.plants[i])
            .filter(inside)
    }

    pub(super) fn lamps_near(&self, p: Vec2, reach: f32) -> Vec<(f32, usize)> {
        let r = Vec2::splat(reach);
        let far = |i: usize| Vec2::new(self.lamps[i].at.x, self.lamps[i].at.z).distance(p);
        self.lamp_cells
            .between(p - r, p + r)
            .map(|i| (far(i), i))
            .filter(|l| l.0 < reach)
            .collect()
    }
    pub(super) fn lamp(&self, i: usize) -> StreetLamp {
        self.lamps[i]
    }

    pub fn lamps_in(&self, lo: Vec2, hi: Vec2) -> impl Iterator<Item = &StreetLamp> {
        let inside = move |p: &&StreetLamp| {
            let q = Vec2::new(p.at.x, p.at.z);
            q.cmpge(lo).all() && q.cmplt(hi).all()
        };
        self.lamp_cells
            .between(lo, hi)
            .map(|i| &self.lamps[i])
            .filter(inside)
    }

    /// The strips of quay along the water, in the straight plan: from, to.
    pub(super) fn quays(&self) -> Vec<(Vec2, Vec2)> {
        let (s, r) = (&self.spec, self.spec.radius_m);
        let east = s.coast_m.unwrap_or(r).min(r);
        let mut to = Vec::new();
        if s.river_m > 0.0 {
            let (a, b) = (
                self.river_z - s.river_m * 0.5,
                self.river_z + s.river_m * 0.5,
            );
            // The water lies to the left of the way one goes.
            to.push((Vec2::new(-r, a), Vec2::new(east, a)));
            to.push((Vec2::new(east, b), Vec2::new(-r, b)));
        }
        if let Some(c) = s.coast_m {
            let wide = (r * r - c * c).max(0.0).sqrt();
            if s.river_m > 0.0 {
                let (a, b) = (
                    self.river_z - s.river_m * 0.5,
                    self.river_z + s.river_m * 0.5,
                );
                to.push((Vec2::new(c, a), Vec2::new(c, -wide)));
                to.push((Vec2::new(c, wide), Vec2::new(c, b)));
            } else {
                to.push((Vec2::new(c, wide), Vec2::new(c, -wide)));
            }
        }
        to
    }

    /// Its harbour before the quay, where there is room for one.
    pub(super) fn harbour(&self) -> Option<landmarks::Harbour> {
        let (s, r) = (&self.spec, self.spec.radius_m);
        let quay = s.coast_m.filter(|c| *c < r)?;
        let along = (r * r - quay * quay).max(0.0).sqrt();
        let (half, out) = (190.0, 250.0);
        // On the far side of the river from the old town.
        let middle = self.river_z + s.river_m * 0.5 + 70.0 + half;
        if middle + half + 30.0 > along || r <= 1200.0 {
            return None;
        }
        // Not where something else stands.
        let taken = (0..=8).any(|i| {
            (0..=8).any(|k| {
                let at = Vec2::new(
                    quay + out * i as f32 / 8.0,
                    middle + half * (k as f32 / 4.0 - 1.0),
                );
                self.kept_out(self.bend(at))
            })
        });
        (!taken).then_some(landmarks::Harbour {
            quay,
            middle,
            half,
            out,
        })
    }

    /// Houses look out over the harbour here, in the straight plan.
    fn by_harbour(&self, c: Vec2) -> bool {
        self.harbour()
            .is_some_and(|h| c.x > h.quay - 260.0 && (c.y - h.middle).abs() < h.half + 60.0)
    }

    /// The bridges: where avenues cross the river, from bank to bank in the
    /// straight plan, and their width.
    pub(super) fn bridges(&self) -> &[(Vec2, Vec2, f32)] {
        &self.bridges
    }
}
