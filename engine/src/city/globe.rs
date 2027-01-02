//! Cities on a planet of full size ([`crate::globe`]): from lights seen in
//! orbit down to the pavement.
//!
//! [`SettledGlobe`] is a planet's rule with cities worked into it: level
//! ground, paint, no wild trees in the streets, their look from afar and
//! their light at night. [`GlobeCities`] builds the ones the eye comes near.
//! A planet holds hundreds of them: each is planned only when somebody comes
//! close.
use super::country::{
    cell_of, field, lamp_spot, run_together, Beside, Field, Kept, Last, Roads, Settling, Spot,
    SpotCell, DRIVE_M, LAST, ROAD_M, SIDE_M, VERGE_M,
};
use super::lights::PLAN_M;
use super::stand::Stand;
use super::traffic::{Fleet, Routes};
use super::{City, CityGround, CityLook, CityPeople, CityPlan, CitySpec, Plant};
use crate::error::EngineResult;
use crate::fast_map::HashMap;
use crate::flat;
use crate::globe::{Chart, Cover, Followed, GlobeGenerator, GlobeGround, GroundAt, InlandWater};
use crate::ground_paint::MAX_GROUND_LAYERS;
use crate::parallel::{shared_out, Job};
use crate::pieces::PieceSettings;
use crate::place::Place;
use crate::rng::{smoothstep, SplitMix64};
use crate::world::{EntityId, World};
use glam::{DVec3, IVec3, Vec2, Vec3};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// Metres past its last houses in which a city's level ground runs out into
/// the land's own.
const RUN_OUT_M: f32 = 900.0;
/// Sides of the cells sites are looked up by, in radii of the planet.
const CELL: f64 = 0.05;

static OWNERS: AtomicU64 = AtomicU64::new(1);

/// Seen in spots wider than this, a village is a point of light and no more.
const HAMLET_M: f32 = 200.0;
/// From this far off towns and villages between the cities stand there in the
/// round.
const HAMLETS_SEEN_M: [f64; 2] = [22_000.0, 9_000.0];

/// Where a city stands on a planet.
#[derive(Clone, Debug)]
pub struct CitySite {
    /// Its middle, from the planet's middle on the planet's own axes.
    pub direction: DVec3,
    /// Which way its own +Z runs, as [`Chart::new`] has it.
    pub heading_deg: f64,
    /// The level of its water, metres above the planet's radius: 0 by a sea.
    pub level_m: f64,
    pub spec: CitySpec,
}

struct Site {
    at: CitySite,
    /// Its own flat map: the plan's metres.
    chart: Chart,
    /// Its heights and waters, without a house.
    sketch: CityPlan,
    city: OnceLock<City>,
    routes: OnceLock<Routes>,
    /// A town or village of the country.
    small: bool,
}

impl Site {
    fn city(&self) -> &City {
        self.city.get_or_init(|| City::plan(self.at.spec.clone()))
    }
    /// The ways of its traffic.
    fn routes(&self) -> &Routes {
        self.routes
            .get_or_init(|| Routes::new(self.city().plan_of(), 1.0))
    }
    fn radius(&self) -> f32 {
        self.at.spec.radius_m
    }
    fn own(&self, direction: DVec3) -> Vec2 {
        let p = self.chart.from_planet(direction * self.chart.radius_m());
        Vec2::new(p.x as f32, p.z as f32)
    }
    /// How far the ground is the city's: 1 in it, 0 well outside.
    fn level_share(&self, p: Vec2) -> f32 {
        let (r, out) = match self.sketch.is_village() {
            true => (self.radius() + 45.0, self.radius() * 0.9),
            false => (self.radius() + 150.0, RUN_OUT_M),
        };
        1.0 - smoothstep(r, r + out, p.length())
    }
}

/// Which of the planet's texture sets a city's ground is painted with
/// ([`GlobeGenerator::paint`]).
#[derive(Clone, Copy, Debug)]
pub struct CityPaint {
    pub street: usize,
    pub lane: usize,
    pub path: usize,
    /// The floor of its waters.
    pub bed: usize,
    pub green: usize,
}

/// A city, or a town or village of the country.
enum Held<'a> {
    City(&'a Site),
    Small(Arc<Site>),
}

impl std::ops::Deref for Held<'_> {
    type Target = Site;
    fn deref(&self) -> &Site {
        match self {
            Self::City(s) => s,
            Self::Small(s) => s,
        }
    }
}

/// A planet with cities on it. Hand it to [`crate::globe::Globe::shared`].
pub struct SettledGlobe {
    land: Arc<dyn GlobeGenerator>,
    sites: Vec<Arc<Site>>,
    cells: HashMap<IVec3, Vec<u16>>,
    paint: CityPaint,
    light: f32,
    country: f32,
    /// Places the country leaves alone, and how far round them in metres.
    kept: Vec<(DVec3, f64)>,
    roads: Roads,
    spots: Kept<SpotCell, Option<Spot>>,
    /// The roads through each of the villages' cells.
    through: Kept<SpotCell, Arc<[u32]>>,
    /// Its number among all there ever were.
    owner: u64,
    hamlets: Kept<SpotCell, Arc<Site>>,
}

fn cell(d: DVec3) -> IVec3 {
    (d / CELL).floor().as_ivec3()
}

impl SettledGlobe {
    /// `sites`: [`find_sites`], or your own.
    pub fn new(land: Arc<dyn GlobeGenerator>, sites: Vec<CitySite>, paint: CityPaint) -> Self {
        let radius = land.radius_m();
        let mut cells: HashMap<IVec3, Vec<u16>> = HashMap::default();
        let sites: Vec<Arc<Site>> = sites
            .into_iter()
            .take(usize::from(u16::MAX))
            .map(|at| Site {
                chart: Chart::new(radius, at.direction, at.heading_deg),
                sketch: CityPlan::sketch(at.spec.clone()),
                city: OnceLock::new(),
                routes: OnceLock::new(),
                small: false,
                at,
            })
            .map(Arc::new)
            .collect();
        for (i, s) in sites.iter().enumerate() {
            let d = s.at.direction.normalize();
            let (lo, hi) = (
                cell(d - DVec3::splat(CELL * 0.8)),
                cell(d + DVec3::splat(CELL * 0.8)),
            );
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        cells.entry(IVec3::new(x, y, z)).or_default().push(i as u16);
                    }
                }
            }
        }
        Self {
            land,
            sites,
            cells,
            paint,
            light: 1.0,
            country: 0.0,
            kept: Vec::new(),
            roads: Roads::default(),
            spots: Kept::default(),
            through: Kept::default(),
            owner: OWNERS.fetch_add(1, Ordering::Relaxed),
            hamlets: Kept::default(),
        }
    }

    /// How bright the cities are from above at night: 1 as they are.
    pub fn light(mut self, by: f32) -> Self {
        self.light = by;
        self
    }

    /// Keeps the [`Self::countryside`] away from places of the game's own,
    /// each told from the planet's middle with the metres round it: no
    /// village, field or road comes that near. Say it before `countryside`.
    /// The cities are where their sites say.
    pub fn keep_out(mut self, places: Vec<(DVec3, f64)>) -> Self {
        self.kept = places;
        self
    }

    /// Whether a place lies within `more` metres of one that is kept.
    fn is_kept(&self, d: DVec3, more: f64) -> bool {
        let radius = self.land.radius_m();
        let near = |k: &(DVec3, f64)| k.0.normalize().distance(d) * radius < k.1 + more;
        self.kept.iter().any(near)
    }

    /// Settles the land between the cities: small towns, villages and roads
    /// from one city to the next, thickest round the cities. 0 (as it
    /// starts): none; 1: as on a settled planet. All of it is there to walk
    /// into, and its lamps are seen from orbit.
    pub fn countryside(mut self, by: f32) -> Self {
        self.country = by.max(0.0);
        if self.country > 0.0 && self.roads.is_empty() {
            let reach = ROAD_M / self.land.radius_m();
            let mut ends: Vec<(usize, usize)> = Vec::new();
            for (i, s) in self.sites.iter().enumerate() {
                let here = s.chart.anchor();
                let mut next: Vec<(f64, usize)> = (self.cells.get(&cell(here)).into_iter())
                    .flatten()
                    .map(|&k| usize::from(k))
                    .map(|k| (self.sites[k].chart.anchor().distance(here), k))
                    .filter(|(far, _)| (1e-9..reach).contains(far))
                    .collect();
                next.sort_by(|a, b| a.0.total_cmp(&b.0));
                ends.extend(next.iter().take(3).map(|n| (i.min(n.1), i.max(n.1))));
            }
            ends.sort_unstable();
            ends.dedup();
            let on = |i: usize| self.sites[i].chart.anchor();
            // No road ends at a place that is kept: it is not built at all.
            ends.retain(|e| {
                let (a, b) = (on(e.0), on(e.1));
                let steps = (a.distance(b) * self.land.radius_m() / 2000.0).ceil() as u32 + 1;
                (0..=steps).all(|i| {
                    let d = a.lerp(b, f64::from(i) / f64::from(steps)).normalize();
                    !self.is_kept(d, 2000.0)
                })
            });
            let ends: Vec<(DVec3, DVec3)> = ends.iter().map(|e| (on(e.0), on(e.1))).collect();
            self.roads = Roads::new(&ends);
        }
        self
    }

    /// How many people live about a place between the cities, 0 to 1.
    fn lively(&self, d: DVec3, height: f64) -> f64 {
        let radius = self.land.radius_m();
        let here = d * radius;
        let close: f64 = (self.cells.get(&cell(d)).into_iter().flatten())
            .map(|&i| {
                let s = &self.sites[usize::from(i)];
                let size = f64::from(s.radius()) * 40.0;
                (-s.chart.anchor().distance(d) * radius / size).exp()
            })
            .sum();
        // Fewer in the hills and far from everywhere, and in drifts.
        let wave = |k: f64| {
            let q = here / k;
            (q.y * 1.7 + q.z).sin() + (q.z * 1.3 + q.x).sin() + (q.x * 1.9 + q.y).sin()
        };
        let low = 1.0 - (height / 1500.0).clamp(0.0, 1.0);
        let drift = 0.5 + wave(64_000.0) / 6.0 + wave(23_000.0) / 12.0;
        let all = (0.05 + close.min(1.4)) * low * (0.35 + 1.2 * drift);
        (all * f64::from(self.country)).clamp(0.0, 0.95)
    }

    /// The town (0) or village (1) whose cell a place is in.
    fn spot(&self, kind: usize, d: DVec3) -> Option<Spot> {
        let (key, _) = cell_of(kind, self.land.radius_m(), d);
        if let Some(s) = self.last(|l| l.spots[kind].filter(|s| s.0 == key)) {
            return s.1;
        }
        let shard = (key.2 ^ key.3 << 2) as usize;
        let spot = self.spots.get(key, shard, 400_000, || {
            let radius = self.land.radius_m();
            let taken = |d: DVec3, r: f32| {
                let far = |to: DVec3| (to.distance(d) * radius) as f32;
                let city = (self.cells.get(&cell(d)).into_iter().flatten()).any(|&i| {
                    let s = &self.sites[usize::from(i)];
                    far(s.chart.anchor()) < s.radius() + 1500.0 + r * 2.5
                });
                let kept = self.is_kept(d, f64::from(r) * 2.6 + 500.0);
                let town = || (kind == 1).then(|| self.spot(0, d)).flatten();
                kept || city
                    || town().is_some_and(|t| far(t.direction) < t.radius_m + 1300.0 + r * 2.5)
            };
            Settling {
                land: &self.land,
                roads: &self.roads,
                height: &|d, f| self.wild_height(d, f),
                lively: &|d, h| self.lively(d, h),
                taken: &taken,
            }
            .spot(key)
        });
        self.last(|l| l.spots[kind] = Some((key, spot)));
        spot
    }

    /// What this thread asked last about this planet.
    fn last<T>(&self, with: impl FnOnce(&mut Last) -> T) -> T {
        LAST.with_borrow_mut(|l| {
            if l.owner != self.owner {
                (l.owner, l.spots, l.roads) = (self.owner, [None; 2], None);
            }
            with(l)
        })
    }

    /// The plan of a town or village.
    fn hamlet(&self, spot: &Spot) -> Arc<Site> {
        let shard = (spot.cell.2 ^ spot.cell.3) as usize;
        self.hamlets.get(spot.cell, shard, 1600, || {
            let radius = self.land.radius_m();
            // Its street, +-X of its plan, runs along the road.
            let along = |deg: f64| {
                let p = Chart::new(radius, spot.direction, deg).from_planet(spot.ahead * radius);
                (p.x, p.z)
            };
            let (x, z) = along(0.0);
            let turn = z.atan2(x).to_degrees();
            let heading_deg = [turn, -turn]
                .into_iter()
                .min_by(|a, b| along(*a).1.abs().total_cmp(&along(*b).1.abs()))
                .unwrap_or(0.0);
            let village = spot.cell.0 == 1;
            let r = spot.radius_m;
            let spec = CitySpec {
                seed: spot.seed,
                radius_m: r,
                core_m: if village { 0.0 } else { 110.0 },
                old_m: if village || spot.seed.is_multiple_of(3) {
                    0.0
                } else {
                    190.0
                },
                skyline_m: 38.0,
                river_m: 0.0,
                coast_m: None,
                ..CitySpec::default()
            };
            let sketch = CityPlan::sketch(spec.clone());
            let level_m = spot.level_m - f64::from(sketch.height(Vec2::ZERO));
            Arc::new(Site {
                chart: Chart::new(radius, spot.direction, heading_deg),
                sketch,
                city: OnceLock::new(),
                routes: OnceLock::new(),
                small: true,
                at: CitySite {
                    direction: spot.direction,
                    heading_deg,
                    level_m,
                    spec,
                },
            })
        })
    }

    /// The towns and villages between the cities within `reach_m` of a place
    /// (some tens of kilometres at most), the nearest first.
    pub fn villages_near(&self, direction: DVec3, reach_m: f64) -> Vec<CitySite> {
        let all = self.hamlets_near(direction, [reach_m; 2]);
        all.iter().map(|s| s.at.clone()).collect()
    }

    fn hamlets_near(&self, direction: DVec3, reach: [f64; 2]) -> Vec<Arc<Site>> {
        if self.country <= 0.0 {
            return Vec::new();
        }
        let (d, radius) = (direction.normalize(), self.land.radius_m());
        let east = d.any_orthonormal_vector();
        let north = d.cross(east);
        let mut found: Vec<(f64, Spot)> = Vec::new();
        for (kind, reach) in reach.into_iter().enumerate() {
            // Cells are narrower towards a cube's corners.
            let step = SIDE_M[kind] * 0.45;
            let n = (reach / step).ceil() as i32;
            for (i, j) in (-n..=n).flat_map(|i| (-n..=n).map(move |j| (i, j))) {
                let by = (east * f64::from(i) + north * f64::from(j)) * step / radius;
                let Some(s) = self.spot(kind, (d + by).normalize()) else {
                    continue;
                };
                let far = s.direction.distance(d) * radius;
                if far < reach && found.iter().all(|f| f.1.cell != s.cell) {
                    found.push((far, s));
                }
            }
        }
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        found.iter().map(|f| self.hamlet(&f.1)).collect()
    }

    /// How much of the ground is the road's own, its edges soft.
    fn drive(&self, r: &Beside) -> f32 {
        1.0 - smoothstep(DRIVE_M as f32 - 2.0, DRIVE_M as f32 + 2.2, r.off_m as f32)
    }

    /// How far a road keeps what grows away from a place.
    fn road_share(&self, at: &GroundAt) -> f32 {
        if at.finest_m >= 6.0 {
            return 0.0;
        }
        let wide = VERGE_M as f32 + 5.0;
        (self.road(at.direction, f64::from(wide)))
            .map_or(0.0, |r| 1.0 - smoothstep(4.0, wide, r.off_m as f32))
    }

    /// The road beside a place within `reach` metres.
    fn road(&self, d: DVec3, reach: f64) -> Option<Beside> {
        if self.roads.is_empty() || self.is_kept(d, 0.0) {
            return None;
        }
        let land = |d: DVec3, f: f32| self.wild_height(d, f);
        let radius = self.land.radius_m();
        if reach > 500.0 {
            return self.roads.beside(d, reach, radius, &land);
        }
        let (key, _) = cell_of(1, radius, d);
        let known = self.last(|l| l.roads.as_ref().filter(|r| r.0 == key).map(|r| r.1.clone()));
        let through = known.unwrap_or_else(|| {
            let shard = (key.2 ^ key.3 << 2) as usize;
            let all = (self.through).get(key, shard, 200_000, || {
                self.roads.through(key, radius, &land)
            });
            self.last(|l| l.roads = Some((key, all.clone())));
            all
        });
        self.roads.nearest(&through, d, reach, radius, &land)
    }

    /// The field a place is in, where a village's people work the land.
    fn field(&self, d: DVec3) -> Option<Field> {
        if self.country <= 0.0 {
            return None;
        }
        let spot = self.spot(1, d)?;
        let far = spot.direction.distance(d) * self.land.radius_m();
        if far > f64::from(spot.radius_m) * 2.6 + 500.0 {
            return None;
        }
        field(spot.seed, spot.radius_m, self.hamlet(&spot).own(d))
    }

    /// The lamps of the country at a place ([`Self::countryside`]), as spots
    /// of light: near by a village's own streets shine.
    fn strewn(&self, d: DVec3, height: f64, finest: f32) -> Vec3 {
        let radius = self.land.radius_m();
        let mut spots = 0.0;
        for kind in [0, 1] {
            let even = run_together(kind, finest);
            if even < 1.0 && finest >= HAMLET_M {
                if let Some(s) = self.spot(kind, d) {
                    let off = s.direction.distance(d) * radius;
                    spots += lamp_spot(off, s.radius_m, finest) * (1.0 - even);
                }
            }
            if even > 0.0 && (0.0..2200.0).contains(&height) {
                // Wider than the cells one sees only how many there are.
                let rim = [900.0f32, 200.0][kind];
                let share = (rim / SIDE_M[kind] as f32).powf(1.1) * 1.3;
                spots += self.lively(d, height) as f32 * share * 0.6 * even;
            }
        }
        // Lit where people live, and hardly seen from near by.
        let seen = smoothstep(25.0, 110.0, finest);
        let wide = 200.0 + finest * 0.7;
        let mut road = 0.0;
        if seen > 0.0 && finest < 9000.0 {
            if let Some(r) = self.road(d, f64::from(wide) * 2.0) {
                let line = (-(r.off_m as f32 / wide).powi(2)).exp();
                let busy = smoothstep(0.05, 0.5, self.lively(d, height) as f32);
                road = line * (200.0 / wide).powf(0.75) * (0.25 + 0.75 * busy) * seen;
            }
        }
        Vec3::new(1.0, 0.62, 0.30) * spots * 0.8 + Vec3::new(1.0, 0.56, 0.24) * road * 0.3
    }

    pub fn sites(&self) -> impl Iterator<Item = &CitySite> {
        self.sites.iter().map(|s| &s.at)
    }

    /// The planned city of a site. Plans it if nobody has yet, which takes a
    /// second or so for a large one.
    pub fn city(&self, site: usize) -> Option<&City> {
        self.sites.get(site).map(|s| s.city())
    }

    /// The cities near a place with the place in their own metres, seen in
    /// spots `finest` metres wide.
    fn near(&self, d: DVec3, finest: f32) -> impl Iterator<Item = (Held<'_>, Vec2)> {
        // One town and one village at most, and only from near enough.
        let small = (0..2).filter_map(move |kind| {
            if self.country <= 0.0 || finest >= HAMLET_M {
                return None;
            }
            let spot = self.spot(kind, d)?;
            let reach = f64::from(spot.radius_m * 1.9 + [1050.0, 45.0][kind] + finest * 2.0);
            if spot.direction.distance(d) * self.land.radius_m() > reach {
                return None;
            }
            let s = self.hamlet(&spot);
            let p = s.own(d);
            Some((Held::Small(s), p))
        });
        let here = self.cells.get(&cell(d)).map_or(&[][..], Vec::as_slice);
        let large = here.iter().filter_map(move |&i| {
            let s = &self.sites[usize::from(i)];
            let reach = f64::from(s.radius() * 1.6 + 7500.0 + 3.0 * finest) / s.chart.radius_m();
            let apart = s.chart.anchor().distance_squared(d);
            (apart < reach * reach).then(|| (Held::City(s), s.own(d)))
        });
        large.chain(small)
    }

    /// The city whose ground a place is, and the place in its own metres.
    fn town(&self, d: DVec3) -> Option<(Held<'_>, Vec2, f32)> {
        self.near(d, 0.0)
            .map(|(s, p)| {
                let share = s.level_share(p);
                (s, p, share)
            })
            .filter(|t| t.2 > 0.0)
            .max_by(|a, b| a.2.total_cmp(&b.2))
    }

    /// The land's own ground, with the rivers cut that run down to the cities
    /// by the sea.
    fn wild_height(&self, d: DVec3, finest_m: f32) -> f64 {
        let mut h = self.land.height(d, finest_m);
        if h > 0.0 && finest_m < 70.0 {
            let radius = self.land.radius_m();
            for &i in self.cells.get(&cell(d)).into_iter().flatten() {
                let s = &self.sites[usize::from(i)];
                let reach = (f64::from(s.radius()) + 7500.0) * 1.6 / radius;
                if s.chart.anchor().distance_squared(d) > reach * reach {
                    continue;
                }
                let p = s.own(d);
                if let Some(floor) = s.sketch.valley(p).filter(|_| s.at.level_m == 0.0) {
                    h = h.min(f64::from(floor));
                }
            }
        }
        h
    }

    /// The ground with the cities' own, and without a road.
    fn settled_height(&self, d: DVec3, finest_m: f32) -> f64 {
        let wild = self.wild_height(d, finest_m);
        let Some((s, p, share)) = self.town(d) else {
            return wild;
        };
        let plan = match finest_m < PLAN_M {
            true => s.city().plan_of(),
            false => &s.sketch,
        };
        let mut own = plan.land_height(p);
        if finest_m > 70.0 && s.sketch.to_coast(p) > 0.0 {
            // A river narrower than a texel would show as a row of ponds.
            own = own.max(2.8);
        }
        wild + (f64::from(own) + s.at.level_m - wild) * f64::from(share)
    }

    fn cover_of_towns(&self, at: &GroundAt) -> Cover {
        let mut out = match self.has_sea() && at.height < 0.0 {
            true => self.land.cover(at),
            false => self.land.cover(&self.untouched(at)),
        };
        for (s, p) in self.near(at.direction, at.finest_m) {
            let share = s.sketch.built(p, at.finest_m, 1.0, 1.0);
            if share < 0.01 || (self.has_sea() && at.height < 0.0) {
                continue;
            }
            let spec = &s.at.spec;
            let old = spec.old_m > 0.0 && p.distance(s.sketch.old_middle()) < spec.old_m;
            let core = 1.0 - smoothstep(spec.core_m * 0.7, spec.core_m * 1.3, p.length());
            let (color, much) = if old {
                (Vec3::new(0.30, 0.15, 0.10), 0.85)
            } else {
                let homes = Vec3::new(0.27, 0.27, 0.24);
                (
                    homes.lerp(Vec3::new(0.40, 0.39, 0.37), core),
                    0.55 + 0.3 * core,
                )
            };
            let (color, much) = if at.finest_m < PLAN_M {
                match s.city().plan_of().ground(p) {
                    CityGround::Lane => (Vec3::splat(0.13), 1.0),
                    CityGround::Street | CityGround::Paved => (Vec3::new(0.34, 0.32, 0.29), 1.0),
                    CityGround::Land => (color, 0.0),
                    _ => (color, 0.35),
                }
            } else {
                (color, much)
            };
            out.color = out.color.lerp(color, much * share);
            out.roughness += (0.8 - out.roughness) * share;
        }
        out
    }

    /// A place as the land itself would have it, without the city's cuts and
    /// banks: for its colours.
    fn untouched(&self, at: &GroundAt) -> GroundAt {
        if self.town(at.direction).is_none_or(|t| t.2 < 0.02) {
            return *at;
        }
        GroundAt {
            height: (self.land.height(at.direction, at.finest_m) as f32).max(at.height.max(6.0)),
            slope: at.slope.min(0.02),
            ..*at
        }
    }

    /// Whether a place is a city's own ground (its streets, yards, parks and
    /// waters), a road or a village's field, where nothing grows but what [`Self::plants_in`] plants.
    pub fn is_city(&self, direction: DVec3) -> bool {
        self.town(direction).is_some_and(|(s, p, _)| {
            s.sketch.share(p) > 0.0 && s.city().plan_of().ground(p) != CityGround::Land
        }) || self.road(direction, VERGE_M + 1.5).is_some()
            || self.field(direction).is_some_and(|f| f != Field::Edge)
    }

    /// The top of the highest building within `near` metres of a place, in
    /// metres above the planet's radius: what a ship would come down on. Only
    /// of cities and villages that are planned already, as [`GlobeCities`]
    /// plans all that are in sight, so that asking never waits.
    pub fn roof(&self, direction: DVec3, near: f32) -> Option<f64> {
        let tops = self.near(direction.normalize(), 0.0).filter_map(|(s, p)| {
            let top = s.city.get()?.plan_of().roof(p, near)?;
            Some(s.at.level_m + f64::from(top))
        });
        tops.max_by(f64::total_cmp)
    }

    /// How much of the land's own growth is left at a place.
    fn grown(&self, at: &GroundAt) -> f32 {
        if at.finest_m < PLAN_M {
            // A road is narrower than these spots: its trees are left away one
            // by one.
            let town = self.town(at.direction).is_some_and(|(s, p, _)| {
                s.sketch.share(p) > 0.0 && s.city().plan_of().ground(p) != CityGround::Land
            });
            let field = || self.field(at.direction).is_some_and(|f| f != Field::Edge);
            return f32::from(u8::from(!town && !field())) * (1.0 - self.road_share(at));
        }
        self.town(at.direction).map_or(1.0, |(s, p, _)| {
            1.0 - s.sketch.built(p, at.finest_m, 1.0, 1.0)
        })
    }

    /// What grows in the cities between two corners `(x, z)` of a chart, in
    /// that chart's metres.
    pub fn plants_in(&self, chart: &Chart, lo: Vec2, hi: Vec2) -> Vec<Plant> {
        let mid = (lo + hi) * 0.5;
        let middle = chart.direction(f64::from(mid.x), f64::from(mid.y));
        let reach = (hi - lo).length() * 0.5 + 2.0;
        let mut out = Vec::new();
        for (s, p) in self.near(middle, reach) {
            if p.length() > s.radius() * 1.3 + 600.0 + reach {
                continue;
            }
            let on = stand(&s, chart);
            let frame = flat::Frame::new(on.position, on.yaw_degrees);
            let (a, b) = (p - Vec2::splat(reach), p + Vec2::splat(reach));
            for plant in s.city().plan_of().plants_in(a, b) {
                let q = Vec2::from(frame.to_world(plant.at));
                if q.cmpge(lo).all() && q.cmplt(hi).all() {
                    out.push(Plant {
                        at: Vec3::new(q.x, plant.at.y + on.position.y, q.y),
                        yaw_deg: plant.yaw_deg + on.yaw_degrees,
                        ..*plant
                    });
                }
            }
        }
        out
    }
}

/// Where a city's own metres lie on a chart.
fn stand(s: &Site, chart: &Chart) -> Place {
    let on = |x: f64, z: f64| chart.from_planet(s.chart.to_planet(DVec3::new(x, s.at.level_m, z)));
    let (o, ahead) = (on(0.0, 0.0), on(0.0, 200.0));
    Place::new(o.x as f32, o.y as f32, o.z as f32)
        .with_yaw_deg(flat::yaw_to([o.x, o.y, o.z], [ahead.x, ahead.y, ahead.z]) as f32)
}

impl GlobeGenerator for SettledGlobe {
    fn radius_m(&self) -> f64 {
        self.land.radius_m()
    }

    fn height(&self, d: DVec3, finest_m: f32) -> f64 {
        let own = self.settled_height(d, finest_m);
        if finest_m > 40.0 {
            return own;
        }
        let Some(road) = self.road(d, 42.0) else {
            return own;
        };
        // In a city its own streets go on.
        let wild = 1.0 - self.town(d).map_or(0.0, |t| t.2);
        if wild <= 0.0 {
            return own;
        }
        // Level from side to side, over short dips, and on a dam over water.
        let by = (road.ahead - road.on) * 0.2;
        let even = [road.on - by, road.on, road.on + by].map(|p| self.settled_height(p, 60.0));
        let level = (even[0] * 0.25 + even[1] * 0.5 + even[2] * 0.25).max(3.2);
        let bank = (6.0 + (own - level).abs() * 1.8).min(34.0);
        let share = 1.0 - smoothstep(VERGE_M as f32, (VERGE_M + bank) as f32, road.off_m as f32);
        own + (level - own) * f64::from(share) * f64::from(wild)
    }

    fn cover(&self, at: &GroundAt) -> Cover {
        let mut out = self.cover_of_towns(at);
        if at.finest_m < 120.0 && at.slope < 0.25 {
            let share = 1.0 - self.town(at.direction).map_or(0.0, |t| t.2 * 0.5);
            let crop = match self.field(at.direction) {
                Some(Field::Ploughed) => Some((Vec3::new(0.13, 0.085, 0.055), 0.85)),
                Some(Field::Corn) => Some((Vec3::new(0.36, 0.28, 0.10), 0.75)),
                Some(Field::Clover) => Some((Vec3::new(0.07, 0.15, 0.035), 0.7)),
                Some(Field::Meadow) => Some((Vec3::new(0.13, 0.20, 0.05), 0.5)),
                Some(Field::Edge) => Some((Vec3::new(0.04, 0.075, 0.02), 0.6)),
                None => None,
            };
            if let Some((color, much)) = crop {
                out.color = out.color.lerp(color, much * share);
            }
        }
        // A thin line from above.
        let wide = VERGE_M as f32 + at.finest_m * 0.5;
        if at.finest_m < 90.0 && (at.height > 0.0 || !self.has_sea()) {
            if let Some(r) = self.road(at.direction, f64::from(wide)) {
                let open = 1.0 - self.town(at.direction).map_or(0.0, |t| t.2);
                let share = (VERGE_M as f32 / wide).sqrt() * open * 0.9;
                let off = r.off_m as f32 / wide;
                let share = share * (1.0 - smoothstep(0.6, 1.0, off));
                out.color = out.color.lerp(Vec3::new(0.20, 0.19, 0.175), share);
                out.roughness += (0.8 - out.roughness) * share;
            }
        }
        out
    }

    fn lights(&self, at: &GroundAt) -> Vec3 {
        let mut sum = Vec3::ZERO;
        if self.country > 0.0 && !(self.has_sea() && at.height < 0.0) {
            sum = self.strewn(at.direction, f64::from(at.height), at.finest_m);
        }
        for (s, p) in self.near(at.direction, at.finest_m) {
            if !(self.has_sea() && at.height < 0.0) {
                sum += s
                    .sketch
                    .glow(p, at.finest_m, || s.city().plan_of().ground(p));
            }
        }
        sum * self.light
    }

    fn has_lights(&self) -> bool {
        true
    }

    fn highest_m(&self) -> f32 {
        self.land.highest_m()
    }

    fn has_sea(&self) -> bool {
        self.land.has_sea()
    }

    fn water(&self, d: DVec3, finest_m: f32) -> Option<InlandWater> {
        let Some((s, p, share)) = self.town(d) else {
            return self.land.water(d, finest_m);
        };
        // By the sea its river is the sea's own water.
        let river = s.at.spec.river_m;
        let inland = s.at.level_m > 0.0 && river > 0.0 && share > 0.5;
        (inland && finest_m < 70.0 && s.sketch.height(p) < 0.0).then_some(InlandWater {
            level: s.at.level_m as f32,
            width_m: river,
            share: 1.0,
        })
    }

    fn has_inland_water(&self) -> bool {
        self.land.has_inland_water()
            || (self.sites.iter()).any(|s| s.at.level_m > 0.0 && s.at.spec.river_m > 0.0)
    }

    fn inland_color(&self, d: DVec3) -> Vec3 {
        self.land.inland_color(d)
    }

    fn cliff_face(&self, at: &GroundAt) -> Option<crate::landform::CliffFace> {
        match self.town(at.direction) {
            Some(_) => None,
            None => self.land.cliff_face(at),
        }
    }

    fn wild(&self, at: &GroundAt) -> f32 {
        let field = match self.field(at.direction) {
            // Clover stands high and in flower; the rest is mown.
            Some(Field::Clover) => return 0.9 * (1.0 - self.road_share(at)),
            Some(Field::Edge) | None => 1.0,
            Some(_) => 0.0,
        };
        self.land.wild(at) * self.grown(at) * field
    }

    fn green(&self, at: &GroundAt) -> f32 {
        let mut wild = match self.field(at.direction) {
            Some(Field::Ploughed) => 0.0,
            Some(Field::Corn) => 0.12,
            Some(Field::Clover) => 1.0,
            _ => self.land.green(at),
        };
        if at.finest_m < 20.0 {
            if let Some(r) = self.road(at.direction, VERGE_M) {
                wild *= 1.0 - self.drive(&r);
            }
        }
        let Some((s, p, _)) = self.town(at.direction) else {
            return wild;
        };
        match s.city().plan_of().ground(p) {
            CityGround::Green => 0.75,
            CityGround::Land => wild,
            _ => 0.0,
        }
    }

    fn canopy(&self, at: &GroundAt) -> f32 {
        // From farther off the trees of its parks and yards are a green of
        // their own; near by they stand there one by one.
        let town = self
            .town(at.direction)
            .filter(|_| (4.0..PLAN_M).contains(&at.finest_m));
        if let Some((s, p, _)) = town {
            if s.city().plan_of().ground(p) == CityGround::Green {
                return 0.4;
            }
        }
        self.land.canopy(at) * self.grown(at)
    }

    fn has_clouds(&self) -> bool {
        self.land.has_clouds()
    }

    fn clouds(&self, d: DVec3, finest_m: f32) -> f32 {
        self.land.clouds(d, finest_m)
    }

    fn paint(&self, at: &GroundAt) -> [f32; MAX_GROUND_LAYERS] {
        let one = |set: usize| std::array::from_fn(|i| f32::from(u8::from(i == set)));
        // The road with soft edges: the paint lies on a coarse grid.
        let on_land = |mut own: [f32; MAX_GROUND_LAYERS]| {
            match self.field(at.direction) {
                Some(Field::Ploughed) => own = one(self.paint.bed),
                // Ripe or cut: pale straw over earth.
                Some(Field::Corn) => {
                    own = [0.0; MAX_GROUND_LAYERS];
                    own[self.paint.path] += 0.5;
                    own[self.paint.green] += 0.35;
                    own[self.paint.bed] += 0.15;
                }
                Some(Field::Clover | Field::Meadow) => own = one(self.paint.green),
                _ => {}
            }
            if let Some(r) = self.road(at.direction, VERGE_M) {
                let share = self.drive(&r);
                own.iter_mut().for_each(|w| *w *= 1.0 - share);
                own[self.paint.lane] += share;
            }
            own
        };
        let Some((s, p, _)) = self.town(at.direction) else {
            return on_land(self.land.paint(at));
        };
        let set = match s.city().plan_of().ground(p) {
            CityGround::Street | CityGround::Paved => self.paint.street,
            CityGround::Lane => self.paint.lane,
            CityGround::Path => self.paint.path,
            CityGround::Bed => self.paint.bed,
            CityGround::Green => self.paint.green,
            CityGround::Land => return on_land(self.land.paint(&self.untouched(at))),
        };
        one(set)
    }
}

/// How a place lies: the heading at which the sea is ahead along +X and how
/// far it is, where there is one; its level.
type Lie = (Option<(f64, f32)>, f64);

/// How good a place is for a city to stand on, and how it lies there; `None`
/// where a part of it would be drowned or the land is too steep.
fn lie(land: &dyn GlobeGenerator, direction: DVec3) -> Option<(f32, Lie)> {
    let radius = land.radius_m();
    let mut best: Option<(f32, Lie)> = None;
    for k in 0..8 {
        let heading = f64::from(k) * 45.0;
        let chart = Chart::new(radius, direction, heading);
        let high = |x: f64, z: f64| land.height(chart.direction(x, z), 200.0);
        let round: Vec<f64> = [(0.0, 0.0), (-2500.0, 0.0), (0.0, 2500.0), (0.0, -2500.0)]
            .iter()
            .map(|p| high(p.0, p.1))
            .collect();
        let (lo, hi) = (round.iter()).fold((f64::MAX, f64::MIN), |a, v| (a.0.min(*v), a.1.max(*v)));
        if lo < 1.0 {
            continue;
        }
        let rough = ((hi - lo) / 160.0) as f32;
        // How far the sea is along +X.
        let sea = land
            .has_sea()
            .then(|| (4..14).map(|i| f64::from(i) * 300.0));
        let sea = sea
            .and_then(|mut all| all.find(|x| high(*x, 0.0) < 0.0 && high(*x + 1500.0, 0.0) < 0.0));
        let score = 1.0 - rough + if sea.is_some() && hi < 90.0 { 0.6 } else { 0.0 };
        if rough < 1.0 && best.as_ref().is_none_or(|b| score > b.0) {
            let coast = sea.filter(|_| hi < 90.0).map(|x| (heading, x as f32));
            best = Some((score, (coast, lo + (hi - lo) * 0.35)));
        }
    }
    best
}

/// Cities that have their place on the planet already: each stands on the best
/// ground within `reach_m` of where it is wanted, the nearer the better, level
/// and clear of the sea, of rivers and of lakes. Its coast is set here. `None`
/// for one that finds no such ground. Nothing keeps two of them apart.
pub fn sites_at(
    land: &dyn GlobeGenerator,
    reach_m: f64,
    wanted: &[(DVec3, CitySpec)],
) -> Vec<Option<CitySite>> {
    let radius = land.radius_m();
    let place = |(wish, spec): &(DVec3, CitySpec)| {
        let map = Chart::new(radius, wish.normalize(), 0.0);
        let wide = f64::from(spec.radius_m);
        let dry = |d: DVec3| {
            let about = Chart::new(radius, d, 0.0);
            let free = |p: (f64, f64)| {
                let there = about.direction(p.0 * wide, p.1 * wide);
                land.water(there, 300.0).is_none()
            };
            let round = (0..8).map(|k| (f64::from(k) * std::f64::consts::FRAC_PI_4).sin_cos());
            free((0.0, 0.0)) && round.flat_map(|p| [p, (p.0 * 0.5, p.1 * 0.5)]).all(free)
        };
        let steps = (reach_m / 1_500.0).ceil() as i32;
        let tries = (-steps..=steps).flat_map(|x| (-steps..=steps).map(move |z| (x, z)));
        let mut all: Vec<(f64, DVec3)> = tries
            .map(|(x, z)| (f64::from(x) * 1_500.0, f64::from(z) * 1_500.0))
            .filter(|p| p.0.hypot(p.1) <= reach_m)
            .map(|p| (p.0.hypot(p.1) / reach_m, map.direction(p.0, p.1)))
            .collect();
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut best: Option<(f32, DVec3, Lie)> = None;
        for (far, d) in all {
            // No ground is better than 1.6: nothing farther out can win.
            if best.as_ref().is_some_and(|b| b.0 >= 1.6 - far as f32) {
                break;
            }
            let Some((score, how)) = lie(land, d) else {
                continue;
            };
            let score = score - far as f32;
            if best.as_ref().is_none_or(|b| score > b.0) && dry(d) {
                best = Some((score, d, how));
            }
        }
        let (_, direction, (coast, level)) = best?;
        let turned = SplitMix64::new(u64::from(spec.seed)).range(0.0, 360.0);
        Some(stands(direction, coast, level, spec.clone(), turned))
    };
    shared_out(|| wanted.par_iter().map(place).collect())
}

/// A city on its ground: by the sea as the coast runs, else `turned` at will.
fn stands(
    direction: DVec3,
    coast: Option<(f64, f32)>,
    level: f64,
    mut spec: CitySpec,
    turned: f32,
) -> CitySite {
    spec.coast_m = coast.map(|c| c.1);
    let (heading_deg, level_m) = match coast {
        Some((heading, _)) => (heading, 0.0),
        None => (f64::from(turned), (level - 9.0).max(0.5)),
    };
    CitySite {
        direction,
        heading_deg,
        level_m,
        spec,
    }
}

/// Looks for places people would settle: level, neither drowned nor high up,
/// by the sea where there is one, and far enough apart. `many` of them at
/// most, the largest first. `like` says what a city there is like, given how
/// good the place is (1 the best, towards 0) and a seed of its own; its
/// coast is set here. `suits` turns places down (too cold, too dry).
pub fn find_sites(
    land: &dyn GlobeGenerator,
    seed: u64,
    many: usize,
    suits: impl Fn(&GroundAt) -> bool + Sync,
    like: impl Fn(f32, u32) -> CitySpec,
) -> Vec<CitySite> {
    let radius = land.radius_m();
    let mut rng = SplitMix64::new(seed ^ 0x517E5);
    let tries: Vec<(DVec3, f32)> = (0..many * 60)
        .map(|_| {
            let y = f64::from(rng.range(-1.0, 1.0));
            let (sin, cos) = f64::from(rng.range(0.0, std::f32::consts::TAU)).sin_cos();
            let r = (1.0 - y * y).sqrt();
            (DVec3::new(r * cos, y, r * sin), rng.range(0.0, 0.35))
        })
        .collect();
    let look = |&(direction, luck): &(DVec3, f32)| {
        let h = land.height(direction, 400.0);
        if !(4.0..900.0).contains(&h) {
            return None;
        }
        let at = GroundAt {
            direction,
            height: h as f32,
            slope: 0.0,
            finest_m: 400.0,
        };
        if !suits(&at) {
            return None;
        }
        lie(land, direction).map(|(score, lie)| (score + luck, direction, lie))
    };
    let mut found: Vec<(f32, DVec3, Lie)> =
        shared_out(|| tries.par_iter().filter_map(look).collect());
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    let apart = (14_000.0 / radius).cos();
    let mut out: Vec<CitySite> = Vec::new();
    for (_, direction, (coast, level)) in found {
        if out.len() >= many {
            break;
        }
        if out.iter().any(|s| s.direction.dot(direction) > apart) {
            continue;
        }
        let good = 1.0 - out.len() as f32 / many as f32;
        let spec = like(good, rng.next_u64() as u32);
        // (Drawn only where it counts, or every seed's cities would change.)
        let turned = if coast.is_some() {
            0.0
        } else {
            rng.range(0.0, 360.0)
        };
        out.push(stands(direction, coast, level, spec, turned));
    }
    out
}

/// One plan may be made twice when it was forgotten between.
fn same(a: &Site, b: &Site) -> bool {
    a.at.direction == b.at.direction && a.at.spec.seed == b.at.spec.seed
}

struct Near {
    site: Arc<Site>,
    city: City,
    id: EntityId,
    /// Where it stands on the map in use, while land is laid.
    place: Option<Place>,
}

/// Builds the cities of a [`SettledGlobe`] that the eye comes near, and takes
/// them away again behind it.
pub struct GlobeCities {
    land: Arc<SettledGlobe>,
    settings: PieceSettings,
    look: Option<CityLook>,
    near: Vec<Near>,
    plans: Vec<(Arc<Site>, Job<()>)>,
    night: f32,
    /// The towns and villages about, and where that was asked.
    small: (DVec3, Vec<Arc<Site>>),
    fleet: Option<Fleet>,
    /// The game's people, and the city they walk in now.
    people: Option<(CityPeople, Option<Arc<Site>>)>,
}

impl GlobeCities {
    /// From this far off a city stands there in the round; from farther away
    /// it is a picture on the ground.
    pub const SEEN_M: f64 = 45_000.0;

    pub fn new(land: Arc<SettledGlobe>, settings: PieceSettings) -> Self {
        Self {
            land,
            settings,
            look: None,
            near: Vec::new(),
            plans: Vec::new(),
            night: -1.0,
            small: (DVec3::ZERO, Vec::new()),
            fleet: None,
            people: None,
        }
    }

    /// Who walks in the streets: the game's own crowds, shown by
    /// [`Self::live`] in the city the eye is in.
    pub fn with_people(mut self, people: CityPeople) -> Self {
        self.people = Some((people, None));
        self
    }

    /// Traffic over the streets of every city in sight, and people on the
    /// pavements about the eye. Call it each frame after [`Self::follow`] with
    /// the time in seconds. `busy`: 1 is a pleasant afternoon, 0.3 the night.
    pub fn live(&mut self, world: &mut World, time: f32, busy: f32) -> EngineResult<()> {
        let eye = world.camera().eye();
        let here: Vec<(&Near, Place)> = (self.near.iter())
            .filter_map(|n| n.place.map(|p| (n, p)))
            .collect();
        if self.fleet.is_none() && !here.is_empty() {
            self.fleet = Some(Fleet::new(world)?);
        }
        if let Some(fleet) = &self.fleet {
            let mut places = Fleet::nobody();
            for (n, p) in &here {
                if let Some(r) = n.site.routes.get() {
                    let when = (time, f32::INFINITY);
                    r.gather(n.city.plan_of(), &(*p).into(), eye, when, &mut places);
                }
            }
            fleet.show(world, places)?;
        }
        let Some((people, walked)) = &mut self.people else {
            return Ok(());
        };
        let out = |n: &Near, p: Place| Stand::from(p).on_plan(eye).length() - n.site.radius();
        let now = here
            .into_iter()
            .min_by(|a, b| out(a.0, a.1).total_cmp(&out(b.0, b.1)));
        let changed = match (&now, &walked) {
            (Some((n, _)), Some(w)) => !same(&n.site, w),
            (a, b) => a.is_some() != b.is_some(),
        };
        if changed {
            people.leave(world);
            *walked = now.as_ref().map(|(n, _)| n.site.clone());
        }
        if let Some((n, p)) = now {
            people.set_place(p);
            people.update(world, n.city.plan_of(), time, busy)?;
        }
        Ok(())
    }

    /// Call it each frame after [`GlobeGround::follow`], with what that
    /// answered. `night`: 0 by day, 1 with every lamp on.
    pub fn follow(
        &mut self,
        world: &mut World,
        ground: &GlobeGround,
        now: &Followed,
        night: f32,
    ) -> EngineResult<()> {
        let eye = now.chart.to_planet(now.eye.as_dvec3());
        let (radius, up) = (self.land.radius_m(), eye.normalize());
        let far = |s: &Site| (s.at.direction.normalize() * radius).distance(eye);
        let seen = |s: &Site| match () {
            () if s.sketch.is_village() => HAMLETS_SEEN_M[1],
            () if s.small => HAMLETS_SEEN_M[0],
            () => Self::SEEN_M,
        };
        if self.small.0.distance(up) * radius > 400.0 {
            let low = eye.length() - radius < HAMLETS_SEEN_M[0] + 3000.0;
            let about = low.then(|| self.land.hamlets_near(up, HAMLETS_SEEN_M));
            self.small = (up, about.unwrap_or_default());
        }
        let mut ids: Vec<Arc<Site>> = (self.land.cells.get(&cell(up)).into_iter().flatten())
            .map(|&i| self.land.sites[usize::from(i)].clone())
            .chain(self.small.1.iter().cloned())
            .collect();
        ids.retain(|s| far(s) < seen(s));
        // A little later than they came, so that none flickers at the edge.
        let mut left = Vec::new();
        for n in std::mem::take(&mut self.near) {
            if far(&n.site) < seen(&n.site) * 1.2 {
                left.push(n);
            } else {
                n.city.light_streets(world, 0)?;
                world.despawn(n.id);
            }
        }
        self.near = left;
        for site in ids {
            if self.near.iter().any(|n| same(&n.site, &site)) {
                continue;
            }
            // The land may have asked for its plan before: then its ways are
            // still to be made.
            let made = site.city.get().filter(|_| site.routes.get().is_some());
            let Some(city) = made.cloned() else {
                if self.plans.iter().all(|p| !same(&p.0, &site)) {
                    let plan = site.clone();
                    let job = Job::start("city plan", move || {
                        plan.city();
                        plan.routes();
                    })?;
                    self.plans.push((site, job));
                }
                continue;
            };
            let look = match &self.look {
                Some(l) => l.clone(),
                None => self.look.insert(CityLook::add(world)?).clone(),
            };
            let id = city.spawn_with(world, look, self.settings)?;
            self.night = -1.0;
            self.near.push(Near {
                site,
                city,
                id,
                place: None,
            });
        }
        self.plans.retain(|(site, _)| site.routes.get().is_none());
        for n in &mut self.near {
            let s = &n.site;
            let place = if ground.is_laid() {
                let p = stand(s, &now.chart);
                n.place = Some(p);
                p
            } else {
                // No bent land: where it is on the round planet.
                n.place = None;
                let Some(globe) = world.globe_place() else {
                    continue;
                };
                let at = globe.to_world(s.chart.to_planet(DVec3::Y * s.at.level_m));
                let turn = globe.turn * s.chart.turn_at(DVec3::ZERO);
                Place::new(at.x as f32, at.y as f32, at.z as f32).with_rotation(turn.as_quat())
            };
            n.city.set_place(world, place)?;
        }
        if let Some(look) = self.look.as_ref().filter(|_| self.night != night) {
            look.set_night(world, night)?;
            self.night = night;
        }
        for n in &self.near {
            let most = if night > 0.0 && n.place.is_some() {
                40
            } else {
                0
            };
            n.city.light_streets(world, most)?;
        }
        Ok(())
    }

    /// Takes all of them out of the world: the eye has left the planet. The
    /// next [`Self::follow`] brings them back.
    pub fn leave(&mut self, world: &mut World) -> EngineResult<()> {
        for n in self.near.drain(..) {
            n.city.light_streets(world, 0)?;
            world.despawn(n.id);
        }
        if let Some(fleet) = &self.fleet {
            fleet.show(world, Fleet::nobody())?;
        }
        if let Some((people, walked)) = &mut self.people {
            people.leave(world);
            *walked = None;
        }
        Ok(())
    }

    /// The cities, towns and villages that stand there now: the site, its plan, and
    /// where its own metres lie in the world
    /// ([`super::CityTraffic::set_place`], [`super::CityPeople::set_place`]). None
    /// of them while the eye is too high for land to be laid.
    pub fn standing(&self) -> impl Iterator<Item = (&CitySite, &City, Place)> {
        (self.near.iter()).filter_map(|n| n.place.map(|p| (&n.site.at, &n.city, p)))
    }

    /// Plans what is near and waits for it: for a start on the ground.
    pub fn prepare(
        &mut self,
        world: &mut World,
        ground: &GlobeGround,
        now: &Followed,
        night: f32,
    ) -> EngineResult<()> {
        self.follow(world, ground, now, night)?;
        for (site, _) in &self.plans {
            site.city();
            site.routes();
        }
        self.follow(world, ground, now, night)?;
        for n in &self.near {
            world.prepare_pieces(n.id, 60.0);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::globe::LivingGlobe;

    const PAINT: CityPaint = CityPaint {
        street: 8,
        lane: 9,
        path: 10,
        bed: 1,
        green: 0,
    };

    fn planet(many: usize) -> SettledGlobe {
        let land = Arc::new(LivingGlobe::new(11));
        let like = |_, seed| CitySpec {
            seed,
            radius_m: 700.0,
            core_m: 150.0,
            old_m: 0.0,
            river_m: 0.0,
            ..CitySpec::default()
        };
        let sites = find_sites(&*land, 5, many, |_| true, like);
        SettledGlobe::new(land, sites, PAINT)
    }

    #[test]
    fn cities_stand_dry_and_apart_and_shine_however_far_one_looks_from() {
        let g = planet(12);
        assert!(g.sites().count() >= 8, "{}", g.sites().count());
        for s in g.sites() {
            assert!(g.land.height(s.direction, 0.0) > 0.0);
            let at = |finest_m| GroundAt {
                direction: s.direction,
                height: 20.0,
                slope: 0.0,
                finest_m,
            };
            let (near, far) = (g.lights(&at(300.0)).x, g.lights(&at(60_000.0)).x);
            assert!(near > 0.5 && far > 0.02 && far < near * 0.5, "{near} {far}");
        }
    }

    #[test]
    #[ignore = "full"]
    fn the_country_between_cities_has_villages_where_its_lights_are() {
        // Two cities an hour's drive apart.
        let land = Arc::new(LivingGlobe::new(11));
        let one = planet(12).sites().next().cloned().expect("a site");
        let there = Chart::new(land.radius_m(), one.direction, 0.0).direction(60_000.0, 0.0);
        let two = CitySite {
            direction: there,
            ..one.clone()
        };
        let g = SettledGlobe::new(land, vec![one.clone(), two], PAINT).countryside(1.0);
        let all = g.villages_near(one.direction, 28_000.0);
        assert!(!all.is_empty());
        for s in all.iter().take(4) {
            let d = s.direction;
            let (near, far) = (g.strewn(d, 20.0, 400.0).x, g.strewn(d, 20.0, 30_000.0).x);
            assert!(near > 0.1 && far > 0.0, "{near} {far}");
            assert!(g.is_city(d));
            // It lies level, and dry.
            let chart = Chart::new(g.radius_m(), d, s.heading_deg);
            let high = |x: f64| g.height(chart.direction(x, 0.0), 10.0);
            let r = f64::from(s.spec.radius_m) * 0.6;
            assert!(high(0.0) > 2.0 && (high(-r) - high(r)).abs() < 6.0);
        }
    }

    #[test]
    #[ignore = "full"]
    fn a_city_stands_near_where_it_is_wanted_on_dry_level_ground() {
        let land = LivingGlobe::new(11);
        let like = |_: f32, seed: u32| CitySpec {
            seed,
            ..CitySpec::default()
        };
        // Each wanted some kilometres beside good ground.
        let wanted: Vec<_> = find_sites(&land, 5, 12, |_| true, like)
            .into_iter()
            .map(|s| {
                let about = Chart::new(land.radius_m(), s.direction, 0.0);
                (about.direction(5_000.0, 2_000.0), s.spec)
            })
            .collect();
        let found = sites_at(&land, 12_000.0, &wanted);
        for (site, (wish, _)) in found.iter().zip(&wanted) {
            let site = site.as_ref().expect("good ground is near");
            assert!(site.direction.distance(*wish) * land.radius_m() < 12_100.0);
            assert!(land.height(site.direction, 200.0) > 1.0);
        }
    }

    #[test]
    #[ignore = "full"]
    fn the_country_leaves_a_kept_place_alone_and_a_roof_is_told_once_it_is_planned() {
        let land = Arc::new(LivingGlobe::new(11));
        let one = planet(12).sites().next().cloned().expect("a site");
        let on = |x: f64| Chart::new(land.radius_m(), one.direction, 0.0).direction(x, 0.0);
        let sites = |x| {
            let direction = on(x);
            vec![
                one.clone(),
                CitySite {
                    direction,
                    ..one.clone()
                },
            ]
        };
        let open = SettledGlobe::new(land.clone(), sites(60_000.0), PAINT).countryside(1.0);
        let v = open.villages_near(one.direction, 28_000.0)[0].clone();
        let kept = SettledGlobe::new(land.clone(), sites(60_000.0), PAINT)
            .keep_out(vec![(v.direction, 3000.0)])
            .countryside(1.0);
        assert!(open.is_city(v.direction) && !kept.is_city(v.direction));
        let far = |s: &CitySite| s.direction.distance(v.direction) * land.radius_m();
        let all = kept.villages_near(one.direction, 28_000.0);
        assert!(!all.is_empty() && all.iter().all(|s| far(s) > 3000.0));
        // A road whose way leads through such a place is not there.
        let barred = SettledGlobe::new(land.clone(), sites(60_000.0), PAINT)
            .keep_out(vec![(on(30_000.0), 3000.0)])
            .countryside(1.0);
        assert!(!open.roads.is_empty() && barred.roads.is_empty());

        assert!(open.roof(one.direction, 200.0).is_none());
        let plan = open.city(0).expect("the first city").plan_of().clone();
        let top = open
            .roof(one.direction, 200.0)
            .expect("houses about the middle");
        assert!(top > one.level_m + 5.0 && top <= one.level_m + f64::from(plan.top()) + 1.0);
    }

    #[test]
    fn a_city_lies_level_and_its_rim_joins_the_land() {
        let g = planet(3);
        let s = &g.sites[0];
        let high = |x: f64| {
            let d = s.chart.direction(-x, 0.0);
            (g.height(d, 40.0), g.land.height(d, 40.0))
        };
        assert!((high(0.0).0 - high(300.0).0).abs() < 12.0);
        let out = high(f64::from(700.0 + 150.0 + RUN_OUT_M) + 1.0);
        assert_eq!(out.0, out.1);
        // The map of the city turned on another map still has its places.
        let chart = Chart::new(g.radius_m(), s.chart.direction(5000.0, 900.0), 77.0);
        let on = stand(s, &chart);
        let [x, z] = flat::Frame::new(on.position, on.yaw_degrees).to_world([250.0, -400.0]);
        let there = chart.from_planet(s.chart.to_planet(DVec3::new(250.0, 0.0, -400.0)));
        assert!(Vec2::new(x - there.x as f32, z - there.z as f32).length() < 0.1);
    }
}
