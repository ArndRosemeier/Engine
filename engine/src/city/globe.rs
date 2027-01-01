//! Cities on a planet of full size ([`crate::globe`]): from lights seen in
//! orbit down to the pavement.
//!
//! [`SettledGlobe`] is a planet's rule with cities worked into it: level
//! ground, paint, no wild trees in the streets, their look from afar and
//! their light at night. [`GlobeCities`] builds the ones the eye comes near.
//! A planet holds hundreds of them: each is planned only when somebody comes
//! close.
use super::{City, CityGround, CityLook, CityPlan, CitySpec, Plant};
use crate::error::EngineResult;
use crate::fast_map::HashMap;
use crate::flat;
use crate::globe::{Chart, Cover, Followed, GlobeGenerator, GlobeGround, GroundAt, InlandWater};
use crate::ground_paint::MAX_GROUND_LAYERS;
use crate::parallel::Job;
use crate::pieces::PieceSettings;
use crate::place::Place;
use crate::rng::{mix64, smoothstep, unit_of_u64, SplitMix64};
use crate::world::{EntityId, World};
use glam::{DVec3, IVec3, Vec2, Vec3};
use std::sync::{Arc, OnceLock};

/// Metres past its last houses in which a city's level ground runs out into
/// the land's own.
const RUN_OUT_M: f32 = 900.0;
/// Sides of the cells sites are looked up by, in radii of the planet.
const CELL: f64 = 0.05;
/// Texels up to this wide ask the plan itself, metres.
const PLAN_M: f32 = 30.0;

/// Sides of the cells that towns and villages between the cities are strewn
/// by, metres, and the metres of their lamps' rim.
const STREWN: [(f64, f64); 2] = [(30_000.0, 1400.0), (9_000.0, 380.0)];
/// The longest road that is lit from one city to the next, metres.
const ROAD_M: f64 = 260_000.0;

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
    /// The middles of the next cities its lit roads run to.
    roads: Vec<DVec3>,
}

impl Site {
    fn city(&self) -> &City {
        self.city.get_or_init(|| City::plan(self.at.spec.clone()))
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
        let r = self.radius() + 150.0;
        1.0 - smoothstep(r, r + RUN_OUT_M, p.length())
    }
    /// How densely it is built at a place, seen in spots `finest` wide.
    /// `bright`: 1 spreads it evenly over a wide spot, less keeps a small
    /// town's lamps in sight from far away, as eyes do.
    fn built(&self, p: Vec2, finest: f32, reach: f32, bright: f32) -> f32 {
        let r = self.radius() * reach;
        let wide = r * r + finest * finest;
        let far = p.length_squared() / wide;
        let small = r * r / wide;
        // A disc with a soft rim from near by, a spot from far away.
        let ragged = match finest < 1500.0 {
            true => self.sketch.patchy(p, 900.0) * 0.55,
            false => 0.0,
        };
        let disc = 1.0 - smoothstep(0.45, 1.15, far.sqrt() + ragged);
        let spot = (-far * 1.4).exp();
        small.powf(bright) * (disc + (spot - disc) * smoothstep(0.15, 0.8, 1.0 - small))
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

/// A planet with cities on it. Hand it to [`crate::globe::Globe::shared`].
pub struct SettledGlobe {
    land: Arc<dyn GlobeGenerator>,
    sites: Vec<Site>,
    cells: HashMap<IVec3, Vec<u16>>,
    paint: CityPaint,
    light: f32,
    country: f32,
}

fn cell(d: DVec3) -> IVec3 {
    (d / CELL).floor().as_ivec3()
}

impl SettledGlobe {
    /// `sites`: [`find_sites`], or your own.
    pub fn new(land: Arc<dyn GlobeGenerator>, sites: Vec<CitySite>, paint: CityPaint) -> Self {
        let radius = land.radius_m();
        let mut cells: HashMap<IVec3, Vec<u16>> = HashMap::default();
        let sites: Vec<Site> = sites
            .into_iter()
            .take(usize::from(u16::MAX))
            .map(|at| Site {
                chart: Chart::new(radius, at.direction, at.heading_deg),
                sketch: CityPlan::sketch(at.spec.clone()),
                city: OnceLock::new(),
                roads: Vec::new(),
                at,
            })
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
        }
    }

    /// How bright the cities are from above at night: 1 as they are.
    pub fn light(mut self, by: f32) -> Self {
        self.light = by;
        self
    }

    /// Lamps between the cities: small towns, villages and the roads from one
    /// city to the next, thickest round the cities. 0 (as it starts): none;
    /// 1: as on a settled planet. They are lights alone, for eyes far up: they
    /// fade out as one comes down, where your own villages take over.
    pub fn country_lights(mut self, by: f32) -> Self {
        self.country = by.max(0.0);
        if self.country > 0.0 && self.sites.iter().all(|s| s.roads.is_empty()) {
            let reach = ROAD_M / self.land.radius_m();
            let roads: Vec<Vec<DVec3>> = (self.sites.iter())
                .map(|s| {
                    let here = s.chart.anchor();
                    let mut next: Vec<(f64, DVec3)> = (self.cells.get(&cell(here)).into_iter())
                        .flatten()
                        .map(|&i| self.sites[usize::from(i)].chart.anchor())
                        .map(|d| (d.distance(here), d))
                        .filter(|(far, _)| (1e-9..reach).contains(far))
                        .collect();
                    next.sort_by(|a, b| a.0.total_cmp(&b.0));
                    next.iter().take(3).map(|n| n.1).collect()
                })
                .collect();
            for (s, r) in self.sites.iter_mut().zip(roads) {
                s.roads = r;
            }
        }
        self
    }

    /// The lamps of the country at a place ([`Self::country_lights`]).
    fn strewn(&self, d: DVec3, height: f64, finest: f32) -> Vec3 {
        // Nothing stands there when one comes near.
        let seen = smoothstep(25.0, 110.0, finest);
        if seen <= 0.0 || height > 2600.0 {
            return Vec3::ZERO;
        }
        let radius = self.land.radius_m();
        let here = d * radius;
        let finest = f64::from(finest);
        let mut close = 0.0f64;
        let mut road = 0.0f64;
        // Roads wind a little.
        let sway = |k: f64, by: f64| {
            let q = here / k;
            DVec3::new(
                (q.y * 1.7 + q.z).sin(),
                (q.z * 1.3 + q.x).sin(),
                (q.x * 1.9 + q.y).sin(),
            ) * by
        };
        let bent = here + sway(21_000.0, 2200.0) + sway(5_300.0, 420.0);
        for &i in self.cells.get(&cell(d)).into_iter().flatten() {
            let s = &self.sites[usize::from(i)];
            let a = s.chart.anchor();
            let size = f64::from(s.radius()) * 40.0;
            close += (-a.distance(d) * radius / size).exp();
            for b in &s.roads {
                let way = *b - a;
                let t = ((d - a).dot(way) / way.length_squared()).clamp(0.0, 1.0);
                let off = (a + way * t).normalize() * radius;
                let wide = 260.0 + finest * 0.7;
                let line = (-(off.distance(bent) / wide).powi(2)).exp();
                road = road.max(line * (260.0 / wide).powf(0.75));
            }
        }
        // Fewer in the hills and far from everywhere, and in drifts.
        let low = 1.0 - (height / 1400.0).clamp(0.0, 1.0);
        let drift = 0.5
            + 0.5
                * (sway(64_000.0, 1.0).element_sum() / 3.0
                    + sway(23_000.0, 0.5).element_sum() / 3.0);
        let lively = ((0.06 + close.min(1.4) * 0.6) * low * (0.3 + 1.2 * drift)).clamp(0.0, 0.95);
        let mut spots = 0.0;
        for (k, (side, rim)) in STREWN.into_iter().enumerate() {
            let at = here / side;
            // Wider than the cells one sees only how many there are.
            let even = crate::ease::smoothstep(0.12, 0.4, (finest / side) as f32) as f64;
            let mean = lively * 1.2 * (rim / side).powi(2) * (side / rim).powf(0.9);
            let mut sum = 0.0;
            let base = (at - 0.5).floor().as_ivec3();
            for c in (0..8).map(|c| base + IVec3::new(c & 1, c >> 1 & 1, c >> 2)) {
                if even >= 1.0 {
                    break;
                }
                let key = [c.x, c.y, c.z]
                    .iter()
                    .fold(k as u64 + 77, |h, &v| mix64(h ^ u64::from(v as u32)));
                let mut rng = SplitMix64::new(key);
                let mut one = || f64::from(unit_of_u64(rng.next_u64()));
                let p = c.as_dvec3() + DVec3::new(one(), one(), one());
                // Those near the ground alone, so that none is cut at a cell.
                let up = (p.length() * side - radius).abs() / side;
                let (size, rare) = (0.45 + 1.1 * one().powi(3), one());
                let there = f64::from(smoothstep(
                    rare as f32,
                    rare as f32 + 0.12,
                    lively as f32 * 1.7,
                ));
                if up > 0.25 || there <= 0.0 {
                    continue;
                }
                let off = (p.normalize() * radius).distance(here);
                let wide = (rim * size).hypot(finest * 0.75);
                sum += there * (-(off / wide).powi(2)).exp() * (rim * size / wide).powf(1.1);
            }
            spots += sum + (mean - sum) * even;
        }
        let warm = Vec3::new(1.0, 0.62, 0.30);
        let road = (road * (0.25 + 0.75 * f64::from(smoothstep(0.05, 0.5, lively as f32)))) as f32;
        (warm * spots as f32 * 0.75 + Vec3::new(1.0, 0.56, 0.24) * road * 0.3) * seen * self.country
    }

    pub fn sites(&self) -> impl Iterator<Item = &CitySite> {
        self.sites.iter().map(|s| &s.at)
    }

    /// The planned city of a site. Plans it if nobody has yet, which takes a
    /// second or so for a large one.
    pub fn city(&self, site: usize) -> Option<&City> {
        self.sites.get(site).map(Site::city)
    }

    /// The cities near a place with the place in their own metres, seen in
    /// spots `finest` metres wide.
    fn near(&self, d: DVec3, finest: f32) -> impl Iterator<Item = (&Site, Vec2)> {
        let here = self.cells.get(&cell(d)).map_or(&[][..], Vec::as_slice);
        here.iter().filter_map(move |&i| {
            let s = &self.sites[usize::from(i)];
            let reach = f64::from(s.radius() * 1.6 + 7500.0 + 3.0 * finest) / s.chart.radius_m();
            let apart = s.chart.anchor().distance_squared(d);
            (apart < reach * reach).then(|| (s, s.own(d)))
        })
    }

    /// The city whose ground a place is, and the place in its own metres.
    fn town(&self, d: DVec3) -> Option<(&Site, Vec2, f32)> {
        self.near(d, 0.0)
            .map(|(s, p)| (s, p, s.level_share(p)))
            .filter(|t| t.2 > 0.0)
            .max_by(|a, b| a.2.total_cmp(&b.2))
    }

    /// The land's own ground, with the rivers cut that run down to the cities
    /// by the sea.
    fn wild_height(&self, d: DVec3, finest_m: f32) -> f64 {
        let mut h = self.land.height(d, finest_m);
        if h > 0.0 && finest_m < 70.0 {
            for (s, p) in self.near(d, 0.0) {
                if let Some(floor) = s.sketch.valley(p).filter(|_| s.at.level_m == 0.0) {
                    h = h.min(f64::from(floor));
                }
            }
        }
        h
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
    /// waters), where nothing grows but what [`Self::plants_in`] plants.
    pub fn is_city(&self, direction: DVec3) -> bool {
        self.town(direction).is_some_and(|(s, p, _)| {
            s.sketch.share(p) > 0.0 && s.city().plan_of().ground(p) != CityGround::Land
        })
    }

    /// How much of the land's own growth is left at a place.
    fn grown(&self, at: &GroundAt) -> f32 {
        if at.finest_m < PLAN_M {
            return f32::from(u8::from(!self.is_city(at.direction)));
        }
        self.town(at.direction)
            .map_or(1.0, |(s, p, _)| 1.0 - s.built(p, at.finest_m, 1.0, 1.0))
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
            let on = stand(s, chart);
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

    fn cover(&self, at: &GroundAt) -> Cover {
        let mut out = match self.has_sea() && at.height < 0.0 {
            true => self.land.cover(at),
            false => self.land.cover(&self.untouched(at)),
        };
        for (s, p) in self.near(at.direction, at.finest_m) {
            let share = s.built(p, at.finest_m, 1.0, 1.0);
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

    fn lights(&self, at: &GroundAt) -> Vec3 {
        let mut sum = Vec3::ZERO;
        if self.country > 0.0 && !(self.has_sea() && at.height < 0.0) {
            sum = self.strewn(at.direction, f64::from(at.height), at.finest_m);
        }
        for (s, p) in self.near(at.direction, at.finest_m) {
            // The glow goes on past the last houses.
            let share = s.built(p, at.finest_m, 1.15, 0.38);
            if share < 1e-4 || (self.has_sea() && at.height < 0.0) {
                continue;
            }
            let spec = &s.at.spec;
            let core = (-p.length_squared() / (spec.core_m * spec.core_m * 2.0)).exp();
            let fine = 1.0 - smoothstep(60.0, 260.0, at.finest_m);
            let mut street = 1.0;
            if at.finest_m < 800.0 {
                // Quarters that sleep, parks, and busy ones.
                street += s.sketch.patchy(p + Vec2::splat(3000.0), 380.0) * 1.6;
                street = street.max(0.15);
            }
            if fine > 0.0 {
                let lit = if at.finest_m < PLAN_M {
                    match s.city().plan_of().ground(p) {
                        CityGround::Lane | CityGround::Street => 2.6,
                        CityGround::Paved => 0.9,
                        CityGround::Green => 0.35,
                        _ => 0.0,
                    }
                } else {
                    // Its main streets, and quarters that sleep.
                    let u = s.sketch.straighten(p);
                    let line = |v: f32| {
                        let off = (v / 420.0 - (v / 420.0).round()).abs() * 420.0;
                        (-(off / (20.0 + at.finest_m * 0.6)).powi(2)).exp()
                    };
                    0.4 + 2.2 * line(u.x).max(line(u.y))
                };
                street *= 1.0 + (lit - 1.0) * fine;
            }
            let warm = Vec3::new(1.0, 0.66, 0.34).lerp(Vec3::new(1.0, 0.86, 0.68), core);
            sum += warm * (0.3 + 0.9 * core) * street * share;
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
        self.land.wild(at) * self.grown(at)
    }

    fn green(&self, at: &GroundAt) -> f32 {
        let wild = self.land.green(at);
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
        let Some((s, p, _)) = self.town(at.direction) else {
            return self.land.paint(at);
        };
        let set = match s.city().plan_of().ground(p) {
            CityGround::Street | CityGround::Paved => self.paint.street,
            CityGround::Lane => self.paint.lane,
            CityGround::Path => self.paint.path,
            CityGround::Bed => self.paint.bed,
            CityGround::Green => self.paint.green,
            CityGround::Land => return self.land.paint(&self.untouched(at)),
        };
        std::array::from_fn(|i| f32::from(u8::from(i == set)))
    }
}

/// How a place lies: the heading at which the sea is ahead along +X and how
/// far it is, where there is one; its level.
type Lie = (Option<(f64, f32)>, f64);

/// Looks for places people would settle: level, neither drowned nor high up,
/// by the sea where there is one, and far enough apart. `many` of them at
/// most, the largest first. `like` says what a city there is like, given how
/// good the place is (1 the best, towards 0) and a seed of its own; its
/// coast is set here. `suits` turns places down (too cold, too dry).
pub fn find_sites(
    land: &dyn GlobeGenerator,
    seed: u64,
    many: usize,
    suits: impl Fn(&GroundAt) -> bool,
    like: impl Fn(f32, u32) -> CitySpec,
) -> Vec<CitySite> {
    let radius = land.radius_m();
    let mut rng = SplitMix64::new(seed ^ 0x517E5);
    let mut found: Vec<(f32, DVec3, Lie)> = Vec::new();
    for _ in 0..many * 60 {
        let y = f64::from(rng.range(-1.0, 1.0));
        let (sin, cos) = f64::from(rng.range(0.0, std::f32::consts::TAU)).sin_cos();
        let r = (1.0 - y * y).sqrt();
        let direction = DVec3::new(r * cos, y, r * sin);
        let h = land.height(direction, 400.0);
        if !(4.0..900.0).contains(&h) {
            continue;
        }
        let at = GroundAt {
            direction,
            height: h as f32,
            slope: 0.0,
            finest_m: 400.0,
        };
        if !suits(&at) {
            continue;
        }
        let mut best: Option<(f32, Lie)> = None;
        for k in 0..8 {
            let heading = f64::from(k) * 45.0;
            let chart = Chart::new(radius, direction, heading);
            let high = |x: f64, z: f64| land.height(chart.direction(x, z), 200.0);
            let round: Vec<f64> = [(0.0, 0.0), (-2500.0, 0.0), (0.0, 2500.0), (0.0, -2500.0)]
                .iter()
                .map(|p| high(p.0, p.1))
                .collect();
            let (lo, hi) =
                (round.iter()).fold((f64::MAX, f64::MIN), |a, v| (a.0.min(*v), a.1.max(*v)));
            if lo < 1.0 {
                continue;
            }
            let rough = ((hi - lo) / 160.0) as f32;
            // How far the sea is along +X.
            let sea = land
                .has_sea()
                .then(|| (4..14).map(|i| f64::from(i) * 300.0));
            let sea = sea.and_then(|mut all| {
                all.find(|x| high(*x, 0.0) < 0.0 && high(*x + 1500.0, 0.0) < 0.0)
            });
            let score = 1.0 - rough + if sea.is_some() && hi < 90.0 { 0.6 } else { 0.0 };
            if rough < 1.0 && best.as_ref().is_none_or(|b| score > b.0) {
                let coast = sea.filter(|_| hi < 90.0).map(|x| (heading, x as f32));
                best = Some((score, (coast, lo + (hi - lo) * 0.35)));
            }
        }
        if let Some((score, lie)) = best {
            found.push((score + rng.range(0.0, 0.35), direction, lie));
        }
    }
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
        let mut spec = like(good, rng.next_u64() as u32);
        let (heading_deg, level_m) = match coast {
            Some((heading, x)) => {
                spec.coast_m = Some(x);
                (heading, 0.0)
            }
            None => {
                spec.coast_m = None;
                (f64::from(rng.range(0.0, 360.0)), (level - 9.0).max(0.5))
            }
        };
        out.push(CitySite {
            direction,
            heading_deg,
            level_m,
            spec,
        });
    }
    out
}

struct Near {
    site: usize,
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
    plans: Vec<(usize, Job<()>)>,
    night: f32,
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
        }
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
        let mut ids: Vec<u16> = self.land.cells.get(&cell(up)).cloned().unwrap_or_default();
        ids.retain(|i| far(&self.land.sites[usize::from(*i)]) < Self::SEEN_M);
        // A little later than they came, so that none flickers at the edge.
        let mut left = Vec::new();
        for n in std::mem::take(&mut self.near) {
            if far(&self.land.sites[n.site]) < Self::SEEN_M * 1.2 {
                left.push(n);
            } else {
                n.city.light_streets(world, 0)?;
                world.despawn(n.id);
            }
        }
        self.near = left;
        for site in ids.into_iter().map(usize::from) {
            if self.near.iter().any(|n| n.site == site) {
                continue;
            }
            let Some(city) = self.land.sites[site].city.get().cloned() else {
                if self.plans.iter().all(|p| p.0 != site) {
                    let land = self.land.clone();
                    let job = Job::start("city plan", move || {
                        land.city(site);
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
        self.plans
            .retain(|(site, _)| self.land.sites[*site].city.get().is_none());
        for n in &mut self.near {
            let s = &self.land.sites[n.site];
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

    /// The cities that stand there now: the site's number, the city, and
    /// where its own metres lie in the world
    /// ([`super::CityTraffic::set_place`], [`super::CityPeople::set_place`]). None
    /// of them while the eye is too high for land to be laid.
    pub fn standing(&self) -> impl Iterator<Item = (usize, &City, Place)> {
        (self.near.iter()).filter_map(|n| n.place.map(|p| (n.site, &n.city, p)))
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
            self.land.city(*site);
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
    fn the_country_between_cities_shines_from_afar_and_goes_dark_near_by() {
        // Two cities an hour's drive apart.
        let land = Arc::new(LivingGlobe::new(11));
        let one = planet(12).sites().next().cloned().expect("a site");
        let there = Chart::new(land.radius_m(), one.direction, 0.0).direction(60_000.0, 0.0);
        let two = CitySite {
            direction: there,
            ..one.clone()
        };
        let g = SettledGlobe::new(land, vec![one, two], PAINT).country_lights(1.0);
        assert!(g.sites.iter().all(|s| s.roads.len() == 1));
        let s = &g.sites[0];
        let seen = |finest_m: f32| -> Vec<f32> {
            let one = |i: i32| {
                let (x, z) = (f64::from(i % 20) * 900.0, f64::from(i / 20) * 900.0);
                let d = s.chart.direction(20_000.0 + x, z);
                g.strewn(d, 20.0, finest_m).x
            };
            (0..400).map(one).collect()
        };
        assert!(seen(20.0).iter().all(|&l| l == 0.0));
        // Spots of light with dark land between them, and a glow from far off.
        let near = seen(900.0);
        assert!(near.iter().any(|&l| l > 0.03));
        assert!(
            near.iter().filter(|&&l| l < 0.005).count() > 200,
            "{near:?}"
        );
        assert!(seen(30_000.0).iter().all(|&l| l > 0.0));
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
