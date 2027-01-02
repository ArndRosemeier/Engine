use super::noise::fbm;
use super::relief::{gullies, massif};
use super::weather::Weather;
use super::{Atlas, Cover, GlobeGenerator, GroundAt, InlandWater, RiverAt};
use crate::ease::smoothstep;
use crate::ground_paint::MAX_GROUND_LAYERS;
use crate::render::ground_paint::SWARD_FROM_AFAR;
use glam::{DVec3, Vec3};
use std::sync::Arc;

/// A whole planet from a seed: oceans with shelves and deeps, continents
/// with ragged coasts, mountain belts cut by valleys, and a climate that
/// lays woods, steppe, desert, tundra and ice on them by latitude, height
/// and rain.
///
/// The same rule gives the view from orbit and the ground underfoot:
/// [`LivingGlobe::height`](GlobeGenerator::height) is as good at a metre as
/// at a thousand kilometres, and [`GlobeGenerator::paint`] names the ground's
/// texture sets in the order of [`LivingGlobe::SETS`].
#[derive(Clone, Debug)]
pub struct LivingGlobe {
    seed: u32,
    radius: f64,
    sea_share: f32,
    warmth: f32,
    rain: f32,
    relief: f32,
    colors: [Vec3; LivingGlobe::SETS],
    woods: Vec3,
    /// Where the sea's level cuts the noise of the continents.
    shore: f32,
    weather: Weather,
    /// Where its land, its rivers and its climate are given, not made up.
    map: Option<Arc<Atlas>>,
}

/// Grassland where a spot of the picture is a kilometre wide, linear.
const SWARD_FROM_ORBIT: Vec3 = Vec3::new(0.078, 0.116, 0.040);

/// What is left of a wood's light where a spot of the picture is a kilometre
/// wide: each crown's shadow lies on the next.
const WOOD_FROM_ORBIT: Vec3 = Vec3::new(0.62, 0.55, 0.62);

/// The weather of a place over the year.
#[derive(Clone, Copy, Debug)]
pub struct Climate {
    /// Degrees Celsius.
    pub warmth: f32,
    /// 0 desert to 1 rainforest.
    pub rain: f32,
}

/// Mountains at their highest, metres.
const PEAKS: f32 = 6400.0;

/// Degrees at the sea's level over the year: 28 at the equator, 11 half way
/// to the pole, -21 there. `y` is the sine of the latitude.
fn by_latitude(y: f64) -> f32 {
    28.0 - 49.0 * (y.abs() * y * y) as f32
}

impl LivingGlobe {
    /// How many texture sets [`GlobeGenerator::paint`] mixes: meadow, dry
    /// earth, forest floor, sand, rock, snow, tundra and red desert ground.
    pub const SETS: usize = 8;
    pub const MEADOW: usize = 0;
    pub const EARTH: usize = 1;
    pub const WOOD_FLOOR: usize = 2;
    pub const SAND: usize = 3;
    pub const ROCK: usize = 4;
    pub const SNOW: usize = 5;
    pub const TUNDRA: usize = 6;
    pub const RED_EARTH: usize = 7;

    /// A planet of Earth's size with two thirds of it under water.
    pub fn new(seed: u32) -> Self {
        let mut made = Self {
            seed: crate::rng::lowbias32(seed ^ 0x6c0b_e000),
            radius: 6_371_000.0,
            sea_share: 0.66,
            warmth: 0.0,
            rain: 0.0,
            relief: 1.0,
            colors: [
                Vec3::new(0.110, 0.150, 0.042),
                Vec3::new(0.215, 0.160, 0.085),
                Vec3::new(0.055, 0.060, 0.028),
                Vec3::new(0.520, 0.400, 0.235),
                Vec3::new(0.180, 0.165, 0.148),
                Vec3::new(0.820, 0.850, 0.890),
                Vec3::new(0.150, 0.140, 0.085),
                Vec3::new(0.360, 0.170, 0.085),
            ],
            woods: Vec3::new(0.034, 0.060, 0.020),
            shore: 0.0,
            weather: Weather::new(seed),
            map: None,
        };
        made.find_shore();
        made
    }

    /// The planet of this map, its radius included: land and sea, mountains,
    /// lakes, rivers, warmth and rain lie where the map has them, and the seed
    /// only makes what is finer than its cells. How much is sea and how high
    /// the mountains are is then the map's to say. Best with a map that has a
    /// warmth of its own ([`Atlas::warmth`]); by latitude otherwise.
    pub fn on_map(mut self, map: Arc<Atlas>) -> Self {
        self.radius = map.radius_m();
        self.map = Some(map);
        self
    }

    /// The planet's radius in metres (100 km and more).
    pub fn radius(mut self, metres: f64) -> Self {
        self.radius = metres.max(100_000.0);
        self.find_shore();
        self
    }

    /// How much of it lies under water, 0 to 0.95. At 0 it has no sea.
    pub fn sea_share(mut self, share: f32) -> Self {
        self.sea_share = share.clamp(0.0, 0.95);
        self.find_shore();
        self
    }

    /// Degrees warmer (or colder) than a world like Earth.
    pub fn warmer(mut self, degrees: f32) -> Self {
        self.warmth = degrees;
        self
    }

    /// Wetter (up to 1) or drier (down to -1) than a world like Earth.
    pub fn wetter(mut self, by: f32) -> Self {
        self.rain = by;
        self
    }

    /// How high mountains and hills stand (1: peaks of about 6 km).
    pub fn relief(mut self, by: f32) -> Self {
        self.relief = by.clamp(0.0, 1.4);
        self
    }

    /// The mean linear colours of the texture sets the ground near by is
    /// painted with, so it does not change colour on the way down.
    pub fn colors(mut self, sets: [Vec3; Self::SETS]) -> Self {
        self.colors = sets;
        self
    }

    /// The mean linear colour of a closed wood from above.
    pub fn wood_color(mut self, color: Vec3) -> Self {
        self.woods = color;
        self
    }

    /// Woods as [`crate::vegetation::TreeModel::far_foliage`] tells of the
    /// trees that stand in them, with the forest floor of
    /// [`LivingGlobe::colors`] between the crowns: then they look from above
    /// as they do on streamed land. Call it after `colors`.
    pub fn wood_of(self, crowns: &crate::stream::FarFoliage) -> Self {
        // Flecks of light on the crowns, by comparison with streamed land.
        const MATCH: f32 = 1.22;
        let leaves = Vec3::new(crowns.color.r, crowns.color.g, crowns.color.b);
        let floor = self.colors[Self::WOOD_FLOOR];
        self.wood_color(floor.lerp(leaves, crowns.coverage.clamp(0.0, 1.0)) * MATCH)
    }

    fn find_shore(&mut self) {
        self.shore = 0.0;
        const N: usize = 1500;
        let turn = std::f64::consts::PI * (3.0 - 5f64.sqrt());
        let mut all: Vec<f32> = (0..N)
            .map(|i| {
                let y = 1.0 - 2.0 * (i as f64 + 0.5) / N as f64;
                let (s, c) = (turn * i as f64).sin_cos();
                let r = (1.0 - y * y).sqrt();
                let p = DVec3::new(r * c, y, r * s) * self.radius;
                self.land_over_sea(p, (self.radius * 0.05) as f32)
            })
            .collect();
        all.sort_by(f32::total_cmp);
        self.shore = if self.sea_share <= 0.0 {
            all[0] - 0.6
        } else {
            all[((N - 1) as f32 * self.sea_share) as usize]
        };
    }

    fn noise(&self, p: DVec3, salt: u32, wave: f64, octaves: u32, finest: f32) -> f32 {
        fbm(p, self.seed.wrapping_add(salt), wave, octaves, 0.5, finest)
    }

    /// Above 0 on land: how far into a continent, about -1 to 1.
    fn land_over_sea(&self, p: DVec3, finest: f32) -> f32 {
        let wide = self.radius;
        let bend = |salt| f64::from(self.noise(p, salt, wide * 0.8, 3, finest));
        let bent = p + DVec3::new(bend(11), bend(12), bend(13)) * wide * 0.28;
        let c = fbm(bent, self.seed, wide * 1.25, 7, 0.52, finest);
        c - self.shore
    }

    /// The climate at a place `height` metres over the sea.
    pub fn climate(&self, direction: DVec3, height: f32, finest: f32) -> Climate {
        let p = direction * self.radius;
        let wander = self.noise(p, 41, self.radius * 0.22, 6, finest);
        let chill = height.max(0.0) * 0.0062;
        if let Some(map) = &self.map {
            let level = map.warmth(direction).unwrap_or(by_latitude(direction.y));
            // The map's cells must not show as cells.
            let blown = self.noise(p, 42, 40_000.0, 8, finest);
            let valley = self.river(direction, finest).map_or(0.0, |r| r.valley);
            let rain = map.rain(direction) + self.rain * 0.5;
            return Climate {
                warmth: level + wander - chill + self.warmth,
                rain: (rain + blown * 0.10 + valley * 0.12 * (1.0 - rain)).clamp(0.0, 1.0),
            };
        }
        let warmth = by_latitude(direction.y) + wander * 7.0 - chill + self.warmth;
        // Wet at the equator and half way to the poles, dry between.
        let lat = direction.y.clamp(-1.0, 1.0).asin() as f32;
        let bands = (6.0 * lat).cos() * 0.24;
        let blown = self.noise(p, 42, self.radius * 0.35, 8, finest);
        Climate {
            warmth,
            rain: (0.5 + bands + blown * 0.52 + self.rain * 0.5).clamp(0.0, 1.0),
        }
    }

    /// How much of the ground stands under trees, 0 to 1.
    pub fn woods(&self, at: &GroundAt) -> f32 {
        self.woods_in(at, self.climate(at.direction, at.height, at.finest_m))
    }

    fn woods_in(&self, at: &GroundAt, c: Climate) -> f32 {
        if at.height < 3.0 {
            return 0.0;
        }
        let p = at.direction * self.radius;
        // Woods thin out into groves, and leave clearings.
        let groves = fbm(
            p,
            self.seed.wrapping_add(51),
            190_000.0,
            15,
            0.62,
            at.finest_m,
        );
        let wet = smoothstep(0.47, 0.55, c.rain + groves * 0.42);
        let warm = smoothstep(-5.0, 1.5, c.warmth - at.height * 0.0016 + groves * 3.0);
        // Glades and heaths in the thick of it: many here, hardly any there.
        let glades = fbm(p, self.seed.wrapping_add(52), 4_700.0, 7, 0.55, at.finest_m);
        // A rainforest has next to none.
        let few = 0.20 + 0.5 * smoothstep(0.62, 0.80, c.rain)
            - 0.45 * fbm(p, self.seed.wrapping_add(53), 70_000.0, 4, 0.5, at.finest_m);
        let closed = 1.0 - smoothstep(few, few + 0.07, glades);
        wet * warm * closed * (1.0 - smoothstep(0.22, 0.42, at.slope)) * (1.0 - self.bank(at))
    }

    fn river(&self, direction: DVec3, finest: f32) -> Option<RiverAt> {
        // What is far too narrow to show need not be looked for.
        let least = if finest > 2_500.0 { finest * 0.3 } else { 0.0 };
        self.map.as_ref()?.near_river(direction, least)
    }

    /// 1 in the water of a river or lake and close beside it, 0 inland.
    fn bank(&self, at: &GroundAt) -> f32 {
        let wide = 7.0 + at.finest_m * 0.3;
        let river = self
            .river(at.direction, at.finest_m)
            .map_or(0.0, |r| 1.0 - smoothstep(0.0, wide, r.off - r.wide * 0.5));
        let lake = self.map.as_ref().and_then(|m| m.lake(at.direction));
        river.max(lake.map_or(0.0, |l| 1.0 - smoothstep(0.3, 2.0, at.height - l)))
    }

    /// The ground of a planet with a map: the map's broad shape, and between
    /// its cells as rough as the map says.
    fn mapped(&self, map: &Atlas, direction: DVec3, finest_m: f32) -> f64 {
        let p = direction * self.radius;
        let broad = map.height(direction);
        let rough = map.rough_m(direction) * self.relief;
        // Coasts and shores finer than the map has them, never a new bay.
        let ragged = self.noise(p, 21, 11_000.0, 11, finest_m);
        let lake = map.lake(direction);
        let over = broad - lake.unwrap_or(0.0).max(0.0);
        let on_land = lake.is_some() || broad > 0.0;
        if !on_land {
            let warmth = map.warmth(direction).unwrap_or(by_latitude(direction.y));
            if warmth + ragged * 2.0 + self.warmth < -14.0 {
                // The polar sea lies frozen.
                let ridged = self.noise(p, 23, 900.0, 8, finest_m);
                return f64::from(1.2 + ridged.max(0.0) * 2.5);
            }
        }
        let by_shore = 1.0 - smoothstep(8.0, 60.0, over.abs());
        let mut h = broad + ragged * (1.5 + (rough * 0.05).min(6.0) + 5.0 * by_shore);
        if over < 0.0 {
            let floor = self.noise(p, 22, 9_000.0, 9, finest_m);
            h += floor * 60.0 * smoothstep(60.0, 1500.0, -over);
        }
        let inland = smoothstep(4.0, 40.0, over);
        if inland > 0.0 {
            let (m, rise) = massif(p, self.seed, finest_m);
            let m = m.max(0.0);
            h += rough * inland * (m * (0.55 + 0.45 * m.min(1.0)) - 0.2);
            h += gullies(p, direction.as_vec3(), rise * rough, self.seed, finest_m) * inland;
        }
        let rolling = self.noise(p, 33, 1_500.0, 11, finest_m);
        h += rolling * (1.0 + (rough * 0.05).min(20.0) * inland);
        if lake.is_none() {
            if over < 0.0 && h > -0.3 && over < -9.0 {
                h = -0.3;
            }
            // Low country stays dry, and beaches rise gently.
            if over > 9.0 {
                h = h.max(1.6);
            }
            if h > 0.0 && h < 6.0 {
                h = h.max(0.15) * 0.5 + h.max(0.15).powi(2) / 12.0;
            }
        }
        if let Some(r) = self.river(direction, finest_m) {
            // A lake drowns the river that runs through it.
            if lake.is_none_or(|l| over > 0.0 && r.level > l + 0.2) {
                h = r.cut(h, |salt, wave, octaves| {
                    self.noise(p, salt, wave, octaves, finest_m)
                });
            }
        }
        f64::from(h)
    }

    /// How much of the ground is green with grass. Warm and dry meadows are
    /// paler than cool wet ones.
    fn grass(&self, at: &GroundAt, c: Climate, w: &[f32; Self::SETS]) -> f32 {
        if at.height < 1.5 {
            return 0.0;
        }
        let meadow = w[Self::MEADOW] * (1.0 - 0.75 * smoothstep(0.62, 0.34, c.rain));
        (meadow + w[Self::TUNDRA] * 0.35 + w[Self::WOOD_FLOOR] * 0.25 + w[Self::EARTH] * 0.2)
            .min(1.0)
    }

    fn weights(&self, at: &GroundAt, c: Climate, wood: f32) -> [f32; Self::SETS] {
        let p = at.direction * self.radius;
        let patchy = self.noise(p, 61, 2_600.0, 9, at.finest_m);
        let mut w = [0.0; Self::SETS];
        let steep = smoothstep(0.16, 0.34, at.slope + patchy * 0.07);
        let cold = smoothstep(-4.0, -7.0, c.warmth + patchy * 4.0);
        let snow = cold * (1.0 - smoothstep(0.30, 0.52, at.slope));
        // A beach is narrow: from far up it is nothing.
        let beach = (1.0 - smoothstep(2.0, 6.0, at.height + patchy * 2.5))
            * (1.0 - smoothstep(60.0, 600.0, at.finest_m))
            * (1.0 - smoothstep(0.02, 0.08, at.slope));
        let tundra = smoothstep(4.0, -1.0, c.warmth + patchy * 3.0);
        let dry = smoothstep(0.42, 0.24, c.rain + patchy * 0.10);
        let desert =
            smoothstep(0.26, 0.10, c.rain + patchy * 0.07) * smoothstep(6.0, 14.0, c.warmth);
        let red = smoothstep(
            -0.05,
            0.35,
            self.noise(p, 62, self.radius * 0.12, 6, at.finest_m),
        );
        let bank = match self.map {
            Some(_) => self.bank(at),
            None => 0.0,
        };
        let mut left = 1.0;
        let mut take = |set: usize, share: f32| {
            let share = share.clamp(0.0, 1.0) * left;
            w[set] += share;
            left -= share;
        };
        take(Self::SNOW, snow);
        take(Self::ROCK, steep);
        take(Self::SAND, beach);
        take(Self::EARTH, bank);
        take(Self::RED_EARTH, desert * red);
        take(Self::SAND, desert);
        take(Self::TUNDRA, tundra);
        take(Self::WOOD_FLOOR, wood);
        take(Self::EARTH, dry * 0.85 + smoothstep(0.1, 0.6, patchy) * 0.3);
        take(Self::MEADOW, 1.0);
        w
    }
}

impl GlobeGenerator for LivingGlobe {
    fn radius_m(&self) -> f64 {
        self.radius
    }

    fn has_sea(&self) -> bool {
        self.sea_share > 0.0 || self.map.is_some()
    }

    fn highest_m(&self) -> f32 {
        // A map may have an Everest.
        let top = if self.map.is_some() { 10_500.0 } else { 9000.0 };
        top * self.relief.max(0.2)
    }

    fn height(&self, direction: DVec3, finest_m: f32) -> f64 {
        if let Some(map) = &self.map {
            return self.mapped(map, direction, finest_m);
        }
        let p = direction * self.radius;
        let mut c = self.land_over_sea(p, finest_m);
        // The coast's own raggedness, and the shelf's.
        let ragged = self.noise(p, 21, 130_000.0, 14, finest_m);
        c += ragged * 0.022;
        let relief = self.relief;
        if c <= 0.0 {
            let d = -c;
            let deep = 2.5 * smoothstep(0.0, 0.0001, d)
                + 9.0 * smoothstep(0.0, 0.002, d)
                + 130.0 * smoothstep(0.0, 0.05, d)
                + 3900.0 * smoothstep(0.035, 0.20, d);
            let floor = self.noise(p, 22, 220_000.0, 9, finest_m);
            let h = -deep + floor * 420.0 * smoothstep(0.05, 0.2, d);
            // The polar sea lies frozen, its rim broken into floes.
            let warmth = by_latitude(direction.y) + ragged * 9.0 + self.warmth;
            if warmth < -11.0 {
                let ridged = self.noise(p, 23, 900.0, 8, finest_m);
                return f64::from(1.2 + ridged.max(0.0) * 2.5);
            }
            return f64::from(h.min(-0.4 * smoothstep(0.0, 0.0005, d)));
        }
        let inland = smoothstep(0.0, 0.30, c);
        let plain = 9.0 * smoothstep(0.0, 0.00012, c)
            + 8.0 * smoothstep(0.0, 0.002, c)
            + 46.0 * smoothstep(0.0, 0.03, c)
            + 420.0 * inland;
        // Belts where the crust was folded, and country that is merely hilly.
        let fold = self.noise(p, 31, self.radius * 0.55, 5, finest_m);
        let broken = self.noise(p, 34, 260_000.0, 5, finest_m);
        let belt = smoothstep(0.26, 0.03, fold.abs() + broken * 0.14) * smoothstep(0.01, 0.12, c);
        let hilly = smoothstep(
            -0.25,
            0.5,
            self.noise(p, 32, 420_000.0, 4, finest_m) + broken * 0.3,
        );
        let shore = smoothstep(0.0, 0.010, c);
        let (massif, rise) = massif(p, self.seed, finest_m);
        let tall = (PEAKS * belt + 1100.0 * (0.08 + hilly) * shore) * relief;
        let high =
            tall * massif.max(0.0) * (0.5 + 0.5 * massif.clamp(0.0, 1.0)) + 700.0 * belt * relief;
        let cut = gullies(p, direction.as_vec3(), rise * tall, self.seed, finest_m);
        // Ground that is flat on a map is not flat to the foot.
        let rolling =
            self.noise(p, 33, 1_900.0, 11, finest_m) * 30.0 * shore * (0.35 + hilly) * relief;
        f64::from((plain + high + cut * shore + rolling).max(0.15))
    }

    fn water(&self, direction: DVec3, finest_m: f32) -> Option<InlandWater> {
        let level = self.map.as_ref()?.lake(direction);
        if let Some(level) = level.filter(|l| self.height(direction, finest_m) < f64::from(*l)) {
            return Some(InlandWater {
                level,
                width_m: 4_000.0,
                share: 1.0,
            });
        }
        self.river(direction, finest_m)?.water(finest_m)
    }

    fn has_inland_water(&self) -> bool {
        self.map.is_some()
    }

    fn cover(&self, at: &GroundAt) -> Cover {
        if at.height < 0.0 {
            // The sea floor, which shallows show through the water.
            return Cover {
                // From far up a coast's sand is thinner than it shows.
                color: self.colors[Self::SAND]
                    * (0.8 - 0.55 * smoothstep(20.0, 200.0, at.finest_m)),
                roughness: 0.9,
            };
        }
        let c = self.climate(at.direction, at.height, at.finest_m);
        let wood = self.woods_in(at, c);
        let weights = self.weights(at, c, wood);
        let mut color = Vec3::ZERO;
        for (w, set) in weights.iter().zip(&self.colors) {
            color += *set * *w;
        }
        // From high up a meadow is no lawn: its dry stalks and bare spots, hedges
        // and shadows are all in one spot of the picture.
        let high = smoothstep(80.0, 1_500.0, at.finest_m);
        let sward = SWARD_FROM_AFAR.lerp(SWARD_FROM_ORBIT, high);
        color = color.lerp(sward, self.grass(at, c, &weights));
        let snow = weights[Self::SNOW];
        // Crowns hide the floor; snow lies on them too.
        let crowns = self.woods.lerp(self.colors[Self::SNOW] * 0.45, snow * 0.6);
        color = color.lerp(crowns * Vec3::ONE.lerp(WOOD_FROM_ORBIT, high), wood);
        let p = at.direction * self.radius;
        let mottled = self.noise(p, 71, 700.0, 7, at.finest_m);
        let worn = self.noise(p, 72, 60_000.0, 7, at.finest_m);
        // Crowns and the gaps between them, tufts and bare spots.
        let close = self.noise(p, 73, 42.0, 5, at.finest_m);
        color *= 1.0 + mottled * 0.30 + worn * 0.20 + close * (0.25 + 0.55 * wood);
        Cover {
            color,
            roughness: 0.92 - 0.25 * snow,
        }
    }

    fn has_clouds(&self) -> bool {
        true
    }

    fn clouds(&self, direction: DVec3, finest_m: f32) -> f32 {
        self.weather.cover(direction, self.radius, finest_m)
    }

    fn green(&self, at: &GroundAt) -> f32 {
        let c = self.climate(at.direction, at.height, at.finest_m);
        self.grass(at, c, &self.weights(at, c, self.woods_in(at, c)))
    }

    fn canopy(&self, at: &GroundAt) -> f32 {
        self.woods(at)
    }

    fn paint(&self, at: &GroundAt) -> [f32; MAX_GROUND_LAYERS] {
        let c = self.climate(at.direction, at.height, at.finest_m);
        let mut w = [0.0; MAX_GROUND_LAYERS];
        if at.height < 0.0 {
            w[Self::SAND] = 1.0;
        } else {
            w[..Self::SETS].copy_from_slice(&self.weights(at, c, self.woods_in(at, c)));
        }
        w
    }
}
