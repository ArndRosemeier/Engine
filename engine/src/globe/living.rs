use super::noise::{fbm, noise_d, seen, stripes};
use super::weather::Weather;
use super::{Cover, GlobeGenerator, GroundAt};
use crate::ease::smoothstep;
use crate::ground_paint::MAX_GROUND_LAYERS;
use crate::render::ground_paint::SWARD_FROM_AFAR;
use glam::{DVec3, Vec3};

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
}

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
/// The widest gullies, metres from one to the next.
const GULLY_M: f64 = 5_200.0;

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
        };
        made.find_shore();
        made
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

    /// Massifs cut by valleys, about 0 to 1, and how the ground rises there
    /// per metre. Each finer octave is weaker where the ground is already
    /// steep: rough crests over smooth, wide valley floors.
    fn massif(&self, p: DVec3, finest: f32) -> (f32, Vec3) {
        let (mut sum, mut amp, mut wave) = (0.0, 0.50, 30_000.0);
        let (mut slope, mut rise) = (Vec3::ZERO, Vec3::ZERO);
        // Crests run crooked.
        let bend = |salt| f64::from(self.noise(p, salt, 9_000.0, 3, finest)) * 9_000.0;
        let p = p + DVec3::new(bend(81), bend(82), bend(83)) * 0.30;
        for i in 0..16 {
            let share = seen(wave, finest);
            // The long ones are wanted from everywhere: the gullies follow
            // their slopes.
            let long = wave > GULLY_M;
            if share <= 0.0 && !long {
                break;
            }
            let (n, g) = noise_d(p / wave, self.seed.wrapping_add(500 + i * 131));
            // Crests are sharp, valley floors round.
            let edge = (n * n + 0.02).sqrt();
            let (v, g) = (0.50 - 1.3 * edge + n * 0.55, g * (0.55 - 1.3 * n / edge));
            slope += g * 0.45;
            let worn = 1.0 / (1.0 + slope.length_squared() * 0.5);
            sum += amp * share * v * worn;
            if long {
                rise += g * (amp * worn / wave as f32);
            }
            amp *= 0.52;
            wave /= 1.97;
        }
        (sum * 1.55 + 0.28, rise * 1.55)
    }

    /// What water has cut into a slope: gullies that run straight down it,
    /// finer ones into their sides. `rise` is the slope in metres per metre;
    /// the answer is metres to add.
    fn gullies(&self, p: DVec3, up: Vec3, rise: Vec3, finest: f32) -> f32 {
        let mut rise = rise - up * rise.dot(up);
        let (mut sum, mut wave) = (0.0, GULLY_M);
        for i in 0..6 {
            let share = seen(wave, finest);
            let steep = rise.length();
            if share <= 0.0 || steep < 1e-4 {
                break;
            }
            let along = up.cross(rise) / steep;
            let (c, s) = stripes(p / wave, along, self.seed.wrapping_add(900 + i * 77));
            // Flat ground is not cut.
            let deep = wave as f32 * 0.075 * smoothstep(0.05, 0.55, steep) * 0.80f32.powi(i as i32);
            sum += deep * share * (c - 0.3);
            rise -= along * (s * deep * std::f32::consts::TAU / wave as f32);
            wave /= 2.1;
        }
        sum
    }

    /// The climate at a place `height` metres over the sea.
    pub fn climate(&self, direction: DVec3, height: f32, finest: f32) -> Climate {
        let p = direction * self.radius;
        let wander = self.noise(p, 41, self.radius * 0.22, 6, finest);
        let warmth =
            by_latitude(direction.y) + wander * 7.0 - height.max(0.0) * 0.0062 + self.warmth;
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
        let few = 0.20 - 0.45 * fbm(p, self.seed.wrapping_add(53), 70_000.0, 4, 0.5, at.finest_m);
        let closed = 1.0 - smoothstep(few, few + 0.07, glades);
        wet * warm * closed * (1.0 - smoothstep(0.22, 0.42, at.slope))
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
        let mut left = 1.0;
        let mut take = |set: usize, share: f32| {
            let share = share.clamp(0.0, 1.0) * left;
            w[set] += share;
            left -= share;
        };
        take(Self::SNOW, snow);
        take(Self::ROCK, steep);
        take(Self::SAND, beach);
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
        self.sea_share > 0.0
    }

    fn highest_m(&self) -> f32 {
        9000.0 * self.relief.max(0.2)
    }

    fn height(&self, direction: DVec3, finest_m: f32) -> f64 {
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
        let (massif, rise) = self.massif(p, finest_m);
        let tall = (PEAKS * belt + 1100.0 * (0.08 + hilly) * shore) * relief;
        let high =
            tall * massif.max(0.0) * (0.5 + 0.5 * massif.clamp(0.0, 1.0)) + 700.0 * belt * relief;
        let cut = self.gullies(p, direction.as_vec3(), rise * tall, finest_m);
        // Ground that is flat on a map is not flat to the foot.
        let rolling =
            self.noise(p, 33, 1_900.0, 11, finest_m) * 30.0 * shore * (0.35 + hilly) * relief;
        f64::from((plain + high + cut * shore + rolling).max(0.15))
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
        color = color.lerp(SWARD_FROM_AFAR, self.grass(at, c, &weights));
        let snow = weights[Self::SNOW];
        // Crowns hide the floor; snow lies on them too.
        let crowns = self.woods.lerp(self.colors[Self::SNOW] * 0.45, snow * 0.6);
        color = color.lerp(crowns, wood);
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
