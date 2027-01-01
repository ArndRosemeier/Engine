//! Moons and planets without air.

use super::noise::{fbm, noise, seen};
use super::{ChartLand, Cover, GlobeGenerator, GlobeGround, GroundAt};
use crate::craters::{Crater, Dent, Strewn, REACH};
use crate::ease::smoothstep;
use crate::error::EngineResult;
use crate::ground_paint::{GroundLayers, Stones, MAX_GROUND_LAYERS};
use crate::lod::LodId;
use crate::rng::{lowbias32, SplitMix64};
use crate::rocks::{rock_model_with, rock_solid, RockShape};
use crate::scatter::Scatter;
use crate::stream::{StreamSettings, Tile, WorldGenerator};
use crate::texgen::{layer as texture_layer, NaturalLayer, TextureLayer};
use crate::world::World;
use glam::{DVec3, Vec3};
use std::f64::consts::TAU;

/// A whole moon without air, or a planet that lost it, from a seed: craters
/// of every size from great basins down to a step across, dark plains of old
/// lava in some of the basins, and a few young craters with bright rays.
///
/// As with every [`GlobeGenerator`], one rule gives the view from afar and
/// the ground underfoot. [`AirlessGlobe::ground`] makes the ground one walks
/// on: dust, stones and blocks in this moon's own colours.
///
/// ```no_run
/// # use engine::prelude::*;
/// # use engine::globe::{AirlessGlobe, Globe};
/// # fn f(world: &mut World) -> EngineResult<()> {
/// let moon = AirlessGlobe::moon(4).radius(1_737_000.0);
/// world.set_globe(Some(Globe::new(moon.clone())))?;
/// let mut ground = moon.ground(world)?;
/// // Each frame, with the eye from the moon's middle on its own axes:
/// let eye = engine::glam::DVec3::new(0.0, 0.0, 1_740_000.0);
/// let now = ground.follow(world, eye)?;
/// world.look_first_person(now.eye, 0.0, -10.0);
/// # Ok(()) }
/// ```
#[derive(Clone, Debug)]
pub struct AirlessGlobe {
    seed: u32,
    radius: f64,
    relief: f32,
    /// How much of the ground craters cover, 0 to 1.
    craters: f32,
    plains: u32,
    rayed: u32,
    cracks: f32,
    colors: [Vec3; AirlessGlobe::SETS],
    basins: Vec<Basin>,
    young: Vec<Young>,
}

/// A hollow of the oldest times, filled with dark lava.
#[derive(Clone, Copy, Debug)]
struct Basin {
    middle: DVec3,
    /// Of the moon's radius.
    wide: f32,
}

/// A large new crater and its rays.
#[derive(Clone, Copy, Debug)]
struct Young {
    middle: DVec3,
    /// Metres to its rim.
    radius: f32,
    /// How bright its rays are.
    rays: f32,
    salt: u32,
}

/// As far as rays reach, in a crater's radii.
const RAYS: f32 = 16.0;

impl AirlessGlobe {
    /// How many texture sets [`GlobeGenerator::paint`] mixes: pale dust of
    /// the highlands, dark dust of the plains, fresh bright dust, bare rock.
    pub const SETS: usize = 4;
    pub const DUST: usize = 0;
    pub const PLAIN: usize = 1;
    pub const FRESH: usize = 2;
    pub const ROCK: usize = 3;

    /// A moon like Earth's: pale highlands, dark plains, bright rays.
    pub fn moon(seed: u32) -> Self {
        Self {
            seed: lowbias32(seed ^ 0xA1_71E55),
            radius: 1_737_400.0,
            relief: 1.0,
            craters: 1.0,
            plains: 13,
            rayed: 46,
            cracks: 0.0,
            colors: [
                Vec3::new(0.200, 0.192, 0.180),
                Vec3::new(0.086, 0.083, 0.081),
                Vec3::new(0.390, 0.380, 0.364),
                Vec3::new(0.190, 0.182, 0.170),
            ],
            basins: Vec::new(),
            young: Vec::new(),
        }
        .made()
    }

    /// A scorched brown world close to its sun: craters side by side and no
    /// plains.
    pub fn scorched(seed: u32) -> Self {
        Self {
            radius: 2_440_000.0,
            craters: 1.0,
            plains: 0,
            rayed: 60,
            colors: [
                Vec3::new(0.152, 0.128, 0.104),
                Vec3::new(0.090, 0.078, 0.068),
                Vec3::new(0.270, 0.245, 0.215),
                Vec3::new(0.150, 0.125, 0.102),
            ],
            ..Self::moon(seed)
        }
        .made()
    }

    /// A moon of ice: bright, with long cracks stained from below, and few
    /// craters, for its ground is young.
    pub fn ice(seed: u32) -> Self {
        Self {
            radius: 1_560_000.0,
            relief: 0.35,
            craters: 0.22,
            plains: 0,
            rayed: 10,
            cracks: 1.0,
            colors: [
                Vec3::new(0.640, 0.655, 0.665),
                Vec3::new(0.330, 0.225, 0.150),
                Vec3::new(0.800, 0.820, 0.840),
                Vec3::new(0.500, 0.540, 0.580),
            ],
            ..Self::moon(seed)
        }
        .made()
    }

    /// Its radius in metres (10 km and more; smaller bodies are an
    /// [`crate::asteroid::Asteroid`]).
    pub fn radius(mut self, metres: f64) -> Self {
        self.radius = metres.max(10_000.0);
        self.made()
    }

    /// How high the ground stands and how deep its craters are, 1 as they
    /// come.
    pub fn relief(mut self, by: f32) -> Self {
        self.relief = by.clamp(0.0, 2.0);
        self
    }

    /// How much of the ground craters cover, 0 to 1.
    pub fn craters(mut self, share: f32) -> Self {
        self.craters = share.clamp(0.0, 1.0);
        self
    }

    /// How many basins are filled with dark lava, and how many young craters
    /// have bright rays.
    pub fn plains_and_rays(mut self, plains: u32, rayed: u32) -> Self {
        (self.plains, self.rayed) = (plains.min(40), rayed.min(200));
        self.made()
    }

    /// Long cracks with a ridge on either side, as ice has, 0 to 1. Their
    /// stain is the colour of [`Self::PLAIN`].
    pub fn cracks(mut self, strength: f32) -> Self {
        self.cracks = strength.clamp(0.0, 1.0);
        self
    }

    /// The mean linear colours of the ground's sets, in their order.
    pub fn colors(mut self, sets: [Vec3; Self::SETS]) -> Self {
        self.colors = sets;
        self
    }

    /// Works out the basins and the young craters.
    fn made(mut self) -> Self {
        let mut rng = SplitMix64::new(u64::from(self.seed) ^ 0xBA51);
        let way = |rng: &mut SplitMix64| {
            let y = f64::from(rng.range(-1.0, 1.0));
            let (s, c) = f64::from(rng.range(0.0, std::f32::consts::TAU)).sin_cos();
            let r = (1.0 - y * y).sqrt();
            DVec3::new(r * c, y, r * s)
        };
        // Most of the dark plains lie on one side, as the Moon's do.
        let side = way(&mut rng);
        self.basins = (0..self.plains)
            .map(|i| {
                let stray = if i % 5 == 4 { 3.0 } else { 0.85 };
                Basin {
                    middle: (side + way(&mut rng) * stray).normalize(),
                    wide: 0.16
                        + 0.26 * rng.unit() * rng.unit()
                        + 0.14 * (1.0 - i as f32 / 13.0).max(0.0),
                }
            })
            .collect();
        self.young = (0..self.rayed)
            .map(|i| Young {
                middle: way(&mut rng),
                radius: (self.radius * 0.026) as f32 / (1.0 + i as f32 * 0.45)
                    * rng.range(0.7, 1.1),
                rays: rng.range(0.2, 1.0).sqrt(),
                salt: rng.next_u64() as u32,
            })
            .collect();
        self
    }

    /// How high its plain ground stands over its radius, metres. Small moons
    /// are rougher for their size: nothing pulls them flat.
    fn lift(&self) -> f32 {
        (self.radius as f32 * 0.06).min(8_000.0) * self.relief.max(0.1)
    }

    /// 0 in the highlands to 1 on a plain of dark lava.
    fn plain(&self, p: DVec3, finest: f32) -> f32 {
        if self.basins.is_empty() {
            return 0.0;
        }
        let r = self.radius;
        let ragged = fbm(p, self.seed ^ 0x3A2E, r * 0.24, 12, 0.56, finest);
        let d = p / r;
        let deep = self.basins.iter().fold(-9.0f32, |best, b| {
            best.max(1.0 - d.distance(b.middle) as f32 / b.wide)
        });
        smoothstep(0.0, 0.09, deep + ragged * 0.50 - 0.03)
    }

    /// The large young craters, and how much of their dust lies here.
    fn youngest(&self, d: DVec3, finest: f32) -> Dent {
        let mut all = Dent::default();
        for c in &self.young {
            let off = (d - c.middle) * self.radius;
            let x = off.length() as f32 / c.radius;
            if x > RAYS {
                continue;
            }
            if x < REACH {
                let here = Crater {
                    radius: c.radius,
                    age: 0.0,
                }
                .at(x);
                // Wide ones fall back into terraces, flat floors and a peak.
                let wide = smoothstep(6_000.0, 20_000.0, c.radius);
                let floor = -0.105 * c.radius;
                let steps = f64::from(c.radius) * 0.35;
                let wall = fbm(off, c.salt, steps, 6, 0.5, finest) * 0.05 * c.radius;
                let low = here.height.max(floor + wall * 0.35);
                let peak =
                    0.085 * c.radius * (1.0 - smoothstep(0.0, 0.24, x + wall / c.radius * 2.0));
                all.height += here.height
                    + (low + peak + wall * smoothstep(1.5, 0.7, x) - here.height) * wide;
                all.fresh = all.fresh.max(here.fresh * 0.9);
            }
            // Rays: streaks that run outward, each of its own length.
            let out = (off / c.radius as f64).normalize_or(DVec3::X);
            let streak = noise(out * 3.7, c.salt) + 0.8 * noise(out * 11.0, c.salt ^ 7);
            let broken =
                0.6 + 0.7 * fbm(off, c.salt ^ 3, f64::from(c.radius) * 2.2, 7, 0.6, finest);
            let reach = 1.0 - smoothstep(0.1, 1.0, x / RAYS);
            let near = smoothstep(4.0, 1.0, x);
            let ray = (2.6 * smoothstep(0.0, 0.55, streak) * broken * reach + near * 0.7) * c.rays;
            all.fresh = all.fresh.max(ray * smoothstep(0.6, 1.2, x));
        }
        all
    }

    /// Cracks: how near one is (1 in it) and how high its banks stand.
    fn crack(&self, p: DVec3, finest: f32) -> (f32, f32) {
        let (mut stain, mut high) = (0.0f32, 0.0);
        if self.cracks <= 0.0 {
            return (stain, high);
        }
        let mut wave = self.radius * 0.62;
        let mut wide = self.radius as f32 * 0.0042;
        for i in 0..11u32 {
            // Ice breaks where it is pulled, so those of one age run about
            // the same way, and cross the older ones.
            let turn = f64::from(lowbias32(self.seed ^ (i * 0x51))) * (TAU / 4_294_967_296.0);
            let rise = f64::from(i % 3) - 1.0;
            let pull = DVec3::new(turn.cos(), rise * 0.7, turn.sin()).normalize();
            let q = p + pull * (p.dot(pull) * 2.0);
            let n = noise(q / wave, self.seed ^ 0xC7AC ^ (i * 77));
            let share = seen(f64::from(wide) * 4.0, finest);
            if share <= 0.0 {
                break;
            }
            // The bends move a line by no more than this.
            if n.abs() < 0.16 {
                let bend = fbm(p, self.seed ^ 0xC2AC ^ (i * 91), wave * 0.3, 5, 0.5, finest) * 0.08;
                // Metres from the line where the noise is nothing.
                let off = (n + bend).abs() * wave as f32 * 0.28;
                if off < wide * 4.0 {
                    let x = off / wide;
                    let bank = (-(x - 1.1).powi(2) * 3.0).exp() - 0.7 * (-x * x * 4.0).exp();
                    high += bank * wide.min(900.0) * 0.16 * share;
                    // The young are stained the most.
                    let strong = 0.35 + 0.65 * ((i * 5 + 2) % 7) as f32 / 6.0;
                    stain = stain.max((1.0 - smoothstep(0.5, 2.4, x)) * share * strong);
                }
            }
            // Many of about one size, then ever finer ones.
            let (w, t) = if i < 6 { (0.86, 0.85) } else { (0.40, 0.40) };
            wave *= w;
            wide *= t;
        }
        (stain * self.cracks, high * self.cracks)
    }

    fn dents(&self, p: DVec3, plain: f32, finest: f32) -> Dent {
        let r = self.radius;
        let up = p / p.length();
        let mut all = Dent::default();
        let mut add = |strewn: Strewn, share: f32, bright: f32| {
            if share > 0.0 {
                let d = strewn.at(p, finest, Some(r));
                all.height += d.height * share;
                all.fresh = all.fresh.max(d.fresh * share * bright);
            }
        };
        let great = r * 0.62;
        // The lava drowned the old large craters of the plains.
        add(
            Strewn {
                seed: self.seed ^ 0x61,
                cell: great,
                octaves: 6,
                share: self.craters * 0.5,
                layers: 4,
            },
            1.0 - 0.94 * plain,
            1.0,
        );
        let small = great / 64.0;
        add(
            Strewn {
                seed: self.seed ^ 0x62,
                cell: small,
                octaves: 5,
                share: self.craters * 0.45,
                layers: 3,
            },
            1.0 - 0.55 * plain,
            0.75,
        );
        let tiny = small / 32.0;
        let octaves = (tiny / 7.0).log2().ceil().max(1.0) as u32;
        add(
            Strewn {
                seed: self.seed ^ 0x63,
                cell: tiny,
                octaves,
                share: self.craters * 0.38,
                layers: 2,
            },
            1.0,
            0.4,
        );
        let young = self.youngest(up, finest);
        all.height += young.height;
        all.fresh = all.fresh.max(young.fresh);
        all
    }

    fn weights(&self, at: &GroundAt) -> [f32; Self::SETS] {
        let p = at.direction * self.radius;
        let finest = at.finest_m;
        let plain = self.plain(p, finest).max(self.crack(p, finest).0);
        let fresh = self.dents(p, plain, finest).fresh;
        let patchy = fbm(p, self.seed ^ 0x88, 1_300.0, 9, 0.55, finest);
        let rock = smoothstep(0.17, 0.30, at.slope + patchy * 0.06);
        let fresh = (fresh * (1.0 + patchy * 0.5)).clamp(0.0, 1.0) * (1.0 - rock);
        let left = 1.0 - rock - fresh;
        [left * (1.0 - plain), left * plain, fresh, rock]
    }

    /// The texture sets of its ground, in the order of
    /// [`GlobeGenerator::paint`] and in this moon's colours.
    pub fn layers(&self) -> EngineResult<GroundLayers> {
        let dust = texture_layer(NaturalLayer::MoonDust);
        let rock = texture_layer(NaturalLayer::RockFace);
        let sets = [&dust, &dust, &dust, &rock];
        let layers = (sets.iter().zip(&self.colors))
            .map(|(l, c)| tinted(l, *c))
            .collect();
        let stone = |c: Vec3| crate::color::Color {
            r: c.x,
            g: c.y,
            b: c.z,
            a: 1.0,
        };
        GroundLayers::new(layers)?
            .with_stones(
                Self::DUST,
                Stones::new(0.35, 0.10, stone(self.colors[0])).like_ground(0.6),
            )?
            .with_stones(
                Self::PLAIN,
                Stones::new(0.35, 0.12, stone(self.colors[1])).like_ground(0.6),
            )?
            .with_stones(
                Self::FRESH,
                Stones::new(0.8, 0.22, stone(self.colors[2])).like_ground(0.7),
            )?
            .with_stones(
                Self::ROCK,
                Stones::new(0.6, 0.25, stone(self.colors[3])).like_ground(0.7),
            )
    }

    /// The ground one walks on: [`GlobeGround`] in this moon's colours, with
    /// stones, and blocks that craters threw out. Call it once, behind a
    /// loading screen.
    pub fn ground(&self, world: &mut World) -> EngineResult<GlobeGround> {
        let layers = self.layers()?;
        let rock = tinted(
            &texture_layer(NaturalLayer::RockFace),
            self.colors[Self::ROCK],
        );
        let kinds = [0u32, 1, 2, 3, 4];
        let made = crate::parallel::build_all(&kinds, |&k| {
            let mut model = rock_model_with(RockShape::Block, k ^ self.seed, None)?;
            for mesh in [&mut model.near, &mut model.mid, &mut model.far] {
                rock.apply_triplanar(mesh)?;
            }
            Ok(model)
        })?;
        let blocks: Vec<(LodId, f32, f32)> = made
            .iter()
            .map(|m| Ok((world.spawn_lod(m.lod_levels_scaled(2.0))?, m.foot, m.height)))
            .collect::<EngineResult<_>>()?;
        let moon = self.clone();
        let c = self.colors[Self::DUST];
        let dust = crate::color::Color {
            r: c.x,
            g: c.y,
            b: c.z,
            a: 1.0,
        };
        Ok(GlobeGround::new(StreamSettings::default())
            .terrain(move |t| {
                t.with_ground_layers(Some(layers.clone()))
                    .with_grass(None)
                    .with_color(dust)
                    .with_dry_ground(dust)
            })
            .dress(move |here, tile| moon.strew(&blocks, here, tile)))
    }

    /// Blocks on one tile: many round young craters, one here and there
    /// elsewhere.
    fn strew(
        &self,
        blocks: &[(LodId, f32, f32)],
        here: &ChartLand,
        tile: &mut Tile,
    ) -> EngineResult<()> {
        let (min, max) = (tile.min(), tile.max());
        let many = |x: f32, z: f32| {
            let at = here.at(x, z);
            let w = self.weights(&at);
            0.05 + 0.75 * w[Self::FRESH] + 0.35 * w[Self::ROCK]
        };
        for (salt, spacing, sizes) in [
            (11u32, 3.0, (0.08, 0.3)),
            (12, 12.0, (0.3, 1.1)),
            (13, 60.0, (1.0, 3.0)),
        ] {
            let places = Scatter::new(tile.seed() ^ salt)
                .rect(min.x, min.y, max.x, max.y)
                .spacing(spacing)
                .scale_range(sizes.0, sizes.1)
                .on_ground(|x, z| here.height(x, z))
                .places()?;
            for (i, place) in places.into_iter().enumerate() {
                let roll = lowbias32(tile.seed() ^ salt ^ (i as u32).wrapping_mul(0x9E37_79B1));
                let p = place.position;
                if crate::rng::unit_of_u32(roll) > many(p.x, p.z) {
                    continue;
                }
                let (id, foot, height) = blocks[roll as usize % blocks.len()];
                // Sunk into the dust by a part of its own height.
                let sunk =
                    height * place.scale * (0.15 + 0.3 * crate::rng::unit_of_u32(lowbias32(roll)));
                let place = crate::place::Place {
                    position: p - Vec3::Y * sunk,
                    ..place
                };
                tile.place(id, place);
                if place.scale > 0.25 {
                    tile.add_solid(rock_solid(foot, height, &place));
                }
            }
        }
        Ok(())
    }
}

/// A texture set with its colours scaled so that they come to `mean` (linear).
fn tinted(layer: &TextureLayer, mean: Vec3) -> TextureLayer {
    let mut made = layer.clone();
    let mut texels = layer.albedo.texels().into_owned();
    let linear: Vec<f32> = (0..=255)
        .map(|i| crate::srgb::to_linear(i as f32 / 255.0))
        .collect();
    let mut sum = [0.0f64; 3];
    for t in texels.chunks_exact(4) {
        for (s, v) in sum.iter_mut().zip(t) {
            *s += f64::from(linear[*v as usize]);
        }
    }
    let n = (texels.len() / 4).max(1) as f64;
    // One step per value a texel can have.
    let to: [Vec<u8>; 3] = std::array::from_fn(|c| {
        let by = mean[c] / (sum[c] / n).max(1e-4) as f32;
        let s = |v: &f32| (crate::srgb::from_linear((v * by).clamp(0.0, 1.0)) * 255.0 + 0.5) as u8;
        linear.iter().map(s).collect()
    });
    for t in texels.chunks_exact_mut(4) {
        for c in 0..3 {
            t[c] = to[c][t[c] as usize];
        }
    }
    made.albedo = texels.into();
    made.albedo.pack();
    made
}

impl GlobeGenerator for AirlessGlobe {
    fn radius_m(&self) -> f64 {
        self.radius
    }

    fn has_plants(&self) -> bool {
        false
    }

    fn highest_m(&self) -> f32 {
        self.lift() * 2.3
    }

    fn height(&self, direction: DVec3, finest_m: f32) -> f64 {
        let p = direction * self.radius;
        let plain = self.plain(p, finest_m);
        let size = (self.radius as f32 / 1.7e6).min(1.0);
        let old = fbm(p, self.seed ^ 0x11, self.radius * 0.4, 14, 0.52, finest_m) * 2600.0 * size;
        // Hills of old rims and rubble, and ground that looks level and is
        // not level to the foot.
        let hills = fbm(p, self.seed ^ 0x14, 15_000.0, 6, 0.58, finest_m) * 620.0 * size;
        let old = old + hills;
        let uneven = fbm(p, self.seed ^ 0x12, 340.0, 9, 0.5, finest_m) * 11.0;
        let wrinkles = noise(p / 31_000.0, self.seed ^ 0x13).abs();
        let sea = -2300.0 * size + smoothstep(0.10, 0.0, wrinkles) * 110.0 * size + old * 0.06;
        let base = old + (sea - old) * plain + uneven;
        let crack = self.crack(p, finest_m).1;
        // The radius is that of its deepest hollows: below 0 there would be a
        // sea's floor on any other globe.
        let h = (base + self.dents(p, plain, finest_m).height) * self.relief + crack + self.lift();
        let h = if h < 20.0 {
            20.0 / (1.0 + (20.0 - h) * 0.05)
        } else {
            h
        };
        let most = self.highest_m();
        // No rim of a rim of a rim stands higher than told.
        f64::from(if h > most * 0.7 {
            most * (1.0 - 0.3 * (-(h / most - 0.7) / 0.3).exp())
        } else {
            h
        })
    }

    fn cover(&self, at: &GroundAt) -> Cover {
        let w = self.weights(at);
        let mut color: Vec3 = w.iter().zip(&self.colors).map(|(w, c)| *c * *w).sum();
        let p = at.direction * self.radius;
        let mottled = fbm(
            p,
            self.seed ^ 0x21,
            self.radius * 0.07,
            14,
            0.62,
            at.finest_m,
        );
        color *= 1.0 + mottled * 0.34;
        Cover {
            color,
            roughness: 0.97,
        }
    }

    fn paint(&self, at: &GroundAt) -> [f32; MAX_GROUND_LAYERS] {
        let mut all = [0.0; MAX_GROUND_LAYERS];
        all[..Self::SETS].copy_from_slice(&self.weights(at));
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ways(n: usize) -> impl Iterator<Item = DVec3> {
        let turn = std::f64::consts::PI * (3.0 - 5f64.sqrt());
        (0..n).map(move |i| {
            let y = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let (s, c) = (turn * i as f64).sin_cos();
            let r = (1.0 - y * y).sqrt();
            DVec3::new(r * c, y, r * s)
        })
    }

    #[test]
    fn a_moons_ground_has_no_steps_and_stays_below_its_highest() {
        for moon in [AirlessGlobe::moon(4), AirlessGlobe::ice(2)] {
            for d in ways(300) {
                let h = moon.height(d, 0.0);
                assert!(h < f64::from(moon.highest_m()), "{h}");
                assert!(h > 0.0, "{h}");
                let beside = (d * moon.radius + d.any_orthonormal_vector() * 0.02).normalize();
                let step = (moon.height(beside, 0.0) - h).abs();
                assert!(step < 0.12, "a step of {step} m in 2 cm");
            }
        }
    }

    #[test]
    fn its_sets_always_come_to_one() {
        let moon = AirlessGlobe::moon(4);
        let (mut dark, mut n) = (0.0, 0.0);
        for d in ways(300) {
            let at = GroundAt {
                direction: d,
                height: 0.0,
                slope: 0.02,
                finest_m: 3000.0,
            };
            let w = moon.weights(&at);
            assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-4 && w.iter().all(|w| *w >= 0.0));
            dark += w[AirlessGlobe::PLAIN];
            n += 1.0;
        }
        assert!(
            (0.04..0.5).contains(&(dark / n)),
            "dark plains: {}",
            dark / n
        );
    }
}
