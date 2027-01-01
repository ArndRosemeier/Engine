//! The sky of open space: stars from a list, the glow of a galaxy, suns and
//! planets, seen from a ship, a station or through a window.
//!
//! [`SpaceSky`], set with [`crate::world::World::set_space_sky`], is drawn
//! behind the whole scene. Nothing in it has a horizon, so a camera may turn
//! any way. It holds:
//!
//! * [`SkyStar`]s: a direction, a magnitude and a temperature each, and a
//!   distance if they should shift as the ship travels
//!   ([`SpaceSky::moved`]). A game with a galaxy of its own hands over the
//!   stars of that galaxy; [`scattered_stars`] makes some up.
//! * a [`SkyGlow`]: everything too faint and too many to list (the band of
//!   a galaxy, nebulae), baked once from any function of the direction.
//! * [`SkySun`]s and [`Planet`]s with their true places and sizes in
//!   metres. A planet is worked out per pixel: land, sea, clouds and their
//!   shadows, craters, bands and storms, city lights, air that glows at the
//!   rim and turns red at dusk, rings, and the shadows bodies throw on each
//!   other. No textures are loaded, and it stays sharp from a dot to a low
//!   orbit.
//!
//! **Air.** [`SpaceSky::air`] says how much of the world's usual sky lies
//! between the eye and space: 0 (the default) is a vacuum, 1 the full
//! [`crate::world::World::set_physical_sky`] or gradient sky. In between the
//! blue thins out, the haze with it, and the stars come through, so a camera
//! can leave the ground for orbit without a cut ([`SpaceSky::air_above`]).
//!
//! **Bent light.** [`SpaceSky::lens`] bends all of it round one point, as a
//! black hole does ([`SkyLens`]).
//!
//! **Light.** Unless [`SpaceSky::lights`] is off, the first sun is the
//! scene's sun: its direction and colour light every surface, it goes dark
//! while a planet stands before it, and sunlit planets throw a faint light
//! of their own colour into the shadows. The rest is black, as it is out
//! there: give a ship lamps.
//!
//! These bodies are a backdrop: nothing collides with them and the scene's
//! own geometry always lies in front.

use crate::color::Color;
use crate::error::{EngineError, EngineResult};
use crate::proc::Noise;
use crate::rng::{smoothstep, SplitMix64};
use glam::{DVec3, Quat, Vec3};
use std::sync::Arc;

/// Most planets and moons in one [`SpaceSky`].
pub const MAX_PLANETS: usize = 8;
/// Most suns in one [`SpaceSky`].
pub const MAX_SUNS: usize = 4;
/// Most stars in one [`SpaceSky`].
pub const MAX_SKY_STARS: usize = 1 << 20;

/// The colour a thing glows in at `kelvin`, linear, its brightest part 1.
/// Red dwarfs near 3000, sunlight near 5800, blue giants above 15000.
pub fn glow_colour(kelvin: f32) -> Vec3 {
    // Planck's law at three wavelengths (nm), against that of 6500 K, which
    // counts as white.
    let t = kelvin.clamp(800.0, 60_000.0);
    let c = Vec3::new(611.0, 549.0, 465.0).to_array().map(|nm| {
        let x = 1.438_777e7 / nm;
        ((x / 6500.0).exp() - 1.0) / ((x / t).exp() - 1.0)
    });
    let c = Vec3::from(c);
    c / c.max_element().max(1e-20)
}

/// One star of a [`SpaceSky`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyStar {
    /// Where it stands from the middle of the list, a unit direction.
    pub toward: Vec3,
    /// How far off, in any unit (parsecs, light years): the unit of
    /// [`SpaceSky::moved`]. 0: so far that travelling never shifts it.
    pub away: f32,
    /// How bright it looks from the middle of the list: astronomers' way,
    /// 0 a very bright star, 6 the faintest an eye sees.
    pub magnitude: f32,
    /// How hot it is, which gives its colour ([`glow_colour`]).
    pub kelvin: f32,
}

impl SkyStar {
    pub fn new(toward: impl Into<Vec3>, magnitude: f32, kelvin: f32) -> Self {
        Self {
            toward: toward.into().normalize_or(Vec3::Y),
            away: 0.0,
            magnitude,
            kelvin,
        }
    }

    /// Its distance, so it shifts as [`SpaceSky::moved`] grows.
    pub fn away(mut self, distance: f32) -> Self {
        self.away = distance;
        self
    }

    /// As the graphics card takes it: place, and colour times light.
    pub(crate) fn packed(&self) -> [f32; 8] {
        let c = glow_colour(self.kelvin) * 10f32.powf(-0.4 * self.magnitude.clamp(-12.0, 20.0));
        let d = self.toward;
        [d.x, d.y, d.z, self.away.max(0.0), c.x, c.y, c.z, 0.0]
    }
}

/// Stars made up from a seed, as many bright and faint ones as a real sky
/// has. With a `glow` they crowd where it is bright, so a galaxy's band is
/// full of them.
pub fn scattered_stars(seed: u64, count: usize, glow: Option<&SkyGlow>) -> Vec<SkyStar> {
    let mut rng = SplitMix64::new(seed);
    let count = count.min(MAX_SKY_STARS);
    let brightest = glow.map_or(0.0, |g| {
        let light = g.texels.iter().map(|t| t[0] + t[1] + t[2]);
        light.fold(0.0f32, f32::max)
    });
    let mut stars = Vec::with_capacity(count);
    while stars.len() < count {
        let y = rng.range(-1.0, 1.0);
        let (s, c) = rng.range(0.0, std::f32::consts::TAU).sin_cos();
        let flat = (1.0 - y * y).sqrt();
        let toward = Vec3::new(c * flat, y, s * flat);
        if let Some(g) = glow.filter(|_| brightest > 0.0) {
            let share = g.at(toward).element_sum() / brightest;
            if !rng.chance(0.12 + 0.88 * share.sqrt()) {
                continue;
            }
        }
        // Four times as many for every magnitude fainter, up to 8.5.
        let magnitude = 8.5 + rng.unit().max(1e-7).log10() / 0.52;
        // Most are cool; the hot ones are few.
        let kelvin = 2600.0 + 4400.0 * rng.unit() + 18_000.0 * rng.unit().powi(4);
        stars.push(SkyStar::new(toward, magnitude, kelvin));
    }
    stars
}

/// The light of all that is too faint to list, all round: a cube of
/// `size` x `size` texels a side, linear colour, 1 as bright as a lit wall.
#[derive(Clone, Debug, PartialEq)]
pub struct SkyGlow {
    size: u32,
    texels: Vec<[f32; 3]>,
}

impl SkyGlow {
    /// Ask `light` for every direction, on all cores. 256 to 512 texels a
    /// side are plenty for clouds of light. Takes up to a second: do it on a
    /// loading thread and keep the result in an `Arc`.
    pub fn from_fn(size: u32, light: impl Fn(Vec3) -> Vec3 + Sync) -> EngineResult<Self> {
        if !(1..=2048).contains(&size) {
            return bad("a sky glow has 1 to 2048 texels a side");
        }
        let rows: Vec<u32> = (0..6 * size).collect();
        let texels = crate::parallel::build_all(&rows, |&row| {
            Ok((0..size)
                .map(|x| {
                    let c = light(cube_direction(row / size, x, row % size, size));
                    let c = if c.is_finite() { c } else { Vec3::ZERO };
                    c.clamp(Vec3::ZERO, Vec3::splat(1000.0)).to_array()
                })
                .collect::<Vec<_>>())
        })?;
        Ok(Self {
            size,
            texels: texels.into_iter().flatten().collect(),
        })
    }

    pub fn size(&self) -> u32 {
        self.size
    }

    /// The texels of face 0 to 5 (+X, -X, +Y, -Y, +Z, -Z), row by row.
    pub(crate) fn texels(&self) -> &[[f32; 3]] {
        &self.texels
    }

    /// Its light in a direction (the nearest texel's).
    pub fn at(&self, toward: Vec3) -> Vec3 {
        let (face, u, v) = cube_place(toward);
        let i = |t: f32| (((t * 0.5 + 0.5) * self.size as f32) as u32).min(self.size - 1);
        let at = (face * self.size + i(v)) * self.size + i(u);
        Vec3::from(self.texels[at as usize])
    }
}

/// The direction of a texel's middle in a cube map (WebGPU's face layout).
fn cube_direction(face: u32, x: u32, y: u32, size: u32) -> Vec3 {
    let at = |i: u32| (i as f32 + 0.5) / size as f32 * 2.0 - 1.0;
    let (u, v) = (at(x), at(y));
    match face {
        0 => Vec3::new(1.0, -v, -u),
        1 => Vec3::new(-1.0, -v, u),
        2 => Vec3::new(u, 1.0, v),
        3 => Vec3::new(u, -1.0, -v),
        4 => Vec3::new(u, -v, 1.0),
        _ => Vec3::new(-u, -v, -1.0),
    }
    .normalize()
}

/// The face a direction falls on, and where on it (-1..1).
fn cube_place(d: Vec3) -> (u32, f32, f32) {
    let a = d.abs();
    let m = a.max_element().max(1e-20);
    let d = d / m;
    if a.x >= m {
        (u32::from(d.x < 0.0), -d.z * d.x.signum(), -d.y)
    } else if a.y >= m {
        (2 + u32::from(d.y < 0.0), d.x, d.z * d.y.signum())
    } else {
        (4 + u32::from(d.z < 0.0), d.x * d.z.signum(), -d.y)
    }
}

/// A galaxy seen from inside, for games without one of their own: hand
/// [`GalaxyGlow::light`] to [`SkyGlow::from_fn`], alone or with more added.
#[derive(Clone, Debug)]
pub struct GalaxyGlow {
    /// Towards the pole of its disc; the band runs at right angles to it.
    pub pole: Vec3,
    /// Towards its middle, where the band is widest and warmest.
    pub centre: Vec3,
    /// How bright the band is (0.02 a dark-adapted eye's, 0.15 a painter's).
    pub brightness: f32,
    /// How much dark dust lies in the band, 0..1.
    pub dust: f32,
    /// Glowing clouds of gas along the band and off it: their colours, and
    /// how much of the sky they take (0..1).
    pub nebulae: Vec<(Color, f32)>,
    noise: Noise,
}

impl GalaxyGlow {
    pub fn new(seed: u32) -> Self {
        Self {
            pole: Vec3::Y,
            centre: Vec3::Z,
            brightness: 0.16,
            dust: 0.8,
            nebulae: Vec::new(),
            noise: Noise::new(seed),
        }
    }

    /// Its light in one direction.
    pub fn light(&self, toward: Vec3) -> Vec3 {
        let n = &self.noise;
        let pole = self.pole.normalize_or(Vec3::Y);
        let mid = (self.centre - pole * self.centre.dot(pole))
            .normalize_or(pole.any_orthonormal_vector());
        let high = toward.dot(pole);
        let ahead = toward.dot(mid) * 0.5 + 0.5;
        // Nothing in it is a clean stripe: its edges wander and fray.
        let wander = fbm(n, toward * 2.1, 4, 2.0, 0.5);
        let fray = fbm(n, toward * 7.0 + Vec3::splat(11.0), 5, 2.1, 0.58);
        let wide = 0.06 + 0.12 * ahead * ahead * ahead;
        let h = (high + wander * 0.07) / (wide * (1.0 + 0.5 * fray));
        let band = (-h * h).exp() + 0.16 * (-h.abs() * 0.8).exp();
        let bulge = (-(1.0 - toward.dot(mid)) * 9.0 - (high / 0.2).powi(2)).exp();
        let dust = fbm(n, toward * 31.0 + Vec3::splat(3.0), 5, 2.1, 0.7);
        let clouds = (0.55 + 1.5 * fray + 0.9 * dust).max(0.04);
        let warm = Vec3::new(1.0, 0.80, 0.66).lerp(
            Vec3::new(0.46, 0.66, 1.0),
            smoothstep(0.98, 0.55, ahead + 0.25 * fray),
        );
        let mut c = warm * (band * (0.35 + 0.65 * ahead) * clouds)
            + Vec3::new(1.0, 0.74, 0.52) * bulge * (1.0 + 0.9 * dust);
        // Lanes of dust: thin sheets seen edge on, close to the middle line.
        let lane = 1.0 - fbm(n, toward * 5.3 + Vec3::splat(wander), 8, 2.15, 0.62).abs() * 3.0;
        let near = (-(high + wander * 0.05).powi(2) / (wide * wide * 0.45)).exp();
        let dark = smoothstep(0.25, 0.95, lane) * near * self.dust.clamp(0.0, 1.0);
        c *= (Vec3::new(-2.9, -3.2, -3.6) * dark).exp();
        for (i, (colour, share)) in self.nebulae.iter().enumerate() {
            let off = Vec3::splat(37.0 * (i + 1) as f32);
            let q = toward * 1.7 + off;
            let bend = Vec3::new(
                n.sample3(q * 1.3),
                n.sample3(q * 1.3 + Vec3::X * 9.0),
                n.sample3(q * 1.3 + Vec3::Y * 9.0),
            );
            let body =
                fbm(n, q + bend * 0.7, 3, 2.0, 0.5) + (share - 0.5) * 0.9 - high * high * 0.25;
            let strands = 1.0 - fbm(n, q * 3.1 + bend * 1.4, 6, 2.1, 0.6).abs() * 2.6;
            let thick = smoothstep(-0.12, 0.62, body);
            // Bright strands burn out towards white, the rest stays dim.
            let lit = thick * thick * (0.16 + 0.84 * strands.max(0.0).powi(3)) * 1.5;
            c += colour
                .to_vec3()
                .lerp(Vec3::splat(0.55), 0.10 + 0.25 * lit.min(1.0))
                * lit;
        }
        (c * self.brightness).max(Vec3::ZERO)
    }
}

/// Octaves of noise, -1..1. Each is turned against the last: on a sky one
/// looks along the lattice, and its planes would show as straight edges.
fn fbm(noise: &Noise, p: Vec3, octaves: u32, lacunarity: f32, gain: f32) -> f32 {
    let turn = Quat::from_xyzw(0.36, 0.48, -0.60, 0.53).normalize();
    let (mut p, mut amp, mut sum, mut norm) = (turn * p, 1.0, 0.0, 0.0);
    for _ in 0..octaves {
        sum += amp * noise.sample3(p);
        norm += amp;
        amp *= gain;
        p = turn * p * lacunarity;
    }
    sum / norm
}

/// A sun: a bright disc with a glow round it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkySun {
    pub toward: Vec3,
    /// Half its width in the sky, degrees (ours from Earth: 0.27).
    pub radius_deg: f32,
    /// Linear colour of its light, its brightest part about 1.
    pub color: Vec3,
    /// How much light it throws: 1 is Engine's usual daylight.
    pub light: f32,
    /// The glow round the disc, 1 the usual.
    pub glow: f32,
}

impl SkySun {
    pub fn new(toward: impl Into<Vec3>, kelvin: f32) -> Self {
        // A cooler sun than ours still looks nearly white to an eye that has
        // got used to it, so only a third of its colour is kept.
        let c = glow_colour(kelvin).lerp(Vec3::ONE, 0.65);
        Self {
            toward: toward.into().normalize_or(Vec3::Y),
            radius_deg: 0.3,
            color: c,
            light: 1.0,
            glow: 1.0,
        }
    }

    pub fn radius_deg(mut self, degrees: f32) -> Self {
        self.radius_deg = degrees;
        self
    }

    pub fn light(mut self, light: f32) -> Self {
        self.light = light;
        self
    }
}

/// The air round a [`Planet`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanetAir {
    /// What it scatters, linear: blue for air like ours.
    pub color: Vec3,
    /// 1 is a clear sky over a living world, 4 a thick shroud.
    pub density: f32,
    /// How far up it can be seen, as a share of the planet's radius.
    pub height: f32,
}

impl Default for PlanetAir {
    fn default() -> Self {
        Self {
            color: Vec3::new(0.17, 0.41, 1.0),
            density: 1.0,
            height: 0.035,
        }
    }
}

/// Rings round a [`Planet`]'s equator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanetRings {
    /// Where they begin and end, in radii of the planet.
    pub inner: f32,
    pub outer: f32,
    pub color: Color,
    /// How much light they stop, 0..1.
    pub density: f32,
}

/// How a planet's face looks. One set of rules draws them all; the numbers
/// make it an ocean world, a desert, a bare moon or a giant of gas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanetFace {
    pub seed: u32,
    /// A ball of gas: bands and storms in the three colours, no ground.
    pub gas: bool,
    /// Lowlands, uplands and heights (gas: the three kinds of band).
    pub colors: [Color; 3],
    /// Share of the ground under the sea, 0..1.
    pub sea: f32,
    pub sea_color: Color,
    /// How far down from the poles ice reaches, 0 none .. 1 all of it.
    pub ice: f32,
    /// How rough the ground looks in slanting light, 0..1.
    pub relief: f32,
    /// How thickly it is covered in craters, 0..1.
    pub craters: f32,
    /// Share of it under clouds, 0..1.
    pub clouds: f32,
    /// Lights of cities on the dark side, 0..1.
    pub cities: f32,
    pub city_color: Color,
}

impl PlanetFace {
    /// Seas, green and brown land, clouds and ice.
    pub fn living(seed: u32) -> Self {
        Self {
            seed,
            gas: false,
            colors: [
                Color::rgb(62, 84, 44),
                Color::rgb(142, 116, 78),
                Color::rgb(116, 104, 92),
            ],
            sea: 0.62,
            sea_color: Color::rgb(10, 38, 78),
            ice: 0.18,
            relief: 0.6,
            craters: 0.0,
            clouds: 0.5,
            cities: 0.0,
            city_color: Color::rgb(255, 190, 110),
        }
    }

    /// A bare, cratered world without air.
    pub fn barren(seed: u32) -> Self {
        Self {
            colors: [
                Color::rgb(92, 86, 80),
                Color::rgb(148, 138, 126),
                Color::rgb(176, 168, 156),
            ],
            sea: 0.0,
            ice: 0.0,
            relief: 0.7,
            craters: 1.0,
            clouds: 0.0,
            ..Self::living(seed)
        }
    }

    /// Red and ochre dust, dry basins, thin caps of ice.
    pub fn desert(seed: u32) -> Self {
        Self {
            colors: [
                Color::rgb(150, 82, 48),
                Color::rgb(196, 134, 84),
                Color::rgb(110, 66, 48),
            ],
            sea: 0.0,
            ice: 0.07,
            relief: 0.8,
            craters: 0.35,
            clouds: 0.06,
            ..Self::living(seed)
        }
    }

    /// Ice from pole to pole over a dark sea that shows in the cracks.
    pub fn frozen(seed: u32) -> Self {
        Self {
            colors: [
                Color::rgb(190, 206, 218),
                Color::rgb(226, 232, 236),
                Color::rgb(150, 166, 182),
            ],
            sea: 0.12,
            sea_color: Color::rgb(26, 60, 84),
            ice: 0.75,
            relief: 0.5,
            craters: 0.15,
            clouds: 0.12,
            ..Self::living(seed)
        }
    }

    /// A giant of gas with bands and storms.
    pub fn gas(seed: u32) -> Self {
        Self {
            gas: true,
            colors: [
                Color::rgb(222, 206, 180),
                Color::rgb(170, 116, 78),
                Color::rgb(198, 184, 172),
            ],
            sea: 0.0,
            ice: 0.0,
            relief: 0.0,
            craters: 0.0,
            clouds: 0.0,
            ..Self::living(seed)
        }
    }

    pub fn colors(mut self, low: Color, mid: Color, high: Color) -> Self {
        self.colors = [low, mid, high];
        self
    }

    /// Lights of cities on the dark side.
    pub fn cities(mut self, share: f32) -> Self {
        self.cities = share;
        self
    }
}

/// A planet or a moon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Planet {
    /// Its middle in the world, metres (`f64`: it may be millions of
    /// kilometres off).
    pub at: DVec3,
    pub radius_m: f64,
    /// How it stands: +Y of the turned frame is its north pole.
    pub turn: Quat,
    /// How far it has spun about its pole, degrees.
    pub spin_deg: f32,
    /// How far its clouds have drifted over the ground, degrees.
    pub drift_deg: f32,
    pub face: PlanetFace,
    pub air: Option<PlanetAir>,
    pub rings: Option<PlanetRings>,
}

impl Planet {
    pub fn new(at: impl Into<DVec3>, radius_m: f64, face: PlanetFace) -> Self {
        Self {
            at: at.into(),
            radius_m,
            turn: Quat::IDENTITY,
            spin_deg: 0.0,
            drift_deg: 0.0,
            face,
            air: None,
            rings: None,
        }
    }

    pub fn air(mut self, air: PlanetAir) -> Self {
        self.air = Some(air);
        self
    }

    pub fn rings(mut self, rings: PlanetRings) -> Self {
        self.rings = Some(rings);
        self
    }

    /// Lean its pole over.
    pub fn turn(mut self, turn: Quat) -> Self {
        self.turn = turn;
        self
    }

    pub fn spin_deg(mut self, degrees: f32) -> Self {
        self.spin_deg = degrees;
        self
    }

    /// About how light its face is on the whole, linear.
    fn mean_colour(&self) -> Vec3 {
        let f = &self.face;
        let [a, b, c] = f.colors.map(|c| c.to_vec3());
        let ground = (a + b + c) / 3.0;
        let open = ground.lerp(f.sea_color.to_vec3(), f.sea.clamp(0.0, 1.0));
        open.lerp(Vec3::splat(0.7), f.clouds.clamp(0.0, 1.0) * 0.6)
    }
}

/// Something that bends the light of all that lies behind it: a black hole, a
/// drive that folds space. The stars, the suns and the planets of the sky are
/// bent exactly, at no loss of sharpness, with the second image of each on the
/// far side; the scene in front stays as it is. For a ring of bent space that
/// runs through the scene see [`crate::ripples::Ripple`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyLens {
    /// Towards its middle, from the eye.
    pub toward: Vec3,
    /// The angle from its middle to the bright ring that a star right behind
    /// it is drawn out to, degrees. 0 bends nothing, so it may grow from there.
    pub ring_deg: f32,
    /// How far the stars near it are dragged along round it, as a share of a
    /// turn in radians: 0 for a thing at rest.
    pub drag: f32,
}

impl SkyLens {
    pub fn new(toward: impl Into<Vec3>, ring_deg: f32) -> Self {
        Self {
            toward: toward.into(),
            ring_deg,
            drag: 0.0,
        }
    }

    pub fn drag(mut self, drag: f32) -> Self {
        self.drag = drag;
        self
    }
}

/// All that is behind the scene out in space. See the [module](self).
#[derive(Clone, Debug, PartialEq)]
pub struct SpaceSky {
    pub stars: Arc<Vec<SkyStar>>,
    /// How bright the stars are drawn, 1 the usual.
    pub star_light: f32,
    pub glow: Option<Arc<SkyGlow>>,
    /// How far the eye has travelled among the stars since the list was
    /// made, in the unit of [`SkyStar::away`]. Near stars shift and change
    /// their brightness; nothing is uploaded again.
    pub moved: Vec3,
    /// How the stars and the glow are turned: for a ship that comes about
    /// while the game's own world stays as it is. `moved` is told as in the
    /// list, before the turn; suns, planets and `rush` are the world's.
    pub turn: Quat,
    /// Rushing through space: the way one goes, as long as how fast it
    /// looks (0..0.99). The stars crowd ahead, bluer and brighter, and
    /// draw out into streaks.
    pub rush: Vec3,
    /// What bends the light of the sky.
    pub lens: Option<SkyLens>,
    pub suns: Vec<SkySun>,
    pub planets: Vec<Planet>,
    /// How much of the world's own sky and haze is left, 0..1.
    pub air: f32,
    /// Whether the first sun and the planets light the scene.
    pub lights: bool,
}

impl Default for SpaceSky {
    fn default() -> Self {
        Self {
            stars: Arc::default(),
            star_light: 1.0,
            glow: None,
            moved: Vec3::ZERO,
            turn: Quat::IDENTITY,
            rush: Vec3::ZERO,
            lens: None,
            suns: Vec::new(),
            planets: Vec::new(),
            air: 0.0,
            lights: true,
        }
    }
}

/// The eye's true place in the world, for a camera in render space.
pub(crate) fn world_eye(eye: Vec3, origin: crate::space::RenderOrigin) -> DVec3 {
    let at = origin.horizontal();
    eye.as_dvec3() + DVec3::new(at.x, 0.0, at.z)
}

fn bad<T>(why: &str) -> EngineResult<T> {
    Err(EngineError::InvalidValue(why.into()))
}

impl SpaceSky {
    pub fn new(stars: impl Into<Arc<Vec<SkyStar>>>) -> Self {
        Self {
            stars: stars.into(),
            ..Self::default()
        }
    }

    pub fn glow(mut self, glow: impl Into<Arc<SkyGlow>>) -> Self {
        self.glow = Some(glow.into());
        self
    }

    /// The first is the one that lights the scene.
    pub fn sun(mut self, sun: SkySun) -> Self {
        self.suns.push(sun);
        self
    }

    pub fn planet(mut self, planet: Planet) -> Self {
        self.planets.push(planet);
        self
    }

    /// How much of the sky is left (see [`Self::air`]).
    pub fn with_air(mut self, air: f32) -> Self {
        self.air = air;
        self
    }

    /// The air left above an eye `height_m` up, where it halves every
    /// `half_m`: 5500 for a world like ours, as little as you like for a
    /// ring's or a dome's.
    pub fn air_above(height_m: f32, half_m: f32) -> f32 {
        0.5f32.powf(height_m.max(0.0) / half_m.max(1e-3)).min(1.0)
    }

    pub fn validate(&self) -> EngineResult<()> {
        let within = |v: f32, lo: f32, hi: f32| v.is_finite() && (lo..=hi).contains(&v);
        if self.stars.len() > MAX_SKY_STARS {
            return bad("a space sky holds at most 1048576 stars");
        }
        if self.suns.len() > MAX_SUNS || self.planets.len() > MAX_PLANETS {
            return bad("a space sky holds at most 4 suns and 8 planets");
        }
        if !within(self.air, 0.0, 1.0)
            || !within(self.star_light, 0.0, 100.0)
            || !self.moved.is_finite()
            || !self.turn.is_normalized()
            || !within(self.rush.length(), 0.0, 0.99)
        {
            return bad("space sky: air 0..1, star light 0..100, rush no longer than 0.99, a turn of length 1");
        }
        if let Some(l) = &self.lens {
            let dir = l.toward.is_finite() && l.toward.length_squared() > 1e-12;
            if !dir || !within(l.ring_deg, 0.0, 60.0) || !within(l.drag, 0.0, 1.0) {
                return bad("sky lens: a direction, a ring of 0..60 degrees, drag 0..1");
            }
        }
        for s in &self.suns {
            let dir = s.toward.is_finite() && s.toward.length_squared() > 1e-12;
            if !dir
                || !within(s.radius_deg, 0.001, 45.0)
                || !within(s.light, 0.0, 1000.0)
                || !within(s.glow, 0.0, 100.0)
                || !s.color.is_finite()
                || s.color.min_element() < 0.0
            {
                return bad(
                    "sun: a direction, radius 0.001..45 degrees, light 0..1000, glow 0..100",
                );
            }
        }
        for p in &self.planets {
            let f = &p.face;
            let shares = [f.sea, f.ice, f.relief, f.craters, f.clouds, f.cities];
            if !p.at.is_finite()
                || !(p.radius_m.is_finite() && p.radius_m > 0.0)
                || !p.turn.is_finite()
                || !p.turn.is_normalized()
                || !p.spin_deg.is_finite()
                || !p.drift_deg.is_finite()
                || shares.iter().any(|&s| !within(s, 0.0, 1.0))
            {
                return bad("planet: a place, a radius above 0, a turn, and a face of shares 0..1");
            }
            if let Some(a) = &p.air {
                let tint = a.color.is_finite() && a.color.min_element() >= 0.0;
                if !tint || !within(a.density, 0.0, 50.0) || !within(a.height, 0.001, 1.0) {
                    return bad("planet's air: density 0..50, height 0.001..1 of its radius");
                }
            }
            if let Some(r) = &p.rings {
                let order = within(r.inner, 1.0, 100.0) && within(r.outer, r.inner, 100.0);
                if !order || !within(r.density, 0.0, 1.0) {
                    return bad("rings: 1 <= inner <= outer <= 100 radii, density 0..1");
                }
            }
        }
        Ok(())
    }

    /// The share of the first sun that planets leave free, seen from `eye`.
    pub fn sun_seen_from(&self, eye: DVec3) -> f32 {
        let Some(sun) = self.suns.first() else {
            return 0.0;
        };
        let to = sun.toward.normalize_or(Vec3::Y).as_dvec3();
        let wide = f64::from(sun.radius_deg).to_radians();
        self.planets.iter().fold(1.0, |seen, p| {
            let there = p.at - eye;
            let far = there.length();
            if far <= p.radius_m {
                return 0.0;
            }
            let apart = there.cross(to).length().atan2(there.dot(to));
            let half = (p.radius_m / far).asin();
            // A small moon hides only as much of the disc as it covers.
            let cover = (half / wide).powi(2).min(1.0) as f32;
            let free = smoothstep(half - wide, half + wide, apart) as f32;
            seen * (1.0 - cover * (1.0 - free))
        })
    }

    /// The light sunlit planets throw at `eye` from above, from the side
    /// and from below.
    pub(crate) fn planet_shine(&self, eye: DVec3) -> [Vec3; 3] {
        let mut dome = [Vec3::ZERO; 3];
        let Some(sun) = self.suns.first() else {
            return dome;
        };
        let to_sun = sun.toward.normalize_or(Vec3::Y).as_dvec3();
        for p in &self.planets {
            let there = p.at - eye;
            let far = there.length().max(p.radius_m * 1.000_1);
            let to = there / far;
            // How much of its face is day, as seen from here.
            let day = (0.5 - 0.5 * to.dot(to_sun)) as f32;
            let share = (1.0 - (1.0 - (p.radius_m / far).powi(2)).sqrt()) as f32;
            let light = p.mean_colour() * sun.color * (sun.light * day * share);
            let y = to.y as f32;
            dome[0] += light * (0.35 + 0.65 * y.max(0.0));
            dome[1] += light * (0.35 + 0.65 * (1.0 - y.abs()));
            dome[2] += light * (0.35 + 0.65 * (-y).max(0.0));
        }
        dome
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cube_direction_finds_its_own_texel() {
        for face in 0..6 {
            for (x, y) in [(0, 0), (6, 1), (3, 7), (7, 7)] {
                let (f, u, v) = cube_place(cube_direction(face, x, y, 8));
                let i = |t: f32| ((t * 0.5 + 0.5) * 8.0) as u32;
                assert_eq!((f, i(u), i(v)), (face, x, y));
            }
        }
    }

    #[test]
    fn hot_stars_are_blue_and_cool_ones_red() {
        let (cool, white, hot) = (
            glow_colour(3000.0),
            glow_colour(6500.0),
            glow_colour(20_000.0),
        );
        assert!(cool.x > cool.y && cool.y > cool.z);
        assert!((white - Vec3::ONE).length() < 1e-3);
        assert!(hot.z > hot.y && hot.y > hot.x);
    }

    #[test]
    fn a_planet_before_the_sun_puts_out_its_light() {
        let world = Planet::new((0.0, 0.0, 1.0e8), 6.0e6, PlanetFace::living(1));
        let sky = SpaceSky::default()
            .sun(SkySun::new(Vec3::Z, 5800.0))
            .planet(world);
        assert_eq!(sky.sun_seen_from(DVec3::ZERO), 0.0);
        assert_eq!(sky.sun_seen_from(DVec3::new(0.0, 9.0e6, 0.0)), 1.0);
        let edge = sky.sun_seen_from(DVec3::new(0.0, 6.0e6, 0.0));
        assert!(edge > 0.2 && edge < 0.8, "{edge}");
        // From the day side it lights what looks at it; from the night side not.
        let day = sky.planet_shine(DVec3::new(0.0, 0.0, 1.1e8))[1];
        let night = sky.planet_shine(DVec3::new(0.0, 0.0, 0.9e8))[1];
        assert!(day.z > 0.05 && night.z < day.z * 0.01, "{day} {night}");
    }

    #[test]
    fn a_space_sky_refuses_what_cannot_be_drawn() {
        assert!(SpaceSky::default().validate().is_ok());
        assert!(SpaceSky::default().with_air(1.5).validate().is_err());
        let flat = Planet::new(DVec3::ZERO, 0.0, PlanetFace::gas(1));
        assert!(SpaceSky::default().planet(flat).validate().is_err());
        let rush = SpaceSky {
            rush: Vec3::X,
            ..SpaceSky::default()
        };
        assert!(rush.validate().is_err());
        let turn = SpaceSky {
            turn: Quat::from_xyzw(0.0, 0.0, 0.0, 2.0),
            ..SpaceSky::default()
        };
        assert!(turn.validate().is_err());
    }
}
