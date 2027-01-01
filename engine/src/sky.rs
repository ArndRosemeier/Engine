//! A physical sky with a day, a moon and weather (port of AssetGenerator's
//! `@futuremagic/sky`, itself from Scale's SkySystem).
//!
//! [`PhysicalSky`] says what time it is and what the weather does; the world
//! turns that into the sun or moon light, the sky-dome ambient, haze and
//! exposure each frame, and the sky pass draws a Preetham sky with a sun
//! disc and glow, twilight after sunset, a deep-blue night with stars, a
//! phased moon, and a cloud layer. This module is the numbers half: where
//! the sun and moon stand and what light they give, no GPU.

use glam::{Vec2, Vec2Swizzles, Vec3, Vec3Swizzles};

/// Days from one new moon to the next.
pub const SYNODIC_DAYS: f32 = 29.53;

/// Angular radius of the drawn sun and moon discs (about three times the
/// real ones, so they read on screen).
pub const SUN_RADIUS: f32 = 0.026;
pub const MOON_RADIUS: f32 = 0.024;

use crate::rng::smoothstep;

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Unit direction to the sun at `hour` (0..24) on a path like ~45°N around
/// the equinox: up at 6, highest at noon in the south (+z), down at 18. The
/// moon runs the same path, shifted by its phase.
pub fn sky_path(hour: f32) -> Vec3 {
    let t = (hour - 6.0) / 24.0 * std::f32::consts::TAU;
    let elev = t.sin() * 0.8;
    let az = t + 0.4;
    Vec3::new(
        az.cos() * elev.cos(),
        elev.sin(),
        az.sin() * elev.cos() * 0.6 + 0.35,
    )
    .normalize()
}

/// Lunar phase 0..1 (0 new, 0.5 full) `hours` into the game.
pub fn moon_phase(hours: f32, offset: f32) -> f32 {
    (hours / 24.0 / SYNODIC_DAYS + offset).rem_euclid(1.0)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moon {
    pub dir: Vec3,
    /// Direction sunlight falls on the moon from (sets the phase shown).
    pub sun_side: Vec3,
    /// Lit fraction of the disc, 0 new .. 1 full.
    pub lit: f32,
}

/// The moon at `hour` of a day `hours` into the game: it runs the sun's
/// path, lagging by its phase.
pub fn moon_at(hour: f32, hours: f32, sun: Vec3) -> Moon {
    MoonSpec::default().at(hour, hours, sun).moon
}

/// Most moons in a sky.
pub const MAX_MOONS: usize = 4;

/// One moon of a world with several (see
/// [`crate::world::World::set_moons`]): how big it looks, how fast it goes
/// through its phases, where in its cycle it starts and how its path is
/// tilted against the sun's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoonSpec {
    /// Disc size, 1 = the usual moon (0.1..8).
    pub size: f32,
    /// Days from one new moon to the next (Earth's: 29.53).
    pub period_days: f32,
    /// Where in its cycle it is on day 0 (0 new, 0.5 full).
    pub phase: f32,
    /// Its path turned this many degrees about the east-west line from the
    /// sun's (it rides higher or lower in the sky).
    pub tilt_deg: f32,
    /// Light it reflects, 1 = the usual moon.
    pub brightness: f32,
    /// Colour of its surface (and its light).
    pub color: Vec3,
    /// A broken moon: 0 whole .. 1 split by glowing fissures, with chunks
    /// missing from its rim.
    pub cracks: f32,
    /// A ribbon of tumbling debris along its whole path, horizon to horizon,
    /// densest round the moon: 0 none .. 1 thick.
    pub debris: f32,
    /// How wide that ribbon is, in degrees across the sky.
    pub debris_width_deg: f32,
    /// How bright its disc and its debris are drawn in the sky, times
    /// their usual brightness, apart from the light it throws on the land
    /// (`brightness`): a moon that should catch the eye without lighting
    /// the night like day.
    pub shine: f32,
    /// A broken moon's core still burning: 0 none .. 1 bright. Its light
    /// shows through the fissures and the torn-open side (where the inside
    /// of the moon lies bare), on the dark side as well as the lit one, and
    /// as a halo round the disc. Only drawn in the sky, not cast on the land.
    pub glow: f32,
    /// Colour of that light (linear RGB).
    pub glow_color: Vec3,
    /// A stream of rubble pouring from the torn side along its path: 0
    /// none .. 1 thick. Boulders near the wound (with a lit and a dark side,
    /// hiding what is behind them), smaller and denser farther out,
    /// drifting slowly away from the moon and tumbling as they go.
    pub shed: f32,
}

impl Default for MoonSpec {
    fn default() -> Self {
        Self {
            size: 1.0,
            period_days: SYNODIC_DAYS,
            phase: 0.3,
            tilt_deg: 0.0,
            brightness: 1.0,
            color: Vec3::ONE,
            cracks: 0.0,
            debris: 0.0,
            debris_width_deg: 6.0,
            shine: 1.0,
            glow: 0.0,
            glow_color: Vec3::new(0.75, 0.86, 1.0),
            shed: 0.0,
        }
    }
}

impl MoonSpec {
    pub fn new(size: f32, period_days: f32, phase: f32) -> Self {
        Self {
            size,
            period_days,
            phase,
            ..Self::default()
        }
    }

    pub fn tilt(mut self, degrees: f32) -> Self {
        self.tilt_deg = degrees;
        self
    }

    pub fn brightness(mut self, b: f32) -> Self {
        self.brightness = b;
        self
    }

    /// Surface colour as linear RGB (white: none).
    pub fn color(mut self, color: crate::color::Color) -> Self {
        self.color = color.to_vec3();
        self
    }

    /// A shattered moon: `cracks` (0..1) splits its face with glowing
    /// fissures and breaks chunks off its rim.
    pub fn cracked(mut self, cracks: f32) -> Self {
        self.cracks = cracks;
        self
    }

    /// A ribbon of debris along the moon's path across the sky, horizon to
    /// horizon and densest round the moon: `density` 0..1, `width_deg` how
    /// wide it is (1..30 degrees). Lit by the sun like the moon, so it has a
    /// bright and a dark side, and still faintly there by day.
    pub fn debris(mut self, density: f32, width_deg: f32) -> Self {
        self.debris = density;
        self.debris_width_deg = width_deg;
        self
    }

    /// How bright the disc and the debris are drawn, times their usual
    /// brightness (0..20), apart from the light on the land.
    pub fn shine(mut self, shine: f32) -> Self {
        self.shine = shine;
        self
    }

    /// A broken moon whose core still burns: `glow` (0..1) of `color`
    /// through its fissures and its torn side, and a halo round it.
    pub fn glowing(mut self, glow: f32, color: crate::color::Color) -> Self {
        self.glow = glow;
        self.glow_color = color.to_vec3();
        self
    }

    /// A stream of rubble (0..1) pouring from the torn side of a broken
    /// moon along its path, drifting away and tumbling.
    pub fn shedding(mut self, shed: f32) -> Self {
        self.shed = shed;
        self
    }

    pub fn validate(&self) -> crate::error::EngineResult<()> {
        let ok = |v: f32, lo: f32, hi: f32| v.is_finite() && (lo..=hi).contains(&v);
        if !ok(self.size, 0.1, 8.0)
            || !ok(self.period_days, 0.1, 10_000.0)
            || !self.phase.is_finite()
            || !ok(self.tilt_deg, -80.0, 80.0)
            || !ok(self.brightness, 0.0, 10.0)
            || !self.color.is_finite()
            || self.color.min_element() < 0.0
            || !ok(self.cracks, 0.0, 1.0)
            || !ok(self.debris, 0.0, 1.0)
            || !ok(self.debris_width_deg, 1.0, 30.0)
            || !ok(self.shine, 0.0, 20.0)
            || !ok(self.glow, 0.0, 1.0)
            || !self.glow_color.is_finite()
            || self.glow_color.min_element() < 0.0
            || !ok(self.shed, 0.0, 1.0)
        {
            return Err(crate::error::EngineError::InvalidValue(
                "moon out of range (size 0.1..8, period 0.1..10000 days, tilt -80..80, \
                 brightness 0..10, cracks, debris, glow and shed 0..1, debris width 1..30 \
                 degrees, shine 0..20, colours not negative)"
                    .into(),
            ));
        }
        Ok(())
    }

    /// This moon at `hour` of a day `hours` into the game.
    pub fn at(&self, hour: f32, hours: f32, sun: Vec3) -> MoonView {
        let phase = (hours / 24.0 / self.period_days + self.phase).rem_euclid(1.0);
        let turn = glam::Quat::from_rotation_x(self.tilt_deg.to_radians());
        let dir = turn * sky_path(hour - phase * 24.0);
        // The great circle through the moon along the way it is moving.
        let ahead = turn * sky_path(hour - phase * 24.0 + 0.5);
        let path_normal = dir.cross(ahead).normalize_or(Vec3::X);
        let pa = phase * std::f32::consts::TAU;
        let mut perp = sun - dir * sun.dot(dir);
        if perp.length_squared() < 1e-6 {
            perp = Vec3::new(-dir.x * dir.y, 1.0 - dir.y * dir.y, -dir.z * dir.y);
        }
        let perp = perp.normalize_or_zero();
        let s = pa.sin() * if pa > std::f32::consts::PI { -1.0 } else { 1.0 };
        MoonView {
            moon: Moon {
                dir,
                sun_side: dir * pa.cos() + perp * s,
                lit: (1.0 - pa.cos()) * 0.5,
            },
            radius: MOON_RADIUS * self.size,
            light: self.brightness * self.size * self.size,
            color: self.color,
            clear: 1.0,
            path_normal,
            cracks: self.cracks,
            debris: self.debris,
            debris_width: self.debris_width_deg.to_radians(),
            shine: self.shine,
            glow: self.glow,
            glow_color: self.glow_color,
            shed: self.shed,
        }
    }
}

/// A moon as it stands in the sky right now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoonView {
    pub moon: Moon,
    /// Angular radius of its disc.
    pub radius: f32,
    /// Light it gives when full and high, 1 = the usual moon.
    pub light: f32,
    pub color: Vec3,
    /// How much of its light gets past the clouds, 0..1: 1 in a clear sky
    /// or a gap, 0 behind thick cloud. [`PhysicalSky::moon_views_seen_from`]
    /// reads it off the cloud layer the sky draws.
    pub clear: f32,
    /// Normal of the great circle through the moon along the way it moves
    /// across the sky (where its debris ribbon lies).
    pub path_normal: Vec3,
    /// See [`MoonSpec::cracks`].
    pub cracks: f32,
    /// See [`MoonSpec::debris`].
    pub debris: f32,
    /// Width of the debris ribbon, radians.
    pub debris_width: f32,
    /// See [`MoonSpec::shine`].
    pub shine: f32,
    /// See [`MoonSpec::glow`].
    pub glow: f32,
    /// See [`MoonSpec::glow_color`].
    pub glow_color: Vec3,
    /// See [`MoonSpec::shed`].
    pub shed: f32,
}

/// Weather as the sky sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyWeather {
    /// Cloud cover 0..1.
    pub cover: f32,
    /// Cloud opacity.
    pub density: f32,
    /// Storm darkness 0..1.
    pub dark: f32,
    /// Direct sun left, 0..1.
    pub sun: f32,
    /// Fog 0..1.
    pub fog: f32,
    /// Rain 0..1.
    pub rain: f32,
}

impl SkyWeather {
    /// How grey the clouds make the sky and the air before the land: the
    /// share, and how bright the grey is beside the colour it replaces.
    /// The sky and the air take the same, so the far sea meets its sky.
    pub(crate) fn grey(&self) -> [f32; 2] {
        [
            smoothstep(0.55, 1.0, self.cover) * 0.9,
            0.72 - self.dark * 0.4,
        ]
    }

    /// The sky's light `horizon` along the horizon as it looks under these
    /// clouds, which grey it and, with `shadows` (0..1), shade the air.
    pub(crate) fn veiled(&self, horizon: Vec3, shadows: f32) -> Vec3 {
        let [share, light] = self.grey();
        let lum = horizon.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        let grey = horizon.lerp(Vec3::splat(lum * light), share);
        grey * (1.0 - DECK_SHADE * share * shadows.clamp(0.0, 1.0))
    }

    pub const CLEAR: Self = Self {
        cover: 0.35,
        density: 0.45,
        dark: 0.0,
        sun: 1.0,
        fog: 0.0,
        rain: 0.0,
    };
    pub const OVERCAST: Self = Self {
        cover: 0.95,
        density: 0.8,
        dark: 0.25,
        sun: 0.25,
        fog: 0.1,
        rain: 0.0,
    };
    pub const STORM: Self = Self {
        cover: 1.0,
        density: 1.0,
        dark: 0.8,
        sun: 0.08,
        fog: 0.3,
        rain: 1.0,
    };
}

impl Default for SkyWeather {
    fn default() -> Self {
        Self::CLEAR
    }
}

/// What a game sets: the time and the weather. Hand it to
/// [`crate::world::World::set_physical_sky`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicalSky {
    /// Hour of the day, 0..24.
    pub hour: f32,
    /// Whole days since the game began (the moon's phase follows them).
    pub day: f32,
    pub weather: SkyWeather,
    /// Metres up to the cloud layer: clouds pass overhead as the camera
    /// moves. 0 keeps them fixed to the view.
    pub cloud_height_m: f32,
    /// How fast clouds drift (1 = default).
    pub cloud_speed: f32,
    /// Towards the sun, in place of where the hour puts it: for a world whose
    /// sun is a real one somewhere in space. (With a globe and a space sky it
    /// is set each frame: [`crate::world::World::set_globe`].)
    pub toward: Option<Vec3>,
}

impl PhysicalSky {
    pub fn at_hour(hour: f32) -> Self {
        Self {
            hour,
            day: 0.0,
            weather: SkyWeather::CLEAR,
            cloud_height_m: 1500.0,
            cloud_speed: 1.0,
            toward: None,
        }
    }

    pub fn with_weather(mut self, weather: SkyWeather) -> Self {
        self.weather = weather;
        self
    }

    pub fn sun(&self) -> Vec3 {
        self.toward.unwrap_or_else(|| sky_path(self.hour))
    }

    pub fn moon(&self) -> Moon {
        moon_at(self.hour, self.day * 24.0 + self.hour, self.sun())
    }

    pub fn lighting(&self) -> SkyLighting {
        sky_lighting(self.sun(), self.moon(), self.weather)
    }

    /// Each of `moons` as it stands now (the usual single moon if empty).
    pub fn moon_views(&self, moons: &[MoonSpec]) -> Vec<MoonView> {
        let hours = self.day * 24.0 + self.hour;
        if moons.is_empty() {
            return vec![MoonSpec::default().at(self.hour, hours, self.sun())];
        }
        moons
            .iter()
            .map(|m| m.at(self.hour, hours, self.sun()))
            .collect()
    }

    /// [`Self::moon_views`] with each moon's `clear` read off the cloud layer
    /// the sky draws, as seen from `eye` at `time` seconds: a moon in a gap
    /// lights the scene, one behind thick cloud does not, and the light
    /// comes and goes as clouds drift across it.
    pub fn moon_views_seen_from(&self, moons: &[MoonSpec], eye: Vec3, time: f32) -> Vec<MoonView> {
        let mut views = self.moon_views(moons);
        for v in &mut views {
            // The disc's centre and four points round its rim, so a cloud
            // edge crossing the disc dims the light gradually.
            let d = v.moon.dir;
            let side = d.cross(Vec3::Y).normalize_or(Vec3::X);
            let up = side.cross(d);
            let r = v.radius.max(0.01);
            let mut through = 0.0;
            for o in [Vec3::ZERO, side, -side, up, -up] {
                let dir = (d + o * r).normalize_or(d);
                through += 1.0 - self.cloud_alpha(dir, eye, time);
            }
            v.clear = through / 5.0;
        }
        views
    }

    /// How opaque the cloud layer the sky shader draws is in `direction`
    /// (0 clear .. 1 solid), seen from `eye` at `time` seconds. A copy of
    /// the shader's cloud mask (`render/sky_pipeline.rs`, keep them alike).
    pub fn cloud_alpha(&self, direction: Vec3, eye: Vec3, time: f32) -> f32 {
        let wx = self.weather;
        if direction.y <= 0.0 || wx.cover <= 0.0 {
            return 0.0;
        }
        let drift = time * self.cloud_speed;
        let origin = if self.cloud_height_m > 0.0 {
            eye
        } else {
            Vec3::ZERO
        };
        let elevation = lerp(1.0, 0.1, CLOUD_ELEVATION);
        let flat = Vec2::new(direction.x, direction.z) / direction.y.max(0.02)
            + Vec2::new(origin.x, origin.z) / self.cloud_height_m.max(1.0);
        let uv = flat / elevation * 0.0002 + Vec2::splat(drift * 0.00002);
        let evolve = drift * 0.00002 * 300.0;
        let noise = (cloud_fbm(uv * 1000.0, evolve) * 0.7 + 0.5).clamp(0.0, 1.0);
        let region = cloud_noise(uv * 300.0) * 0.37 + 0.5;
        let cov = (wx.cover + (region - 0.5) * 0.6).clamp(0.0, 1.0);
        let fade = smoothstep(0.0, 0.03 + 0.06 * CLOUD_ELEVATION, direction.y);
        let depth = (noise - (1.0 - cov)).max(0.0);
        (1.0 - (-depth * wx.density * 12.0).exp()) * fade
    }

    /// The lighting as it is under these moons once the sun is well down,
    /// whatever the hour here: what the night side of a planet gets.
    pub(crate) fn night_lighting(&self, moons: &[MoonView]) -> SkyLighting {
        sky_lighting_moons(Vec3::NEG_Y, moons, self.weather)
    }

    /// The lighting with several moons: their light adds up, coming from
    /// where the brightest stand, tinted by their colours.
    pub fn lighting_with(&self, moons: &[MoonView]) -> SkyLighting {
        sky_lighting_moons(self.sun(), moons, self.weather)
    }
}

/// How much of the sun's light gets through the air to the ground, per
/// channel, relative to a sun straight overhead: the sky shader's own
/// extinction (Rayleigh + Mie, Preetham's air mass), so the light's colour
/// matches the sky's. White at noon, orange near the horizon, red at sunset.
pub fn sun_transmittance(sun_up: f32) -> Vec3 {
    let (turbidity, rayleigh, mie) = (4.0_f32, 1.4_f32, 0.004_f32);
    const R: [f32; 3] = [5.804_543e-6, 1.356_291_2e-5, 3.026_590_2e-5];
    const M: [f32; 3] = [1.839_991_9e14, 2.779_802_4e14, 4.079_048e14];
    let c = 0.2 * turbidity * 10e-18;
    let depth = |up: f32, i: usize| {
        let z = up.clamp(0.0, 1.0).acos();
        let inv = 1.0 / (z.cos() + 0.15 * (93.885 - z.to_degrees()).powf(-1.253));
        R[i] * rayleigh * 8.4e3 * inv + 0.434 * c * M[i] * mie * 1.25e3 * inv
    };
    Vec3::from_array(std::array::from_fn(|i| {
        (depth(1.0, i) - depth(sun_up.max(0.0), i)).exp()
    }))
}

/// The lighting a sky gives at one moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyLighting {
    /// 0 night .. 1 day; golden hour and night 0..1.
    pub day: f32,
    pub golden: f32,
    pub night: f32,
    /// Direction the key light comes from (sun by day, moon by night).
    pub light_dir: Vec3,
    pub light_color: Vec3,
    /// In AssetGenerator's units: 3.2 for a low clear sun, about 4.5 at noon.
    pub light_intensity: f32,
    pub sky_color: Vec3,
    pub ground_color: Vec3,
    pub hemi_intensity: f32,
    /// Horizon colour and exponential fog density per metre.
    pub fog_color: Vec3,
    pub fog_density: f32,
    /// Tone-mapping exposure (AssetGenerator's scale: 0.55 by day).
    pub exposure: f32,
    pub overcast: f32,
    pub sky_fog: f32,
    pub stars: f32,
    pub moon_bright: f32,
}

/// The night sky at the horizon, moons aside: the sky shader's too.
pub(crate) const NIGHT_HORIZON: Vec3 = Vec3::new(0.022, 0.03, 0.055);

/// How brightly the air glows at the horizon by night under these moons, as
/// the sky shader's `night_sky` has it (but for their halos).
pub(crate) fn night_glow(moons: &[MoonView]) -> Vec3 {
    let up = |m: &MoonView| smoothstep(-0.05, 0.25, m.moon.dir.y) * m.light.min(1.5);
    let moon_up = moons.iter().map(up).sum::<f32>().min(1.4);
    NIGHT_HORIZON * (moon_up * 1.2 + 0.6)
}

/// The least sky light under a physical atmosphere.
pub(crate) const AIR_AMBIENT: f32 = 0.05;

impl SkyLighting {
    /// The key light in the engine's units: 1 for a low clear sun.
    pub(crate) fn key(&self) -> Vec3 {
        self.light_color * (self.light_intensity / 3.2)
    }

    /// The sky's share of the light ([`crate::world::Light::ambient`]).
    pub(crate) fn ambient(&self) -> f32 {
        (self.hemi_intensity * 0.3).clamp(0.0, 1.0)
    }
}

pub fn sky_lighting(sun: Vec3, moon: Moon, wx: SkyWeather) -> SkyLighting {
    let view = MoonView {
        moon,
        radius: MOON_RADIUS,
        light: 1.0,
        color: Vec3::ONE,
        clear: 1.0,
        path_normal: sky_path(0.0).cross(sky_path(6.0)).normalize(),
        cracks: 0.0,
        debris: 0.0,
        debris_width: 0.1,
        shine: 1.0,
        glow: 0.0,
        glow_color: Vec3::ONE,
        shed: 0.0,
    };
    sky_lighting_moons(sun, &[view], wx)
}

/// How much of the far air's light a closed deck of clouds takes (about
/// what the sky keeps of it near the horizon, fog and gaps included).
const DECK_SHADE: f32 = 0.35;

/// The sky shader's `cloud_elevation`.
const CLOUD_ELEVATION: f32 = 0.5;

fn fract2(v: Vec2) -> Vec2 {
    v - v.floor()
}

/// The sky shader's `pgrad`.
fn cloud_grad(i: Vec2) -> Vec2 {
    let mut p = i.xyx() * Vec3::new(0.1031, 0.1030, 0.0973);
    p -= p.floor();
    p += Vec3::splat(p.dot(p.yzx() + Vec3::splat(33.33)));
    fract2((p.xx() + p.yz()) * p.zy()) * 2.0 - Vec2::ONE
}

/// The sky shader's `pnoise`.
fn cloud_noise(p: Vec2) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * f * (f * (f * 6.0 - Vec2::splat(15.0)) + Vec2::splat(10.0));
    let a = cloud_grad(i).dot(f);
    let b = cloud_grad(i + Vec2::X).dot(f - Vec2::X);
    let c = cloud_grad(i + Vec2::Y).dot(f - Vec2::Y);
    let d = cloud_grad(i + Vec2::ONE).dot(f - Vec2::ONE);
    lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y) * 1.6
}

/// The sky shader's `pfbm`.
fn cloud_fbm(position: Vec2, drift: f32) -> f32 {
    let mut p = position;
    let mut result = 0.0;
    let mut amplitude = 1.0;
    for _ in 0..4 {
        result += amplitude * cloud_noise(p);
        amplitude *= 0.5;
        p = p * 2.0 + Vec2::splat(drift);
    }
    result
}

/// How much it is day (0 night .. 1 day) for a sun this high (`sun.y`).
pub fn sky_day(sun_up: f32) -> f32 {
    smoothstep(-0.12, 0.15, sun_up)
}

pub fn sky_lighting_moons(sun: Vec3, moons: &[MoonView], wx: SkyWeather) -> SkyLighting {
    let sun_up = sun.y;
    let day = sky_day(sun_up);
    let night = 1.0 - smoothstep(-0.2, 0.02, sun_up);
    let golden = smoothstep(0.35, 0.02, sun_up) * day;
    let [overcast, _] = wx.grey();
    let sky_fog = (wx.fog * 1.1 + wx.rain * 0.25).clamp(0.0, 1.0);
    // Moonlight: each moon by how high and how bright it is; the light
    // comes from where the moons are (weighted), tinted by their colours.
    let mut toward = Vec3::ZERO;
    let mut reach = 0.0;
    let mut lit = 0.0;
    let mut tint = Vec3::ZERO;
    // Moonlight gets through where the clouds let it (each moon's `clear`),
    // not by the weather's `sun`: a moon in a gap of a rain sky lights the
    // wet stones.
    for m in moons {
        let up = smoothstep(-0.03, 0.2, m.moon.dir.y) * m.clear.clamp(0.0, 1.0);
        toward += m.moon.dir * up * m.light;
        reach += up * m.light;
        lit += m.moon.lit * up * m.light;
        tint += m.color * (m.moon.lit * up * m.light + 1e-4);
    }
    let tint = tint / tint.max_element().max(1e-4);
    // A high sun in a clear sky gives most of the light, so shadows read at
    // midday; a low or clouded sun leaves the sky to light the shade.
    let high = smoothstep(0.2, 0.7, sun_up) * wx.sun;
    let (light_dir, light_color, light_intensity) = if sun_up > -0.05 {
        let t = sun_transmittance(sun_up);
        (
            sun,
            Vec3::new(
                t.x.powf(0.8) + 0.03,
                t.y.powf(0.8) + 0.02,
                t.z.powf(0.8) + 0.02,
            ),
            3.2 * smoothstep(-0.05, 0.12, sun_up) * wx.sun * (1.0 + 0.4 * high),
        )
    } else {
        // Night: the moons while they are up, else a faint glow from overhead.
        let to = toward.normalize_or(Vec3::Y);
        let n = Vec3::new(to.x * 0.5, 1.0, to.z * 0.5).normalize();
        let d = n.lerp(to, reach.min(1.0)).normalize_or_zero();
        (
            d,
            Vec3::new(0.55, 0.65, 0.9) * tint,
            0.25 * night * (0.45 * wx.sun.max(reach.min(1.0)) + 0.75 * lit.min(4.0)),
        )
    };
    let dull = 1.0 - wx.sun;
    let hemi_intensity = lerp(0.06, 0.75, day) * (1.0 + 0.35 * dull) * (1.0 - 0.4 * wx.dark);
    let mut sky = Vec3::new(
        lerp(0.25, 0.75, day),
        lerp(0.3, 0.84, day),
        lerp(0.5, 1.0, day),
    );
    let grey = (sky.x + sky.y + sky.z) / 3.0;
    sky = sky.lerp(Vec3::splat(grey), dull * 0.75);
    let ground = Vec3::new(
        lerp(0.06, 0.38, day),
        lerp(0.06, 0.34, day),
        lerp(0.08, 0.28, day),
    );
    let mut fog = Vec3::new(
        lerp(0.03, 0.72, day) + golden * 0.15,
        lerp(0.04, 0.8, day) + golden * 0.05,
        lerp(0.07, 0.9, day) - golden * 0.1,
    );
    let g = lerp(0.035, 0.66 * (1.0 - 0.6 * wx.dark), day);
    let gw = overcast.max((wx.fog * 1.3).min(1.0));
    fog = fog.lerp(Vec3::new(g * 0.96, g, g * 1.03), gw);
    SkyLighting {
        day,
        golden,
        night,
        light_dir,
        light_color,
        light_intensity,
        sky_color: sky,
        ground_color: ground,
        hemi_intensity,
        fog_color: fog,
        fog_density: 0.00012 + 0.0062 * wx.fog.powf(2.2) + 0.0011 * wx.rain,
        exposure: lerp(1.6, 0.55, day) * (1.0 + 0.45 * dull * day) * (1.0 - 0.45 * wx.dark * day),
        overcast,
        sky_fog,
        stars: night * (1.0 - smoothstep(0.4, 0.85, wx.cover)) * (1.0 - sky_fog),
        moon_bright: lerp(1.5, 0.3, day),
    }
}

/// A storm lightning flash triggered via [`crate::world::World::trigger_lightning`].
///
/// Backlights the storm clouds in the sky around [`Self::position`] from any
/// distance, pulses directional and ambient light within [`Self::light_range_m`],
/// and optionally spawns a brief jagged forked bolt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lightning {
    /// World position of the cloud discharge (`y` typically 200..450 m).
    pub position: Vec3,
    /// Peak brightness (`0.0..=5.0`, default `1.2`).
    pub intensity: f32,
    /// Flash tint (default cool blue-white `rgb(215, 232, 255)`).
    pub color: crate::color::Color,
    /// Angular radius of the cloud sheet-lightning glow in radians (default `0.58`).
    pub spread_rad: f32,
    /// Total duration in seconds (default `0.36`, clamped to `0.08..=1.5` when played).
    pub duration_s: f32,
    /// Distance in metres over which the directional wall/ground flash fades to
    /// zero (default `420.0`). Sky and cloud backlighting stays visible at any distance.
    pub light_range_m: f32,
    /// Draw a brief visible jagged forked bolt from the discharge downward (default `false`).
    pub bolt: bool,
    /// Deterministic seed for the jagged bolt and its branches.
    pub bolt_seed: u64,
    /// Optional lower Y target for the bolt (`None` uses `position.y - 180.0`).
    pub bolt_end_y: Option<f32>,
}

impl Default for Lightning {
    fn default() -> Self {
        Self {
            position: Vec3::new(0.0, 320.0, 300.0),
            intensity: 1.2,
            color: crate::color::Color::rgb(215, 232, 255),
            spread_rad: 0.58,
            duration_s: 0.36,
            light_range_m: 420.0,
            bolt: false,
            bolt_seed: 0,
            bolt_end_y: None,
        }
    }
}

impl Lightning {
    /// A sheet-lightning flash centred at `position`.
    pub fn at(position: impl Into<Vec3>) -> Self {
        Self {
            position: position.into(),
            ..Self::default()
        }
    }

    pub fn intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    pub fn color(mut self, color: crate::color::Color) -> Self {
        self.color = color;
        self
    }

    pub fn spread_rad(mut self, spread_rad: f32) -> Self {
        self.spread_rad = spread_rad;
        self
    }

    pub fn duration(mut self, seconds: f32) -> Self {
        self.duration_s = seconds;
        self
    }

    pub fn light_range(mut self, metres: f32) -> Self {
        self.light_range_m = metres;
        self
    }

    pub fn bolt(mut self, on: bool) -> Self {
        self.bolt = on;
        self
    }

    /// Enable a deterministic jagged forked bolt with `seed`.
    pub fn with_bolt(mut self, seed: u64) -> Self {
        self.bolt = true;
        self.bolt_seed = seed;
        self
    }

    pub fn bolt_seed(mut self, seed: u64) -> Self {
        self.bolt_seed = seed;
        self
    }

    pub fn bolt_end_y(mut self, y: f32) -> Self {
        self.bolt_end_y = Some(y);
        self
    }

    /// Duration clamped to the playable range `0.08..=1.5` seconds.
    pub fn clamped_duration_s(&self) -> f32 {
        self.duration_s.clamp(0.08, 1.5)
    }

    pub fn validate(&self) -> crate::error::EngineResult<()> {
        let color_ok = self.color.r.is_finite()
            && self.color.g.is_finite()
            && self.color.b.is_finite()
            && self.color.a.is_finite()
            && self.color.r >= 0.0
            && self.color.g >= 0.0
            && self.color.b >= 0.0;
        if !self.position.is_finite()
            || !self.intensity.is_finite()
            || !(0.0..=5.0).contains(&self.intensity)
            || !color_ok
            || !self.spread_rad.is_finite()
            || !(0.02..=std::f32::consts::PI).contains(&self.spread_rad)
            || !self.duration_s.is_finite()
            || self.duration_s <= 0.0
            || !self.light_range_m.is_finite()
            || self.light_range_m < 0.0
            || self.bolt_end_y.is_some_and(|y| !y.is_finite())
        {
            return Err(crate::error::EngineError::InvalidValue(
                "lightning out of range (finite position, intensity 0..=5, spread_rad 0.02..=pi, \
                 positive duration_s, non-negative light_range_m)"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// Realistic two-stroke lightning brightness envelope over normalised lifetime
/// `t_norm` in `0..=1`, bounded to `[0.0, 1.0]`.
///
/// Fast rise (`0..0.06`) to `1.0`, decay through `0.06..0.28` to a dip around
/// `0.18` at `0.35`, secondary restrike peak around `0.78` at `0.48`, and a
/// smooth exponential tail to `0.0` at `1.0`.
pub fn lightning_envelope(t_norm: f32) -> f32 {
    if !t_norm.is_finite() || t_norm <= 0.0 || t_norm >= 1.0 {
        return 0.0;
    }
    let v = if t_norm < 0.06 {
        smoothstep(0.0, 0.06, t_norm)
    } else if t_norm < 0.35 {
        lerp(1.0, 0.18, smoothstep(0.06, 0.35, t_norm))
    } else if t_norm < 0.48 {
        lerp(0.18, 0.78, smoothstep(0.35, 0.48, t_norm))
    } else {
        let u = (t_norm - 0.48) / 0.52;
        let floor = (-5.0_f32).exp();
        let tail = ((-u * 5.0).exp() - floor) / (1.0 - floor);
        0.78 * tail
    };
    v.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lightning_envelope_two_stroke_shape_and_bounds() {
        assert_eq!(lightning_envelope(-0.5), 0.0);
        assert_eq!(lightning_envelope(0.0), 0.0);
        assert_eq!(lightning_envelope(1.0), 0.0);
        assert_eq!(lightning_envelope(1.5), 0.0);
        assert_eq!(lightning_envelope(f32::NAN), 0.0);

        let peak1 = lightning_envelope(0.06);
        let dip = lightning_envelope(0.35);
        let peak2 = lightning_envelope(0.48);
        let tail = lightning_envelope(0.75);
        assert!((peak1 - 1.0).abs() < 1e-5, "peak1 {peak1}");
        assert!((dip - 0.18).abs() < 1e-3, "dip {dip}");
        assert!((peak2 - 0.78).abs() < 1e-3, "peak2 {peak2}");
        assert!(peak1 > peak2 && peak2 > dip && dip > tail && tail > 0.0);

        for i in 0..=200 {
            let t = i as f32 / 200.0;
            let v = lightning_envelope(t);
            assert!(v.is_finite() && (0.0..=1.0).contains(&v), "t={t} v={v}");
        }
    }

    #[test]
    fn lightning_validation_rejects_bad_values() {
        assert!(Lightning::default().validate().is_ok());
        assert!(Lightning::at((0.0, 300.0, 200.0))
            .with_bolt(7)
            .validate()
            .is_ok());
        assert!(Lightning::default().intensity(6.0).validate().is_err());
        assert!(Lightning::default().intensity(-0.1).validate().is_err());
        assert!(Lightning::default().duration(0.0).validate().is_err());
        assert!(Lightning::default().light_range(-10.0).validate().is_err());
        assert!(Lightning::at((f32::NAN, 300.0, 0.0)).validate().is_err());
        assert_eq!(
            Lightning::default().duration(0.01).clamped_duration_s(),
            0.08
        );
        assert_eq!(Lightning::default().duration(5.0).clamped_duration_s(), 1.5);
    }

    #[test]
    fn sun_rises_at_six_peaks_at_noon_sets_at_eighteen() {
        assert!(sky_path(6.0).y.abs() < 1e-5);
        assert!(sky_path(18.0).y.abs() < 1e-5);
        assert!(
            sky_path(12.0).y > 0.6 && sky_path(12.0).z > 0.0,
            "high, in the south"
        );
        assert!(sky_path(0.0).y < -0.6);
    }

    #[test]
    fn noon_light_is_white_and_sunset_red() {
        let noon = sun_transmittance(0.7);
        assert!(noon.x > 0.85 && noon.z > 0.7, "{noon}");
        let low = sun_transmittance(0.03);
        assert!(low.x > low.y && low.y > low.z, "reddened: {low}");
    }

    #[test]
    fn day_and_night_lighting() {
        let noon = PhysicalSky::at_hour(12.0).lighting();
        assert!(noon.day > 0.99 && noon.light_intensity > 4.0);
        assert!(noon.stars == 0.0);
        let midnight = PhysicalSky::at_hour(0.0).lighting();
        assert!(midnight.night > 0.99 && midnight.light_intensity < 0.3);
        assert!(midnight.exposure > noon.exposure);
        let storm = PhysicalSky::at_hour(12.0)
            .with_weather(SkyWeather::STORM)
            .lighting();
        assert!(storm.light_intensity < noon.light_intensity * 0.2);
        assert!(storm.fog_density > noon.fog_density * 5.0);
        // Rain hides what is far in the light of its own sky, not in a
        // lighter one; a clear sky keeps its colour.
        let pale = Vec3::new(0.7, 0.8, 0.9);
        assert_eq!(SkyWeather::CLEAR.veiled(pale, 1.0), pale);
        assert!(SkyWeather::STORM.veiled(pale, 1.0).max_element() < 0.5);
    }

    #[test]
    fn several_moons_add_their_light() {
        let sky = PhysicalSky::at_hour(0.0);
        let one = sky.lighting_with(&sky.moon_views(&[]));
        assert_eq!(one, sky.lighting(), "no moons listed: the usual one");
        // Two full moons high at midnight light more than one.
        let full = |size: f32, tilt: f32| MoonSpec::new(size, 10.0, 0.5).tilt(tilt);
        let a = sky.moon_views(&[full(1.0, 0.0)]);
        let b = sky.moon_views(&[full(1.0, 0.0), full(2.0, -20.0)]);
        assert!(a[0].moon.lit > 0.99 && a[0].moon.dir.y > 0.3);
        let la = sky.lighting_with(&a);
        let lb = sky.lighting_with(&b);
        assert!(
            lb.light_intensity > la.light_intensity * 1.5,
            "{} {}",
            la.light_intensity,
            lb.light_intensity
        );
        // A red moon tints the night light.
        let red = sky.moon_views(&[full(1.5, 0.0).color(crate::color::Color::rgb(255, 120, 90))]);
        let lr = sky.lighting_with(&red);
        assert!(lr.light_color.x / lr.light_color.z > la.light_color.x / la.light_color.z);
        assert!(MoonSpec::new(20.0, 1.0, 0.0).validate().is_err());
    }

    #[test]
    #[ignore = "full"]
    fn moonlight_gets_through_where_the_clouds_part() {
        let eye = Vec3::new(0.0, 2.0, 0.0);
        let full = [MoonSpec::new(1.0, 10.0, 0.5)];
        // A clear night: nothing in the way.
        let clear = PhysicalSky::at_hour(0.0);
        let views = clear.moon_views_seen_from(&full, eye, 0.0);
        assert_eq!(views[0].clear, 1.0);
        // A broken rain sky with no sun left: somewhere the moon stands in
        // a gap and somewhere behind thick cloud, as the sky draws them.
        let mut rain = clear;
        rain.weather = SkyWeather {
            cover: 0.8,
            density: 0.8,
            dark: 0.4,
            sun: 0.0,
            fog: 0.2,
            rain: 0.8,
        };
        let (mut gap, mut hidden) = (None, None);
        for i in 0..400 {
            let t = i as f32 * 1e4;
            let v = rain.moon_views_seen_from(&full, eye, t);
            assert!((0.0..=1.0).contains(&v[0].clear));
            if v[0].clear > 0.9 {
                gap = Some(v);
            } else if v[0].clear < 0.2 {
                hidden = Some(v);
            }
        }
        let (gap, hidden) = (gap.expect("a gap"), hidden.expect("thick cloud"));
        let lit = rain.lighting_with(&gap).light_intensity;
        let dark = rain.lighting_with(&hidden).light_intensity;
        assert!(lit > dark * 2.0, "gap {lit}, hidden {dark}");
        // Thick overcast hides the moon nearly everywhere.
        let mut storm = clear;
        storm.weather = SkyWeather::STORM;
        let mean: f32 = (0..64)
            .map(|i| storm.moon_views_seen_from(&full, eye, i as f32 * 1e4)[0].clear)
            .sum::<f32>()
            / 64.0;
        assert!(mean < 0.2, "{mean}");
    }

    #[test]
    fn moon_phase_cycles() {
        let new = moon_at(0.0, (1.0 - 0.3) * SYNODIC_DAYS * 24.0, sky_path(0.0));
        assert!(new.lit < 0.01, "{}", new.lit);
        let full = moon_at(0.0, (1.5 - 0.3) * SYNODIC_DAYS * 24.0, sky_path(0.0));
        assert!(full.lit > 0.99);
    }
}
