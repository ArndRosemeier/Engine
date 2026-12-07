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

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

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
        {
            return Err(crate::error::EngineError::InvalidValue(
                "moon out of range (size 0.1..8, period 0.1..10000 days, tilt -80..80, \
                 brightness 0..10, cracks and debris 0..1, debris width 1..30 degrees, \
                 shine 0..20)"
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
}

impl PhysicalSky {
    pub fn at_hour(hour: f32) -> Self {
        Self {
            hour,
            day: 0.0,
            weather: SkyWeather::CLEAR,
            cloud_height_m: 1500.0,
            cloud_speed: 1.0,
        }
    }

    pub fn with_weather(mut self, weather: SkyWeather) -> Self {
        self.weather = weather;
        self
    }

    pub fn sun(&self) -> Vec3 {
        sky_path(self.hour)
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
    };
    sky_lighting_moons(sun, &[view], wx)
}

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
    let overcast = smoothstep(0.55, 1.0, wx.cover) * 0.9;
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

#[cfg(test)]
mod tests {
    use super::*;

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
