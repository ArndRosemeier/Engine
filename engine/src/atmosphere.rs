//! A physically based sky and air: the light of a real atmosphere.
//!
//! [`Atmosphere`] describes the air (Rayleigh scattering by the gas, Mie
//! scattering by dust and droplets, ozone) and the sun. Turned on with
//! [`crate::world::World::set_atmosphere`] next to a physical sky, it
//! replaces the analytic sky model with the light such air really gives:
//!
//! - the sky's colour in every direction, from single scattering plus an
//!   approximation of all higher orders (Hillaire 2020, "A Scalable and
//!   Production Ready Sky and Atmosphere Rendering Technique"): blue
//!   overhead, pale at the horizon, a warm glow round a low sun;
//! - the sun's colour and strength after its path through the air (white at
//!   noon, gold in the evening, red at sunset);
//! - sky light on surfaces from the same sky, including the warmer side
//!   facing the sun;
//! - aerial perspective: things far away fade into the air's own light,
//!   which glows towards the sun (Mie forward scattering) and is bluer away
//!   from it.
//!
//! Everything is computed on the CPU into small tables (a transmittance
//! table, a multiple-scattering table and a sky-view table) when the sun or
//! the air changes, so the GPU cost is one texture lookup for the sky and a
//! few multiplications per pixel for the haze.
//!
//! Units: the engine's lighting units, where a white surface facing the sun
//! has the brightness of [`Atmosphere::sun_illuminance`] times the sun's
//! transmittance; sky colours are radiance times pi, so a uniform sky of
//! colour `c` lights an upward surface with `c`.

use std::sync::{Arc, OnceLock};

use glam::Vec3;
use rayon::prelude::*;

use crate::error::{EngineError, EngineResult};

const PI: f32 = std::f32::consts::PI;

/// Size of the sky-view table: azimuth (from the sun, 0..180 degrees) by
/// elevation (-90..90 degrees, denser near the horizon).
pub const SKY_VIEW_W: usize = 96;
pub const SKY_VIEW_H: usize = 64;

const TRANS_W: usize = 64;
const TRANS_H: usize = 32;
const MS_SIZE: usize = 16;

/// The air of a planet, and its sun.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Atmosphere {
    /// Planet radius and atmosphere top, metres from the centre.
    pub ground_radius_m: f32,
    pub top_radius_m: f32,
    /// Rayleigh scattering per metre at the ground (red, green, blue).
    pub rayleigh: Vec3,
    /// Height in metres over which the gas thins by 1/e.
    pub rayleigh_height_m: f32,
    /// Mie scattering and absorption per metre at the ground.
    pub mie_scattering: f32,
    pub mie_absorption: f32,
    pub mie_height_m: f32,
    /// Henyey-Greenstein asymmetry of Mie scattering: 0.8 is a bright glow
    /// around the sun.
    pub mie_g: f32,
    /// Ozone absorption per metre at its densest (25 km up).
    pub ozone: Vec3,
    /// How much light the ground reflects (lights the undersides).
    pub ground_albedo: Vec3,
    /// Multiplies the Mie (dust and water) part: 1 is very clear air,
    /// 5 to 15 a summer haze, 30 and more a milky day.
    pub haze: f32,
    /// Makes the air between the eye and the scene this many times thicker
    /// than it is, so a world of a few kilometres shows the depth a real
    /// landscape shows over tens. The sky is unchanged.
    pub distance_scale: f32,
    /// Sunlight above the air, in the engine's lighting units.
    pub sun_illuminance: f32,
}

impl Default for Atmosphere {
    fn default() -> Self {
        Self::earth()
    }
}

impl Atmosphere {
    /// Earth's clear air (Hillaire's reference values).
    pub fn earth() -> Self {
        Self {
            ground_radius_m: 6_360_000.0,
            top_radius_m: 6_460_000.0,
            rayleigh: Vec3::new(5.802e-6, 13.558e-6, 33.1e-6),
            rayleigh_height_m: 8_000.0,
            mie_scattering: 3.996e-6,
            mie_absorption: 0.444e-6,
            mie_height_m: 1_200.0,
            mie_g: 0.8,
            ozone: Vec3::new(0.650e-6, 1.881e-6, 0.085e-6),
            ground_albedo: Vec3::splat(0.2),
            haze: 1.0,
            distance_scale: 1.0,
            sun_illuminance: 1.6,
        }
    }

    /// More dust and water in the air (see [`Atmosphere::haze`]).
    pub fn haze(mut self, haze: f32) -> Self {
        self.haze = haze;
        self
    }

    /// How high the dust and water reach: they thin by 1/e every this many
    /// metres (1200 clear; 2000 to 3000 pales the whole sky on a hazy day).
    pub fn haze_height(mut self, metres: f32) -> Self {
        self.mie_height_m = metres;
        self
    }

    /// Thicker air between the eye and the scene (see
    /// [`Atmosphere::distance_scale`]).
    pub fn distance_scale(mut self, scale: f32) -> Self {
        self.distance_scale = scale;
        self
    }

    /// How much light the ground reflects, as a colour.
    pub fn ground_albedo(mut self, color: crate::color::Color) -> Self {
        self.ground_albedo = color.to_vec3();
        self
    }

    /// Sunlight above the air, in the engine's lighting units.
    pub fn sun_illuminance(mut self, e: f32) -> Self {
        self.sun_illuminance = e;
        self
    }

    pub fn validate(&self) -> EngineResult<()> {
        let finite = [
            self.ground_radius_m,
            self.top_radius_m,
            self.rayleigh_height_m,
            self.mie_scattering,
            self.mie_absorption,
            self.mie_height_m,
            self.mie_g,
            self.haze,
            self.distance_scale,
            self.sun_illuminance,
        ]
        .iter()
        .chain(self.rayleigh.to_array().iter())
        .chain(self.ozone.to_array().iter())
        .chain(self.ground_albedo.to_array().iter())
        .all(|v| v.is_finite());
        if !finite {
            return Err(EngineError::InvalidValue(
                "atmosphere: every value must be a finite number".into(),
            ));
        }
        if self.ground_radius_m < 1000.0 || self.top_radius_m <= self.ground_radius_m + 1000.0 {
            return Err(EngineError::InvalidValue(format!(
                "atmosphere: the top ({} m) must be at least 1 km above the ground radius ({} m)",
                self.top_radius_m, self.ground_radius_m
            )));
        }
        if self.rayleigh_height_m <= 0.0 || self.mie_height_m <= 0.0 {
            return Err(EngineError::InvalidValue(
                "atmosphere: scale heights must be above 0".into(),
            ));
        }
        if self.rayleigh.min_element() < 0.0
            || self.mie_scattering < 0.0
            || self.mie_absorption < 0.0
            || self.ozone.min_element() < 0.0
            || self.haze < 0.0
            || self.distance_scale < 0.0
            || self.sun_illuminance < 0.0
        {
            return Err(EngineError::InvalidValue(
                "atmosphere: coefficients, haze, distance scale and sun must not be negative"
                    .into(),
            ));
        }
        if !(-0.99..=0.99).contains(&self.mie_g) {
            return Err(EngineError::InvalidValue(format!(
                "atmosphere: mie_g {} must be within -0.99..0.99",
                self.mie_g
            )));
        }
        Ok(())
    }

    fn mie_s(&self) -> f32 {
        self.mie_scattering * self.haze
    }

    fn mie_t(&self) -> f32 {
        (self.mie_scattering + self.mie_absorption) * self.haze
    }

    /// Scattering (Rayleigh, Mie) and extinction at `h` metres up.
    fn medium(&self, h: f32) -> (Vec3, f32, Vec3) {
        let h = h.max(0.0);
        let dr = (-h / self.rayleigh_height_m).exp();
        let dm = (-h / self.mie_height_m).exp();
        let doz = (1.0 - (h - 25_000.0).abs() / 15_000.0).max(0.0);
        let ray = self.rayleigh * dr;
        let mie = self.mie_s() * dm;
        let ext = ray + Vec3::splat(self.mie_t() * dm) + self.ozone * doz;
        (ray, mie, ext)
    }
}

/// Distance along a ray from radius `r` with cosine `mu` (to the zenith) to
/// the sphere of radius `big`, or None when it misses.
fn to_sphere(r: f32, mu: f32, big: f32) -> Option<f32> {
    let disc = r * r * (mu * mu - 1.0) + big * big;
    if disc < 0.0 {
        return None;
    }
    let s = disc.sqrt();
    let far = -r * mu + s;
    if far < 0.0 {
        return None;
    }
    let near = -r * mu - s;
    Some(if near > 0.0 { near } else { far })
}

fn hits_ground(a: &Atmosphere, r: f32, mu: f32) -> bool {
    mu < 0.0 && r * r * (mu * mu - 1.0) + a.ground_radius_m * a.ground_radius_m >= 0.0
}

fn to_top(a: &Atmosphere, r: f32, mu: f32) -> f32 {
    let disc = (r * r * (mu * mu - 1.0) + a.top_radius_m * a.top_radius_m).max(0.0);
    (-r * mu + disc.sqrt()).max(0.0)
}

fn rayleigh_phase(c: f32) -> f32 {
    3.0 / (16.0 * PI) * (1.0 + c * c)
}

fn hg_phase(g: f32, c: f32) -> f32 {
    let g2 = g * g;
    (1.0 - g2) / (4.0 * PI * (1.0 + g2 - 2.0 * g * c).max(1e-4).powf(1.5))
}

use crate::rng::smoothstep;

/// Tables for one set of air parameters.
#[derive(Clone, Debug)]
struct Tables {
    air: Atmosphere,
    trans: Vec<Vec3>,
    ms: Vec<Vec3>,
}

impl Tables {
    fn new(air: Atmosphere) -> Self {
        let mut t = Self {
            air,
            trans: vec![Vec3::ONE; TRANS_W * TRANS_H],
            ms: vec![Vec3::ZERO; MS_SIZE * MS_SIZE],
        };
        t.build_transmittance();
        t.build_multiple_scattering();
        t
    }

    fn horizon_span(&self) -> f32 {
        let a = &self.air;
        (a.top_radius_m * a.top_radius_m - a.ground_radius_m * a.ground_radius_m).sqrt()
    }

    // Bruneton's mapping: exact at the horizon, dense near the ground.
    fn trans_uv(&self, r: f32, mu: f32) -> (f32, f32) {
        let a = &self.air;
        let h = self.horizon_span();
        let rho = (r * r - a.ground_radius_m * a.ground_radius_m)
            .max(0.0)
            .sqrt();
        let d = to_top(a, r, mu);
        let d_min = a.top_radius_m - r;
        let d_max = rho + h;
        let x_mu = (d - d_min) / (d_max - d_min).max(1e-3);
        (x_mu.clamp(0.0, 1.0), (rho / h).clamp(0.0, 1.0))
    }

    fn build_transmittance(&mut self) {
        let a = self.air;
        let h = self.horizon_span();
        const STEPS: usize = 40;
        for j in 0..TRANS_H {
            let x_r = j as f32 / (TRANS_H - 1) as f32;
            let rho = h * x_r;
            let r = (rho * rho + a.ground_radius_m * a.ground_radius_m).sqrt();
            for i in 0..TRANS_W {
                let x_mu = i as f32 / (TRANS_W - 1) as f32;
                let d_min = a.top_radius_m - r;
                let d_max = rho + h;
                let d = d_min + x_mu * (d_max - d_min);
                let mu = if d <= 0.0 {
                    1.0
                } else {
                    ((h * h - rho * rho - d * d) / (2.0 * r * d)).clamp(-1.0, 1.0)
                };
                let dt = d / STEPS as f32;
                let mut depth = Vec3::ZERO;
                for k in 0..STEPS {
                    let t = (k as f32 + 0.5) * dt;
                    let rr = (r * r + t * t + 2.0 * r * mu * t).sqrt();
                    depth += self.air.medium(rr - a.ground_radius_m).2 * dt;
                }
                self.trans[j * TRANS_W + i] = (-depth).exp();
            }
        }
    }

    /// Transmittance from radius `r` along `mu` to the top of the air;
    /// zero when the ray meets the ground (the sun has set there).
    fn transmittance(&self, r: f32, mu: f32) -> Vec3 {
        let a = &self.air;
        let r = r.clamp(a.ground_radius_m, a.top_radius_m);
        if hits_ground(a, r, mu) {
            // A soft edge a fraction of a degree wide, so the earth's shadow
            // does not step across the sky.
            let horizon = -(1.0 - (a.ground_radius_m / r).powi(2)).max(0.0).sqrt();
            let fade = smoothstep(horizon - 0.01, horizon, mu);
            if fade <= 0.0 {
                return Vec3::ZERO;
            }
            return self.lookup_trans(r, horizon) * fade;
        }
        self.lookup_trans(r, mu)
    }

    fn lookup_trans(&self, r: f32, mu: f32) -> Vec3 {
        let (u, v) = self.trans_uv(r, mu);
        bilinear(&self.trans, TRANS_W, TRANS_H, u, v)
    }

    fn ms_lookup(&self, r: f32, mu_s: f32) -> Vec3 {
        let a = &self.air;
        let u = (mu_s * 0.5 + 0.5).clamp(0.0, 1.0);
        let v = ((r - a.ground_radius_m) / (a.top_radius_m - a.ground_radius_m)).clamp(0.0, 1.0);
        bilinear(&self.ms, MS_SIZE, MS_SIZE, u, v)
    }

    // Hillaire's multiple-scattering table: the light of all orders above
    // the first, as an isotropic source per unit scattering, for a sun of
    // illuminance 1.
    fn build_multiple_scattering(&mut self) {
        let a = self.air;
        const DIRS: usize = 32;
        const STEPS: usize = 16;
        let golden = PI * (3.0 - 5.0_f32.sqrt());
        let dirs: Vec<Vec3> = (0..DIRS)
            .map(|k| {
                let y = 1.0 - 2.0 * (k as f32 + 0.5) / DIRS as f32;
                let rad = (1.0 - y * y).max(0.0).sqrt();
                let th = golden * k as f32;
                Vec3::new(rad * th.cos(), y, rad * th.sin())
            })
            .collect();
        let iso = 1.0 / (4.0 * PI);
        for j in 0..MS_SIZE {
            let h = (j as f32 + 0.5) / MS_SIZE as f32 * (a.top_radius_m - a.ground_radius_m);
            let r = a.ground_radius_m + h.max(1.0);
            for i in 0..MS_SIZE {
                let mu_s = (i as f32 + 0.5) / MS_SIZE as f32 * 2.0 - 1.0;
                let sun = Vec3::new((1.0 - mu_s * mu_s).max(0.0).sqrt(), mu_s, 0.0);
                let mut l2 = Vec3::ZERO;
                let mut fms = Vec3::ZERO;
                for d in &dirs {
                    let mu = d.y;
                    let ground = hits_ground(&a, r, mu);
                    let len = if ground {
                        to_sphere(r, mu, a.ground_radius_m).unwrap_or(0.0)
                    } else {
                        to_top(&a, r, mu)
                    };
                    let dt = len / STEPS as f32;
                    let mut tr = Vec3::ONE;
                    let mut lum = Vec3::ZERO;
                    let mut f = Vec3::ZERO;
                    for k in 0..STEPS {
                        let t = (k as f32 + 0.5) * dt;
                        let p = Vec3::new(0.0, r, 0.0) + *d * t;
                        let pr = p.length();
                        let up = p / pr;
                        let (ray, mie, ext) = a.medium(pr - a.ground_radius_m);
                        let scat = ray + Vec3::splat(mie);
                        let step_t = (-ext * dt).exp();
                        let ts = self.transmittance(pr, up.dot(sun));
                        let s = scat * ts * iso;
                        let integ = (Vec3::ONE - step_t) / ext.max(Vec3::splat(1e-12));
                        lum += tr * s * integ;
                        f += tr * scat * integ;
                        tr *= step_t;
                    }
                    if ground {
                        let p = Vec3::new(0.0, r, 0.0) + *d * len;
                        let up = p.normalize();
                        let mu_g = up.dot(sun).max(0.0);
                        let ts = self.transmittance(p.length(), up.dot(sun));
                        lum += tr * ts * mu_g * a.ground_albedo / PI;
                    }
                    l2 += lum;
                    fms += f;
                }
                l2 /= DIRS as f32;
                fms /= DIRS as f32;
                // f_ms already holds the uniform phase in its average over
                // the sphere (1/4pi times 4pi).
                let psi = l2 / (Vec3::ONE - fms.min(Vec3::splat(0.99)));
                self.ms[j * MS_SIZE + i] = psi;
            }
        }
    }

    /// Radiance (times pi) seen from radius `r` along `dir`, for a sun of
    /// illuminance 1 in direction `sun`; frame with the local up = +Y.
    fn sky_radiance(&self, r: f32, dir: Vec3, sun: Vec3, steps: usize) -> Vec3 {
        let a = &self.air;
        let mu = dir.y;
        let len = if hits_ground(a, r, mu) {
            to_sphere(r, mu, a.ground_radius_m).unwrap_or(0.0)
        } else {
            to_top(a, r, mu)
        };
        if len <= 0.0 {
            return Vec3::ZERO;
        }
        let cos_t = dir.dot(sun);
        let pr_r = rayleigh_phase(cos_t);
        let pr_m = hg_phase(a.mie_g, cos_t);
        let mut tr = Vec3::ONE;
        let mut lum = Vec3::ZERO;
        let mut prev = 0.0;
        for k in 0..steps {
            // Denser samples near the eye, where the air is.
            let x = (k as f32 + 0.5) / steps as f32;
            let t = len * x * x;
            let x1 = (k as f32 + 1.0) / steps as f32;
            let t1 = len * x1 * x1;
            let dt = t1 - prev;
            prev = t1;
            let p = Vec3::new(0.0, r, 0.0) + dir * t;
            let pr = p.length();
            let up = p / pr;
            let (ray, mie, ext) = a.medium(pr - a.ground_radius_m);
            let mu_s = up.dot(sun);
            let ts = self.transmittance(pr, mu_s);
            let ms = self.ms_lookup(pr, mu_s);
            let s = (ray * pr_r + Vec3::splat(mie * pr_m)) * ts + (ray + Vec3::splat(mie)) * ms;
            let step_t = (-ext * dt).exp();
            let integ = (Vec3::ONE - step_t) / ext.max(Vec3::splat(1e-12));
            lum += tr * s * integ;
            tr *= step_t;
        }
        lum * PI
    }
}

fn bilinear(data: &[Vec3], w: usize, h: usize, u: f32, v: f32) -> Vec3 {
    let x = u.clamp(0.0, 1.0) * (w - 1) as f32;
    let y = v.clamp(0.0, 1.0) * (h - 1) as f32;
    let x0 = (x.floor() as usize).min(w - 1);
    let y0 = (y.floor() as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let a = data[y0 * w + x0].lerp(data[y0 * w + x1], fx);
    let b = data[y1 * w + x0].lerp(data[y1 * w + x1], fx);
    a.lerp(b, fy)
}

/// Elevation (radians, -pi/2..pi/2) of sky-view row coordinate `v` (0..1):
/// squared about the horizon, so the rows crowd where the sky changes most.
pub fn sky_view_elevation(v: f32) -> f32 {
    let c = v * 2.0 - 1.0;
    c.signum() * c * c * PI * 0.5
}

/// The light the air gives at one moment, from one place.
#[derive(Clone, Debug)]
pub struct AtmosphereLight {
    /// The sun's light at the eye (its colour and strength after the air),
    /// in engine units, before clouds.
    pub sun: Vec3,
    /// The sun's transmittance at the eye (0..1 per channel).
    pub sun_transmittance: Vec3,
    /// Sky light on a surface facing up, facing sideways (averaged round the
    /// horizon) and facing down (light off the ground), in engine units.
    pub irradiance_up: Vec3,
    pub irradiance_side: Vec3,
    pub irradiance_down: Vec3,
    /// How much more sky light a sideways surface facing the sun gets than
    /// the average sideways one (the same amount less facing away).
    pub irradiance_sun_side: Vec3,
    /// All the higher orders of scattering, as an isotropic source per unit
    /// scattering (times pi), at the eye: the haze's light besides the sun.
    pub haze_ambient: Vec3,
    /// The sky's radiance (times pi) along the horizon, averaged round it.
    pub horizon: Vec3,
    /// Sky-view table, [`SKY_VIEW_W`] by [`SKY_VIEW_H`], rows from the
    /// nadir up, columns from the sun's azimuth to the opposite one;
    /// radiance times pi in engine units.
    pub sky_view: Vec<[f32; 4]>,
    /// Changes whenever the tables do, so the renderer uploads them once.
    pub version: u64,
}

/// An atmosphere with its tables, updated as the sun moves.
///
/// A running day moves the sun a little every second, and a new sky takes
/// a few tens of milliseconds to work out: after the first one, that work
/// runs on a background thread while the frames go on with the last sky,
/// so a moving sun costs no frame time. A verify run (and a big jump of
/// the sun or the eye) works it out within the frame instead.
#[derive(Clone, Debug)]
pub struct AtmosphereState {
    tables: Arc<Tables>,
    key: Option<(Vec3, f32)>,
    /// Shared, so a frame's view holds it without copying the sky table.
    light: Option<Arc<AtmosphereLight>>,
    version: u64,
    /// The sky being worked out in the background, for the key it holds.
    pending: Option<Arc<SkyJob>>,
    /// Air set by [`AtmosphereState::set_atmosphere`] whose tables are still
    /// being built in the background (the frame keeps the last sky).
    wanted: Option<Atmosphere>,
}

/// One sky worked out off the frame.
#[derive(Debug)]
struct SkyJob {
    key: (Vec3, f32),
    /// The sky, and the tables it came from when the job changed the air.
    done: OnceLock<(AtmosphereLight, Option<Arc<Tables>>)>,
}

/// Tables for `air`, reusing `base`'s when only the eye-side settings
/// (distance scale, sun strength) differ.
fn tables_for(base: &Tables, air: Atmosphere) -> Tables {
    let same_tables = Atmosphere {
        distance_scale: base.air.distance_scale,
        sun_illuminance: base.air.sun_illuminance,
        ..air
    } == base.air;
    if same_tables {
        Tables {
            air,
            ..base.clone()
        }
    } else {
        Tables::new(air)
    }
}

/// The sun moves farther than this between two skies, or the eye climbs
/// farther, before the frame waits for the new one: a jump, not a day.
const JUMP_COS: f32 = 0.998_629_5; // cos 3 degrees
const JUMP_ALTITUDE_M: f32 = 500.0;

impl AtmosphereState {
    pub fn new(air: Atmosphere) -> Self {
        Self {
            tables: Arc::new(Tables::new(air)),
            key: None,
            light: None,
            version: 0,
            pending: None,
            wanted: None,
        }
    }

    pub fn atmosphere(&self) -> Atmosphere {
        self.wanted.unwrap_or(self.tables.air)
    }

    /// Change the air, keeping the tables when only the eye-side settings
    /// (distance scale, sun strength) differ. Once a sky is shown, the new
    /// tables and sky are worked out in the background and come in a few
    /// frames later (a game easing its haze over region borders would
    /// otherwise stall a frame for each step).
    pub fn set_atmosphere(&mut self, air: Atmosphere) {
        if air == self.atmosphere() {
            return;
        }
        match self.key {
            Some(key) if self.light.is_some() && !crate::verify::steady_frames() => {
                self.wanted = Some(air);
                let job = Arc::new(SkyJob {
                    key,
                    done: OnceLock::new(),
                });
                let (base, work) = (self.tables.clone(), job.clone());
                crate::parallel::background_pool().spawn(move || {
                    let tables = Arc::new(tables_for(&base, air));
                    let light = compute(&tables, work.key.0, work.key.1);
                    let _ = work.done.set((light, Some(tables)));
                });
                self.pending = Some(job);
            }
            _ => {
                self.tables = Arc::new(tables_for(&self.tables, air));
                self.wanted = None;
                self.key = None;
                self.pending = None;
            }
        }
    }

    pub fn light(&self) -> Option<&AtmosphereLight> {
        self.light.as_deref()
    }

    /// [`Self::light`], held by reference.
    pub(crate) fn light_shared(&self) -> Option<Arc<AtmosphereLight>> {
        self.light.clone()
    }

    pub(crate) fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// Recompute the sky for a sun direction (world space, +Y up) and an eye
    /// altitude in metres; cheap when neither moved noticeably. A small move
    /// is worked out in the background and shows a frame or two later.
    pub fn update(&mut self, sun: Vec3, eye_altitude_m: f32) -> &AtmosphereLight {
        let sun = sun.normalize_or(Vec3::Y);
        let alt = eye_altitude_m.clamp(1.0, 50_000.0);
        let near = |key: (Vec3, f32), cos: f32, metres: f32| {
            key.0.dot(sun) > cos && (key.1 - alt).abs() < metres
        };
        // A finished background sky comes in first.
        if let Some(job) = self.pending.as_ref().filter(|j| j.done.get().is_some()) {
            let key = job.key;
            let (light, tables) = job.done.get().cloned().expect("checked above");
            self.pending = None;
            if let Some(tables) = tables {
                self.tables = tables;
                self.wanted = None;
            }
            self.install(light, key);
        }
        let fresh_cos = 0.05_f32.to_radians().cos();
        let fresh = self.key.is_some_and(|k| near(k, fresh_cos, 50.0));
        if self.light.is_none() || !fresh {
            let small = self.key.is_some_and(|k| near(k, JUMP_COS, JUMP_ALTITUDE_M));
            if self.light.is_none() || !small || crate::verify::steady_frames() {
                self.pending = None;
                // A jump while new air is still being built: build it here.
                if let Some(air) = self.wanted.take() {
                    self.tables = Arc::new(tables_for(&self.tables, air));
                }
                let light = compute(&self.tables, sun, alt);
                self.install(light, (sun, alt));
            } else if self.pending.is_none() {
                let job = Arc::new(SkyJob {
                    key: (sun, alt),
                    done: OnceLock::new(),
                });
                let (tables, work) = (self.tables.clone(), job.clone());
                crate::parallel::background_pool().spawn(move || {
                    let _ = work
                        .done
                        .set((compute(&tables, work.key.0, work.key.1), None));
                });
                self.pending = Some(job);
            }
        }
        self.light.as_deref().expect("computed above")
    }

    fn install(&mut self, mut light: AtmosphereLight, key: (Vec3, f32)) {
        self.version += 1;
        light.version = self.version;
        self.light = Some(Arc::new(light));
        self.key = Some(key);
    }
}

/// The sky for a sun direction and an eye altitude (`version` 0: the
/// state numbers it when it takes it).
fn compute(t: &Tables, sun_world: Vec3, alt: f32) -> AtmosphereLight {
    let a = &t.air;
    let e = a.sun_illuminance;
    let r = a.ground_radius_m + alt;
    // Sun-relative frame: the sun in the x-y plane.
    let sun = Vec3::new(
        (sun_world.x * sun_world.x + sun_world.z * sun_world.z).sqrt(),
        sun_world.y,
        0.0,
    )
    .normalize_or(Vec3::Y);
    let mut sky_view = vec![[0.0_f32; 4]; SKY_VIEW_W * SKY_VIEW_H];
    let mut grid = vec![Vec3::ZERO; SKY_VIEW_W * SKY_VIEW_H];
    let elevation = |j: usize| sky_view_elevation(j as f32 / (SKY_VIEW_H - 1) as f32);
    // Below the horizon: the air seen against the ground, which the terrain
    // hides; the horizon's row is copied there instead.
    let low = (0..SKY_VIEW_H)
        .rposition(|j| elevation(j) <= 0.0)
        .unwrap_or(0);
    // A jump makes the frame wait for this, so every core takes its rows.
    crate::parallel::shared_out(|| {
        let rows = grid.par_chunks_mut(SKY_VIEW_W).enumerate();
        rows.skip(low).for_each(|(j, row)| {
            let el = elevation(j).max(0.0);
            for (i, l) in row.iter_mut().enumerate() {
                let az = i as f32 / (SKY_VIEW_W - 1) as f32 * PI;
                let dir = Vec3::new(el.cos() * az.cos(), el.sin(), el.cos() * az.sin());
                *l = t.sky_radiance(r, dir, sun, 30) * e;
            }
        });
    });
    for j in 0..low {
        grid.copy_within(low * SKY_VIEW_W..(low + 1) * SKY_VIEW_W, j * SKY_VIEW_W);
    }
    for (l, out) in grid.iter().zip(&mut sky_view) {
        *out = [l.x, l.y, l.z, 1.0];
    }
    // Irradiance from the table: cosine-weighted sums over the upper
    // hemisphere. Table values are radiance times pi.
    let mut up = Vec3::ZERO;
    let mut toward = Vec3::ZERO;
    let mut away = Vec3::ZERO;
    let mut side = Vec3::ZERO;
    let mut horizon = Vec3::ZERO;
    const N_EL: usize = 24;
    const N_AZ: usize = 48;
    let d_el = PI * 0.5 / N_EL as f32;
    let d_az = 2.0 * PI / N_AZ as f32;
    let lookup = |dir: Vec3| -> Vec3 {
        let el = dir.y.clamp(-1.0, 1.0).asin();
        let az = dir.z.abs().atan2(dir.x);
        let c = (el / (PI * 0.5)).clamp(-1.0, 1.0);
        let v = 0.5 + 0.5 * c.signum() * c.abs().sqrt();
        bilinear(&grid, SKY_VIEW_W, SKY_VIEW_H, az / PI, v)
    };
    for k in 0..N_EL {
        let el = (k as f32 + 0.5) * d_el;
        for m in 0..N_AZ {
            let az = (m as f32 + 0.5) * d_az;
            let dir = Vec3::new(el.cos() * az.cos(), el.sin(), el.cos() * az.sin());
            let l = lookup(dir) / PI;
            let d_omega = el.cos() * d_el * d_az;
            up += l * dir.y * d_omega;
            toward += l * dir.x.max(0.0) * d_omega;
            away += l * (-dir.x).max(0.0) * d_omega;
            let horiz = (dir.x * dir.x + dir.z * dir.z).sqrt();
            // A vertical wall facing every way in turn: the average of
            // cos to its normal over azimuths is horiz / pi.
            side += l * horiz / PI * d_omega;
        }
    }
    for m in 0..N_AZ {
        let az = (m as f32 + 0.5) * d_az;
        horizon += lookup(Vec3::new(az.cos(), 0.0, az.sin())) / N_AZ as f32;
    }
    let ts = t.transmittance(r, sun.y);
    // The sun's disc sinks below the horizon over half a degree.
    let disc = smoothstep(-0.0045, 0.0045, sun.y);
    let sun_light = ts * e * disc;
    // The ground under the sun and the sky, reflected up.
    let ground_e = sun_light * sun.y.max(0.0) + up;
    let down = ground_e * a.ground_albedo;
    // A wall sees half sky, half ground: the ground's light comes in
    // as well. The sun-side term is the sky's own asymmetry.
    let side_all = side + down * 0.5;
    AtmosphereLight {
        sun: sun_light,
        sun_transmittance: ts,
        irradiance_up: up,
        irradiance_side: side_all,
        irradiance_down: down,
        irradiance_sun_side: (toward - away) * 0.5,
        haze_ambient: t.ms_lookup(r, sun.y) * e * PI,
        horizon,
        sky_view,
        version: 0,
    }
}

/// Sizes of [`GlobeAir::sky`]: the sun's height over the horizon (its sine,
/// -0.3 to 1) by the ground's height (0 to [`GLOBE_SKY_TOP_M`]).
pub(crate) const GLOBE_SKY_W: usize = 64;
pub(crate) const GLOBE_SKY_H: usize = 4;
pub(crate) const GLOBE_SKY_TOP_M: f32 = 9_000.0;

/// The same air from any side: what a whole planet is drawn with
/// ([`crate::globe`]). All of it is for a sun of illuminance 1.
#[derive(Clone, Debug)]
pub(crate) struct GlobeAir {
    pub air: Atmosphere,
    /// How much sunlight comes through to a height, [`Self::TRANS`] wide and
    /// high, by [`Tables::trans_uv`]'s mapping.
    pub trans: Vec<Vec3>,
    /// The light of all further scattering, [`Self::MS`] square.
    pub ms: Vec<Vec3>,
    /// Sky light on level ground.
    pub sky: Vec<Vec3>,
}

impl GlobeAir {
    pub const TRANS: [usize; 2] = [TRANS_W, TRANS_H];
    pub const MS: usize = MS_SIZE;

    fn new(t: &Tables) -> Self {
        let mut sky = Vec::with_capacity(GLOBE_SKY_W * GLOBE_SKY_H);
        for j in 0..GLOBE_SKY_H {
            let high = GLOBE_SKY_TOP_M * j as f32 / (GLOBE_SKY_H - 1) as f32;
            for i in 0..GLOBE_SKY_W {
                let y = -0.3 + 1.3 * i as f32 / (GLOBE_SKY_W - 1) as f32;
                let sun = Vec3::new((1.0 - y * y).max(0.0).sqrt(), y, 0.0);
                sky.push(t.level_irradiance(t.air.ground_radius_m + high + 2.0, sun));
            }
        }
        Self {
            air: t.air,
            trans: t.trans.clone(),
            ms: t.ms.clone(),
            sky,
        }
    }
}

impl Tables {
    /// Sky light on level ground at radius `r`, over the whole sky.
    fn level_irradiance(&self, r: f32, sun: Vec3) -> Vec3 {
        const UP: usize = 6;
        const ROUND: usize = 6;
        let mut sum = Vec3::ZERO;
        for k in 0..UP {
            // Equal shares of the cosine-weighted sky.
            let up = ((k as f32 + 0.5) / UP as f32).sqrt();
            let side = (1.0 - up * up).sqrt();
            for m in 0..ROUND {
                // Half round: the sky is the same on both sides of the sun.
                let (s, c) = ((m as f32 + 0.5) / ROUND as f32 * PI).sin_cos();
                sum += self.sky_radiance(r, Vec3::new(side * c, up, side * s), sun, 12);
            }
        }
        sum / (UP * ROUND) as f32
    }
}

impl AtmosphereState {
    /// This air for a planet seen from any side.
    pub(crate) fn globe_air(&self) -> GlobeAir {
        GlobeAir::new(&self.tables)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A globe's ground near by is lit as the land round the eye is.
    #[test]
    #[ignore = "full"]
    fn a_globe_gets_the_sky_light_the_land_gets() {
        let mut s = AtmosphereState::new(Atmosphere::earth());
        let air = s.globe_air();
        for deg in [5.0, 30.0, 70.0] {
            let sun = sun_at(deg);
            let land = s.update(sun, 2.0).irradiance_up / s.atmosphere().sun_illuminance;
            let x = (sun.y + 0.3) / 1.3 * (GLOBE_SKY_W - 1) as f32;
            let globe = air.sky[x.round() as usize];
            assert!(
                (luma(land) / luma(globe) - 1.0).abs() < 0.12,
                "{deg}: {land} {globe}"
            );
        }
    }

    fn luma(c: Vec3) -> f32 {
        c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
    }

    fn sun_at(deg: f32) -> Vec3 {
        let r = deg.to_radians();
        Vec3::new(r.cos(), r.sin(), 0.0)
    }

    #[test]
    #[ignore = "full"]
    fn noon_sky_is_blue_and_the_horizon_paler() {
        let mut s = AtmosphereState::new(Atmosphere::earth());
        let l = s.update(sun_at(70.0), 10.0).clone();
        let zenith = l.sky_view[(SKY_VIEW_H - 1) * SKY_VIEW_W + SKY_VIEW_W / 2];
        let z = Vec3::new(zenith[0], zenith[1], zenith[2]);
        assert!(z.z > z.y && z.y > z.x, "zenith {z}");
        let h = l.horizon;
        assert!(h.x / h.z > z.x / z.z, "horizon {h} vs zenith {z}");
        assert!(l.sun.x > 1.2 && l.sun.z > 1.0, "noon sun {}", l.sun);
        assert!(luma(l.irradiance_up) > 0.1 && luma(l.irradiance_up) < luma(l.sun));
    }

    #[test]
    #[ignore = "full"]
    fn low_sun_is_gold_and_lights_its_side() {
        let mut s = AtmosphereState::new(Atmosphere::earth());
        let low = s.update(sun_at(4.0), 10.0).clone();
        assert!(
            low.sun_transmittance.x > 1.8 * low.sun_transmittance.z,
            "{}",
            low.sun_transmittance
        );
        assert!(luma(low.irradiance_sun_side) > 0.0);
        // Below the horizon the sun is gone.
        let set = s.update(sun_at(-3.0), 10.0).clone();
        assert_eq!(set.sun, Vec3::ZERO);
    }

    #[test]
    #[ignore = "full"]
    fn haze_brightens_the_glow_round_the_sun() {
        let toward_sun = |haze: f32| {
            let l = AtmosphereState::new(Atmosphere::earth().haze(haze))
                .update(sun_at(15.0), 10.0)
                .clone();
            let row = SKY_VIEW_H / 2 + 4;
            let c = l.sky_view[row * SKY_VIEW_W];
            luma(Vec3::new(c[0], c[1], c[2]))
        };
        assert!(toward_sun(10.0) > 1.3 * toward_sun(1.0));
    }

    #[test]
    #[ignore = "full"]
    fn the_world_takes_its_light_from_the_air() {
        use crate::world::World;
        let mut world = World::new();
        assert!(world
            .set_atmosphere(Some(Atmosphere::earth().haze(-2.0)))
            .is_err());
        world.set_physical_sky(Some(crate::sky::PhysicalSky::at_hour(17.0)));
        world
            .set_atmosphere(Some(Atmosphere::earth().haze(8.0)))
            .unwrap();
        let light = world.atmosphere_light().expect("the air lights the world");
        assert!(
            light.sun.x > light.sun.z,
            "evening sun is warm: {}",
            light.sun
        );
        let c = world.light().color;
        assert!(c.x > c.z, "the key light takes the sun's colour: {c}");
        let haze = world.atmosphere_haze().expect("the scene gets the haze");
        assert_eq!(haze[0][3], 1.0);
        let sky = world.physical_sky().expect("a sky");
        assert_eq!(haze[4][..2], sky.weather.grey(), "air as grey as the sky");
        let (tints, day) = world.atmosphere_sky_light().expect("sky light");
        assert!(
            day > 0.5 && tints[0].z > tints[0].x,
            "sky light from above is blue"
        );
        world.set_atmosphere(None).unwrap();
        assert!(world.atmosphere_light().is_none());
        assert!(world.atmosphere_haze().is_none());
    }

    /// A trace of mist hid the sea four kilometres off as if it were thick.
    #[test]
    #[ignore = "full"]
    fn a_trace_of_mist_leaves_the_far_sea_in_sight() {
        use crate::sky::{PhysicalSky, SkyWeather};
        let mut world = crate::world::World::new();
        world.set_view_distance(4000.0).unwrap();
        let mut veiled = |fog: f32| {
            let weather = SkyWeather {
                fog,
                ..SkyWeather::CLEAR
            };
            world.set_physical_sky(Some(PhysicalSky::at_hour(16.0).with_weather(weather)));
            world.set_atmosphere(Some(Atmosphere::earth())).unwrap();
            let k = world.haze().map_or(0.0, |h| h.density());
            1.0 - (-(4000.0 * k).powi(2)).exp()
        };
        assert_eq!(veiled(0.0), 0.0);
        assert!(veiled(0.1) < 0.02, "{}", veiled(0.1));
        assert!(veiled(0.6) > 0.9, "thick fog still hides it");
    }

    #[test]
    #[ignore = "full"]
    fn a_moving_sun_is_worked_out_off_the_frame() {
        let mut s = AtmosphereState::new(Atmosphere::earth());
        let first = s.update(sun_at(30.0), 10.0).version;
        // Half a degree on: the frame keeps the last sky and goes on.
        let start = crate::platform::time::Instant::now();
        assert_eq!(s.update(sun_at(30.5), 10.0).version, first);
        assert!(
            start.elapsed() < crate::platform::time::Duration::from_millis(5),
            "the frame waited"
        );
        let mut new = first;
        for _ in 0..400 {
            crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(5));
            new = s.update(sun_at(30.5), 10.0).version;
            if new != first {
                break;
            }
        }
        assert!(new > first, "the background sky never came");
        let want = compute(&s.tables, sun_at(30.5), 10.0);
        assert!((luma(s.light().unwrap().irradiance_up) - luma(want.irradiance_up)).abs() < 1e-4);
        // A jump (the hour set by hand) is worked out at once.
        let jumped = s.update(sun_at(60.0), 10.0).version;
        assert!(jumped > new);
    }

    #[test]
    #[ignore = "full"]
    fn new_air_is_worked_out_off_the_frame() {
        let mut s = AtmosphereState::new(Atmosphere::earth());
        let first = s.update(sun_at(30.0), 10.0).version;
        let hazy = Atmosphere::earth().haze(8.0);
        // New tables and a new sky: the frame keeps the last sky and goes on.
        let start = crate::platform::time::Instant::now();
        s.set_atmosphere(hazy);
        assert_eq!(s.update(sun_at(30.0), 10.0).version, first);
        assert!(
            start.elapsed() < crate::platform::time::Duration::from_millis(5),
            "the frame waited"
        );
        assert_eq!(s.atmosphere(), hazy, "the new air is reported at once");
        let mut new = first;
        for _ in 0..400 {
            crate::platform::thread::sleep(crate::platform::time::Duration::from_millis(5));
            new = s.update(sun_at(30.0), 10.0).version;
            if new != first {
                break;
            }
        }
        assert!(new > first, "the background sky never came");
        let want = compute(&Tables::new(hazy), sun_at(30.0), 10.0);
        assert!((luma(s.light().unwrap().irradiance_up) - luma(want.irradiance_up)).abs() < 1e-4);
        // Air set and a jump at once: the jump uses the new air.
        let clear = Atmosphere::earth().haze(0.5);
        s.set_atmosphere(clear);
        s.update(sun_at(60.0), 10.0);
        let want = compute(&Tables::new(clear), sun_at(60.0), 10.0);
        assert!((luma(s.light().unwrap().irradiance_up) - luma(want.irradiance_up)).abs() < 1e-4);
    }

    #[test]
    fn bad_air_is_refused() {
        assert!(Atmosphere::earth().validate().is_ok());
        assert!(Atmosphere::earth().haze(-1.0).validate().is_err());
        let mut a = Atmosphere::earth();
        a.mie_g = 1.0;
        assert!(a.validate().is_err());
        a = Atmosphere::earth();
        a.top_radius_m = a.ground_radius_m;
        assert!(a.validate().is_err());
    }
}
