//! Bloom, tone mapping, vsync, haze, sky, moons, wind, seasons and glow channels.
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::*;
use crate::snow_cover::SnowCover;

/// Weather rain lighter than this draws no falling rain.
const RAIN_MIN: f32 = 0.02;
/// The falling rain starts again at the new strength when the weather's
/// rain changes by more than this.
const RAIN_STEP: f32 = 0.05;
/// Seconds of full rain that soak a dry surface, and that dry a soaked one.
const WET_SECONDS: f32 = 40.0;
const DRY_SECONDS: f32 = 600.0;
/// Seconds for puddles to fill in full rain, and to dry up.
const PUDDLE_SECONDS: f32 = 150.0;
const PUDDLE_DRY_SECONDS: f32 = 1200.0;

/// Maximum concurrent lightning flashes tracked at once.
const MAX_ACTIVE_LIGHTNING: usize = 4;
/// Minimum change in wind strength before a rain breach emitter restarts.
const BREACH_WIND_STEP: f32 = 0.1;

/// Opaque handle to a broken-window rain breach added with [`World::add_rain_breach`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RainBreachId(pub(crate) u64);

/// A broken window or wall opening that blows slanted storm rain indoors even
/// when global outdoor rain particles are turned off (`set_rain_particles(false)`).
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct RainBreach {
    /// World centre of the opening.
    pub center: Vec3,
    /// Direction rain blows into the room (normalised internally).
    pub inward_dir: Vec3,
    /// Opening width × height in metres.
    pub size: Vec2,
    /// Multiplier on the outdoor rain intensity (default `1.0`, `0.0..=2.0`).
    pub strength: f32,
}

impl RainBreach {
    pub fn new(
        center: impl Into<Vec3>,
        inward_dir: impl Into<Vec3>,
        size: impl Into<Vec2>,
    ) -> Self {
        Self {
            center: center.into(),
            inward_dir: inward_dir.into(),
            size: size.into(),
            strength: 1.0,
        }
    }

    pub fn strength(mut self, strength: f32) -> Self {
        self.strength = strength;
        self
    }

    pub fn validate(&self) -> EngineResult<()> {
        if !self.center.is_finite()
            || !self.inward_dir.is_finite()
            || self.inward_dir.length_squared() <= 1e-6
            || !self.size.is_finite()
            || self.size.x <= 0.0
            || self.size.y <= 0.0
            || !self.strength.is_finite()
            || !(0.0..=2.0).contains(&self.strength)
        {
            return Err(EngineError::InvalidValue(
                "rain breach out of range (finite center, non-zero inward_dir, positive size, strength 0..=2)"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// Internal managed rain breach entry; mutated only via `World::add_rain_breach`,
/// `World::remove_rain_breach`, and `World::tick_rain`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ManagedRainBreach {
    pub(crate) breach: RainBreach,
    pub(crate) emitter: Option<(crate::particles::EmitterId, f32, f32)>,
}

/// Active lightning flash; mutated only via `World::trigger_lightning` and `World::tick_lightning`.
#[derive(Clone, Debug)]
pub(crate) struct ActiveLightning {
    pub(crate) flash: crate::sky::Lightning,
    pub(crate) age_s: f32,
    pub(crate) duration_s: f32,
    pub(crate) bolt_lines: Vec<crate::fx_lines::FxLineId>,
}

impl ActiveLightning {
    fn envelope(&self) -> f32 {
        crate::sky::lightning_envelope(self.age_s / self.duration_s)
    }
}

/// Inputs already folded into the world's lighting by [`World::tick_sky`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SkyTickKey {
    pub(crate) sky: crate::sky::PhysicalSky,
    pub(crate) eye: Vec3,
    pub(crate) time: f32,
    pub(crate) view_distance: f32,
    pub(crate) moons_rev: u64,
    pub(crate) atmo_rev: u64,
}

impl World {
    pub fn bloom(&self) -> BloomSettings {
        self.bloom
    }

    pub fn set_bloom(&mut self, bloom: BloomSettings) {
        self.bloom = bloom;
    }

    /// Depth of field (off by default): things nearer or farther than the
    /// focus go soft (README "Depth of field and motion blur").
    /// `ENGINE_DOF=0` turns it off to compare, `=1` on with the defaults.
    pub fn set_depth_of_field(
        &mut self,
        dof: Option<crate::lens::DepthOfField>,
    ) -> crate::error::EngineResult<()> {
        if let Some(d) = &dof {
            d.validate()?;
        }
        self.depth_of_field = dof;
        Ok(())
    }

    pub fn depth_of_field(&self) -> Option<crate::lens::DepthOfField> {
        match crate::lens::env_switch("ENGINE_DOF") {
            Some(false) => None,
            Some(true) => self.depth_of_field.or(Some(Default::default())),
            None => self.depth_of_field,
        }
    }

    /// Motion blur (off by default): fast movement on screen streaks.
    /// `ENGINE_MOTION_BLUR=0` turns it off to compare, `=1` on with the
    /// defaults.
    pub fn set_motion_blur(
        &mut self,
        blur: Option<crate::lens::MotionBlur>,
    ) -> crate::error::EngineResult<()> {
        if let Some(b) = &blur {
            b.validate()?;
        }
        self.motion_blur = blur;
        Ok(())
    }

    pub fn motion_blur(&self) -> Option<crate::lens::MotionBlur> {
        match crate::lens::env_switch("ENGINE_MOTION_BLUR") {
            Some(false) => None,
            Some(true) => self.motion_blur.or(Some(Default::default())),
            None => self.motion_blur,
        }
    }

    /// The whole view as an oil painting (off by default), under the UI: set
    /// it each frame while it changes, `None` when it is over (README "The
    /// view as a painting").
    pub fn set_painted(
        &mut self,
        painted: Option<crate::lens::Painted>,
    ) -> crate::error::EngineResult<()> {
        if let Some(p) = &painted {
            p.validate()?;
        }
        self.painted = painted;
        Ok(())
    }

    /// What `set_painted` was given, while any of it shows.
    pub fn painted(&self) -> Option<crate::lens::Painted> {
        self.painted.filter(|p| p.amount > 0.0)
    }

    /// The view and the hearing of somebody stunned or hurt (off by default),
    /// under the UI: set it each frame while it fades, `None` when it is over
    /// (README "From star to star: bent space and shaken senses").
    ///
    /// # Errors
    /// When a part of it is out of range.
    pub fn set_dazed(
        &mut self,
        dazed: Option<crate::lens::Dazed>,
    ) -> crate::error::EngineResult<()> {
        if let Some(d) = &dazed {
            d.validate()?;
        }
        self.dazed = dazed;
        Ok(())
    }

    pub fn dazed(&self) -> Option<crate::lens::Dazed> {
        self.dazed
    }

    /// Choose the tone-mapping curve (AgX by default). `ENGINE_TONEMAP=aces`
    /// or `agx` overrides it for quick comparisons.
    pub fn set_tone_map(&mut self, tone_map: ToneMap) {
        self.tone_map = tone_map;
    }

    pub fn tone_map(&self) -> ToneMap {
        self.tone_map
    }

    /// Request synchronized presentation (FIFO). Turning it off presents
    /// uncapped (`Immediate`, or `Mailbox` when the surface offers it); the
    /// renderer must refuse a surface that cannot present uncapped.
    pub fn set_vsync(&mut self, vsync: bool) {
        self.vsync = vsync;
    }

    pub fn vsync(&self) -> bool {
        self.vsync
    }

    /// Show the engine's "Engine 0.001 · What's new" button in the bottom
    /// right corner (default on; hidden in screenshot runs). Turn it off for
    /// a shipped game, or call [`crate::whats_new_ui`] where you want it.
    pub fn set_whats_new_button(&mut self, show: bool) {
        self.whats_new_button = show;
    }

    pub fn whats_new_button(&self) -> bool {
        self.whats_new_button
    }

    /// Give the "What's new" button the game's own changelog (its name and
    /// the text of its `CHANGELOG.md`, usually `include_str!`): the button
    /// then shows the game's version, and its window lists the game's
    /// changes first and the engine's below them.
    pub fn set_game_changelog(&mut self, name: &str, changelog: &'static str) {
        self.game_changelog = Some((name.to_string(), changelog));
    }

    /// The game's changelog given to [`World::set_game_changelog`].
    pub fn game_changelog(&self) -> Option<(&str, &'static str)> {
        self.game_changelog.as_ref().map(|(n, t)| (n.as_str(), *t))
    }
    pub(crate) fn note_shadow_contact(&mut self, snap: ContactSnapshot, epoch: u64) {
        if self.shadow_contact_epoch != epoch {
            self.shadow_contact_epoch = epoch;
            self.shadow_contact = snap;
        }
    }

    pub(crate) fn shadow_contact(&self) -> &ContactSnapshot {
        &self.shadow_contact
    }

    pub(crate) fn shadow_contact_epoch(&self) -> u64 {
        self.shadow_contact_epoch
    }

    pub fn set_clear_color(&mut self, color: Color) {
        self.clear_color = color;
    }

    /// Put air in the scene, or take it out again with `None`.
    pub fn set_haze(&mut self, haze: Option<Haze>) {
        self.haze = haze;
    }

    pub fn haze(&self) -> Option<Haze> {
        self.haze
    }

    /// Put a sky behind the scene, or fall back to [`Self::clear_color`].
    pub fn set_sky(&mut self, sky: Option<Sky>) {
        self.sky = sky;
    }

    pub fn sky(&self) -> Option<Sky> {
        self.sky
    }

    /// Drive the sun, moon, sky dome, ambient light, haze and exposure from
    /// a time of day and weather (see [`crate::sky`]). Change `hour` every
    /// frame for a running day. `None` hands sun, sky and haze back to the
    /// game, as they were last set.
    pub fn set_physical_sky(&mut self, sky: Option<crate::sky::PhysicalSky>) {
        if self.physical_sky == sky && (sky.is_none() || self.sky_ticked.is_some()) {
            return;
        }
        self.physical_sky = sky;
        if sky.is_none() {
            self.sky_ticked = None;
            return;
        }
        self.tick_sky();
    }

    pub fn physical_sky(&self) -> Option<crate::sky::PhysicalSky> {
        self.physical_sky
    }

    /// Light the physical sky with a physically based atmosphere (see
    /// [`crate::atmosphere`]): the sky's colours, the sun's colour, the sky
    /// light on surfaces and the haze over distance all come from the air
    /// it describes. `None` (the default) keeps the analytic sky. Only has
    /// an effect while a physical sky is set.
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # let mut world = World::new();
    /// world.set_physical_sky(Some(PhysicalSky::at_hour(17.0)));
    /// // A warm summer haze, deepened so a few kilometres read as far.
    /// world.set_atmosphere(Some(Atmosphere::earth().haze(8.0).distance_scale(6.0)))?;
    /// # Ok::<(), EngineError>(())
    /// ```
    pub fn set_atmosphere(
        &mut self,
        air: Option<crate::atmosphere::Atmosphere>,
    ) -> EngineResult<()> {
        match air {
            None => self.atmosphere = None,
            Some(air) => {
                air.validate()?;
                match self.atmosphere.as_deref_mut() {
                    Some(state) => state.set_atmosphere(air),
                    None => {
                        self.atmosphere =
                            Some(Box::new(crate::atmosphere::AtmosphereState::new(air)))
                    }
                }
            }
        }
        self.atmo_sky_light = None;
        self.sky_atmo_rev = self.sky_atmo_rev.wrapping_add(1);
        self.sky_ticked = None;
        self.tick_sky();
        Ok(())
    }

    /// Real clouds with depth in place of the physical sky's flat layer
    /// (see [`crate::clouds`]): marched through a shell of the sky, lit by
    /// the sun through the cloud above each point and by the sky. Their
    /// cover, density, darkness and drift follow the physical sky's
    /// weather. `None` (the default) keeps the flat clouds.
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # let mut world = World::new();
    /// world.set_physical_sky(Some(PhysicalSky::at_hour(16.0).with_weather(SkyWeather { cover: 0.5, ..SkyWeather::CLEAR })));
    /// world.set_volumetric_clouds(Some(VolumetricClouds::cumulus()))?;
    /// # Ok::<(), EngineError>(())
    /// ```
    pub fn set_volumetric_clouds(
        &mut self,
        clouds: Option<crate::clouds::VolumetricClouds>,
    ) -> EngineResult<()> {
        if let Some(c) = &clouds {
            c.validate()?;
        }
        self.volumetric_clouds = clouds;
        Ok(())
    }

    /// The clouds set with [`World::set_volumetric_clouds`].
    pub fn volumetric_clouds(&self) -> Option<crate::clouds::VolumetricClouds> {
        self.volumetric_clouds
    }

    /// The atmosphere set with [`World::set_atmosphere`].
    pub fn atmosphere(&self) -> Option<crate::atmosphere::Atmosphere> {
        self.atmosphere.as_ref().map(|s| s.atmosphere())
    }

    /// The atmosphere's light as of the last frame (sun, sky light, sky
    /// table), when one is on and a physical sky is set.
    pub fn atmosphere_light(&self) -> Option<&crate::atmosphere::AtmosphereLight> {
        self.physical_sky?;
        self.atmosphere.as_ref()?.light()
    }

    /// [`Self::atmosphere_light`], held by reference.
    pub(crate) fn atmosphere_light_shared(
        &self,
    ) -> Option<std::sync::Arc<crate::atmosphere::AtmosphereLight>> {
        self.physical_sky?;
        self.atmosphere.as_ref()?.light_shared()
    }

    /// The haze's numbers for the scene shaders: the sun's light at the eye
    /// (w 1 = on), Rayleigh and Mie scattering times the distance scale,
    /// the higher orders' light (w Mie g), the scale heights, and how the
    /// clouds grey it all.
    pub(crate) fn atmosphere_haze(&self) -> Option<[[f32; 4]; 5]> {
        let sky = self.physical_sky?;
        let state = self.atmosphere.as_deref()?;
        let l = state.light()?;
        let a = state.atmosphere();
        let day = crate::sky::sky_day(sky.sun().y);
        let sun = l.sun * sky.weather.sun.clamp(0.0, 1.0);
        // Under cloud the air still glows with the light the clouds spread.
        let dull = 1.0 - sky.weather.sun.clamp(0.0, 1.0);
        let amb = l.haze_ambient + l.irradiance_up * dull * 0.3;
        let k = a.distance_scale;
        let k = k * self.space_sky.as_ref().map_or(1.0, |s| s.air);
        let mie_s = a.mie_scattering * a.haze;
        let [grey, grey_light] = sky.weather.grey();
        Some([
            [sun.x, sun.y, sun.z, 1.0],
            [
                a.rayleigh.x * k,
                a.rayleigh.y * k,
                a.rayleigh.z * k,
                mie_s * k,
            ],
            [
                amb.x * day.max(0.02),
                amb.y * day.max(0.02),
                amb.z * day.max(0.02),
                a.mie_g,
            ],
            [
                a.rayleigh_height_m,
                a.mie_height_m,
                (a.mie_scattering + a.mie_absorption) / a.mie_scattering.max(1e-12),
                0.0,
            ],
            [grey, grey_light, 0.0, 0.0],
        ])
    }

    /// Sky light from the atmosphere, already divided by `light.ambient`
    /// (up, horizon, down, sun side), and how much it replaces the sky
    /// dome's tints (0 at night .. 1 by day).
    pub(crate) fn atmosphere_sky_light(&self) -> Option<([Vec3; 4], f32)> {
        self.physical_sky?;
        self.atmo_sky_light
    }

    /// Put open space behind the scene: a game's own stars, the glow of a
    /// galaxy, suns and planets (see [`crate::space_sky`]). Set it again
    /// whenever something in it moves; only the star list and the glow are
    /// uploaded, and only when they are other ones. `None` takes it away;
    /// the sun stays as it last was until the game or a sky sets it.
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # let mut world = World::new();
    /// let glow = SkyGlow::from_fn(256, |d| GalaxyGlow::new(7).light(d))?;
    /// let stars = scattered_stars(7, 20_000, Some(&glow));
    /// let home = Planet::new((0.0, -7.2e6, 0.0), 6.4e6, PlanetFace::living(3)).air(PlanetAir::default());
    /// world.set_space_sky(Some(
    ///     SpaceSky::new(stars).glow(glow).sun(SkySun::new((1.0, 0.3, 0.2), 5800.0)).planet(home),
    /// ))?;
    /// # Ok::<(), EngineError>(())
    /// ```
    pub fn set_space_sky(&mut self, sky: Option<crate::space_sky::SpaceSky>) -> EngineResult<()> {
        if let Some(s) = &sky {
            s.validate()?;
        }
        self.space_sky = sky.map(std::sync::Arc::new);
        // The sky's own light comes back whole.
        self.sky_ticked = None;
        if self.space_sky.is_none() {
            self.space_dome = None;
        }
        Ok(())
    }

    /// What [`World::set_space_sky`] last put behind the scene.
    pub fn space_sky(&self) -> Option<&crate::space_sky::SpaceSky> {
        self.space_sky.as_deref()
    }

    pub(crate) fn space_sky_shared(&self) -> Option<std::sync::Arc<crate::space_sky::SpaceSky>> {
        self.space_sky.clone()
    }

    pub(crate) fn space_dome(&self) -> Option<([Vec3; 3], f32)> {
        self.space_dome
    }

    /// Light the scene from space: all of the light in a vacuum, and what
    /// the thinning air leaves room for under a physical sky. Runs each
    /// frame right after [`Self::tick_sky`].
    pub(crate) fn tick_space_sky(&mut self) {
        let Some(space) = self.space_sky.clone() else {
            return;
        };
        let share = 1.0 - space.air;
        if share > 0.0 && self.physical_sky.is_some() {
            // The sky sets its light anew each frame while ours is mixed in.
            self.sky_ticked = None;
            if let Some(haze) = self.haze.as_mut() {
                haze.visibility_m /= space.air.max(1e-4);
            }
            let kept = 1.0 + (self.bloom.exposure() - 1.0) * space.air;
            let _ = self.bloom.set_exposure(kept);
        }
        self.space_dome = None;
        if !space.lights || share <= 0.0 || (space.air > 0.0 && self.physical_sky.is_none()) {
            return;
        }
        let eye = crate::space_sky::world_eye(self.camera.eye(), self.render_origin());
        if let Some(sun) = space.suns.first() {
            let color = sun.color * (sun.light * space.sun_seen_from(eye));
            let toward = sun.toward.normalize_or(Vec3::Y);
            let old = self.light.direction.normalize_or(Vec3::Y);
            self.light.direction = old.lerp(toward, share).normalize_or(toward);
            self.light.color = self.light.color.lerp(color, share);
        } else {
            self.light.color *= space.air;
        }
        // Starlight: just enough to tell a wall from the dark.
        let gas = space.light_in_gas(eye).map_or(Vec3::ZERO, |(_, glow)| glow);
        let dome = space
            .planet_shine(eye)
            .map(|c| c + gas + Vec3::new(0.0045, 0.0050, 0.0060));
        let level = (dome[0] + dome[1] + dome[2]).dot(Vec3::splat(1.0 / 9.0));
        self.light.ambient += (level.min(1.0) - self.light.ambient) * share;
        self.space_dome = Some((dome.map(|c| c / level), share));
    }

    /// The physical sky's moons (up to [`crate::sky::MAX_MOONS`]), each with
    /// its own size, cycle and path; their light adds up at night. Empty
    /// (the default) keeps the one usual moon.
    pub fn set_moons(&mut self, moons: Vec<crate::sky::MoonSpec>) -> EngineResult<()> {
        if moons.len() > crate::sky::MAX_MOONS {
            return Err(EngineError::InvalidValue(format!(
                "at most {} moons",
                crate::sky::MAX_MOONS
            )));
        }
        for m in &moons {
            m.validate()?;
        }
        self.moons = moons;
        self.sky_moons_rev = self.sky_moons_rev.wrapping_add(1);
        self.sky_ticked = None;
        Ok(())
    }

    pub fn moons(&self) -> &[crate::sky::MoonSpec] {
        &self.moons
    }

    /// Whether the physical sky's rain ([`crate::sky::SkyWeather::rain`])
    /// also draws rain falling around the camera (on by default). Off keeps
    /// only what rain does to the sky and the fog.
    pub fn set_rain_particles(&mut self, on: bool) {
        self.rain_particles = on;
    }

    pub fn rain_particles(&self) -> bool {
        self.rain_particles
    }

    /// Register a broken window or opening that blows slanted storm rain indoors
    /// independently of [`Self::set_rain_particles`].
    pub fn add_rain_breach(&mut self, breach: RainBreach) -> EngineResult<RainBreachId> {
        breach.validate()?;
        self.next_rain_breach += 1;
        let id = RainBreachId(self.next_rain_breach);
        self.rain_breaches.insert(
            id,
            ManagedRainBreach {
                breach,
                emitter: None,
            },
        );
        Ok(id)
    }

    /// Remove a rain breach added with [`Self::add_rain_breach`] and stop its
    /// emitter if running. Returns `true` if `id` existed.
    pub fn remove_rain_breach(&mut self, id: RainBreachId) -> bool {
        let Some(entry) = self.rain_breaches.remove(&id) else {
            return false;
        };
        if let Some((eid, _, _)) = entry.emitter {
            if self.particles.is_running(eid) {
                let _ = self.particles.stop(eid);
            }
        }
        true
    }

    /// Explicitly set the outdoor rain intensity (`0.0..=1.0`) driving all
    /// registered [`RainBreach`] emitters. Useful when a game clears
    /// `sky.weather.rain` or turns off global rain particles indoors while
    /// keeping storm rain blowing through broken windows.
    pub fn set_rain_breaches_rain(&mut self, rain: f32) {
        let r = if rain.is_finite() {
            rain.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.rain_breach_rain = Some(r);
    }

    /// Current outdoor rain intensity (`0.0..=1.0`) driving [`RainBreach`]
    /// emitters: the explicit value from [`Self::set_rain_breaches_rain`], or
    /// `sky.weather.rain` when not overridden.
    pub fn rain_breaches_rain(&self) -> f32 {
        self.rain_breach_rain.unwrap_or_else(|| self.rain_now())
    }

    /// Run once a frame by the engine: keeps the weather's rain falling
    /// around the camera and drives all registered [`RainBreach`] openings.
    /// It starts when the weather turns to rain, follows the camera, starts
    /// again when the rain gets heavier or lighter, and stops when the rain
    /// does. A game that cleared all particles gets it back on the next frame.
    pub(crate) fn tick_rain(&mut self) -> EngineResult<()> {
        let want = match self.physical_sky {
            Some(sky) if self.rain_particles && sky.weather.rain.is_finite() => {
                sky.weather.rain.clamp(0.0, 1.0)
            }
            _ => 0.0,
        };
        // Above and a little ahead of the eye, so the streaks fill the view.
        let eye = self.camera.eye();
        let ahead = (self.camera.target() - eye) * glam::Vec3::new(1.0, 0.0, 1.0);
        let snow = self.snowing() > 0.5;
        let up = if snow { 1.0 } else { 7.0 };
        let at = eye + ahead.normalize_or_zero() * 6.0 + glam::Vec3::Y * up;
        let mut keep_global = false;
        if let Some((id, strength, was_snow)) = self.weather_rain {
            let alive = self.particles.is_running(id);
            if alive && want >= RAIN_MIN && (want - strength).abs() <= RAIN_STEP && was_snow == snow
            {
                self.particles.set_emitter_position(id, at)?;
                keep_global = true;
            } else {
                if alive {
                    self.particles.stop(id)?;
                }
                self.weather_rain = None;
            }
        }
        if !keep_global && want >= RAIN_MIN {
            let falls = if snow {
                crate::particles::ParticleEmitter::snowfall(at, want)
            } else {
                crate::particles::ParticleEmitter::rain(at, want)
            };
            let id = self.particles.start(falls.ending_at_water())?;
            self.weather_rain = Some((id, want, snow));
        }
        // It ends where the water stands, seen from above and from below.
        let water = self.weather_rain.and_then(|_| {
            [eye, at]
                .into_iter()
                .find_map(|p| self.water_level_at(p.x, eye.y, p.z))
        });
        self.particles.set_water_level(water);

        // Broken-window rain breaches run independently of `self.rain_particles`.
        let breach_rain = self.rain_breaches_rain();
        let wind = self.wind;
        for (&id, entry) in &mut self.rain_breaches {
            let b_want = (breach_rain * entry.breach.strength).clamp(0.0, 1.0);
            if let Some((eid, prev_s, prev_w)) = entry.emitter {
                let alive = self.particles.is_running(eid);
                if alive
                    && b_want >= RAIN_MIN
                    && (b_want - prev_s).abs() <= RAIN_STEP
                    && (wind - prev_w).abs() <= BREACH_WIND_STEP
                {
                    continue;
                }
                if alive {
                    self.particles.stop(eid)?;
                }
                entry.emitter = None;
            }
            if b_want >= RAIN_MIN {
                let emitter = crate::particles::ParticleEmitter::rain_breach(
                    entry.breach.center,
                    entry.breach.inward_dir,
                    entry.breach.size,
                    wind,
                    b_want,
                )
                .with_seed(id.0 as u32);
                let eid = self.particles.start(emitter)?;
                entry.emitter = Some((eid, b_want, wind));
            }
        }
        Ok(())
    }

    /// Make surfaces wet regardless of the weather: `Some(0..=1)` (1 soaked,
    /// with puddles standing), `None` (the default) to follow the physical
    /// sky's rain again ([`crate::sky::SkyWeather::rain`]).
    ///
    /// Wet surfaces turn darker and glossy; faces that look up gather
    /// puddles in the low parts of their height map (a normal map's alpha,
    /// as texgen layers and [`crate::texgen::TextureLayer::load`] sets
    /// carry), flat and mirror-smooth, with rings where drops land while it
    /// rains. Places under a roof stay dry. Metal does not darken.
    pub fn set_wetness(&mut self, wetness: Option<f32>) -> EngineResult<()> {
        if let Some(w) = wetness {
            if !w.is_finite() || !(0.0..=1.0).contains(&w) {
                return Err(EngineError::InvalidValue(format!(
                    "wetness {w} must be within 0..=1"
                )));
            }
        }
        self.wetness_fixed = wetness;
        if let Some(w) = wetness {
            self.wetness = w;
            self.puddles = w;
        }
        Ok(())
    }

    /// Snow lying on everything that looks up under the open sky: trees,
    /// rocks, roofs, props ([`SnowCover`]); `None` (the default) for none.
    /// What stands under a roof stays bare. The land itself keeps its own
    /// ground (paint it with a snow set); only its steep ledges gather snow.
    pub fn set_snow_cover(&mut self, snow: Option<SnowCover>) {
        self.snow_cover = snow.filter(|s| !s.is_bare());
    }

    /// The snow lying now ([`Self::set_snow_cover`]).
    pub fn snow_cover(&self) -> Option<SnowCover> {
        self.snow_cover
    }

    /// How wet surfaces are now, 0 dry to 1 soaked.
    pub fn wetness(&self) -> f32 {
        self.wetness
    }

    /// How full the puddles are now, 0 none to 1 full. They fill more
    /// slowly than surfaces get wet, and dry more slowly too.
    pub fn puddles(&self) -> f32 {
        self.puddles
    }

    /// How far the weather's rain falls as snow at the camera, 0 (rain) to 1:
    /// it does where snow lies on what stands there
    /// ([`Self::set_snow_cover`]). Snow wets nothing and makes no sound, so
    /// a game turns its rain down by this.
    pub fn snowing(&self) -> f32 {
        let eye = self.camera.eye();
        let lies = self.snow_cover.map_or(0.0, |c| c.at(eye.x, eye.z));
        crate::ease::smoothstep(0.15, 0.45, lies)
    }

    /// The rain falling now, 0..1 (the physical sky's weather).
    pub(crate) fn rain_now(&self) -> f32 {
        match self.physical_sky {
            Some(sky) if sky.weather.rain.is_finite() => sky.weather.rain.clamp(0.0, 1.0),
            _ => 0.0,
        }
    }

    /// Run once a frame by the engine: surfaces get wet while it rains and
    /// dry after. The first frame with a sky starts at the weather's
    /// wetness, so a scene that opens in rain opens wet.
    pub(crate) fn tick_wetness(&mut self, dt: f32) {
        if let Some(w) = self.wetness_fixed {
            self.wetness = w;
            self.puddles = w;
            return;
        }
        let rain = self.rain_now() * (1.0 - self.snowing());
        let target = if rain > 0.0 {
            (0.4 + rain * 0.6).min(1.0)
        } else {
            0.0
        };
        if !self.wet_settled && self.physical_sky.is_some() {
            self.wet_settled = true;
            self.wetness = target;
            self.puddles = target;
            return;
        }
        let dt = dt.clamp(0.0, 1.0);
        let toward = |now: f32, rise_s: f32, fall_s: f32| {
            if target > now {
                (now + dt / rise_s).min(target)
            } else {
                (now - dt / fall_s).max(target)
            }
        };
        self.wetness = toward(self.wetness, WET_SECONDS, DRY_SECONDS);
        self.puddles = toward(self.puddles, PUDDLE_SECONDS, PUDDLE_DRY_SECONDS);
    }

    /// Wind for swaying vegetation (see [`crate::vegetation`]): 0 calm,
    /// 1 a strong breeze, 2 a storm. Default 0.5.
    pub fn set_wind(&mut self, strength: f32) -> EngineResult<()> {
        if !strength.is_finite() || !(0.0..=4.0).contains(&strength) {
            return Err(EngineError::InvalidValue(format!(
                "wind {strength} must be within 0..=4"
            )));
        }
        self.wind = strength;
        Ok(())
    }

    pub fn wind(&self) -> f32 {
        self.wind
    }

    /// Leaf colour season: 0 summer green, 0.5 early autumn, 1 full autumn
    /// (evergreens ignore it).
    pub fn set_season(&mut self, season: f32) -> EngineResult<()> {
        if !season.is_finite() || !(0.0..=1.0).contains(&season) {
            return Err(EngineError::InvalidValue(format!(
                "season {season} must be within 0..=1"
            )));
        }
        self.season = season;
        Ok(())
    }

    pub fn season(&self) -> f32 {
        self.season
    }

    /// Keep `at` in sight through leaves: those within `metres` of the
    /// camera dissolve, and so do those in a cone from there to `at`, so a
    /// camera behind a player that swings into a willow or a hedge still
    /// shows the player. Call it every frame with the player's chest. The
    /// shadows of the leaves stay, and mirrors and doorways show every leaf.
    /// `None`, the default, keeps all of them.
    pub fn set_leaf_clearance(&mut self, clear: Option<(Vec3, f32)>) -> EngineResult<()> {
        if let Some((at, metres)) = clear {
            if !at.is_finite() || !(0.0..=20.0).contains(&metres) {
                return Err(EngineError::InvalidValue(format!(
                    "leaf clearance {metres} m to {at} must be finite and within 0..=20 m"
                )));
            }
        }
        self.leaf_clearance = clear;
        Ok(())
    }

    pub fn leaf_clearance(&self) -> Option<(Vec3, f32)> {
        self.leaf_clearance
    }

    /// Lay the grass flat along the ways somebody went: a track in a meadow, a
    /// place where something slept. The blades lie the way it went, thinned and
    /// without their flowers. Give all of them each time, those near the
    /// camera: 128 points in all, one more for each way than it has legs.
    /// Points are x and z on flat land; round places and lands set down
    /// elsewhere keep their grass standing.
    pub fn set_trodden(&mut self, ways: &[crate::trodden::Trodden]) -> EngineResult<()> {
        self.trodden = crate::trodden::TroddenRaw::new(ways)?;
        Ok(())
    }

    pub(crate) fn trodden_raw(&self) -> crate::trodden::TroddenRaw {
        self.trodden
    }

    /// Switch a glow channel (see [`crate::mesh::SurfaceMaterial::glow_channel`]):
    /// every surface on `channel` (1 to 15) glows `strength` times its
    /// emission (0 dark, 1 as authored, more brighter), in `color` or, with
    /// `None`, in its own colour. Changing it costs nothing: the meshes stay
    /// as they are, so windows can come on at dusk one channel at a time
    /// and neon can flicker. Channel 0 is always on as authored.
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # fn f(world: &mut World, mut mesh: Mesh) -> EngineResult<()> {
    /// // Panes that glow warm at night and look like glass by day.
    /// mesh.set_surface_material(SurfaceMaterial { emission: 1.2, ..SurfaceMaterial::DEFAULT }
    ///     .on_glow_channel(1));
    /// world.set_glow_channel(1, 0.0, Some(Color::rgb(255, 210, 150)))?; // day: off
    /// world.set_glow_channel(1, 1.0, Some(Color::rgb(255, 210, 150)))?; // night: on
    /// # Ok(()) }
    /// ```
    pub fn set_glow_channel(
        &mut self,
        channel: u8,
        strength: f32,
        color: Option<crate::color::Color>,
    ) -> EngineResult<()> {
        if channel == 0 || channel as usize >= crate::mesh::GLOW_CHANNELS {
            return Err(EngineError::InvalidValue(format!(
                "glow channel {channel} must be within 1..={}",
                crate::mesh::GLOW_CHANNELS - 1
            )));
        }
        if !strength.is_finite() || strength < 0.0 {
            return Err(EngineError::InvalidValue(format!(
                "glow strength {strength} must be finite and not negative"
            )));
        }
        if color.is_some_and(|c| !(c.r.is_finite() && c.g.is_finite() && c.b.is_finite())) {
            return Err(EngineError::InvalidColor(
                "glow colour must be finite".into(),
            ));
        }
        let rgb = color.map_or([-1.0, 0.0, 0.0], |c| {
            [c.r.max(0.0), c.g.max(0.0), c.b.max(0.0)]
        });
        self.glow[channel as usize] = [rgb[0], rgb[1], rgb[2], strength];
        Ok(())
    }

    /// A glow channel's strength and colour (`None`: the surfaces' own).
    pub fn glow_channel(&self, channel: u8) -> Option<(f32, Option<crate::color::Color>)> {
        let g = self.glow.get(channel as usize)?;
        let color = (g[0] >= 0.0).then_some(crate::color::Color {
            r: g[0],
            g: g[1],
            b: g[2],
            a: 1.0,
        });
        Some((g[3], color))
    }

    pub(crate) fn glow_table(&self) -> [[f32; 4]; crate::mesh::GLOW_CHANNELS] {
        self.glow
    }

    /// Trigger a storm lightning flash (sky/cloud backlighting, optional local
    /// directional wall/ground flash within [`crate::sky::Lightning::light_range_m`],
    /// and optional forked bolt). Up to 4 flashes can overlap smoothly.
    pub fn trigger_lightning(&mut self, flash: crate::sky::Lightning) -> EngineResult<()> {
        flash.validate()?;
        if self.lightnings.len() >= MAX_ACTIVE_LIGHTNING {
            // Evict the weakest active flash to make room.
            if let Some((idx, _)) = self.lightnings.iter().enumerate().min_by(|(_, a), (_, b)| {
                let sa = a.flash.intensity * a.envelope();
                let sb = b.flash.intensity * b.envelope();
                sa.total_cmp(&sb)
            }) {
                let removed = self.lightnings.remove(idx);
                for id in removed.bolt_lines {
                    self.fx_lines.remove(id);
                }
            }
        }
        let duration_s = flash.clamped_duration_s();
        let bolt_lines = if flash.bolt {
            self.spawn_lightning_bolt(&flash)
        } else {
            Vec::new()
        };
        self.lightnings.push(ActiveLightning {
            flash,
            age_s: 0.0,
            duration_s,
            bolt_lines,
        });
        self.sky_ticked = None;
        Ok(())
    }

    /// Current instantaneous lightning flash envelope in `0.0..=1.0` across
    /// active flashes (`0.0` when quiet).
    pub fn lightning_level(&self) -> f32 {
        self.lightnings
            .iter()
            .fold(0.0_f32, |m, a| m.max(a.envelope()))
    }

    fn spawn_lightning_bolt(
        &mut self,
        flash: &crate::sky::Lightning,
    ) -> Vec<crate::fx_lines::FxLineId> {
        let top = flash.position;
        let end_y = flash.bolt_end_y.unwrap_or(top.y - 180.0);
        let mut h = flash.bolt_seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next_signed =
            || ((crate::rng::xorshift64(&mut h) >> 32) as f32 / u32::MAX as f32) * 2.0 - 1.0;
        let span_y = (top.y - end_y).abs().max(20.0);
        let bottom = Vec3::new(
            top.x + next_signed() * span_y * 0.12,
            end_y,
            top.z + next_signed() * span_y * 0.12,
        );
        let main_pts =
            crate::fx_lines::shapes::lightning(top, bottom, 10, 0.14, flash.bolt_seed as u32);
        let main_width = ((span_y / 180.0).clamp(0.35, 2.0) * 1.1).clamp(0.15, 2.5);
        let branch_width = (main_width * 0.58).clamp(0.1, 1.4);
        let mut ids = Vec::with_capacity(4);
        if let Ok(id) = self.fx_lines.spawn(
            crate::fx_lines::FxLine::open(main_pts.clone(), flash.color)
                .width(main_width)
                .glow(0.0)
                .opacity(0.0),
        ) {
            ids.push(id);
        }
        let branch_count = 2 + usize::from(next_signed() > 0.0);
        let n = main_pts.len();
        if n >= 8 {
            for b in 0..branch_count {
                let jitter = next_signed() * 0.5 + 0.5;
                let frac = 0.16 + (b as f32 + 0.35 * jitter) * (0.42 / branch_count as f32);
                let idx = ((frac * (n - 1) as f32) as usize).clamp(2, n - 4);
                let start = main_pts[idx];
                let rem_y = (start.y - end_y).max(15.0);
                let drop = rem_y * (0.34 + 0.22 * (next_signed() * 0.5 + 0.5));
                let side_sign = if b % 2 == 0 { 1.0 } else { -1.0 };
                let end = Vec3::new(
                    start.x + side_sign * (0.28 + 0.42 * (next_signed() * 0.5 + 0.5)) * drop,
                    start.y - drop,
                    start.z + next_signed() * drop * 0.45,
                );
                let b_seed =
                    (flash.bolt_seed as u32).wrapping_add((b as u32 + 1).wrapping_mul(7919));
                let b_pts = crate::fx_lines::shapes::lightning(start, end, 4, 0.18, b_seed);
                if let Ok(id) = self.fx_lines.spawn(
                    crate::fx_lines::FxLine::open(b_pts, flash.color)
                        .width(branch_width)
                        .glow(0.0)
                        .opacity(0.0),
                ) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    /// Advance active lightning flashes and update or clean up forked bolt lines.
    pub(crate) fn tick_lightning(&mut self, dt: f32) {
        if self.lightnings.is_empty() {
            return;
        }
        let dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        let mut to_remove_lines: Vec<crate::fx_lines::FxLineId> = Vec::new();
        let mut line_updates: Vec<(crate::fx_lines::FxLineId, f32, f32)> = Vec::new();
        self.lightnings.retain_mut(|a| {
            a.age_s += dt;
            if a.age_s >= a.duration_s {
                to_remove_lines.append(&mut a.bolt_lines);
                return false;
            }
            if !a.bolt_lines.is_empty() {
                let bolt_life = a.duration_s * 0.55;
                if a.age_s >= bolt_life {
                    to_remove_lines.append(&mut a.bolt_lines);
                } else {
                    let env = a.envelope();
                    let life_t = (a.age_s / bolt_life).clamp(0.0, 1.0);
                    let fade = (env * (1.0 - life_t * life_t * life_t)).clamp(0.0, 1.0);
                    let intensity = a.flash.intensity.max(0.4);
                    for (i, &id) in a.bolt_lines.iter().enumerate() {
                        let (glow, opacity) = if i == 0 {
                            (12.0 * intensity * fade, fade)
                        } else {
                            (7.5 * intensity * fade, (fade * 0.85).clamp(0.0, 1.0))
                        };
                        line_updates.push((id, glow, opacity));
                    }
                }
            }
            true
        });
        for id in to_remove_lines {
            self.fx_lines.remove(id);
        }
        for (id, glow, opacity) in line_updates {
            if let Some(line) = self.fx_lines.get_mut(id) {
                line.glow = glow;
                line.opacity = opacity;
            }
        }
        // Force tick_sky to re-evaluate this frame (including the restore frame
        // when the last flash finishes).
        self.sky_ticked = None;
    }

    /// The strongest active storm flash, if any.
    pub(crate) fn strongest_flash(&self) -> Option<crate::view::Flash> {
        let mut best: Option<(&ActiveLightning, f32)> = None;
        for a in &self.lightnings {
            let eff = a.flash.intensity * a.envelope();
            if eff > 0.0 && best.is_none_or(|(_, b)| eff > b) {
                best = Some((a, eff));
            }
        }
        best.map(|(a, eff)| crate::view::Flash {
            position: a.flash.position,
            strength: eff,
            color: a.flash.color.to_vec3(),
            spread_rad: a.flash.spread_rad,
        })
    }

    /// Apply the physical sky's lighting to the world's light, sky, haze
    /// and exposure. Runs every frame before rendering.
    pub(crate) fn tick_sky(&mut self) {
        let Some(sky) = self.physical_sky else {
            self.sky_ticked = None;
            return;
        };
        let atmo_pending = self
            .atmosphere
            .as_deref()
            .is_some_and(crate::atmosphere::AtmosphereState::has_pending);
        let lightning_active = !self.lightnings.is_empty();
        let (eye, time) = if !self.moons.is_empty() {
            (self.camera.eye(), self.time())
        } else if self.atmosphere.is_some() {
            (Vec3::new(0.0, self.air_altitude(), 0.0), 0.0)
        } else {
            (Vec3::ZERO, 0.0)
        };
        let key = SkyTickKey {
            sky,
            eye,
            time,
            view_distance: self.view_distance,
            moons_rev: self.sky_moons_rev,
            atmo_rev: self.sky_atmo_rev,
        };
        if !atmo_pending
            && !lightning_active
            && !self.lightning_was_active
            && self.sky_ticked == Some(key)
        {
            return;
        }
        self.sky_ticked = (!lightning_active).then_some(key);
        self.lightning_was_active = lightning_active;
        // Moonlight through the clouds as the sky draws them from here.
        let moons = sky.moon_views_seen_from(&self.moons, self.camera.eye(), self.time());
        let l = sky.lighting_with(&moons);
        // AssetGenerator's sun is 3.2 at a clear low sun, ~4.5 at noon, under
        // an exposure of 0.55; the engine's daylight is 1.0 under exposure 1.
        self.light.direction = l.light_dir;
        self.light.color = l.light_color * (l.light_intensity / 3.2);
        self.light.ambient = (l.hemi_intensity * 0.3).clamp(0.0, 1.0);
        let c = |v: Vec3| Color {
            r: v.x,
            g: v.y,
            b: v.z,
            a: 1.0,
        };
        let sun_color = l.light_color / l.light_color.max_element().max(1e-3);
        self.sky = Some(Sky {
            zenith: c(l.sky_color),
            horizon: c(l.fog_color),
            ground: c(l.ground_color),
            sun_color: c(sun_color),
            sun_size_degrees: crate::sky::SUN_RADIUS.to_degrees(),
            sun_bloom_degrees: 20.0,
            curve: 0.22,
        });
        // exp(-d * density) reaches 2% at 3.9 / density.
        let visibility = (3.9 / l.fog_density).min(self.view_distance.max(50.0) * 1.5);
        self.haze = Some(Haze::new(c(l.fog_color), visibility));
        let _ = self.bloom.set_exposure((l.exposure / 0.55).clamp(0.1, 8.0));
        self.tick_atmosphere(&sky, &l);
        self.apply_lightning_light(l.day);
    }

    /// Pulse the world's directional key and ambient light from active local
    /// lightning flashes without disturbing `bloom.exposure` or eye adaptation.
    fn apply_lightning_light(&mut self, day: f32) {
        if self.lightnings.is_empty() {
            return;
        }
        let eye = self.camera.eye();
        let mut total_color = Vec3::ZERO;
        let mut total_strength = 0.0_f32;
        let mut best_strength = 0.0_f32;
        let mut best_dir = Vec3::Y;
        let scale = 0.45 + 0.40 * day.clamp(0.0, 1.0);
        for a in &self.lightnings {
            let env = a.envelope();
            let to_flash = a.flash.position - eye;
            let dist_xz = Vec2::new(to_flash.x, to_flash.z).length();
            let local = if a.flash.light_range_m > 0.0 {
                (1.0 - (dist_xz / a.flash.light_range_m).clamp(0.0, 1.0)).powi(2)
            } else {
                0.0
            };
            if local * env <= 0.005 {
                continue;
            }
            let strength = local * env * a.flash.intensity;
            total_strength += strength;
            total_color += a.flash.color.to_vec3() * (strength * scale);
            if strength > best_strength {
                best_strength = strength;
                let mut dir = to_flash.normalize_or(Vec3::Y);
                if dir.y < 0.25 {
                    let horiz = Vec2::new(dir.x, dir.z).normalize_or(Vec2::X);
                    let h_scale = (1.0_f32 - 0.25 * 0.25).sqrt();
                    dir = Vec3::new(horiz.x * h_scale, 0.25, horiz.y * h_scale).normalize();
                }
                best_dir = dir;
            }
        }
        if total_strength <= 0.0 {
            return;
        }
        let base_lum = self.light.color.max_element();
        let flash_lum = total_color.max_element();
        let dir_blend = (flash_lum / (base_lum + flash_lum + 1e-4)).clamp(0.0, 1.0);
        self.light.direction = self
            .light
            .direction
            .normalize_or(Vec3::Y)
            .lerp(best_dir, dir_blend)
            .normalize_or(best_dir);
        self.light.color += total_color;
        self.light.ambient =
            (self.light.ambient + (total_strength * 0.14).min(0.32)).clamp(0.0, 0.85);
    }

    /// The atmosphere's part of the physical sky: the sun's colour, the sky
    /// light and the haze, blended in by day over what `tick_sky` set.
    fn tick_atmosphere(&mut self, sky: &crate::sky::PhysicalSky, l: &crate::sky::SkyLighting) {
        let altitude = self.air_altitude() + 2.0;
        let Some(state) = self.atmosphere.as_deref_mut() else {
            self.atmo_sky_light = None;
            return;
        };
        let a = state.update(sky.sun(), altitude);
        let wx = sky.weather;
        let day = l.day;
        let ambient = self.light.ambient.max(0.05);
        self.light.ambient = ambient;
        // Clouds take the direct light and spread it over the sky.
        let direct = a.sun * wx.sun.clamp(0.0, 1.0);
        let spread = a.sun * (1.0 - wx.sun.clamp(0.0, 1.0)) * sky.sun().y.max(0.0) * 0.7;
        let dark = 1.0 - 0.6 * wx.dark.clamp(0.0, 1.0);
        let up = (a.irradiance_up + spread) * dark;
        let side_e = (a.irradiance_side + spread * 0.5) * dark;
        let down = (a.irradiance_down + spread * 0.2) * dark;
        // sky_irradiance blends down, horizon, up as s^2, 2st, t^2: a
        // sideways surface (t = 1/2) gets (down + 2 horizon + up) / 4.
        let horizon = (side_e * 2.0 - (up + down) * 0.5).max(Vec3::ZERO);
        let sun_side = a.irradiance_sun_side * wx.sun.clamp(0.0, 1.0) * dark;
        let sun_color = direct / (1.0 - ambient).max(0.05);
        self.light.color = self.light.color.lerp(sun_color, day);
        self.atmo_sky_light = Some((
            [
                up / ambient,
                horizon / ambient,
                down / ambient,
                sun_side / ambient,
            ],
            day,
        ));
        // The air's own haze replaces the sky's; only weather fog stays.
        let fog = 0.0062 * wx.fog.max(0.0).powf(2.2) + 0.0011 * wx.rain.max(0.0);
        if fog > 1e-5 {
            // As thick as it is and no thicker: the air already veils the end
            // of the view. Drawn in to the view distance, a trace of mist
            // laid a white band over the far sea under a clear sky.
            let visibility = 3.9 / fog;
            // Whatever it hides fades into the sky behind it: rain laid a
            // haze far lighter than its own sky, and islands turned white.
            let shadows = self.volumetric_clouds.as_ref().map_or(0.0, |c| c.shadows);
            let c = l.fog_color.lerp(wx.veiled(a.horizon, shadows), day);
            let color = crate::color::Color {
                r: c.x,
                g: c.y,
                b: c.z,
                a: 1.0,
            };
            self.haze = Some(Haze::new(color, visibility));
        } else {
            self.haze = None;
        }
    }
}
