//! Bloom, tone mapping, vsync, haze, sky, moons, wind, seasons and glow channels.
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::*;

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

    /// The haze's numbers for the scene shaders: the sun's light at the eye
    /// (w 1 = on), Rayleigh and Mie scattering times the distance scale,
    /// the higher orders' light (w Mie g), and the scale heights.
    pub(crate) fn atmosphere_haze(&self) -> Option<[[f32; 4]; 4]> {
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
        let mie_s = a.mie_scattering * a.haze;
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
        ])
    }

    /// Sky light from the atmosphere, already divided by `light.ambient`
    /// (up, horizon, down, sun side), and how much it replaces the sky
    /// dome's tints (0 at night .. 1 by day).
    pub(crate) fn atmosphere_sky_light(&self) -> Option<([Vec3; 4], f32)> {
        self.physical_sky?;
        self.atmo_sky_light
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

    /// Run once a frame by the engine: keeps the weather's rain falling
    /// around the camera. It starts when the weather turns to rain, follows
    /// the camera, starts again when the rain gets heavier or lighter, and
    /// stops when the rain does. A game that cleared all particles gets it
    /// back on the next frame.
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
        let at = eye + ahead.normalize_or_zero() * 6.0 + glam::Vec3::Y * 7.0;
        if let Some((id, strength)) = self.weather_rain {
            let alive = self.particles.is_running(id);
            if alive && want >= RAIN_MIN && (want - strength).abs() <= RAIN_STEP {
                return self.particles.set_emitter_position(id, at);
            }
            if alive {
                self.particles.stop(id)?;
            }
            self.weather_rain = None;
        }
        if want >= RAIN_MIN {
            let id = self
                .particles
                .start(crate::particles::ParticleEmitter::rain(at, want))?;
            self.weather_rain = Some((id, want));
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

    /// How wet surfaces are now, 0 dry to 1 soaked.
    pub fn wetness(&self) -> f32 {
        self.wetness
    }

    /// How full the puddles are now, 0 none to 1 full. They fill more
    /// slowly than surfaces get wet, and dry more slowly too.
    pub fn puddles(&self) -> f32 {
        self.puddles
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
        let rain = self.rain_now();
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
        let (eye, time) = if !self.moons.is_empty() {
            (self.camera.eye(), self.time())
        } else if self.atmosphere.is_some() {
            (Vec3::new(0.0, self.camera.eye().y.max(0.0), 0.0), 0.0)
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
        if !atmo_pending && self.sky_ticked == Some(key) {
            return;
        }
        self.sky_ticked = Some(key);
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
    }

    /// The atmosphere's part of the physical sky: the sun's colour, the sky
    /// light and the haze, blended in by day over what `tick_sky` set.
    fn tick_atmosphere(&mut self, sky: &crate::sky::PhysicalSky, l: &crate::sky::SkyLighting) {
        let altitude = self.camera.eye().y.max(0.0) + 2.0;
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
            let visibility = (3.9 / fog).min(self.view_distance.max(50.0) * 1.5);
            let color = self
                .haze
                .map(|h| h.color)
                .unwrap_or(crate::color::Color::WHITE);
            self.haze = Some(Haze::new(color, visibility));
        } else {
            self.haze = None;
        }
    }
}
