//! The orbit camera, sun, torch and lamps.
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::*;

impl World {
    /// Orbit camera helper (yaw/pitch in degrees).
    pub fn look_orbit(
        &mut self,
        target: impl Into<Vec3>,
        distance: f32,
        yaw_degrees: f32,
        pitch_degrees: f32,
    ) {
        // Keep the game's lens (World::set_camera_lens): only the pose changes.
        let (fov, near) = (self.camera.fov_y_degrees(), self.camera.near());
        self.camera = Camera::orbit(target, distance, yaw_degrees, pitch_degrees).with_lens(
            fov,
            near,
            self.view_distance,
        );
    }

    /// Set sun direction (need not be normalized) and ambient 0..1.
    pub fn set_sun(&mut self, direction: impl Into<Vec3>, ambient: f32) {
        self.light.direction = direction.into();
        self.light.ambient = ambient.clamp(0.0, 1.0);
    }

    /// Light the scene from the camera eye — a lantern or headlamp — or take
    /// it out again with `None`.
    ///
    /// The torch follows the view every frame; there is no separate position.
    pub fn set_torch(&mut self, torch: Option<TorchLight>) {
        self.torch = torch;
    }

    pub fn torch(&self) -> Option<TorchLight> {
        self.torch
    }

    /// Place a lamp (point light or spotlight) in the space things currently
    /// spawn in. See [`crate::lamps`].
    pub fn add_lamp(&mut self, lamp: crate::lamps::Lamp) -> EngineResult<crate::lamps::LampId> {
        lamp.validate()?;
        let id = crate::lamps::LampId(self.next_lamp);
        self.next_lamp = self.next_lamp.wrapping_add(1).max(1);
        self.lamps.insert(id, (lamp, self.spawn_space));
        Ok(id)
    }

    /// Change everything about a lamp at once.
    pub fn set_lamp(
        &mut self,
        id: crate::lamps::LampId,
        lamp: crate::lamps::Lamp,
    ) -> EngineResult<()> {
        lamp.validate()?;
        let slot = self.lamps.get_mut(&id).ok_or(EngineError::UnknownEntity)?;
        slot.0 = lamp;
        Ok(())
    }

    /// Move a lamp (a lantern someone carries, a car's headlight).
    pub fn set_lamp_position(
        &mut self,
        id: crate::lamps::LampId,
        position: impl Into<Vec3>,
    ) -> EngineResult<()> {
        let p = position.into();
        crate::place::ensure_finite3(p, "lamp position")?;
        let slot = self.lamps.get_mut(&id).ok_or(EngineError::UnknownEntity)?;
        slot.0.position = p;
        Ok(())
    }

    pub fn lamp(&self, id: crate::lamps::LampId) -> Option<&crate::lamps::Lamp> {
        self.lamps.get(&id).map(|(l, _)| l)
    }

    pub fn remove_lamp(&mut self, id: crate::lamps::LampId) {
        self.rooms.lamps.remove(&id);
        self.lamps.remove(&id);
        self.hierarchy.lamps.remove(&id);
    }

    /// Every lamp, with the space it lives in.
    pub fn lamps(
        &self,
    ) -> impl Iterator<Item = (crate::lamps::LampId, &crate::lamps::Lamp, SpaceId)> {
        self.lamps.iter().map(|(id, (l, s))| (*id, l, *s))
    }

    /// The lamps of a space that may light what is in view, each with what the
    /// frame adds to it, the sphere round the body it lights evenly and what it
    /// moves along with.
    pub(crate) fn lamps_in_view(
        &self,
        live: SpaceId,
    ) -> impl Iterator<
        Item = (
            crate::lamps::LampId,
            crate::lamps::Lamp,
            Option<crate::lamps::BodySphere>,
            Option<crate::hierarchy::Carriage>,
        ),
    > + '_ {
        self.lamps()
            .filter(move |(id, _, space)| {
                *space == live && (self.lamp_visible(*id) || self.rooms.spill.contains_key(id))
            })
            .map(|(id, lamp, _)| {
                let mut lamp = *lamp;
                lamp.shadow_ignore = lamp.shadow_ignore.or_else(|| self.lamp_carrier(id));
                lamp.walls = self.lamp_walls(id);
                lamp.intensity *= self.rooms.spill.get(&id).map_or(1.0, |s| s.glow);
                let carrier = lamp
                    .shadow_ignore
                    .filter(|_| lamp.even_on_carrier)
                    .and_then(|body| self.body_sphere(body));
                (id, lamp, carrier, self.lamp_carriage(id))
            })
    }

    /// How strongly lamps light the air around them (default 1): the glow
    /// round a torch in fog, haze or rain. The air's own murk sets how much
    /// there is (`Haze`, or a physical sky's fog and rain); this scales it
    /// for the look, 0 turns it off. The four most important lamps of a
    /// frame light the air, their shadows included.
    pub fn set_air_glow(&mut self, strength: f32) -> EngineResult<()> {
        if !strength.is_finite() || !(0.0..=10.0).contains(&strength) {
            return Err(EngineError::InvalidValue(format!(
                "air glow {strength} must be within 0..=10"
            )));
        }
        self.air_glow = strength;
        Ok(())
    }

    pub fn air_glow(&self) -> f32 {
        self.air_glow
    }

    /// How much the air scatters lamplight toward the eye now (1/m): a
    /// quarter of the haze's density, plus what falling rain adds, times
    /// [`Self::air_glow`].
    pub fn air_scatter(&self) -> f32 {
        let haze = self.screen_haze().map_or(0.0, |h| h.density());
        (haze * AIR_HAZE_SCATTER + self.rain_now() * AIR_RAIN_SCATTER) * self.air_glow
    }

    /// The faint light and the mist of places under the land (caves, cellars,
    /// dungeons), or none. Without it a hall is black wherever no lamp
    /// reaches; with it its walls and far end stay just readable. It shows
    /// only where a [`WorldGenerator`](crate::stream::WorldGenerator)'s land
    /// lies over both the eye and what it sees, fades in from 4 to 8 m under
    /// the land's top, and never lights the open. It needs global
    /// illumination on, which is what keeps the sky's light out of a cave.
    pub fn set_under_land_light(
        &mut self,
        light: Option<crate::lamps::UnderLandLight>,
    ) -> EngineResult<()> {
        if let Some(l) = &light {
            l.validate()?;
        }
        self.under_land_light = light;
        Ok(())
    }

    pub fn under_land_light(&self) -> Option<crate::lamps::UnderLandLight> {
        self.under_land_light
    }

    /// The light of a glowing floor (a lake of lava, a sea of light), or
    /// none: it lights walls and undersides from below, fades upward and past
    /// the floor's edge, shines in metal, and glows in the air over it. It
    /// costs next to nothing, where a field of lamps would fill the lamp
    /// grid. It casts no shadows and does not know of roofs. The floor's own
    /// glow is its material's emission.
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # fn lake(world: &mut World) -> EngineResult<()> {
    /// world.set_floor_glow(Some(FloorGlow {
    ///     center: Vec3::new(0., 4., 0.),
    ///     radius_m: 300.,
    ///     color: rgb(255, 150, 60),
    ///     strength: 1.5,
    ///     rise_m: 30.,
    ///     air_per_m: 0.001,
    /// }))
    /// # }
    /// ```
    pub fn set_floor_glow(&mut self, glow: Option<crate::lamps::FloorGlow>) -> EngineResult<()> {
        if let Some(g) = &glow {
            g.validate()?;
        }
        self.floor_glow = glow;
        Ok(())
    }

    pub fn floor_glow(&self) -> Option<crate::lamps::FloorGlow> {
        self.floor_glow
    }

    /// Shafts of sun- or moonlight in the air: where the air is murky (haze,
    /// fog, rain) the main light lights it, and whatever stands in its way
    /// casts a shadow through it, so light falls in beams between towers,
    /// trees and battlements, brightest looking towards the light. The
    /// air's murk sets how much there is; this scales it (0 off, the
    /// default; 1 the same air as lamps light; up to 50 for a stylised
    /// look). Needs sun shadows on.
    pub fn set_light_shafts(&mut self, strength: f32) -> EngineResult<()> {
        if !strength.is_finite() || !(0.0..=50.0).contains(&strength) {
            return Err(EngineError::InvalidValue(format!(
                "light shafts {strength} must be within 0..=50"
            )));
        }
        self.light_shafts = strength;
        Ok(())
    }

    pub fn light_shafts(&self) -> f32 {
        self.light_shafts
    }

    /// How much the air scatters sun- or moonlight toward the eye now
    /// (1/m): the same air lamps light, times [`Self::light_shafts`].
    pub fn shaft_scatter(&self) -> f32 {
        let haze = self.screen_haze().map_or(0.0, |h| h.density());
        (haze * AIR_HAZE_SCATTER + self.rain_now() * AIR_RAIN_SCATTER) * self.light_shafts
    }

    /// Whether any lamp lights the air this frame.
    pub(crate) fn lamps_light_the_air(&self) -> bool {
        !self.lamps.is_empty() && self.air_scatter() > 0.0
    }

    /// How many shadow-casting lamps get their shadows drawn per frame (the
    /// brightest near the camera win; the rest light without shadows).
    /// Default 4; each costs about as much as drawing the scene around it six
    /// times at low resolution (once for a spotlight).
    pub fn set_lamp_shadow_budget(&mut self, lamps: usize) {
        self.lamp_shadow_budget = lamps.min(crate::lamps::MAX_SHADOW_LAMPS);
    }

    pub fn lamp_shadow_budget(&self) -> usize {
        self.lamp_shadow_budget
    }
}

/// Share of the haze's density that scatters lamplight toward the eye.
const AIR_HAZE_SCATTER: f32 = 0.25;
/// Scattering heavy rain adds round a lamp (1/m).
const AIR_RAIN_SCATTER: f32 = 0.008;
