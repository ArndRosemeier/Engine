//! Shadows, ambient occlusion, reflections, reflection probes and GI.
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::*;

impl World {
    /// Enable hybrid sun shadows, or pass `None` to turn them off.
    pub fn set_shadows(&mut self, shadows: Option<ShadowSettings>) {
        self.shadows = shadows;
    }

    pub fn shadows(&self) -> Option<ShadowSettings> {
        self.shadows
    }

    /// Every how many frames each sun cascade (near, middle, far) is drawn
    /// anew. Between redraws a cascade keeps its last map and the light
    /// matrix it was drawn with, so its shadows stay right, only up to
    /// `n - 1` frames old. Redraws of different cascades fall on different
    /// frames, so each frame draws fewer of them. A cascade is drawn at
    /// once when it has no map yet, the sun turns, or the camera moves too
    /// far for the old map.
    ///
    /// The default `[1, 2, 2]` draws the near cascade every frame and the
    /// other two on alternate frames. `[1, 1, 1]` draws all of them every
    /// frame (the old way); the far cascade beyond them is drawn every
    /// fourth frame. `ENGINE_SHADOW_REFRESH=1` forces that for comparisons. Values are
    /// clamped to 1..=8.
    pub fn set_shadow_cascade_refresh(&mut self, every: [u32; 3]) {
        self.shadow_cascade_refresh = every.map(|n| n.clamp(1, 8));
    }

    /// Cache the sun shadows of things that don't move (on by default).
    /// Each cascade keeps a second map holding only its static casters:
    /// meshes and instance batches unchanged for half a second that don't
    /// sway in the wind (in calm weather or from the third cascade on,
    /// 40 m with the default cascades, swaying trees count as still: their
    /// sway is smaller than a texel there), and voxel ground. While none of
    /// them changes and the cascade stays anchored, that map is copied in
    /// and only moving things (characters, crowds, vehicles, swaying plants)
    /// are drawn on top — and when a cached cascade has no moving casters at
    /// all, both the copy and the live render pass are skipped. Empty or
    /// swaying-dominated near cascades automatically draw plain so hardware
    /// depth clear stays fast. A caster that moves leaves the cache at once
    /// and comes back once it has rested. `ENGINE_SHADOW_CACHE=0` or `=1`
    /// overrides this for comparisons.
    pub fn set_shadow_cache(&mut self, on: bool) {
        self.shadow_cache = on;
    }

    /// See [`World::set_shadow_cache`].
    pub fn shadow_cache(&self) -> bool {
        self.shadow_cache
    }

    /// Keep the painted streamed ground round the camera on the card
    /// (default on), instead of working its paint out for every pixel of
    /// every frame: rings of finished ground, sharpest (4 mm) round the
    /// camera and out to 230 m, painted a few tiles a frame as the camera
    /// moves. The ground looks the same with and without it. It takes about
    /// 225 MB of video memory, given back while the memory is short
    /// ([`World::memory_pressure`]) and taken again when there is room.
    /// Only on ground with texture sets
    /// ([`VoxelTerrain::with_ground_layers`]) and on cards with compressed
    /// textures. `ENGINE_GROUND_STORE=0` or `=1` overrides this for
    /// comparisons.
    ///
    /// [`VoxelTerrain::with_ground_layers`]: crate::voxel_terrain::VoxelTerrain::with_ground_layers
    pub fn set_ground_store(&mut self, on: bool) {
        self.ground_store = on;
    }

    /// See [`World::set_ground_store`].
    pub fn ground_store(&self) -> bool {
        self.ground_store
    }

    /// See [`World::set_shadow_cascade_refresh`].
    pub fn shadow_cascade_refresh(&self) -> [u32; 3] {
        self.shadow_cascade_refresh
    }

    /// Every how many frames each face of a lamp's shadow is drawn anew
    /// (a point lamp has six, a spot one). Between redraws a face keeps its
    /// map, so a shadow there is up to `n - 1` frames old; the faces of one
    /// lamp take turns, so each frame draws a share of them. A face is drawn
    /// at once when its layer held another view (a lamp came, went or
    /// moved). The default 3 draws a third of the faces each frame: four
    /// shadowed lamps in a town square drew 24 faces of the town every
    /// frame, 5 ms of a 28 ms frame on an RTX 5070 at 4K (Solvane, Engine
    /// 0.221). 1 draws every face every frame; `ENGINE_SHADOW_REFRESH=1`
    /// forces that for comparisons. Clamped to 1..=8.
    pub fn set_lamp_shadow_refresh(&mut self, every: u32) {
        self.lamp_shadow_refresh = every.clamp(1, 8);
    }

    /// See [`World::set_lamp_shadow_refresh`].
    pub fn lamp_shadow_refresh(&self) -> u32 {
        self.lamp_shadow_refresh
    }

    /// Choose the instanced submit path. Both are first-class; neither falls back.
    pub fn set_instance_submit(&mut self, submit: InstanceSubmit) {
        if self.instance_submit == submit {
            return;
        }
        self.instance_submit = submit;
        self.bump_render_epoch();
    }

    pub fn instance_submit(&self) -> InstanceSubmit {
        self.instance_submit
    }

    /// The ambient occlusion drawn now: `None` too while
    /// [`World::set_target_fps`] holds it off for speed.
    pub fn ambient_occlusion(&self) -> Option<AmbientOcclusion> {
        let off = self.auto_tune.as_ref().is_some_and(|t| t.ao_off);
        self.ambient_occlusion.filter(|_| !off)
    }

    pub fn set_ambient_occlusion(&mut self, ao: Option<AmbientOcclusion>) {
        self.ambient_occlusion = ao;
    }

    /// Worn outside edges and grime in inside corners on every mesh (see
    /// [`Weathering`]). Needs ambient occlusion on.
    pub fn set_weathering(&mut self, weathering: Weathering) {
        self.weathering = weathering;
    }

    pub fn weathering(&self) -> Weathering {
        self.weathering
    }

    /// Turn eye adaptation (auto exposure) on or off; see [`EyeAdaptation`].
    pub fn set_eye_adaptation(&mut self, eye: Option<EyeAdaptation>) {
        self.eye_adaptation = eye;
    }

    pub fn eye_adaptation(&self) -> Option<EyeAdaptation> {
        self.eye_adaptation
    }

    /// Let the eye take the next view as it is, without fading: call it
    /// after a cut or a teleport.
    pub fn reset_eye_adaptation(&mut self) {
        self.eye_adaptation_epoch += 1;
    }

    pub(crate) fn eye_adaptation_epoch(&self) -> u64 {
        self.eye_adaptation_epoch
    }

    /// How far the eye has adapted, in stops, as of the last frame drawn:
    /// positive when it opened up in the dark, negative in glare, 0 off.
    pub fn eye_adaptation_stops(&self) -> f32 {
        self.eye_adaptation_stops
    }

    /// How many times brighter the picture shows a light than under plain
    /// daylight, as of the last frame drawn: the exposure of the hour and of
    /// the colour grade, times what the eye has opened up. By night easily ten. Divide the emission of
    /// something faint by it and it stays as faint on the screen by night as
    /// by day.
    pub fn light_gain(&self) -> f32 {
        self.bloom().exposure() * (self.color_grade().exposure + self.eye_adaptation_stops).exp2()
    }

    pub(crate) fn set_eye_adaptation_stops(&mut self, stops: f32) {
        self.eye_adaptation_stops = stops;
    }

    /// Screen-space reflections (on by default; see [`crate::reflections`]).
    pub fn screen_space_reflections(&self) -> Option<crate::reflections::ScreenSpaceReflections> {
        self.ssr
    }

    pub fn set_screen_space_reflections(
        &mut self,
        ssr: Option<crate::reflections::ScreenSpaceReflections>,
    ) -> EngineResult<()> {
        if let Some(s) = &ssr {
            s.validate()?;
        }
        self.ssr = ssr;
        Ok(())
    }

    /// Add a reflection probe (at most
    /// [`crate::reflections::MAX_REFLECTION_PROBES`]); it is captured over
    /// the next frame.
    pub fn add_reflection_probe(
        &mut self,
        probe: crate::reflections::ReflectionProbe,
    ) -> EngineResult<crate::reflections::ReflectionProbeId> {
        self.reflection_probes.add(probe)
    }

    /// Move or reshape a probe (it is captured again).
    pub fn set_reflection_probe(
        &mut self,
        id: crate::reflections::ReflectionProbeId,
        probe: crate::reflections::ReflectionProbe,
    ) -> EngineResult<()> {
        self.reflection_probes.set(id, probe)
    }

    /// Capture a probe again, after what it sees changed.
    pub fn refresh_reflection_probe(&mut self, id: crate::reflections::ReflectionProbeId) {
        self.reflection_probes.refresh(id);
    }

    /// Capture every probe again (say after the time of day jumped).
    pub fn refresh_reflection_probes(&mut self) {
        self.reflection_probes.refresh_all();
    }

    pub fn remove_reflection_probe(
        &mut self,
        id: crate::reflections::ReflectionProbeId,
    ) -> Option<crate::reflections::ReflectionProbe> {
        self.reflection_probes.remove(id)
    }

    pub fn reflection_probe(
        &self,
        id: crate::reflections::ReflectionProbeId,
    ) -> Option<&crate::reflections::ReflectionProbe> {
        self.reflection_probes.get(id)
    }

    /// Live probes as (slot, probe, version); the version changes whenever
    /// the probe should be captured again.
    pub(crate) fn reflection_probe_slots(
        &self,
    ) -> impl Iterator<Item = (usize, &crate::reflections::ReflectionProbe, u64)> {
        self.reflection_probes.iter()
    }

    /// The bounce light drawn now: `None` too while
    /// [`World::set_target_fps`] holds it off for speed.
    pub fn global_illumination(&self) -> Option<GlobalIllumination> {
        let off = self.auto_tune.as_ref().is_some_and(|t| t.gi_off);
        self.global_illumination.filter(|_| !off)
    }

    pub fn set_global_illumination(&mut self, gi: Option<GlobalIllumination>) {
        self.global_illumination = gi;
    }
}
