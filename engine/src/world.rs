use crate::anim::{AnimatedModel, AnimationAction, AnimationProfile, Animator, Locomotion};
use crate::anim_graph::{AnimEvent, AnimGraph};
use crate::camera::Camera;
use crate::collision::{ActorBody, ActorMove, CollisionWorld};
use crate::color::Color;
use crate::contact::ContactSnapshot;
use crate::error::{EngineError, EngineResult};
use crate::fast_map::{HashMap, HashSet};
use crate::input::Input;
use crate::limits::EngineLimits;
use crate::lod::{LodId, LodLevel, LodSet};
use crate::mesh::{AlbedoMap, BuiltMesh, MaterialMaps, Mesh, PreparedMesh};
use crate::particles::ParticleWorld;
use crate::place::{GlobalPlace, MeshInstance, Place};
use crate::portal::{
    opening_extents, segment_crosses_opening, teleport_yaw, Portal, PortalId, PortalPlane,
    PortalSettings, SpaceId, VisiblePortal, FAR_VIEW_MIN_M, FAR_VIEW_PULL_M, MAX_FAR_VIEWS,
};
use crate::proc_terrain::{HeightField, ProcTerrain};
use crate::ribbons::RibbonWorld;
use crate::space::{ChunkId, GlobalPosition, GlobalXZ, RenderOrigin};
use crate::texture::{
    generate_terrain_albedo, load_rgba8_png, CpuTexture, MaterialId, TerrainAlbedo,
    TerrainMaterial, TerrainMaterialDesc, TextureId, WaterMaterial, WaterMaterialDesc,
    WaterMaterialId,
};
use crate::ui::UiFrame;
use glam::{IVec3, Mat4, Vec2, Vec3};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[path = "save.rs"]
mod save;
pub use save::Loaded;

#[path = "nav.rs"]
mod nav;

#[path = "world_audio.rs"]
mod world_audio;
#[path = "world_buildings.rs"]
mod world_buildings;
#[path = "world_census.rs"]
mod world_census;
#[path = "world_cpu_mesh.rs"]
mod world_cpu_mesh;
#[path = "world_crowds.rs"]
mod world_crowds;
#[path = "world_fluids.rs"]
mod world_fluids;
pub use world_fluids::FluidId;
pub use world_physics::ColliderBox;
pub use world_terrain::{WaterDepth, WaterLevel};
#[path = "world_decals.rs"]
mod world_decals;
pub(crate) use world_decals::DecalDraw;
#[path = "world_effects.rs"]
pub mod world_effects;
#[cfg(test)]
#[path = "world_fuzz.rs"]
pub(crate) mod world_fuzz;
#[path = "world_globe.rs"]
pub(crate) mod world_globe;
#[path = "world_grading.rs"]
mod world_grading;
#[path = "world_ground.rs"]
mod world_ground;
pub use world_cpu_mesh::CpuMeshes;
#[path = "world_components.rs"]
pub(crate) mod world_components;
#[path = "world_ragdolls.rs"]
mod world_ragdolls;
#[path = "world_rooms.rs"]
mod world_rooms;
// `impl World`, by topic.
#[path = "world_animation.rs"]
mod world_animation;
#[path = "world_custom_materials.rs"]
mod world_custom_materials;
#[path = "world_drift.rs"]
mod world_drift;
#[path = "world_hierarchy.rs"]
mod world_hierarchy;
#[path = "world_interiors.rs"]
mod world_interiors;
#[path = "world_labels.rs"]
pub(crate) mod world_labels;
#[path = "world_lamps.rs"]
mod world_lamps;
#[path = "world_lands.rs"]
mod world_lands;
#[path = "world_level_copies.rs"]
mod world_level_copies;
#[path = "world_lighting.rs"]
mod world_lighting;
#[path = "world_loading.rs"]
mod world_loading;
#[path = "world_lod_quality.rs"]
mod world_lod_quality;
#[path = "world_lod_residency.rs"]
mod world_lod_residency;
#[path = "world_physics.rs"]
mod world_physics;
#[path = "world_pieces.rs"]
mod world_pieces;
#[path = "world_reset.rs"]
mod world_reset;
#[path = "world_resources.rs"]
mod world_resources;
#[path = "world_sim.rs"]
mod world_sim;
#[path = "world_sky.rs"]
mod world_sky;
pub use world_sky::{RainBreach, RainBreachId};
#[path = "world_behind.rs"]
mod world_behind;
#[path = "world_camera_feed.rs"]
mod world_camera_feed;
#[path = "world_floating.rs"]
mod world_floating;
#[path = "world_inside_out.rs"]
mod world_inside_out;
#[path = "world_jitter.rs"]
mod world_jitter;
#[path = "world_scan.rs"]
mod world_scan;
#[path = "world_screen_view.rs"]
mod world_screen_view;
#[path = "world_solids.rs"]
mod world_solids;
#[path = "world_spaces.rs"]
mod world_spaces;
#[path = "world_turned_over.rs"]
mod world_turned_over;
#[path = "world_vehicles.rs"]
mod world_vehicles;
#[path = "world_walk.rs"]
mod world_walk;
#[path = "world_walk_through.rs"]
mod world_walk_through;
pub use world_camera_feed::CameraFeed;
pub use world_screen_view::ScreenView;
#[path = "world_spawn.rs"]
mod world_spawn;
pub(crate) use world_spawn::CardReady;
#[path = "world_terrain.rs"]
mod world_terrain;
#[path = "world_verify.rs"]
pub(crate) mod world_verify;
#[path = "world_zfight.rs"]
mod world_zfight;
pub use nav::{NavAgent, NavSettings, NavStats, NavStatus};
pub use world_floating::FloatScan;
pub use world_walk_through::WalkThroughScan;
pub use world_zfight::{WorldScan, MAX_Z_FIGHTING_MARKS};

/// Opaque handle to a spawned entity. Saves can hold it; after loading,
/// map it to the new one with [`Loaded::entity`].
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(transparent)]
pub struct EntityId(u64);

/// A camera that was put beside something physics moves, or into it.
#[derive(Clone, Copy, Debug)]
struct CameraRide {
    on: EntityId,
    /// Where that was then, and the eye: another camera since then rides on nothing.
    was: Mat4,
    eye: Vec3,
    /// It turns with it, as a seat does.
    turns: bool,
}

#[cfg(test)]
impl EntityId {
    pub(crate) fn test(id: u64) -> Self {
        Self(id)
    }
}

impl EntityId {
    /// The id as a number, for game data that keys on plain integers (a
    /// rules crate without the engine, a network message). Turn it back
    /// with [`Self::from_raw`].
    pub fn raw(self) -> u64 {
        self.0
    }

    /// The entity a number from [`Self::raw`] names. A number that never
    /// came from `raw` names no entity: calls with it fail with
    /// `UnknownEntity`.
    pub fn from_raw(raw: u64) -> Self {
        Self(raw)
    }
}

impl fmt::Display for EntityId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[derive(Clone, Debug)]
pub struct Light {
    /// Direction toward the light (will be normalized).
    pub direction: Vec3,
    pub color: Vec3,
    pub ambient: f32,
}

impl Default for Light {
    fn default() -> Self {
        Self {
            direction: Vec3::new(0.4, 1.0, 0.25),
            color: Vec3::splat(1.0),
            ambient: 0.22,
        }
    }
}

/// A light carried by the viewer — a lantern, a torch, headlamp.
///
/// Shaded as a point light at the camera eye with a smooth inverse-square-ish
/// falloff, so nearby surfaces brighten and the glow dies out over
/// [`Self::radius_m`]. The engine holds one; games toggle it per scene.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TorchLight {
    pub color: Color,
    /// Metres at which the torch contribution has faded to nothing.
    pub radius_m: f32,
    /// Exponent of the smooth distance falloff. Lower values keep more light
    /// at range; higher values concentrate the torch near the player.
    pub curve: f32,
}

impl TorchLight {
    /// Warm handheld lantern: amber cast reaching a room-scale distance.
    pub fn lantern() -> Self {
        Self {
            color: Color::rgb(255, 214, 156),
            radius_m: 18.0,
            curve: 2.0,
        }
    }

    /// Cool cave headlamp: whiter, tighter beam reach.
    pub fn headlamp() -> Self {
        Self {
            color: Color::rgb(228, 236, 255),
            radius_m: 50.0,
            curve: 1.35,
        }
    }
}

/// Fast 64-bit hash of texture bytes (several GB/s), to find identical maps.
/// Four independent lanes keep the CPU busy; not for security.
/// The 1x1 white albedo that maps without an albedo ride along with.
fn white_texel() -> AlbedoMap {
    AlbedoMap {
        width: 1,
        height: 1,
        rgba: vec![255; 4].into(),
    }
}

/// The key a texture is shared by: large maps (or all, with `share`) are
/// looked up by content, so generated assets (every tree, every facade)
/// that carry the same maps share one GPU texture. `None`: not shared.
pub(crate) fn texture_key(
    albedo: Option<&AlbedoMap>,
    maps: Option<&MaterialMaps>,
    share: bool,
) -> Option<u64> {
    let white;
    let map = match (albedo, maps) {
        (Some(map), _) => map,
        (None, Some(_)) => {
            white = white_texel();
            &white
        }
        (None, None) => return None,
    };
    (share || map.rgba.len() >= 1 << 20).then(|| {
        let mut h = map.rgba.content_hash() ^ ((map.width as u64) << 32 | map.height as u64);
        let mut mix = |v: u64| h = (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
        if let Some(m) = maps {
            for map in [&m.normal, &m.orm, &m.emissive] {
                mix(map.as_ref().map_or(1, |n| n.rgba.content_hash()));
            }
            mix(m.normal_scale.to_bits() as u64);
            mix(m.roughness.to_bits() as u64);
            mix(m.metallic.to_bits() as u64);
            mix(m.triplanar.to_bits() as u64);
            for v in m.triplanar_offset {
                mix(v.to_bits() as u64);
            }
            mix(m.close_detail.to_bits() as u64);
            mix(m.breakup.to_bits() as u64);
            mix(m.relief.to_bits() as u64);
            for g in [m.growth.moss, m.growth.lichen, m.growth.stains] {
                mix(g.to_bits() as u64);
            }
            mix(u64::from(m.sheds_snow));
            if let Some(b) = m.rock_beds {
                let (beds, colors) = b.uniform();
                for v in beds.into_iter().chain(colors.into_iter().flatten()) {
                    mix(v.to_bits() as u64);
                }
            }
        }
        h
    })
}

pub(crate) use engine_shelf::content_hash;

/// [`crate::world::World::set_debug_shading`] flags: what each bit does.
pub const DEBUG_SHADING_FLAGS: [(u32, &str); 17] = [
    (1, "keep LOD-faded pixels"),
    (2, "keep broken elements"),
    (4, "depth prepass keeps every pixel"),
    (8, "textured surfaces magenta"),
    (16, "untextured surfaces cyan"),
    (32, "every pixel opaque"),
    (64, "invalid colours green"),
    (128, "no reflections"),
    (256, "no lamp light"),
    (512, "no decals"),
    (1024, "no bounce light (GI)"),
    (2048, "textures without normal/ORM maps"),
    (4096, "colour by depth value"),
    (8192, "hide things farther than 60 m"),
    (16384, "world pass writes depth too"),
    (32768, "red where depth does not match position"),
    (65536, "world pass clears its own depth"),
];

/// The curve that turns the HDR scene into screen colours.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToneMap {
    /// AgX (default): bright, saturated light fades towards white like film,
    /// so sunsets, fire and spell effects keep their hue instead of turning
    /// into flat yellow or cyan.
    #[default]
    Agx,
    /// The classic ACES fit: more contrast, more saturated highlights.
    Aces,
}

impl ToneMap {
    /// `"agx"` or `"aces"` (any case), for settings files and env vars.
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "agx" => Some(Self::Agx),
            "aces" => Some(Self::Aces),
            _ => None,
        }
    }
}

/// HDR bloom and tone-mapping controls for the rendered world.
///
/// Values are validated when constructed or changed. Disabling bloom leaves
/// HDR rendering and filmic tone mapping active, but contributes no blur.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BloomSettings {
    enabled: bool,
    threshold: f32,
    soft_knee: f32,
    intensity: f32,
    exposure: f32,
}

impl Default for BloomSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: 1.0,
            soft_knee: 0.5,
            intensity: 0.35,
            exposure: 1.0,
        }
    }
}

impl BloomSettings {
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::default()
        }
    }

    pub fn enabled(self) -> bool {
        self.enabled
    }

    pub fn threshold(self) -> f32 {
        self.threshold
    }

    pub fn soft_knee(self) -> f32 {
        self.soft_knee
    }

    pub fn intensity(self) -> f32 {
        self.intensity
    }

    pub fn exposure(self) -> f32 {
        self.exposure
    }

    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    pub fn with_threshold(mut self, threshold: f32) -> EngineResult<Self> {
        self.set_threshold(threshold)?;
        Ok(self)
    }

    pub fn with_soft_knee(mut self, soft_knee: f32) -> EngineResult<Self> {
        self.set_soft_knee(soft_knee)?;
        Ok(self)
    }

    pub fn with_intensity(mut self, intensity: f32) -> EngineResult<Self> {
        self.set_intensity(intensity)?;
        Ok(self)
    }

    pub fn with_exposure(mut self, exposure: f32) -> EngineResult<Self> {
        self.set_exposure(exposure)?;
        Ok(self)
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn set_threshold(&mut self, threshold: f32) -> EngineResult<()> {
        require_finite_non_negative("bloom threshold", threshold)?;
        self.threshold = threshold;
        Ok(())
    }

    pub fn set_soft_knee(&mut self, soft_knee: f32) -> EngineResult<()> {
        if !soft_knee.is_finite() || !(0.0..=1.0).contains(&soft_knee) {
            return Err(EngineError::InvalidValue(
                "bloom soft knee must be finite and in 0..=1".into(),
            ));
        }
        self.soft_knee = soft_knee;
        Ok(())
    }

    pub fn set_intensity(&mut self, intensity: f32) -> EngineResult<()> {
        require_finite_non_negative("bloom intensity", intensity)?;
        self.intensity = intensity;
        Ok(())
    }

    pub fn set_exposure(&mut self, exposure: f32) -> EngineResult<()> {
        if !exposure.is_finite() || exposure <= 0.0 {
            return Err(EngineError::InvalidValue(
                "tone-map exposure must be finite and > 0".into(),
            ));
        }
        self.exposure = exposure;
        Ok(())
    }
}

/// Screen-space ambient occlusion: contact shadows in creases, under props
/// and where walls meet the ground. It darkens sky light only; the sun has
/// its own shadows. On by default; `World::set_ambient_occlusion(None)`
/// switches it off and skips the depth prepass it needs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmbientOcclusion {
    radius_m: f32,
    intensity: f32,
    contact_m: f32,
}

impl Default for AmbientOcclusion {
    fn default() -> Self {
        Self {
            radius_m: 1.0,
            intensity: 1.0,
            contact_m: 0.35,
        }
    }
}

impl AmbientOcclusion {
    /// `radius_m`: how far, in metres, geometry still occludes a point.
    /// `intensity`: 0 none, 1 the default, higher darkens creases more.
    pub fn new(radius_m: f32, intensity: f32) -> EngineResult<Self> {
        if !radius_m.is_finite() || radius_m <= 0.0 {
            return Err(EngineError::InvalidValue(
                "ambient occlusion radius must be finite and > 0".into(),
            ));
        }
        require_finite_non_negative("ambient occlusion intensity", intensity)?;
        Ok(Self {
            radius_m,
            intensity,
            ..Self::default()
        })
    }

    /// Contact shadows: the sun's shadow of the small things the shadow
    /// maps are too coarse for (a foot on the ground, a fold of cloth, a
    /// stone on a wall), found in the depth buffer by a short march toward
    /// the sun, `length_m` long (0.35 m by default; 0 turns them off).
    pub fn with_contact_shadows(mut self, length_m: f32) -> EngineResult<Self> {
        require_finite_non_negative("contact shadow length", length_m)?;
        self.contact_m = length_m;
        Ok(self)
    }

    /// How far contact shadows reach, in metres (0: off).
    pub fn contact_shadows_m(self) -> f32 {
        self.contact_m
    }

    pub fn radius_m(self) -> f32 {
        self.radius_m
    }

    pub fn intensity(self) -> f32 {
        self.intensity
    }
}

/// Weathering on every mesh: worn, paler outside edges where blocks have
/// been knocked and rubbed, and grime in the inside corners where dirt
/// settles. Measured each frame from the depth buffer, so it follows any
/// shape without extra data; it needs ambient occlusion on (the default at
/// `Quality::Medium` and up) and fades out where an edge gets thinner than a
/// pixel. Off by default: `World::set_weathering`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weathering {
    edge_wear: f32,
    edge_width_m: f32,
    cavity_dirt: f32,
}

impl Default for Weathering {
    fn default() -> Self {
        Self::NONE
    }
}

impl Weathering {
    /// No wear and no grime: surfaces look as their materials say.
    pub const NONE: Self = Self {
        edge_wear: 0.0,
        edge_width_m: 0.03,
        cavity_dirt: 0.0,
    };

    /// `edge_wear`: 0 none to 1 strongly worn edges. `cavity_dirt`: 0 none to
    /// 1 dark grime in inside corners. Edges are 3 cm wide; see `edge_width`.
    pub fn new(edge_wear: f32, cavity_dirt: f32) -> EngineResult<Self> {
        for (name, v) in [("edge wear", edge_wear), ("cavity dirt", cavity_dirt)] {
            if !(0.0..=1.0).contains(&v) {
                return Err(EngineError::InvalidValue(format!(
                    "{name} must be between 0 and 1, got {v}"
                )));
            }
        }
        Ok(Self {
            edge_wear,
            cavity_dirt,
            ..Self::NONE
        })
    }

    /// How far in from an outside corner the wear reaches, in metres
    /// (0.005 to 0.5): 0.02 for a crisp table edge, 0.05 to 0.1 for
    /// rough-hewn stone.
    pub fn edge_width(self, metres: f32) -> EngineResult<Self> {
        if !(0.005..=0.5).contains(&metres) {
            return Err(EngineError::InvalidValue(format!(
                "edge width must be between 0.005 and 0.5 m, got {metres}"
            )));
        }
        Ok(Self {
            edge_width_m: metres,
            ..self
        })
    }

    pub fn edge_wear(self) -> f32 {
        self.edge_wear
    }

    pub fn edge_width_m(self) -> f32 {
        self.edge_width_m
    }

    pub fn cavity_dirt(self) -> f32 {
        self.cavity_dirt
    }
}

/// Eye adaptation (auto exposure): the camera meters how bright the view
/// is and opens up in the dark or stops down in glare over a second or two,
/// like an eye stepping out of a cave into daylight. It corrects around the
/// exposure the sky (or `BloomSettings::exposure`) sets, within a range of
/// stops, so a night scene still looks like night. Off by default:
/// `World::set_eye_adaptation(Some(EyeAdaptation::default()))`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EyeAdaptation {
    min_stops: f32,
    max_stops: f32,
    brighten_per_s: f32,
    darken_per_s: f32,
    compensation: f32,
    strength: f32,
    pub(crate) black_counts: f32,
}

impl Default for EyeAdaptation {
    /// Up to 3 stops brighter in the dark and 1 darker in glare (the sky
    /// already sets daylight right); the eye
    /// gets used to glare in about a third of a second and to the dark in
    /// about a second and a half; it makes up half the difference to an
    /// evenly lit view, so a dark place still reads as dark.
    fn default() -> Self {
        Self {
            min_stops: -1.0,
            max_stops: 3.0,
            brighten_per_s: 0.7,
            darken_per_s: 3.0,
            compensation: 0.0,
            strength: 0.5,
            black_counts: 1.0,
        }
    }
}

impl EyeAdaptation {
    /// How far the eye may correct, in stops (each a factor of 2): `darker`
    /// (0 to 8) in glare and `brighter` (0 to 8) in the dark.
    pub fn range(self, darker: f32, brighter: f32) -> EngineResult<Self> {
        for (name, v) in [("darker", darker), ("brighter", brighter)] {
            if !(0.0..=8.0).contains(&v) {
                return Err(EngineError::InvalidValue(format!(
                    "eye adaptation range {name} must be between 0 and 8 stops, got {v}"
                )));
            }
        }
        Ok(Self {
            min_stops: -darker,
            max_stops: brighter,
            ..self
        })
    }

    /// How fast the eye follows, as rates per second (0.05 to 50): about
    /// the inverse of the seconds it takes to get most of the way there.
    pub fn speeds(self, brighten: f32, darken: f32) -> EngineResult<Self> {
        for (name, v) in [("brighten", brighten), ("darken", darken)] {
            if !(0.05..=50.0).contains(&v) {
                return Err(EngineError::InvalidValue(format!(
                    "eye adaptation {name} speed must be between 0.05 and 50 per second, got {v}"
                )));
            }
        }
        Ok(Self {
            brighten_per_s: brighten,
            darken_per_s: darken,
            ..self
        })
    }

    /// Share of the difference to an evenly lit view that the eye makes up
    /// (0 to 1): 1 makes every place equally bright, 0.5 keeps more mood.
    pub fn strength(self, strength: f32) -> EngineResult<Self> {
        if !(0.0..=1.0).contains(&strength) {
            return Err(EngineError::InvalidValue(format!(
                "eye adaptation strength must be between 0 and 1, got {strength}"
            )));
        }
        Ok(Self { strength, ..self })
    }

    /// How much black parts of the view count beside lit ones (0 to 1, as
    /// standard 1: all the same). In space 0.05 is right: the eye gets used to
    /// the sunlit planet, not to the black sky round it, which would wash the
    /// planet's colours out. A view that is black all over still brightens.
    pub fn black_counts(self, share: f32) -> EngineResult<Self> {
        if !(0.0..=1.0).contains(&share) {
            return Err(EngineError::InvalidValue(format!(
                "eye adaptation black must count between 0 and 1, got {share}"
            )));
        }
        Ok(Self {
            black_counts: share,
            ..self
        })
    }

    /// Stops added after adapting (-4 to 4): positive for a brighter image.
    pub fn compensation(self, stops: f32) -> EngineResult<Self> {
        if !(-4.0..=4.0).contains(&stops) {
            return Err(EngineError::InvalidValue(format!(
                "eye adaptation compensation must be between -4 and 4 stops, got {stops}"
            )));
        }
        Ok(Self {
            compensation: stops,
            ..self
        })
    }

    /// The range in stops: (most darkening as a negative number, most brightening).
    pub fn range_stops(self) -> (f32, f32) {
        (self.min_stops, self.max_stops)
    }

    /// (brighten, darken) rates per second.
    pub fn speeds_per_s(self) -> (f32, f32) {
        (self.brighten_per_s, self.darken_per_s)
    }

    pub fn strength_share(self) -> f32 {
        self.strength
    }

    pub fn compensation_stops(self) -> f32 {
        self.compensation
    }

    /// The correction in stops the eye aims for when the view's average
    /// brightness is `measured_log2` (log2 of the mean luminance after the
    /// base exposure); `key_log2` is the brightness of an evenly lit view.
    pub(crate) fn target_stops(self, measured_log2: f32, key_log2: f32) -> f32 {
        let full = key_log2 - measured_log2;
        (full * self.strength).clamp(self.min_stops, self.max_stops) + self.compensation
    }

    /// One step of `dt` seconds from `current` stops towards `target`:
    /// faster when it darkens (glare) than when it brightens (the dark).
    pub(crate) fn step(self, current: f32, target: f32, dt: f32) -> f32 {
        let rate = if target < current {
            self.darken_per_s
        } else {
            self.brighten_per_s
        };
        current + (target - current) * (1.0 - (-rate * dt.max(0.0)).exp())
    }
}

/// Global illumination: sky light that knows about walls, roofs and caves,
/// plus sunlight bounced off nearby surfaces. Light probes around the camera
/// trace a voxel copy of the scene that is rebuilt whenever geometry changes,
/// so destruction relights itself. On by default;
/// `World::set_global_illumination(None)` switches it off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlobalIllumination {
    probe_spacing_m: f32,
    lamp_bounce: f32,
    leaf_stop: f32,
}

impl Default for GlobalIllumination {
    fn default() -> Self {
        Self {
            probe_spacing_m: 2.0,
            lamp_bounce: 1.0,
            leaf_stop: 0.25,
        }
    }
}

impl GlobalIllumination {
    /// `probe_spacing_m`: metres between light probes. The probe box spans
    /// 64 x 16 x 64 probes around the camera; voxels are half this size.
    /// Smaller spacing gives finer detail over a smaller area.
    pub fn new(probe_spacing_m: f32) -> EngineResult<Self> {
        if !probe_spacing_m.is_finite() || probe_spacing_m <= 0.0 {
            return Err(EngineError::InvalidValue(
                "GI probe spacing must be finite and > 0".into(),
            ));
        }
        Ok(Self {
            probe_spacing_m,
            ..Self::default()
        })
    }

    pub fn probe_spacing_m(self) -> f32 {
        self.probe_spacing_m
    }

    /// How much lamplight bounces (1 by default, 0 for sun and sky only).
    /// Lamps light the walls, floor and ceiling around them, and that light
    /// reaches what the lamp itself does not see: the far side of a pillar,
    /// the ceiling above a torch, a room lit through its doorway.
    pub fn with_lamp_bounce(mut self, strength: f32) -> EngineResult<Self> {
        require_finite_non_negative("GI lamp bounce", strength)?;
        self.lamp_bounce = strength;
        Ok(self)
    }

    pub fn lamp_bounce(self) -> f32 {
        self.lamp_bounce
    }

    /// How much of the light ends in each metre of leaves it crosses, 0 to 1
    /// (0.25 by default: a crown five metres deep lets a quarter through).
    /// Under a high forest, where crowns stand over crowns for tens of
    /// metres, that leaves the ground black, while real leaves pass light on
    /// and have gaps between them. 0.04 to 0.08 gives its green dusk.
    pub fn with_leaf_stop(mut self, share: f32) -> EngineResult<Self> {
        if !(0.0..=1.0).contains(&share) {
            return Err(EngineError::InvalidValue(format!(
                "GI leaf stop must be between 0 and 1, got {share}"
            )));
        }
        self.leaf_stop = share;
        Ok(self)
    }

    pub fn leaf_stop(self) -> f32 {
        self.leaf_stop
    }
}

fn require_finite_non_negative(name: &str, value: f32) -> EngineResult<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(EngineError::InvalidValue(format!(
            "{name} must be finite and >= 0"
        )));
    }
    Ok(())
}

/// Nearby mesh cascades plus optional height-field raymarch.
///
/// Shadows are on by default once a sun is set. Pass `None` to [`World::set_shadows`]
/// to turn them off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowSettings {
    /// Camera-distance splits for the three near cascaded maps, in metres.
    pub cascade_end_m: [f32; 3],
    /// Where the far cascade ends, in metres (0: no far cascade). It holds
    /// what stands taller than the land (towers, bridges, aqueducts, big
    /// trees) out to this distance; past the third cascade nothing else
    /// casts, except the terrain itself (height-marched).
    pub far_end_m: f32,
    /// Edge length of each cascade depth map (the renderer's maps are
    /// made once at 2048; `ENGINE_SHADOW_MAP` changes that for tests).
    pub map_size: u32,
    /// Raymarch a height source (clipmap formula or resident contact atlas).
    pub raymarch_height: bool,
    /// World-XZ extent of the contact height atlas, in metres.
    pub atlas_extent_m: f32,
    /// Edge length of the contact height atlas.
    pub atlas_size: u32,
}

impl ShadowSettings {
    /// The far cascade's end, or 0 when it is off (not past the third).
    pub fn far_reach(&self) -> f32 {
        if self.far_end_m.is_finite() && self.far_end_m > self.cascade_end_m[2] {
            self.far_end_m
        } else {
            0.0
        }
    }
}

impl Default for ShadowSettings {
    fn default() -> Self {
        Self {
            cascade_end_m: [12.0, 40.0, 120.0],
            far_end_m: 1500.0,
            map_size: 2048,
            raymarch_height: true,
            atlas_extent_m: 1024.0,
            atlas_size: 1024,
        }
    }
}

/// A procedural sky dome: zenith, horizon, ground, and a sun.
///
/// Drawn as a fullscreen pass behind every surface. Pair the horizon colour
/// with [`Haze::color`] so distant ground dissolves into the same band the
/// sky is already showing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sky {
    pub zenith: Color,
    pub horizon: Color,
    pub ground: Color,
    pub sun_color: Color,
    /// Angular radius of the sun disc, in degrees.
    pub sun_size_degrees: f32,
    /// How far the sun's bloom reaches past the disc, in degrees.
    pub sun_bloom_degrees: f32,
    /// 0 is an even wash from zenith to horizon; 1 pins colour at the horizon.
    pub curve: f32,
}

impl Sky {
    /// Cool daylight: deeper blue above, a pale warm horizon, a low sun.
    ///
    /// Colours follow the title vista: slate zenith, gold near the sun, a
    /// long bloom rather than a hard disc.
    pub fn daylight() -> Self {
        Self {
            zenith: Color::rgb(74, 114, 168),
            horizon: Color::rgb(214, 208, 198),
            ground: Color::rgb(98, 108, 112),
            sun_color: Color::rgb(255, 244, 220),
            sun_size_degrees: 1.4,
            sun_bloom_degrees: 22.0,
            curve: 0.22,
        }
    }
}

/// The air between the eye and the world.
///
/// Distance haze is what stops a view distance from reading as an edge: with
/// it, ground far enough away is indistinguishable from sky, so the last chunk
/// dissolves instead of ending. Set the colour to the sky's horizon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Haze {
    pub color: Color,
    /// Distance at which a surface has all but dissolved into `color`.
    pub visibility_m: f32,
    /// Altitude the air starts to thin from.
    pub base_y: f32,
    /// Every this many metres above `base_y`, the air is `1/e` as thick, so
    /// mountains stand clear of the murk their valleys are buried in.
    pub height_m: f32,
}

impl Haze {
    /// Air of `visibility_m`, thinning over a kilometre of altitude.
    pub fn new(color: Color, visibility_m: f32) -> Self {
        Self {
            color,
            visibility_m,
            base_y: 0.0,
            height_m: 1_000.0,
        }
    }

    pub fn thinning_above(mut self, base_y: f32, height_m: f32) -> Self {
        self.base_y = base_y;
        self.height_m = height_m;
        self
    }

    /// Reciprocal metres for the shader, from the visibility distance.
    ///
    /// `1 - exp(-(d·k)²)` reaches 0.98 at `d = visibility`, which is where a
    /// surface stops being distinguishable from the sky behind it.
    pub fn density(&self) -> f32 {
        1.978 / self.visibility_m.max(1.0)
    }
}

/// Which world-space material an entity is drawn with, if any.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SurfaceMaterialRef {
    /// World-XZ grass/sand/rock ground.
    Terrain(MaterialId),
    /// Animated water sheet.
    Water(WaterMaterialId),
    /// A game's own shader code (`World::add_material`).
    Custom(crate::custom_material::CustomMaterialId),
}

/// A streamed mesh no longer present when the renderer consumes membership.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Departure {
    pub id: EntityId,
    pub prototype: Option<EntityId>,
}

#[derive(Clone, Debug)]
pub struct Entity {
    /// The mesh as built. Empty once [`Self::released`] is set.
    pub(crate) mesh: BuiltMesh,
    /// Set when the world let go of the CPU copy after the renderer
    /// uploaded it (see [`CpuMeshes`]): what is still known of it.
    pub(crate) released: Option<world_cpu_mesh::Released>,
    pub(crate) transform: Mat4,
    /// Per-instance transforms (+ tint) for GPU instancing.
    pub(crate) instances: Vec<MeshInstance>,
    /// Minimum GPU slot capacity requested by the owner. This reserves space
    /// without drawing placeholder instances.
    pub(crate) instance_reserve: usize,
    /// Whether `instances` is authoritative, even when it is empty.
    ///
    /// An instanced entity with nothing to place draws nothing; a plain entity
    /// with no instances draws once at `transform`.
    pub(crate) instanced: bool,
    pub(crate) material: Option<SurfaceMaterialRef>,
    /// Optional baked albedo sampled with mesh UVs. `None` uses a white 1×1.
    /// Mutate only via World::replace_albedo after spawn.
    pub(crate) albedo: Option<TextureId>,
    /// Bumped when transform or instance list changes. The renderer skips
    /// rewriting the GPU instance buffer when this matches the last upload.
    pub(crate) xform_rev: u64,
    /// Another instanced entity whose GPU mesh this one shares.
    ///
    /// Scatter bins are many placements of one pine, not many pines. CPU submit
    /// gives each bin an instance buffer; GPU submit coalesces compatible bins
    /// into one prototype batch.
    pub(crate) instance_of: Option<EntityId>,
    /// Mesh casters only. Terrain and water never cast, even when this is set.
    pub(crate) casts_shadow: bool,
    pub(crate) space: SpaceId,
    /// Drawn where it stands, whatever the land's curve
    /// ([`World::set_outside_curve`]).
    pub(crate) outside_curve: bool,
    /// See [`Entity::drawn`].
    pub(crate) widened: Option<Mat4>,
    /// What a level of a LOD set hangs on (`World::attach_lod`, a room of an
    /// interior): it has no link of its own in the hierarchy.
    pub(crate) rides: Option<EntityId>,
}

impl Entity {
    /// Where it is drawn. What flies high over land that curves is made
    /// wider here by as much as the bend will make it narrower
    /// (`World::keep_shapes`).
    pub(crate) fn drawn(&self) -> Mat4 {
        self.widened.map_or(self.transform, |w| w * self.transform)
    }

    /// One placed copy of it for the GPU.
    pub(crate) fn raw_instance(&self, place: Mat4, tint: Color) -> crate::mesh::InstanceRaw {
        let mut raw = crate::mesh::InstanceRaw::from_matrix_tint(place, tint);
        raw.outside_curve = u32::from(self.outside_curve);
        raw
    }

    /// The mesh as built. Empty (no vertices) once the world has released
    /// its CPU copy (see [`CpuMeshes`] and [`Self::has_cpu_mesh`]).
    pub fn mesh(&self) -> &BuiltMesh {
        &self.mesh
    }

    /// Whether the world still holds the mesh in RAM. `false` once it was
    /// released after the upload (see [`CpuMeshes`]); the GPU copy draws on.
    pub fn has_cpu_mesh(&self) -> bool {
        self.released.is_none()
    }

    /// Vertices of the mesh, also after its CPU copy was released.
    pub fn vertex_count(&self) -> usize {
        self.released
            .as_ref()
            .map_or(self.mesh.vertex_count(), |r| r.vertex_count)
    }

    /// Indices of the mesh, also after its CPU copy was released.
    pub fn index_count(&self) -> usize {
        self.released
            .as_ref()
            .map_or(self.mesh.index_count(), |r| r.index_count)
    }

    pub fn transform(&self) -> Mat4 {
        self.transform
    }

    pub fn material(&self) -> Option<SurfaceMaterialRef> {
        self.material
    }

    /// Prototype this instance list is drawn with, if it does not own a mesh.
    pub fn instance_of(&self) -> Option<EntityId> {
        self.instance_of
    }

    pub fn casts_shadow(&self) -> bool {
        self.casts_shadow
    }

    pub fn space(&self) -> SpaceId {
        self.space
    }

    /// Whether the instance list is the draw list, including when that list is empty.
    pub fn instanced(&self) -> bool {
        self.instanced
    }

    fn bump_xform(&mut self) {
        self.xform_rev = self.xform_rev.wrapping_add(1);
    }
}

/// What a placed prefab made, so despawning its root removes all of it
/// (parts with dynamic bodies have let go of the root by then).
#[derive(Clone, Debug)]
pub(crate) struct PrefabInstance {
    pub prefab: String,
    pub parts: Vec<EntityId>,
    pub lamps: Vec<crate::lamps::LampId>,
}

#[derive(Clone, Copy, Debug)]
struct AnchoredChunk {
    entity: EntityId,
    anchor: GlobalPosition,
}

/// Skinned entity with clip playback.
#[derive(Clone, Debug)]
pub struct AnimatedEntity {
    pub(crate) animator: Animator,
    /// A state machine choosing the clips (`World::set_anim_graph`).
    pub(crate) graph: Option<Box<crate::anim_graph::AnimGraphRun>>,
    pub(crate) transform: Mat4,
    pub(crate) space: SpaceId,
    /// As [`Entity::widened`].
    pub(crate) widened: Option<Mat4>,
}

impl AnimatedEntity {
    /// As [`Entity::drawn`].
    pub(crate) fn drawn(&self) -> Mat4 {
        self.widened.map_or(self.transform, |w| w * self.transform)
    }

    pub fn animator(&self) -> &Animator {
        &self.animator
    }

    pub fn transform(&self) -> Mat4 {
        self.transform
    }

    pub fn space(&self) -> SpaceId {
        self.space
    }
}

/// Scene state visible to user update callbacks.
#[derive(Debug)]
pub struct World {
    camera: Camera,
    /// What the camera rides on, until physics moves that (`ride_camera`).
    camera_ride: Option<CameraRide>,
    light: Light,
    clear_color: Color,
    pub(crate) limits: EngineLimits,
    next_id: u64,
    entities: HashMap<EntityId, Entity>,
    order: Vec<EntityId>,
    /// Despawned ids still listed in `order` (dropped in bulk, so despawning
    /// many entities stays cheap).
    order_stale: usize,
    /// Changes whenever static render state could require a GPU resync.
    render_epoch: u64,
    animated: HashMap<EntityId, AnimatedEntity>,
    animated_order: Vec<EntityId>,
    /// Chunk key -> entity id for streamed volume meshes (advanced).
    pub(crate) chunk_entities: HashMap<glam::IVec3, EntityId>,
    /// Horizontal anchor that render space is measured from.
    render_origin: RenderOrigin,
    /// Entities whose transform is re-derived on rebase.
    anchored_entities: HashMap<EntityId, GlobalPlace>,
    /// Streamed chunks with global anchors and chunk-local vertices.
    anchored_chunks: HashMap<ChunkId, AnchoredChunk>,
    /// Optional GPU procgen terrain (clipmap). Drawn before entity meshes.
    pub(crate) proc_terrain: Option<ProcTerrain>,
    /// CPU sampler matching the GPU formula (for feet / gameplay).
    pub(crate) height_field: Option<HeightField>,
    pub(crate) textures: HashMap<TextureId, CpuTexture>,
    /// Normal / ORM / emissive maps that go with an albedo texture.
    pub(crate) surface_maps: HashMap<TextureId, std::sync::Arc<MaterialMaps>>,
    pub(crate) materials: HashMap<MaterialId, TerrainMaterial>,
    next_texture_id: u64,
    /// `next_texture_id` when the renderer last synced.
    texture_ids_synced: u64,
    next_material_id: u64,
    pub(crate) water_materials: HashMap<WaterMaterialId, WaterMaterial>,
    /// Changes whenever textures or material resources are added.
    resource_epoch: u64,
    /// Bumped by [`Self::request_gpu_reupload`]: (meshes, textures).
    pub(crate) reupload: (u64, u64),
    /// Bumped by [`Self::request_gpu_check`].
    pub(crate) gpu_check: u64,
    gpu_info: Option<crate::gpu_info::GpuInfo>,
    /// Bumped by [`Self::request_renderer_rebuild`]: (surface, screen buffers).
    pub(crate) renderer_rebuild: (u64, u64),
    /// [`Self::set_debug_shading`] flags.
    pub(crate) debug_shading: u32,
    /// Changes when only instance lists changed (LOD swaps): the renderer
    /// re-uploads instances without rebuilding GI or shadow sources.
    instance_epoch: u64,
    /// Entities moved or given new instance lists since the renderer last
    /// synced, with nothing else about them changed: the renderer updates
    /// just these (their instance buffers and GPU scene rows) instead of
    /// walking every entity. May hold an id twice, or a despawned one.
    touched: Vec<EntityId>,
    /// Mutate only via spawned_member, despawned_member and take_members.
    /// Mesh owners and their copies spawned since the renderer last synced (see
    /// [`Self::take_members`]); the renderer adds just these instead of
    /// rebuilding everything. Changes to one of them before that sync need
    /// no render epoch: the renderer reads them when it adds it.
    spawned: Vec<EntityId>,
    /// `spawned` as a set, for those changes.
    fresh: HashSet<EntityId>,
    /// Departures retain the shared prototype so its batch can remove the slot.
    despawned: Vec<Departure>,
    /// Moves with every change to what is drawn: the render epoch, touches,
    /// meshes spawned or despawned (the z-fighting watch rescans).
    scene_epoch: u64,
    /// Where the render epoch last moved (`ENGINE_CPU_TRACE` lists them).
    pub(crate) render_bump_site: Option<&'static std::panic::Location<'static>>,
    lods: std::collections::BTreeMap<LodId, LodSet>,
    next_lod: u64,
    /// LOD sets that follow an entity ([`Self::attach_lod`]): the parent
    /// and where on it.
    lod_follow: std::collections::BTreeMap<LodId, (EntityId, Vec<crate::place::MeshInstance>)>,
    lod_bias: f32,
    lod_fade: f32,
    /// Applied to fully-opaque `set_chunk_built` uploads when set.
    pub(crate) default_terrain_material: Option<MaterialId>,
    /// Applied to fully-translucent chunk layers when set.
    pub(crate) default_water_material: Option<WaterMaterialId>,
    /// Whether the game wants the pointer pinned for mouse-look.
    pointer_lock: bool,
    /// Whether the game wants the window borderless fullscreen.
    fullscreen: bool,
    /// Ctrl+Enter / Alt+Enter flip `fullscreen` (on unless the game turns it off).
    fullscreen_shortcut: bool,
    /// Settings bind-listen: Esc cancels listen only (no close / unlock / quit).
    bind_listen: bool,
    escape_quits: bool,
    /// A pointer the program moves in place of the mouse, for checks.
    pub(crate) played_pointer: Option<crate::played_pointer::PlayedPointer>,
    /// The loading screen: what the game asked for, and how it went.
    pub(crate) loading: crate::loading_screen::LoadingControl,
    /// The frame's time for work that can wait.
    pub(crate) spare: crate::spare::SpareTime,
    /// Seconds since start, for animated materials.
    time: f32,
    /// How far the camera helpers put their far plane.
    view_distance: f32,
    /// The air, when the game wants any.
    haze: Option<Haze>,
    /// Procedural sky behind the scene, when the game wants one.
    sky: Option<Sky>,
    /// Time of day and weather driving sun, sky, haze and exposure.
    physical_sky: Option<crate::sky::PhysicalSky>,
    /// Last inputs already applied by `tick_sky` (avoids running twice when `set_physical_sky` ran this frame).
    sky_ticked: Option<world_sky::SkyTickKey>,
    sky_moons_rev: u64,
    sky_atmo_rev: u64,
    /// The physically based air under the physical sky, with its tables.
    atmosphere: Option<Box<crate::atmosphere::AtmosphereState>>,
    /// Volumetric clouds in place of the physical sky's flat ones.
    volumetric_clouds: Option<crate::clouds::VolumetricClouds>,
    /// Its sky light as the renderer takes it (see `atmosphere_sky_light`).
    atmo_sky_light: Option<([glam::Vec3; 4], f32)>,
    moons: Vec<crate::sky::MoonSpec>,
    /// A planet of full size (see `World::set_globe`).
    pub(crate) globe: Option<Box<world_globe::GlobeState>>,
    /// How the world's middle moved since the last frame (`World::carry_view`).
    pub(crate) view_carried: glam::Mat4,
    /// Open space behind the scene (see `World::set_space_sky`).
    space_sky: Option<std::sync::Arc<crate::space_sky::SpaceSky>>,
    /// What sunlit planets throw into the shadows, and how much it replaces
    /// the sky's own light.
    space_dome: Option<([glam::Vec3; 3], f32)>,
    /// What the weather lets fall round the camera (see `World::tick_rain`):
    /// its emitter, how heavily, and whether it is snow.
    weather_rain: Option<(crate::particles::EmitterId, f32, bool)>,
    /// Whether the weather's rain draws falling rain (default on).
    rain_particles: bool,
    /// Active storm lightning flashes (mutated only via `World::trigger_lightning` / `tick_lightning`).
    lightnings: Vec<world_sky::ActiveLightning>,
    /// True after a frame with active lightning so `tick_sky` runs once more to restore baseline light.
    lightning_was_active: bool,
    /// Managed broken-window rain breaches (mutated only via `World::add_rain_breach` / `remove_rain_breach` / `tick_rain`).
    rain_breaches: std::collections::BTreeMap<RainBreachId, world_sky::ManagedRainBreach>,
    next_rain_breach: u64,
    /// Optional explicit outdoor rain intensity driving rain breaches (`None` falls back to `sky.weather.rain`).
    rain_breach_rain: Option<f32>,
    /// How wet surfaces are, 0..1, and how full their puddles (see
    /// `World::tick_wetness`); a fixed value from `set_wetness` overrides
    /// the weather. `wet_settled` is false until the first tick with a
    /// sky, which starts at the weather's wetness instead of drying in.
    wetness: f32,
    puddles: f32,
    wetness_fixed: Option<f32>,
    wet_settled: bool,
    /// Snow lying under the open sky (`World::set_snow_cover`).
    snow_cover: Option<crate::snow_cover::SnowCover>,
    /// Scales how much lamps light the air (`World::set_air_glow`).
    air_glow: f32,
    /// How strongly the sun or moon lights the air (`World::set_light_shafts`).
    light_shafts: f32,
    /// `World::set_under_land_light`.
    under_land_light: Option<crate::lamps::UnderLandLight>,
    /// `World::set_floor_glow`.
    floor_glow: Option<crate::lamps::FloorGlow>,
    wind: f32,
    season: f32,
    leaf_clearance: Option<(Vec3, f32)>,
    /// `World::set_trodden`.
    trodden: crate::trodden::TroddenRaw,
    /// Glow channels: colour (r < 0: the surface's own) and strength.
    glow: [[f32; 4]; crate::mesh::GLOW_CHANNELS],
    /// Albedo textures by content, so meshes that share an atlas (every
    /// generated tree) share one GPU texture.
    texture_by_content: HashMap<u64, TextureId>,
    /// Textures the world made itself from a mesh's albedo map: freed once
    /// no entity draws with them (see [`Self::tick_textures`]). Textures
    /// the game creates (`create_texture_rgba`) are never in here.
    auto_textures: HashSet<TextureId>,
    /// The renderer's last count (see [`crate::census`]).
    pub(crate) memory_budget: crate::memory_budget::MemoryBudget,
    gpu_census: crate::census::GpuCensus,
    /// An entity holding an auto texture went away: sweep next tick.
    texture_sweep: bool,
    /// Textures whose pixels the game replaced since the last drawn frame
    /// (`update_texture_rgba`): the renderer rewrites them in place.
    texture_updates: Vec<(TextureId, crate::changed_texels::Cells)>,
    /// Textures the game has rewritten at least once: kept uncompressed on
    /// the card (writing raw pixels into a BC7 texture shows block garbage).
    live_textures: HashSet<TextureId>,
    /// Light carried by the viewer (lantern / headlamp), when lit.
    torch: Option<TorchLight>,
    lamps: std::collections::BTreeMap<crate::lamps::LampId, (crate::lamps::Lamp, SpaceId)>,
    next_lamp: u32,
    lamp_shadow_budget: usize,
    /// Parent/child links, pivots and lamps riding on entities.
    hierarchy: crate::hierarchy::Hierarchy,
    /// Prefabs by name, for spawning by name and for loading saves.
    prefabs: HashMap<String, Arc<crate::prefab::Prefab>>,
    /// Placed prefabs by root: which prefab and every entity and lamp made.
    prefab_instances: HashMap<EntityId, PrefabInstance>,
    /// Walkable areas, paths and agents.
    nav: nav::NavState,
    /// Nearby mesh CSM + height raymarch. `None` disables shadows.
    shadows: Option<ShadowSettings>,
    /// Every how many frames each sun cascade is drawn anew.
    shadow_cascade_refresh: [u32; 3],
    lamp_shadow_refresh: u32,
    shadow_cache: bool,
    ground_store: bool,
    bloom: BloomSettings,
    depth_of_field: Option<crate::lens::DepthOfField>,
    motion_blur: Option<crate::lens::MotionBlur>,
    painted: Option<crate::lens::Painted>,
    dazed: Option<crate::lens::Dazed>,
    pub(crate) ripples: crate::ripples::Ripples,
    ambient_occlusion: Option<AmbientOcclusion>,
    weathering: Weathering,
    eye_adaptation: Option<EyeAdaptation>,
    /// Raised by `reset_eye_adaptation`: the renderer snaps to the new view.
    eye_adaptation_epoch: u64,
    /// The renderer's correction last frame, in stops.
    eye_adaptation_stops: f32,
    /// Custom materials the renderer has compiled and draws with (see
    /// [`World::materials_ready`]).
    materials_compiled: crate::fast_map::HashSet<crate::custom_material::CustomMaterialId>,
    global_illumination: Option<GlobalIllumination>,
    /// Smooth destructible terrain, meshed by the renderer on the GPU.
    voxel_terrain: Option<crate::voxel_terrain::VoxelTerrain>,
    /// Height and cover around the camera for grass on streamed ground.
    ground_map: Option<std::sync::Arc<crate::ground_map::GroundMap>>,
    ground_map_view: Option<std::sync::Arc<crate::ground_map::GroundMap>>,
    /// Coarse cover far round the camera: the ground beyond the grass
    /// takes the sward's colour where grass grows.
    ground_map_far: Option<std::sync::Arc<crate::ground_map::GroundMap>>,
    land_top: Option<std::sync::Arc<crate::ground_map::LandTop>>,
    land_top_epoch: u64,
    /// Paint weights of the streamed ground: fine near the camera, coarse far.
    ground_paint: [Option<std::sync::Arc<crate::ground_paint::PaintMap>>; 3],
    /// The world stream, if one is set (taken out while it updates).
    stream: Option<Box<crate::stream::WorldStream>>,
    /// The game's own water surface (`set_water_level`).
    water_level: Option<WaterLevel>,
    /// Water of any shape (`set_water_depth`).
    water_depth: Option<WaterDepth>,
    /// Still water the game placed (`add_still_water`), drawn by the water
    /// pass; the renderer keeps each sheet while its `Arc` is the same.
    still_waters: Vec<(
        crate::water::StillWaterId,
        std::sync::Arc<crate::water::StillWater>,
    )>,
    next_still_water: u64,
    /// Seconds since swimmers last pushed the water aside (their wakes).
    wake_s: f32,
    /// Volume revision when the voxel terrain was set: chunks changed after
    /// it were dug or built on, and go into saves.
    voxel_baseline_rev: u64,
    water: Option<crate::water::Water>,
    /// Voxel terrain revision the water last read its columns from.
    water_terrain_rev: u64,
    /// Three-dimensional water boxes (see [`crate::fluid`]).
    fluids: world_fluids::Fluids,
    /// Rigid bodies, including pieces of shattered meshes.
    physics: crate::physics::Physics,
    driven: world_vehicles::Driven,
    /// Cheap solids (trunks, posts, rocks, boxes): see [`crate::solids`].
    solids: crate::solids::Solids,
    /// The index entry of each collider box.
    collider_box_solids: HashMap<u32, crate::solids::SolidsId>,
    /// The fixed simulation tick (see [`crate::sim`]), when on.
    sim_clock: Option<crate::sim::SimClock>,
    /// Steps begun with `begin_sim_step`.
    sim_tick: u64,
    /// Where drawing is between the last two steps.
    sim_alpha: f32,
    sim_poses: HashMap<EntityId, crate::sim::SimPose>,
    /// Breakable buildings by their mesh entity.
    buildings: HashMap<EntityId, world_buildings::BuildingVisual>,
    /// Element bits the GPU reads to hide broken parts.
    element_states: world_buildings::ElementStates,
    falling: Vec<world_buildings::FallingPart>,
    rubble: world_buildings::RubbleSet,
    /// Characters knocked down, lying or getting up.
    ragdolls: world_ragdolls::Ragdolls,
    /// Indoor culling: rooms, openings, and what is in which room.
    rooms: crate::rooms::Rooms,
    reflection_probes: crate::reflections::ReflectionProbes,
    decals: world_decals::DecalPool,
    grading: crate::grading::Grading,
    pub(crate) crowds: Vec<Option<crate::crowd::Crowd>>,
    /// Whom crowds make way for ([`World::set_crowds_make_way`]).
    making_way: world_crowds::MakingWay,
    ssr: Option<crate::reflections::ScreenSpaceReflections>,
    entity_rooms: HashMap<EntityId, crate::rooms::RoomId>,
    /// Entities drawn in no pass ([`World::set_unseen`]).
    unseen: crate::fast_map::HashSet<EntityId>,
    /// How the land is bent on the screen ([`World::set_land_curve`]).
    land_curve: Option<crate::land_curve::LandCurve>,
    /// What [`Entity::widened`] is set on.
    widened: Vec<EntityId>,
    /// What keeps its shape over bent land though no physics moves it.
    pub(crate) shaped: Vec<EntityId>,
    /// The round place everything stands on ([`World::set_round`]).
    round: Option<crate::round::Round>,
    /// Lands at places of their own ([`World::add_land`]).
    lands: Vec<crate::lands::PlacedLand>,
    /// The land the camera rides on.
    camera_land: Option<crate::lands::LandId>,
    next_land: u32,
    /// A shadow too large for the shadow maps ([`World::set_land_shade`]).
    land_shade: Option<crate::land_shade::LandShade>,
    /// Bumped when `unseen` changes, so cached draw lists notice.
    unseen_rev: u64,
    /// Z-fighting markers and the `ENGINE_ZFIGHT` watcher.
    zfight: world_zfight::ZFightState,
    floating: world_floating::FloatState,
    walk_through: world_walk_through::WalkThroughState,
    jitter: world_jitter::JitterState,
    /// [`Self::check`] and [`Self::report`] results for verify runs.
    verify: world_verify::VerifyLog,
    /// Game data on entities: see [`World::insert`].
    components: world_components::Components,
    /// What the game started with ([`World::settings`]).
    settings: crate::settings::Settings,
    /// `ENGINE_*` variables set at startup ([`World::env_overrides`]).
    env_overrides: Vec<String>,
    /// What feet stand on: see [`World::ground_below`].
    ground: world_ground::GroundState,
    /// Which CPU copies of meshes go once uploaded: see [`CpuMeshes`].
    cpu_meshes: world_cpu_mesh::CpuMeshState,
    /// Debug names (see [`World::set_name`]).
    entity_names: HashMap<EntityId, String>,
    /// Surface presentation sync. Engine default stays on so demos never tear;
    /// the renderer applies it at every present.
    vsync: bool,
    whats_new_button: bool,
    game_changelog: Option<(String, &'static str)>,
    /// Resident contact grids, pushed by the chunk streamer when they change.
    shadow_contact: ContactSnapshot,
    shadow_contact_epoch: u64,
    /// Named costs for the current frame. Printed only on a hitch, and only
    /// when [`Self::set_hitch_log`] has a path.
    hitch_spans: Vec<HitchSpan>,
    hitch_log: Option<PathBuf>,
    /// Where a crash report goes when the run must stop (None: none).
    crash_reports: Option<PathBuf>,
    /// Frames whose work takes this long go to the hitch log.
    pub(crate) hitch_ms: f32,
    /// The parts of a world tick (`anim.*`), for `ENGINE_CPU_TRACE` and the
    /// hitch log; collected only while one of them is on.
    pub(crate) step_spans: crate::cpu_trace::Spans,
    /// Each LOD set's level entities: (set, level).
    pub(crate) lod_members: HashMap<EntityId, (LodId, usize)>,
    /// Meshes of LOD levels taken off the graphics card while the camera is
    /// far (see `World::set_lod_detail_unload`), by their level entity.
    pub(crate) level_copies: world_level_copies::LevelCopies,
    /// Parked meshes being packed for the card on a background thread,
    /// ahead of coming back.
    pub(crate) packing: crate::parallel::Beside<EntityId, crate::render::gpu_mesh::PackedMesh>,
    /// Entities whose mesh was parked or brought back since the renderer
    /// last looked (with the packed mesh of those coming back): it uploads
    /// them afresh.
    pub(crate) remeshed: Vec<(EntityId, Option<crate::render::gpu_mesh::PackedMesh>)>,
    /// Meshes of new entities already packed for the card on the worker that
    /// made them: the next sync uploads these instead of packing them itself.
    /// (A mesh never changes once it is spawned, so neither can these.)
    pub(crate) packed_ahead: HashMap<EntityId, crate::render::gpu_mesh::PackedMesh>,
    /// Meshes the renderer found in the world and in no picture, one line
    /// each. A verify run fails when there is one.
    pub(crate) lost_meshes: Vec<String>,
    /// Ticks until the next residency pass.
    pub(crate) residency_wait: u32,
    /// A level near an eye is still being packed for its return (set by the
    /// residency pass).
    pub(crate) levels_coming: bool,
    /// Voxel land in view is still to be meshed (set by the app each frame).
    pub(crate) land_pending: bool,
    /// Characters that could not be drawn yet (set by the app each frame).
    pub(crate) bodies_behind: Vec<EntityId>,
    pub(crate) residency_seen:
        world_lod_residency::Seen<([crate::memory_budget::Pressure; 2], f32)>,
    /// The eyes and the bias the LOD sets were last looked at with.
    pub(crate) lods_seen: world_lod_residency::Seen<f32>,
    /// Pictures the game asked to capture after the next drawn frame.
    screenshot_queue: Vec<crate::screenshot::Screenshot>,
    /// Background screenshots written (or failed) since the game last looked.
    pub(crate) screenshots_written: Vec<EngineResult<PathBuf>>,
    /// None closes immediately. Some records whether the game has a pending close.
    /// Mutate only via set_handle_close, defer_close_request and take_close_requested.
    close_request: Option<bool>,
    /// Close the window after this frame (and any queued shots) finish.
    exit_requested: bool,
    /// Set by the game when the scene is ready for a waiting screenshot harness.
    ready: bool,
    /// Static obstacles actors slide against. Independent of render entities.
    collision: CollisionWorld,
    space_by_name: HashMap<String, SpaceId>,
    next_space_id: u32,
    spawn_space: SpaceId,
    live_space: SpaceId,
    /// Named spaces that also draw sky and clipmap. [`SpaceId::DEFAULT`] always does.
    environment_spaces: HashSet<SpaceId>,
    portals: Vec<Portal>,
    next_portal_id: u32,
    /// Max portal-in-portal recursion depth for rendering.
    portal_recursion: u8,
    /// How near an opening must be for its far side to be drawn (see
    /// `set_portal_view_distance`); `None`: at any distance.
    portal_view_distance: Option<f32>,
    /// Where that distance is measured from; `None`: the camera.
    portal_view_from: Option<Vec3>,
    travel_prev: Option<(SpaceId, Vec3)>,
    /// Destination opening ignored for one frame after crossing (prevents ping-pong).
    travel_gate: Option<EntityId>,
    /// Places the game asked to be ready to be seen from (see `set_far_views`).
    far_views: Vec<Vec3>,
    /// The view into a space in a rectangle of the screen (see `set_screen_view`).
    screen_view: Option<world_screen_view::Glued>,
    /// The camera whose live picture is drawn into a texture.
    camera_feed: Option<CameraFeed>,
    /// The textures such a picture may be drawn into, with their pixels.
    feed_textures: HashMap<TextureId, [u32; 2]>,
    particles: ParticleWorld,
    /// Text rising from points (`float_text`).
    float_texts: Vec<crate::labels::FloatText>,
    /// Mutate only via World::add_material and World::set_material_param.
    custom_materials: world_custom_materials::Registry,
    /// What every asteroid is drawn with ([`crate::asteroid`]).
    pub(crate) asteroid_look: Option<crate::custom_material::CustomMaterialId>,
    /// Clip events since `take_anim_events` was last called.
    anim_events: Vec<crate::anim_graph::AnimEvent>,
    labels_on_screen: usize,
    /// Dust and flying chunks when things are dug, shattered or hit.
    destruction_effects: bool,
    audio: crate::audio::AudioScene,
    auto_audio: world_audio::AutoAudio,
    ribbons: RibbonWorld,
    fx_volumes: crate::fx_volumes::FxVolumes,
    fx_liquids: crate::fx_liquids::FxLiquids,
    local_fog: crate::local_fog::LocalFogs,
    plumes: crate::plumes::Plumes,
    /// Insides loaded room by room, by the pivot they hang on.
    interiors: Vec<(EntityId, crate::interior::Interior)>,
    comets: crate::comets::Comets,
    /// Things loaded in pieces, by the pivot they hang on.
    pieces: Vec<(EntityId, crate::pieces::Pieces)>,
    /// Fields of drifting rocks ([`crate::drift`]).
    drifts: Vec<world_drift::PlacedDrift>,
    next_drift: u32,
    body_fx: crate::body_fx::BodyFxs,
    fx_lines: crate::fx_lines::FxLines,
    pub(crate) fx_player: crate::fx::FxPlayer,
    quality: crate::quality::Quality,
    taa: bool,
    /// Share of the window the scene is drawn at (1 = full size).
    render_scale: f32,
    min_render_scale: f32,
    occlusion_mode: OcclusionMode,
    occlusion_stats: OcclusionStats,
    tone_map: ToneMap,
    grass: f32,
    // Feed it frames only via World::watching_tuner.
    auto_tune: Option<crate::quality::AutoTune>,
    /// How many times the world was reset ([`World::reset`]); the renderer
    /// drops the old scene's GPU copies when it changes.
    generation: u64,
}

impl Default for World {
    fn default() -> Self {
        Self {
            camera: Camera::default(),
            camera_ride: None,
            light: Light::default(),
            clear_color: Color::rgb(133, 184, 235),
            limits: EngineLimits::default(),
            next_id: 1,
            entities: HashMap::default(),
            order: Vec::new(),
            order_stale: 0,
            render_epoch: 1,
            animated: HashMap::default(),
            animated_order: Vec::new(),
            chunk_entities: HashMap::default(),
            render_origin: RenderOrigin::default(),
            anchored_entities: HashMap::default(),
            anchored_chunks: HashMap::default(),
            proc_terrain: None,
            height_field: None,
            textures: HashMap::default(),
            surface_maps: HashMap::default(),
            materials: HashMap::default(),
            next_texture_id: 1,
            texture_ids_synced: 1,
            next_material_id: 1,
            water_materials: HashMap::default(),
            resource_epoch: 1,
            reupload: (0, 0),
            gpu_check: 0,
            gpu_info: None,
            renderer_rebuild: (0, 0),
            debug_shading: 0,
            instance_epoch: 1,
            touched: Vec::new(),
            spawned: Vec::new(),
            fresh: HashSet::default(),
            despawned: Vec::new(),
            scene_epoch: 1,
            render_bump_site: None,
            lods: std::collections::BTreeMap::new(),
            next_lod: 1,
            lod_follow: std::collections::BTreeMap::new(),
            lod_bias: 1.0,
            lod_fade: 0.1,
            default_terrain_material: None,
            default_water_material: None,
            pointer_lock: false,
            fullscreen: false,
            fullscreen_shortcut: true,
            bind_listen: false,
            escape_quits: true,
            played_pointer: None,
            loading: Default::default(),
            spare: Default::default(),
            time: 0.0,
            view_distance: Camera::default().far(),
            haze: None,
            sky: None,
            physical_sky: None,
            sky_ticked: None,
            sky_moons_rev: 0,
            sky_atmo_rev: 0,
            atmosphere: None,
            volumetric_clouds: None,
            atmo_sky_light: None,
            globe: None,
            view_carried: glam::Mat4::IDENTITY,
            space_sky: None,
            space_dome: None,
            moons: Vec::new(),
            weather_rain: None,
            rain_particles: true,
            lightnings: Vec::new(),
            lightning_was_active: false,
            rain_breaches: std::collections::BTreeMap::new(),
            next_rain_breach: 0,
            rain_breach_rain: None,
            wetness: 0.0,
            puddles: 0.0,
            wetness_fixed: None,
            snow_cover: None,
            wet_settled: false,
            air_glow: 1.0,
            light_shafts: 0.0,
            under_land_light: None,
            floor_glow: None,
            wind: 0.5,
            season: 0.0,
            leaf_clearance: None,
            trodden: Default::default(),
            glow: [[-1.0, 0.0, 0.0, 1.0]; crate::mesh::GLOW_CHANNELS],
            texture_by_content: HashMap::default(),
            auto_textures: HashSet::default(),
            memory_budget: Default::default(),
            gpu_census: Default::default(),
            texture_sweep: false,
            texture_updates: Vec::new(),
            live_textures: HashSet::default(),
            torch: None,
            lamps: std::collections::BTreeMap::new(),
            next_lamp: 1,
            lamp_shadow_budget: 4,
            hierarchy: Default::default(),
            prefabs: HashMap::default(),
            prefab_instances: HashMap::default(),
            nav: Default::default(),
            shadows: Some(ShadowSettings::default()),
            shadow_cascade_refresh: DEFAULT_SHADOW_CASCADE_REFRESH,
            lamp_shadow_refresh: DEFAULT_LAMP_SHADOW_REFRESH,
            shadow_cache: true,
            ground_store: true,
            bloom: BloomSettings::default(),
            depth_of_field: None,
            motion_blur: None,
            painted: None,
            dazed: None,
            ripples: Default::default(),
            ambient_occlusion: Some(AmbientOcclusion::default()),
            weathering: Weathering::NONE,
            eye_adaptation: None,
            eye_adaptation_epoch: 0,
            eye_adaptation_stops: 0.0,
            materials_compiled: Default::default(),
            global_illumination: Some(GlobalIllumination::default()),
            voxel_terrain: None,
            ground_map: None,
            ground_map_view: None,
            ground_map_far: None,
            land_top: None,
            land_top_epoch: 0,
            ground_paint: [None, None, None],
            voxel_baseline_rev: 0,
            water: None,
            water_terrain_rev: 0,
            fluids: Default::default(),
            stream: None,
            water_level: None,
            water_depth: None,
            still_waters: Vec::new(),
            next_still_water: 0,
            wake_s: 0.0,
            physics: crate::physics::Physics::new(),
            driven: Default::default(),
            solids: crate::solids::Solids::default(),
            collider_box_solids: HashMap::default(),
            sim_clock: None,
            sim_tick: 0,
            sim_alpha: 1.0,
            sim_poses: HashMap::default(),
            buildings: HashMap::default(),
            element_states: Default::default(),
            falling: Vec::new(),
            rubble: Default::default(),
            ragdolls: Default::default(),
            rooms: crate::rooms::Rooms::new(),
            reflection_probes: Default::default(),
            decals: Default::default(),
            grading: Default::default(),
            crowds: Vec::new(),
            making_way: Default::default(),
            ssr: Some(Default::default()),
            entity_rooms: HashMap::default(),
            unseen: Default::default(),
            unseen_rev: 0,
            land_curve: None,
            widened: Vec::new(),
            shaped: Vec::new(),
            round: None,
            lands: Vec::new(),
            camera_land: None,
            next_land: 0,
            land_shade: None,
            zfight: Default::default(),
            floating: Default::default(),
            walk_through: Default::default(),
            jitter: Default::default(),
            verify: Default::default(),
            components: Default::default(),
            settings: Default::default(),
            env_overrides: Vec::new(),
            ground: Default::default(),
            cpu_meshes: Default::default(),
            entity_names: HashMap::default(),
            vsync: true,
            whats_new_button: true,
            game_changelog: None,
            shadow_contact: ContactSnapshot::default(),
            shadow_contact_epoch: 0,
            hitch_spans: Vec::new(),
            hitch_log: None,
            crash_reports: Some(PathBuf::from(".")),
            hitch_ms: 33.0,
            step_spans: crate::cpu_trace::Spans::default(),
            lod_members: HashMap::default(),
            level_copies: world_level_copies::LevelCopies::new(),
            packing: crate::parallel::Beside::new(),
            remeshed: Vec::new(),
            packed_ahead: HashMap::default(),
            lost_meshes: Vec::new(),
            residency_wait: 0,
            levels_coming: false,
            land_pending: false,
            bodies_behind: Vec::new(),
            residency_seen: Default::default(),
            lods_seen: Default::default(),
            screenshot_queue: Vec::new(),
            screenshots_written: Vec::new(),
            close_request: None,
            exit_requested: false,
            ready: false,
            collision: CollisionWorld::new(),
            space_by_name: HashMap::default(),
            next_space_id: 1,
            spawn_space: SpaceId::DEFAULT,
            live_space: SpaceId::DEFAULT,
            environment_spaces: HashSet::default(),
            portals: Vec::new(),
            next_portal_id: 1,
            portal_recursion: 3,
            portal_view_distance: None,
            portal_view_from: None,
            travel_prev: None,
            travel_gate: None,
            far_views: Vec::new(),
            screen_view: None,
            camera_feed: None,
            feed_textures: HashMap::default(),
            particles: ParticleWorld::default(),
            float_texts: Vec::new(),
            custom_materials: Default::default(),
            asteroid_look: None,
            anim_events: Vec::new(),
            labels_on_screen: 0,
            destruction_effects: true,
            audio: crate::audio::AudioScene::new(),
            auto_audio: Default::default(),
            ribbons: RibbonWorld::default(),
            fx_volumes: crate::fx_volumes::FxVolumes::default(),
            fx_liquids: crate::fx_liquids::FxLiquids::default(),
            local_fog: crate::local_fog::LocalFogs::default(),
            plumes: crate::plumes::Plumes::default(),
            interiors: Vec::new(),
            comets: crate::comets::Comets::default(),
            pieces: Vec::new(),
            drifts: Vec::new(),
            next_drift: 0,
            body_fx: crate::body_fx::BodyFxs::default(),
            fx_lines: crate::fx_lines::FxLines::default(),
            fx_player: crate::fx::FxPlayer::default(),
            quality: crate::quality::Quality::High,
            taa: true,
            render_scale: 1.0,
            min_render_scale: crate::quality::DEFAULT_MIN_RENDER_SCALE,
            occlusion_mode: OcclusionMode::Auto,
            occlusion_stats: OcclusionStats::default(),
            tone_map: ToneMap::default(),
            grass: 1.0,
            auto_tune: None,
            generation: 0,
        }
    }
}

/// Most touched entities kept between renderer syncs (see `World::touch`).
const TOUCHED_LIMIT: usize = 1 << 16;
/// Below this many instances to reassign, LOD assignment runs on the
/// calling thread instead of all cores.
const LOD_PARALLEL_PLACES: usize = 8192;
/// The near sun cascade every frame, the other two on alternate frames.
pub const DEFAULT_SHADOW_CASCADE_REFRESH: [u32; 3] = [1, 2, 2];
/// Each face of a lamp's shadow is drawn every third frame.
pub const DEFAULT_LAMP_SHADOW_REFRESH: u32 = 3;
/// From this many animated characters their clocks tick on the frame's
/// threads (a clock alone is a few nanoseconds).
const ANIM_PARALLEL_CLOCKS: usize = 512;
/// From this many characters their poses are sampled on the frame's
/// threads (one pose is tens of microseconds; waking threads costs a few).
pub(crate) const ANIM_PARALLEL_POSES: usize = 4;

impl World {
    pub fn new() -> Self {
        crate::parallel::ready();
        Self::default()
    }

    pub fn with_limits(mut self, limits: EngineLimits) -> Self {
        self.limits = limits;
        self
    }

    pub fn ribbons_mut(&mut self) -> &mut RibbonWorld {
        &mut self.ribbons
    }
    pub(crate) fn ribbon_frame(&self) -> Vec<crate::ribbons::RibbonSnapshot> {
        self.ribbons.snapshots()
    }

    /// Volumetric fire, smoke, mist, glow and heat shimmer
    /// ([`crate::FxVolume`]).
    pub fn fx_volumes_mut(&mut self) -> &mut crate::fx_volumes::FxVolumes {
        &mut self.fx_volumes
    }
    pub fn fx_volumes(&self) -> &crate::fx_volumes::FxVolumes {
        &self.fx_volumes
    }
    /// Liquid shapes: bodies of water made of blobs that melt together
    /// ([`crate::FxLiquid`]), shaded like the lakes.
    pub fn fx_liquids_mut(&mut self) -> &mut crate::fx_liquids::FxLiquids {
        &mut self.fx_liquids
    }
    pub fn fx_liquids(&self) -> &crate::fx_liquids::FxLiquids {
        &self.fx_liquids
    }
    /// Exhaust plumes of ships, rockets and thrusters ([`crate::Plume`]).
    pub fn plumes_mut(&mut self) -> &mut crate::plumes::Plumes {
        &mut self.plumes
    }
    pub fn plumes(&self) -> &crate::plumes::Plumes {
        &self.plumes
    }
    /// The clouds and tails of comets ([`crate::Comet`]).
    pub fn comets_mut(&mut self) -> &mut crate::comets::Comets {
        &mut self.comets
    }
    pub fn comets(&self) -> &crate::comets::Comets {
        &self.comets
    }
    /// Every burning plume where it stands in the world, with its space.
    /// One on a hidden entity is left out.
    pub(crate) fn plumes_shown(
        &self,
    ) -> impl Iterator<Item = (crate::plumes::PlumeId, crate::plumes::Plume, SpaceId)> + '_ {
        use crate::plumes::PlumeBase;
        self.plumes.drawn().filter_map(|(id, p, base)| {
            let (p, space) = match *base {
                PlumeBase::World(space) => (*p, space),
                PlumeBase::Entity(e) if self.is_unseen(e) => return None,
                PlumeBase::Entity(e) => (p.carried(self.matrix_of(e)?), self.space_of(e)),
            };
            p.validate().is_ok().then_some((id, p, space))
        })
    }
    /// Fog that sits in places: ground mist, haze in a hall, a fog bank
    /// ([`crate::LocalFog`]), lit by the sun, sky and lamps.
    pub fn local_fog_mut(&mut self) -> &mut crate::local_fog::LocalFogs {
        &mut self.local_fog
    }
    pub fn local_fog(&self) -> &crate::local_fog::LocalFogs {
        &self.local_fog
    }
    /// Looks that grow on animated bodies: frost, char, veins, holy light
    /// (see [`crate::body_fx`]).
    pub fn body_fx_mut(&mut self) -> &mut crate::body_fx::BodyFxs {
        &mut self.body_fx
    }
    pub fn body_fx(&self) -> &crate::body_fx::BodyFxs {
        &self.body_fx
    }
    /// Crisp glowing lines: halos, sigils, lattices, lightning (see
    /// [`crate::fx_lines`]).
    pub fn fx_lines_mut(&mut self) -> &mut crate::fx_lines::FxLines {
        &mut self.fx_lines
    }
    pub fn fx_lines(&self) -> &crate::fx_lines::FxLines {
        &self.fx_lines
    }

    pub fn particles_mut(&mut self) -> &mut ParticleWorld {
        &mut self.particles
    }
    pub(crate) fn particles_frame(&mut self) -> (Vec<crate::particles::ParticleCommand>, f32, f32) {
        self.particles.drain()
    }

    pub fn camera(&self) -> &Camera {
        &self.camera
    }

    pub fn light(&self) -> &Light {
        &self.light
    }

    pub fn clear_color(&self) -> Color {
        self.clear_color
    }

    pub fn set_camera_lens(&mut self, fov_y_degrees: f32, near: f32) {
        self.camera = self
            .camera
            .clone()
            .with_lens(fov_y_degrees, near, self.view_distance);
    }

    pub fn set_sun_color(&mut self, color: Vec3) {
        self.light.color = color;
    }

    pub fn limits(&self) -> &EngineLimits {
        &self.limits
    }

    #[track_caller]
    fn bump_render_epoch(&mut self) {
        self.render_bump_site = Some(std::panic::Location::caller());
        self.scene_epoch += 1;
        // The renderer builds everything again: what it would add or remove
        // one by one is in that.
        self.spawned.clear();
        self.fresh.clear();
        self.despawned.clear();
        self.render_epoch = self
            .render_epoch
            .checked_add(1)
            .expect("world render epoch overflow");
    }

    fn bump_resource_epoch(&mut self) {
        self.resource_epoch = self
            .resource_epoch
            .checked_add(1)
            .expect("world resource epoch overflow");
    }

    pub(crate) fn render_epoch(&self) -> u64 {
        self.render_epoch
    }

    pub(crate) fn instance_epoch(&self) -> u64 {
        self.instance_epoch
    }

    /// Notes that entity `id` moved or its instance list changed, and
    /// nothing that decides how or whether it is drawn (see `touched`).
    fn touch(&mut self, id: EntityId) {
        self.scene_epoch += 1;
        if !self.lod_members.contains_key(&id) {
            self.ground.mark_dirty(id);
        }
        // A world no renderer reads (tests, tools) must not pile them up:
        // past a bound, a full resync is cheaper anyway.
        if self.touched.len() >= TOUCHED_LIMIT {
            self.touched.clear();
            self.bump_render_epoch();
            return;
        }
        self.touched.push(id);
    }

    /// The entities touched since the last call (see `touched`).
    pub(crate) fn take_touched(&mut self) -> Vec<EntityId> {
        std::mem::take(&mut self.touched)
    }

    /// Notes a mesh just spawned (see `spawned`).
    #[track_caller]
    pub(super) fn spawned_member(&mut self, id: EntityId) {
        self.ground.mark_dirty(id);
        if self.spawned.len() >= TOUCHED_LIMIT {
            self.bump_render_epoch();
            return;
        }
        self.scene_epoch += 1;
        self.spawned.push(id);
        self.fresh.insert(id);
    }

    /// Notes a mesh just despawned (see `despawned`).
    #[track_caller]
    pub(super) fn despawned_member(&mut self, id: EntityId, prototype: Option<EntityId>) {
        if self.despawned.len() >= TOUCHED_LIMIT {
            self.bump_render_epoch();
            return;
        }
        self.scene_epoch += 1;
        self.fresh.remove(&id);
        self.despawned.push(Departure { id, prototype });
    }

    /// Something that decides how entity `id` is drawn changed (its
    /// texture, material, whether it casts a shadow): nothing to do if the
    /// renderer has not seen it yet, else everything is synced again.
    #[track_caller]
    pub(super) fn redraw(&mut self, id: EntityId) {
        self.scene_epoch += 1;
        if !self.fresh.contains(&id) {
            self.bump_render_epoch();
        }
    }

    /// The pictures of the meshes spawned since the renderer last took
    /// them ([`Self::take_members`]). Only these can show a picture no
    /// thing showed before without the render epoch moving: giving an
    /// older thing another picture moves it ([`Self::replace_albedo`]).
    pub(crate) fn fresh_albedos(&self) -> impl Iterator<Item = TextureId> + '_ {
        self.spawned
            .iter()
            .filter_map(|id| self.entities.get(id)?.albedo)
    }

    /// Whether this frame already brought a picture the graphics card does
    /// not hold yet. A picture and its maps cost a few milliseconds there
    /// (smaller copies are drawn, all of it is packed), so whoever hands
    /// over scenery during play leaves the rest for the next frame once this
    /// is true ([`PreparedTown`](crate::settlement::draw::PreparedTown) does).
    /// Never under a loading screen, where frames may be long.
    pub fn picture_budget_spent(&self) -> bool {
        self.next_texture_id > self.texture_ids_synced && !self.loading_shown()
    }

    /// The meshes spawned and despawned since the last call, for the
    /// renderer. An id may be in both (spawned, then despawned).
    pub(crate) fn take_members(&mut self) -> (Vec<EntityId>, Vec<Departure>) {
        self.texture_ids_synced = self.next_texture_id;
        self.fresh.clear();
        (
            std::mem::take(&mut self.spawned),
            std::mem::take(&mut self.despawned),
        )
    }
}

/// One timed slice of a frame, kept until the hitch log prints or discards it.
#[derive(Clone, Debug)]
pub struct HitchSpan {
    pub name: String,
    pub ms: f32,
    pub detail: String,
}

/// Per-frame timing and input passed to the update closure.
#[derive(Clone, Debug)]
pub struct Frame {
    pub dt: f32,
    pub time: f32,
    /// Smoothed frames per second (updated about twice a second). In a
    /// verify run it is the fixed step's rate (60), so a frame rate drawn on
    /// the screen is the same in every run.
    pub fps: f32,
    pub width: u32,
    pub height: u32,
    pub aspect: f32,
    /// True only on the first update after the window is ready.
    pub first: bool,
    /// Keys held this frame (cleared while UI wants keyboard/pointer).
    pub input: Input,
    /// Immediate-mode UI (modals, buttons, images).
    pub ui: UiFrame,
    /// Fixed simulation steps due this frame (see [`World::set_sim_rate`]).
    pub sim: crate::sim::SimSteps,
}

#[cfg(test)]
mod bloom_tests {
    use super::*;

    #[test]
    fn bloom_settings_reject_invalid_values() {
        assert!(BloomSettings::default().with_threshold(f32::NAN).is_err());
        assert!(BloomSettings::default().with_soft_knee(1.1).is_err());
        assert!(BloomSettings::default().with_intensity(-0.01).is_err());
        assert!(BloomSettings::default().with_exposure(0.0).is_err());
    }

    #[test]
    fn content_hash_tells_maps_apart() {
        let a = vec![7u8; 1 << 20];
        let mut b = a.clone();
        assert_eq!(content_hash(&a), content_hash(&b));
        b[123_457] = 8;
        assert_ne!(content_hash(&a), content_hash(&b));
        assert_ne!(content_hash(&a[..1000]), content_hash(&a[..1001]));
    }

    #[test]
    fn bloom_can_be_explicitly_disabled() {
        let settings = BloomSettings::disabled();
        assert!(!settings.enabled());
        assert_eq!(settings.intensity(), BloomSettings::default().intensity());
    }
}

#[cfg(test)]
mod vsync_tests {
    use super::*;

    #[test]
    fn vsync_defaults_on_and_tracks_the_preference() {
        let mut world = World::default();
        assert!(world.vsync(), "engine default must be synchronized");
        world.set_vsync(false);
        assert!(!world.vsync());
        world.set_vsync(true);
        assert!(world.vsync());
    }
}

/// Meshes the occlusion pass tested in a frame and how many were hidden.
/// The answer comes back from the GPU a frame or two late.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OcclusionStats {
    /// Structural GPU work in the previous rendered frame.
    pub rebuilds: crate::rebuilds::Rebuilds,
    pub tested: u32,
    pub hidden: u32,
    /// Doorways (portals) in the main view, and how many did not draw
    /// their far side because something hid the opening.
    pub doorways: u32,
    pub doorways_hidden: u32,
    /// Doorways (at any depth) that showed nothing beyond them because too
    /// many doorways were in view for the frame's budget of views.
    pub doorways_over_budget: u32,
    /// Views through a doorway or rift into another space that drew that
    /// space's particles this frame.
    pub doorway_particle_views: u32,
}

/// When occlusion culling runs ([`World::set_occlusion_mode`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OcclusionMode {
    /// Never.
    Off,
    /// Every frame.
    On,
    /// Where it pays: tried whenever enough meshes are in view, kept while
    /// it hides a good share of them.
    #[default]
    Auto,
}

/// `ENGINE_OCCLUSION=0|1|auto` overrides [`World::set_occlusion_mode`].
fn occlusion_env() -> Option<OcclusionMode> {
    static ENV: std::sync::OnceLock<Option<OcclusionMode>> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| match crate::env::text("ENGINE_OCCLUSION").as_deref() {
        Some("0") => Some(OcclusionMode::Off),
        Some("1") => Some(OcclusionMode::On),
        Some("auto") => Some(OcclusionMode::Auto),
        Some(other) => panic!("ENGINE_OCCLUSION must be 0, 1 or auto, got {other:?}"),
        None => None,
    })
}
