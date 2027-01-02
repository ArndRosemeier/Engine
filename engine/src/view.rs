//! The view: one frame's camera and settings, copied out of the world once.
//!
//! The drawing code reads these from the [`View`], never from the
//! [`World`], so a frame is drawn with one set of settings from its first
//! pass to its last, and the drawing code names what it needs. A getter has
//! the name of the world's own, and its value is the world's at the moment
//! the view was taken ([`World::view`], once a frame, before the renderer
//! takes the world's changes).
//!
//! What belongs here: values without an argument that are cheap to copy.
//! Tables (the sky-view table, the land's top, the contact shadows' fields)
//! are shared by reference. What depends on an entity or a space is not a
//! setting and stays out.

use crate::atmosphere::{Atmosphere, AtmosphereLight};
use crate::camera::Camera;
use crate::clouds::VolumetricClouds;
use crate::color::Color;
use crate::contact::ContactSnapshot;
use crate::grading::ColorGrade;
use crate::ground_map::LandTop;
use crate::land_curve::LandCurve;
use crate::land_shade::LandShade;
use crate::lens::{DepthOfField, MotionBlur, Painted};
use crate::mesh::GLOW_CHANNELS;
use crate::portal::SpaceId;
use crate::reflections::ScreenSpaceReflections;
use crate::round::Round;
use crate::sky::{MoonSpec, PhysicalSky, MAX_MOONS};
use crate::snow_cover::SnowCover;
use crate::space::RenderOrigin;
use crate::space_sky::SpaceSky;
use crate::world::{
    AmbientOcclusion, BloomSettings, EyeAdaptation, GlobalIllumination, Haze, Light, OcclusionMode,
    ShadowSettings, Sky, ToneMap, TorchLight, Weathering, World,
};
use glam::Vec3;
use std::sync::Arc;

/// The strongest storm flash at one moment, as the sky shader needs it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Flash {
    pub(crate) position: Vec3,
    /// Its intensity times where it is in its flicker.
    pub(crate) strength: f32,
    pub(crate) color: Vec3,
    pub(crate) spread_rad: f32,
}

impl Flash {
    /// Uniform data `(lightning, lightning_color)` for the sky shader, as
    /// seen from `eye`; without a flash the values that draw none.
    pub(crate) fn uniform(flash: Option<Self>, eye: Vec3) -> ([f32; 4], [f32; 4]) {
        let Some(f) = flash else {
            return ([0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.58]);
        };
        let dir = (f.position - eye).normalize_or(Vec3::Y);
        (
            [dir.x, dir.y, dir.z, f.strength],
            [f.color.x, f.color.y, f.color.z, f.spread_rad],
        )
    }
}

/// A screen view as one frame draws it (`World::set_screen_view`).
#[derive(Clone, Debug)]
pub(crate) struct ScreenViewFrame {
    /// The space shown.
    pub space: SpaceId,
    /// Its rectangle in shares of the window.
    pub rect: [f32; 4],
    /// The glued opening in the live space.
    pub opening: crate::world::EntityId,
}

/// One frame's camera and settings (see the module's text).
#[derive(Clone, Debug)]
pub(crate) struct View {
    camera: Camera,
    scene_camera: Camera,
    /// The screen view, once glued this frame.
    screen_view: Option<ScreenViewFrame>,
    camera_feed: Option<crate::world::CameraFeed>,
    light: Light,
    time: f32,
    living_in: SpaceId,
    render_origin: RenderOrigin,
    clear_color: Color,
    render_scale: f32,
    taa: bool,
    vsync: bool,
    texture_mip_drop: u8,
    grass_scale: f32,
    lod_bias: f32,
    occlusion_mode: OcclusionMode,
    portal_recursion: u8,
    portal_view_distance: Option<f32>,
    portal_view_from: Option<Vec3>,

    sky: Option<Sky>,
    physical_sky: Option<PhysicalSky>,
    moons: [MoonSpec; MAX_MOONS],
    moon_count: usize,
    volumetric_clouds: Option<VolumetricClouds>,
    atmosphere: Option<Atmosphere>,
    atmosphere_light: Option<Arc<AtmosphereLight>>,
    atmosphere_haze: Option<[[f32; 4]; 5]>,
    atmosphere_sky_light: Option<([Vec3; 4], f32)>,
    flash: Option<Flash>,
    globe: Option<crate::globe::tree::GlobeFrame>,
    riding: crate::render::gi::Riding,
    space_sky: Option<Arc<SpaceSky>>,
    space_dome: Option<([Vec3; 3], f32)>,
    land_curve: Option<LandCurve>,
    round: Option<Round>,
    lands: crate::lands::LandsRaw,
    /// The fog that stands in banks.
    fog_banks: crate::local_fog::BanksRaw,
    /// Those that moved since the last frame.
    land_moves: Vec<crate::lands::LandMove>,
    land_shade: Option<LandShade>,

    wind: f32,
    season: f32,
    leaf_clearance: Option<(Vec3, f32)>,
    trodden: crate::trodden::TroddenRaw,
    wetness: f32,
    puddles: f32,
    rain_now: f32,
    snow_cover: Option<SnowCover>,
    weathering: Weathering,
    glow_table: [[f32; 4]; GLOW_CHANNELS],
    torch: Option<TorchLight>,
    air_scatter: f32,
    shaft_scatter: f32,
    under_land_light: Option<crate::lamps::UnderLandLight>,
    floor_glow: Option<crate::lamps::FloorGlow>,
    lamps_light_the_air: bool,

    screen_haze: Option<Haze>,
    screen_grade: ColorGrade,
    bloom: BloomSettings,
    tone_map: ToneMap,
    eye_adaptation: Option<EyeAdaptation>,
    eye_adaptation_epoch: u64,
    depth_of_field: Option<DepthOfField>,
    motion_blur: Option<MotionBlur>,
    painted: Option<Painted>,
    dazed: Option<crate::lens::Dazed>,
    /// The rings of bent space that run now.
    ripples: crate::ripples::RipplesRaw,
    ambient_occlusion: Option<AmbientOcclusion>,
    global_illumination: Option<GlobalIllumination>,
    screen_space_reflections: Option<ScreenSpaceReflections>,

    shadows: Option<ShadowSettings>,
    shadow_cache: bool,
    ground_store: bool,
    shadow_cascade_refresh: [u32; 3],
    shadow_contact: ContactSnapshot,
    shadow_contact_epoch: u64,
    lamp_shadow_budget: usize,
    lamp_shadow_refresh: u32,
    land_top: Option<Arc<LandTop>>,
    land_top_epoch: u64,
    /// [`World::set_debug_shading`] flags.
    debug_shading: u32,
}

impl World {
    /// This frame's camera and settings, for the drawing code. Taken once a
    /// frame, after the game's update and the engine's own ticks.
    pub(crate) fn view(&self) -> View {
        let mut moons = [MoonSpec::default(); MAX_MOONS];
        let set = self.moons();
        moons[..set.len()].copy_from_slice(set);
        View {
            camera: self.camera().clone(),
            scene_camera: self.to_the_globes_edge(self.main_scene_camera()),
            screen_view: self.screen_view_frame(),
            camera_feed: self.camera_feed(),
            light: self.light().clone(),
            time: self.time(),
            living_in: self.living_in(),
            render_origin: self.render_origin(),
            clear_color: if self.space_sky().is_some() || self.globe().is_some() {
                Color::BLACK
            } else {
                self.clear_color()
            },
            render_scale: self.render_scale(),
            taa: self.taa(),
            vsync: self.vsync(),
            texture_mip_drop: self.texture_mip_drop(),
            grass_scale: self.grass_scale(),
            lod_bias: self.lod_bias(),
            occlusion_mode: if self.land_curve().is_some() {
                // The depth pyramid is of bent land, the boxes it is asked
                // about are of the flat one.
                OcclusionMode::Off
            } else {
                self.occlusion_mode()
            },
            land_curve: self.land_curve(),
            round: self.round(),
            lands: match self.living_in() {
                SpaceId::DEFAULT => crate::lands::raw(self.placed_lands(), self.camera().eye()),
                _ => crate::lands::raw(&[], Vec3::ZERO),
            },
            fog_banks: crate::local_fog::banks_raw(
                self.local_fog().drawn().map(|(_, f, _)| f),
                self.time(),
            ),
            land_moves: match self.living_in() {
                SpaceId::DEFAULT => {
                    let mut moves = crate::lands::moves(self.placed_lands(), self.camera().eye());
                    moves.extend(self.globe_move());
                    moves
                }
                _ => Vec::new(),
            },
            land_shade: self.land_shade().cloned(),
            portal_recursion: self.portal_recursion(),
            portal_view_distance: self.portal_view_distance(),
            portal_view_from: self.portal_view_from(),

            sky: self.sky(),
            physical_sky: self.physical_sky(),
            moons,
            moon_count: set.len(),
            volumetric_clouds: self
                .volumetric_clouds()
                .filter(|_| !self.globe_has_clouds()),
            atmosphere: self.atmosphere(),
            atmosphere_light: self.atmosphere_light_shared(),
            atmosphere_haze: self.atmosphere_haze(),
            atmosphere_sky_light: self.atmosphere_sky_light(),
            flash: self.strongest_flash(),
            globe: self.globe_frame(),
            riding: self.light_rides(),
            space_sky: self.space_sky_shared(),
            space_dome: self.space_dome(),

            wind: self.wind(),
            season: self.season(),
            leaf_clearance: self.leaf_clearance(),
            trodden: self.trodden_raw(),
            wetness: self.wetness(),
            puddles: self.puddles(),
            rain_now: self.rain_now(),
            snow_cover: self.snow_cover(),
            weathering: self.weathering(),
            glow_table: self.glow_table(),
            torch: self.torch(),
            air_scatter: self.air_scatter(),
            shaft_scatter: self.shaft_scatter(),
            under_land_light: self.under_land_light(),
            floor_glow: self.floor_glow(),
            lamps_light_the_air: self.lamps_light_the_air(),

            screen_haze: self.screen_haze(),
            screen_grade: self.screen_grade(),
            bloom: self.bloom(),
            tone_map: self.tone_map(),
            eye_adaptation: self.eye_adaptation(),
            eye_adaptation_epoch: self.eye_adaptation_epoch(),
            depth_of_field: self.depth_of_field(),
            motion_blur: self.motion_blur(),
            painted: self.painted(),
            dazed: self.dazed(),
            ripples: self.ripples_raw(),
            ambient_occlusion: self.ambient_occlusion(),
            global_illumination: self.global_illumination(),
            screen_space_reflections: self.screen_space_reflections(),

            shadows: self.shadows(),
            shadow_cache: self.shadow_cache(),
            ground_store: self.ground_store(),
            shadow_cascade_refresh: self.shadow_cascade_refresh(),
            shadow_contact: self.shadow_contact().clone(),
            shadow_contact_epoch: self.shadow_contact_epoch(),
            lamp_shadow_budget: self.lamp_shadow_budget(),
            lamp_shadow_refresh: self.lamp_shadow_refresh(),
            land_top: self.land_top().cloned(),
            land_top_epoch: self.land_top_epoch(),
            debug_shading: self.debug_shading,
        }
    }
}

impl View {
    /// The lands that moved since the last frame, those nearest first.
    pub(crate) fn land_moves(&self) -> &[crate::lands::LandMove] {
        &self.land_moves
    }

    /// A shadow too large for the shadow maps.
    pub(crate) fn land_shade(&self) -> Option<&LandShade> {
        self.land_shade.as_ref()
    }
}

/// Getters that hand out a copy.
macro_rules! copies {
    ($($(#[$doc:meta])* $name:ident: $ty:ty,)*) => {
        impl View {
            $($(#[$doc])* pub(crate) fn $name(&self) -> $ty {
                self.$name
            })*
        }
    };
}

copies! {
    time: f32,
    /// The space the camera is in.
    living_in: SpaceId,
    render_origin: RenderOrigin,
    clear_color: Color,
    render_scale: f32,
    taa: bool,
    vsync: bool,
    /// Mip levels to leave off scalable textures while memory is tight.
    texture_mip_drop: u8,
    grass_scale: f32,
    lod_bias: f32,
    /// The game's choice, or `ENGINE_OCCLUSION` when set.
    occlusion_mode: OcclusionMode,
    portal_recursion: u8,
    /// How near an opening's far side is drawn ([`World::set_portal_view_distance`]).
    portal_view_distance: Option<f32>,
    /// Where that is measured from in the live view; `None`: the camera.
    portal_view_from: Option<Vec3>,
    sky: Option<Sky>,
    physical_sky: Option<PhysicalSky>,
    volumetric_clouds: Option<VolumetricClouds>,
    atmosphere: Option<Atmosphere>,
    /// Sun, sky and ground terms of the haze under the physical atmosphere.
    atmosphere_haze: Option<[[f32; 4]; 5]>,
    /// Sky light up, at the horizon, down and to the sun's side, and how
    /// much day there is.
    atmosphere_sky_light: Option<([Vec3; 4], f32)>,
    /// The light planets throw (up, level, down) and how much it replaces
    /// the sky's.
    space_dome: Option<([Vec3; 3], f32)>,
    /// How the land curves.
    land_curve: Option<LandCurve>,
    /// The round place everything stands on.
    round: Option<Round>,
    /// The lands set down in the world, for the shaders.
    lands: crate::lands::LandsRaw,
    /// The fog that stands in banks, for what is drawn over it.
    fog_banks: crate::local_fog::BanksRaw,
    wind: f32,
    season: f32,
    leaf_clearance: Option<(Vec3, f32)>,
    trodden: crate::trodden::TroddenRaw,
    wetness: f32,
    puddles: f32,
    /// How hard it rains now (0..1).
    rain_now: f32,
    snow_cover: Option<SnowCover>,
    weathering: Weathering,
    glow_table: [[f32; 4]; GLOW_CHANNELS],
    torch: Option<TorchLight>,
    air_scatter: f32,
    shaft_scatter: f32,
    under_land_light: Option<crate::lamps::UnderLandLight>,
    floor_glow: Option<crate::lamps::FloorGlow>,
    lamps_light_the_air: bool,
    /// The haze after colour grading zones.
    screen_haze: Option<Haze>,
    /// The colour grade after grading zones.
    screen_grade: ColorGrade,
    bloom: BloomSettings,
    tone_map: ToneMap,
    eye_adaptation: Option<EyeAdaptation>,
    eye_adaptation_epoch: u64,
    /// The game's choice, or `ENGINE_DOF` when set.
    depth_of_field: Option<DepthOfField>,
    /// The game's choice, or `ENGINE_MOTION_BLUR` when set.
    motion_blur: Option<MotionBlur>,
    painted: Option<Painted>,
    dazed: Option<crate::lens::Dazed>,
    /// The rings of bent space that run now.
    ripples: crate::ripples::RipplesRaw,
    ambient_occlusion: Option<AmbientOcclusion>,
    global_illumination: Option<GlobalIllumination>,
    screen_space_reflections: Option<ScreenSpaceReflections>,
    shadows: Option<ShadowSettings>,
    shadow_cache: bool,
    ground_store: bool,
    shadow_cascade_refresh: [u32; 3],
    shadow_contact_epoch: u64,
    lamp_shadow_budget: usize,
    lamp_shadow_refresh: u32,
    land_top_epoch: u64,
    debug_shading: u32,
}

impl View {
    /// The game's camera.
    pub(crate) fn camera(&self) -> &Camera {
        &self.camera
    }

    /// The camera the scene is drawn from: the game's, or the far side's
    /// when the eye stands in a portal.
    pub(crate) fn scene_camera(&self) -> &Camera {
        &self.scene_camera
    }

    /// The screen view this frame.
    pub(crate) fn screen_view(&self) -> Option<&ScreenViewFrame> {
        self.screen_view.as_ref()
    }

    /// The camera whose live picture goes into a texture.
    pub(crate) fn camera_feed(&self) -> Option<&crate::world::CameraFeed> {
        self.camera_feed.as_ref()
    }

    pub(crate) fn light(&self) -> &Light {
        &self.light
    }

    pub(crate) fn moons(&self) -> &[MoonSpec] {
        &self.moons[..self.moon_count]
    }

    /// Open space behind the scene.
    /// What the camera's room stands on.
    pub(crate) fn riding(&self) -> crate::render::gi::Riding {
        self.riding
    }

    pub(crate) fn globe(&self) -> Option<&crate::globe::tree::GlobeFrame> {
        self.globe.as_ref()
    }

    pub(crate) fn space_sky(&self) -> Option<&Arc<SpaceSky>> {
        self.space_sky.as_ref()
    }

    /// Whether anything is drawn behind the scene.
    pub(crate) fn has_backdrop(&self) -> bool {
        self.sky.is_some() || self.space_sky.is_some() || self.globe.is_some()
    }

    pub(crate) fn atmosphere_light(&self) -> Option<&AtmosphereLight> {
        self.atmosphere_light.as_deref()
    }

    /// Uniform data `(lightning, lightning_color)` for the sky shader, for
    /// the strongest flash as seen from `eye`.
    pub(crate) fn lightning_uniform(&self, eye: Vec3) -> ([f32; 4], [f32; 4]) {
        Flash::uniform(self.flash, eye)
    }

    pub(crate) fn shadow_contact(&self) -> &ContactSnapshot {
        &self.shadow_contact
    }

    pub(crate) fn land_top(&self) -> Option<&Arc<LandTop>> {
        self.land_top.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_view_holds_the_settings_of_the_moment_it_was_taken() {
        let mut world = World::new();
        world.look_orbit(Vec3::new(1.0, 2.0, 3.0), 8.0, 30.0, 20.0);
        world.set_physical_sky(Some(PhysicalSky::at_hour(15.0)));
        world
            .set_moons(vec![MoonSpec::default(), MoonSpec::default()])
            .unwrap();
        world.tick_sky();
        let vw = world.view();
        assert_eq!(vw.camera().eye(), world.camera().eye());
        assert_eq!(vw.scene_camera().eye(), world.main_scene_camera().eye());
        assert_eq!(vw.light().direction, world.light().direction);
        assert_eq!(vw.sky(), world.sky());
        assert_eq!(vw.physical_sky(), world.physical_sky());
        assert_eq!(vw.moons(), world.moons());
        assert_eq!(vw.screen_grade(), world.screen_grade());
        assert_eq!(vw.living_in(), world.living_in());
        // No storm: the values that draw no flash.
        assert_eq!(vw.lightning_uniform(Vec3::ZERO).0[3], 0.0);

        // What the game changes afterwards belongs to the next frame.
        let (eye, hour) = (vw.camera().eye(), vw.physical_sky());
        world.look_orbit(Vec3::ZERO, 20.0, 200.0, 5.0);
        world.set_physical_sky(Some(PhysicalSky::at_hour(3.0)));
        world.set_wetness(Some(1.0)).unwrap();
        assert_eq!(vw.camera().eye(), eye);
        assert_eq!(vw.physical_sky(), hour);
        assert_eq!(vw.wetness(), 0.0);
        assert_eq!(world.view().wetness(), 1.0);
    }
}
