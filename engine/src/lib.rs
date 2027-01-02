//! A procedural 3D engine built on wgpu.
//!
//! You write one closure that runs every frame; [`Engine::run`] owns the
//! window, the GPU and the loop. Import [`prelude`] for everyday work; power
//! users can open [`advanced`].
//!
//! ```no_run
//! use engine::prelude::*;
//!
//! fn main() -> EngineResult<()> {
//!     let mut camera = FlyCamera::new((0.0, 3.0, -12.0), 0.0, -8.0);
//!     Engine::run("hello", move |world, frame| {
//!         if frame.first {
//!             world.spawn(Shape::box_at((0.0, -0.05, 0.0), (60.0, 0.1, 60.0), rgb(90, 120, 70))?);
//!             world.set_physical_sky(Some(PhysicalSky::at_hour(15.0)));
//!             let places = Scatter::new(1).rect(-25.0, 5.0, 25.0, 30.0).spacing(8.0).places()?;
//!             world.spawn_lod_at(tree_model(TreeSpecies::Birch, 0)?.lod_levels(), &places)?;
//!         }
//!         camera.update(world, frame);
//!         Ok(())
//!     })
//! }
//! ```
//!
//! Where to look next:
//!
//! - [`world::World`]: the scene and every setting (camera, sky, lights, LOD,
//!   quality, terrain, portals).
//! - [`mesh::Mesh`] and [`mesh::Shape`]: build geometry; [`model::Model`] loads glTF.
//! - Generators: [`vegetation`], [`rocks`], [`texgen`], [`scatter`],
//!   [`proc_terrain`], [`landscape`], [`voxel_terrain`].
//! - [`quality`]: presets and the frame-rate auto-tuner.
//! - [`fly::FlyCamera`], [`input::Input`], [`ui`], [`audio`], [`collision`].
//! - [`version`]: the engine version (`CHANGELOG.md`) and the "What's new" button.
//! - [`behind`]: find faces one sees from behind, where they are not drawn.
//! - [`inside_out`]: find closed bodies whose faces look inwards.
//! - [`turned_over`]: find open strips and sheets drawn from the wrong side.
//! - [`floating`]: find things that hang in the air (`ENGINE_FLOATING=1`).
//! - [`walk_through`]: find things that look solid and stop nobody
//!   (`ENGINE_WALK_THROUGH=1`).
//! - [`jitter`]: find bodies that jump or shake as they move (`ENGINE_JITTER=1`).
//! - [`zfight`]: find flickering, overlapping faces (`ENGINE_ZFIGHT=1`).
//!
//! Coordinates are metres with Y up; yaw is in degrees, 0 facing +Z.

/// A line for whoever watches the program run: on a page, the console.
#[cfg(target_arch = "wasm32")]
macro_rules! eprintln {
    ($($line:tt)*) => { crate::platform::web::log(&format!($($line)*)) };
}

pub mod advanced;
pub mod anim;
mod anim_change;
pub mod anim_eyes;
pub mod anim_fall;
pub(crate) mod anim_footing;
pub mod anim_graph;
pub mod anim_ik;
pub mod anim_layers;
pub mod anim_life;
mod anim_life_rig;
pub mod anim_moves;
pub mod architecture;
pub mod asteroid;
pub mod atmosphere;
pub mod audio;
pub mod behind;
pub mod body_fx;
pub mod brush;
pub mod building;
mod buried;
pub mod camera;
pub mod canvas;
pub mod cats;
pub mod census;
pub(crate) mod changed_texels;
pub mod chunk_stream;
pub mod city;
pub mod cloth;
pub mod clouds;
pub mod collision;
pub mod color;
pub mod comets;
#[cfg(not(target_arch = "wasm32"))]
mod console_relay;
pub mod contact;
mod cpu_trace;
mod craters;
pub mod critters;
pub mod crowd;
mod crowd_way;
pub mod custom_material;
pub mod debris;
pub mod decals;
pub mod dress;
pub mod drift;
pub mod effects;
pub mod env;
pub mod error;
pub mod fast_map;
pub mod floating;
pub mod fluid;
pub mod fly;
pub mod fracture;
mod frame_clock;
pub mod free_look;
pub mod fx;
pub mod fx_lines;
pub mod fx_liquids;
pub mod fx_roots;
pub mod fx_volumes;
pub mod globe;
pub mod gpu_field;
pub mod gpu_info;
pub mod grading;
pub mod ground_map;
pub mod ground_paint;
pub(crate) mod ground_probe;
pub mod herd;
pub mod hierarchy;
pub mod hud;
pub mod input;
pub mod inside_out;
pub mod interior;
pub mod jitter;
pub mod labels;
pub mod lamps;
pub mod landform;
pub mod landscape;
pub mod lens;
pub mod lettering;
pub mod light_jumps;
pub mod limits;
pub mod living_lights;
pub mod loading_screen;
pub mod local_fog;
pub mod lod;
pub mod masonry;
pub mod memory_budget;
pub mod mesh;
pub mod minerals;
pub mod model;
pub mod parallel;
pub mod particles;
pub mod physics;
pub mod pieces;
pub mod place;
pub mod platform;
pub mod played_pointer;
pub mod plumes;
pub mod portal;
pub mod prefab;
pub mod prelude;
pub mod proc;
pub mod proc_terrain;
pub mod props;
pub mod quality;
pub mod ragdoll;
pub mod rebuilds;
pub mod reflections;
pub mod ribbons;
pub mod turned_over;
pub use engine_procgen::{angle, ease, flat, rng, srgb};
pub mod gas_giant;
pub mod land_curve;
pub mod land_shade;
pub mod lands;
pub mod nebula;
mod planet_picture;
mod rings;
pub mod ripples;
pub mod rocks;
pub mod rooms;
pub mod round;
pub mod scatter;
pub mod scene_changes;
pub mod screenshot;
pub mod settings;
pub mod settlement;
pub mod shared;
pub mod ship;
pub mod sim;
pub mod sky;
pub mod snow_cover;
pub mod solids;
pub mod space;
pub mod space_anchor;
pub mod space_sky;
pub mod star_field;
pub mod star_system;
pub mod surface;
pub mod surface_terrain;
pub mod terrain;
mod texel_pack;
pub mod texgen;
pub mod texture;
pub mod townsfolk;
pub mod trodden;
pub mod walk_surface;
pub mod walk_through;
pub mod walls;

pub mod stream;
pub mod tree;
pub mod ui;
mod ui_shader;
pub use ui_shader::{UiPicture, UiShader};
pub mod ui_skin;
pub mod vegetation;
pub mod vehicle;
pub mod version;
pub mod vfx;
pub mod voxel_terrain;
pub mod water;
pub mod water_mesh;
pub mod world;
pub mod zfight;

/// The agent guide's code blocks are compiled as doc tests, so the guide
/// cannot drift from the API.
#[cfg(doctest)]
#[doc = include_str!("../../AGENTS.md")]
pub struct AgentsGuide;

/// The same for the page that shows what the engine can do and what it costs.
#[cfg(doctest)]
#[doc = include_str!("../../docs/WHAT_ENGINE_CAN_DO.md")]
pub struct WhatEngineCanDo;

pub(crate) mod app;
pub(crate) mod crash_report;
pub(crate) mod draw_thread;
pub(crate) mod gpu_lost;
pub(crate) mod marching_cubes;
pub(crate) mod render;
pub(crate) mod scene;
pub(crate) mod spare;
pub(crate) mod spill;
pub(crate) mod thread_panic;
pub(crate) mod ui_backend;
pub(crate) mod verify;
pub(crate) mod view;
pub(crate) mod volume;

#[cfg(test)]
mod tint_proof;

pub use anim::{
    AnimatedModel, AnimationAction, AnimationClip, AnimationProfile, Animator, FootIk, Locomotion,
    PoseScratch,
};
pub use anim_eyes::{EyeReport, Eyes};
pub use anim_graph::{AnimEvent, AnimGraph, AnimState, BlendSpace, Overlay, When};
pub use anim_ik::{Aim, Hand, HandIk, HandTarget, LookAt};
pub use anim_layers::{LayerBlend, LayerMask, LayerPlay};
pub use anim_life::{BodyPlan, LifeRig, Liveliness};
pub use anim_moves::{ArmPosture, Move, Posture};
pub use audio::{
    Acoustics, Audio, AudioScene, Bus, ClipId, LiveSound, MicState, Microphone, MusicLayer,
    MusicTrack, Play, PlaySound, Reverb, Sound, SoundId, SoundStream, Stock, StreamClock, VoiceId,
};
pub use body_fx::{BodyFx, BodyFxId, BodyFxs, BodyLook, MAX_BODY_FX};
pub use camera::Camera;
pub use chunk_stream::{ChunkBuilder, ChunkPayload, ChunkStream};
pub use collision::{
    ActorBody, ActorMove, ColliderId, ColliderLayer, ColliderShape, CollisionWorld, StaticCollider,
};
pub use color::{rgb, rgba, Color};
pub use comets::{Comet, CometId, Comets, MAX_COMETS};
pub use contact::{ContactGrid, ContactSnapshot};
pub use custom_material::{CustomMaterial, CustomMaterialId};
pub use debris::Shatter;
pub use error::{EngineError, EngineResult};
pub use fx::{Fx, FxEnd, FxHandle, FxPlay, FxPlayer};
pub use fx_lines::{shapes, FxLine, FxLineId, FxLines, Seal, SealArt, MAX_FX_LINE_SEGMENTS};
pub use fx_liquids::{
    FxLiquid, FxLiquidId, FxLiquids, LiquidBlob, MAX_FX_LIQUIDS, MAX_LIQUID_BLOBS,
};
pub use fx_roots::{root_mesh, RootSpec};
pub use fx_volumes::{FxLook, FxVolume, FxVolumeId, FxVolumes, MAX_FX_VOLUMES};
/// The maths types the engine's API uses (`Vec3`, `Mat4`, `Quat`...).
pub use glam;
pub use gpu_field::{
    demo_sphere_density, extract_mesh_cpu, gpu_tests_enabled, CustomFieldKernel, DensityMirror,
    DensityReferenceFn, FieldBounds, FieldChunkKey, FieldChunkMesh, FieldGpuContext, FieldGrid,
    FieldKernel, FieldMeshBounds, FieldParamsBlob, GpuField, PaintedField, ParamsMirror,
    FIELD_CHUNK_SIZE, MAX_FIELD_UNIFORM_BYTES,
};
pub use hud::Anchor;
pub use input::{Input, Key, MouseButton};
pub use interior::{
    Doorway, InteriorPlan, InteriorSettings, InteriorState, RoomContent, RoomDetail,
};
pub use labels::{Label, NameEdge, NameLook};
pub use lamps::{FloorGlow, Lamp, LampId, LampShape, UnderLandLight};
pub use landscape::Landscape;
pub use lens::{Dazed, DepthOfField, MotionBlur, Painted};
pub use limits::EngineLimits;
pub use local_fog::{FogBanks, FogShape, LocalFog, LocalFogId, LocalFogs, MAX_LOCAL_FOGS};
pub use mesh::{
    AlbedoMap, BuiltMesh, EyeLook, Growth, MaterialMaps, Mesh, PointId, PointSurfaces,
    PreparedMesh, Shape, SurfaceLook, SurfaceMaterial,
};
pub use model::{scatter_places, Model, ModelScene};
pub use nebula::{Nebula, NebulaKind};
pub use particles::{
    EmitterId, ParticleBlend, ParticleCollision, ParticleEmitter, ParticleForce, ParticleMode,
    ParticleShape, ParticleSilhouette, ParticleWorld, SizeOverLife, MAX_PARTICLES,
    MAX_PARTICLE_EMITTERS,
};
pub use physics::{
    Body, BodyHit, BodyId, BodyImpact, BodyKind, BodyShape, BuildingColliders, Character,
    CharacterState, CharacterUp, FieldBody, FieldProbe, Float, FloatMove, GravityField, Impact,
    Joint, JointId, JointKind, PhysicsGround, PhysicsSettings, PhysicsWorld, RayHit, SharedField,
    SolidMesh, Trigger, TriggerEvent, TriggerShape,
};
pub use pieces::{Piece, PieceCube, PieceSettings, PieceSource, PiecesState};
pub use place::{GlobalPlace, MeshInstance, Place};
pub use planet_picture::PlanetPicture;
pub use plumes::{Plume, PlumeId, Plumes, MAX_PLUMES};
pub use portal::{
    Portal, PortalId, PortalSettings, SpaceId, FAR_VIEW_LEAD_M, FAR_VIEW_PULL_M, MAX_FAR_VIEWS,
    PORTAL_VIEW_FADE_M,
};
pub use proc_terrain::{
    demo_terrain_rules, ClipmapConfig, Grass, HeightField, ProcTerrain, TerrainLayers,
};
pub use props::{PropModel, PropPack};
pub use ragdoll::{Knock, RagdollEvent, RagdollSettings, RagdollState};
pub use ribbons::{RibbonId, RibbonProfile, RibbonStyle, RibbonWorld};
pub use ripples::{Ripple, MAX_RIPPLES};
pub use rooms::{Opening, OpeningId, Room, RoomId};
pub use screenshot::Screenshot;
/// For your save data: `#[derive(engine::serde::Serialize, engine::serde::Deserialize)]`
/// with `#[serde(crate = "engine::serde")]`, or add serde to your own crate.
pub use serde;
pub use settings::Settings;
pub use sim::{Headless, HeadlessRun, SimClock, SimSteps};
pub use snow_cover::SnowCover;
pub use space::{
    ChunkCoord, ChunkId, ChunkLayer, ChunkLevel, ChunkSpan, GlobalPosition, GlobalXZ, RenderOrigin,
    RenderPosition,
};
pub use space_sky::{
    scattered_stars, GalaxyGlow, Planet, PlanetAir, PlanetFace, PlanetRings, SkyGlow, SkyLens,
    SkyStar, SkySun, SpaceSky, SunFace,
};
pub use surface::{SurfaceSample, SurfaceSource, WaterSurface, WATER_CLEARANCE};
pub use surface_terrain::{SurfaceMeshStyle, SurfaceStream, SurfaceTerrain};
pub use terrain::{HeightTerrain, TerrainRules, TerrainSample, TerrainStream};
pub use texture::{
    generate_cave_albedo, generate_terrain_albedo, load_rgba8_png, MaterialId, TerrainAlbedo,
    TerrainMaterialDesc, TextureId,
};
pub use tree::{BranchNode, LeafKind, TreeAsset, TreeKind, TreeLod, TreeProfile, TreeSettings};
pub use trodden::{Trodden, MAX_TRODDEN};
pub use ui::{egui, UiFrame, UiPanel};
pub use version::{version, whats_new_ui, whats_new_ui_for};
pub use vfx::{Delivery, EffectHandle, EffectSpec, VfxPalette, VfxSystem, VisualKind};
pub use voxel_terrain::{flower_field, GroundCover, VoxelTerrain, FLOWER_COLORS, VOXEL_MAX_LOD};
pub use world::world_effects::Fire;

pub use sky::{lightning_envelope, Lightning, MoonSpec, PhysicalSky, SkyWeather, MAX_MOONS};
pub use water_mesh::{band_mesh, polygon_fill_mesh, rect_fill_mesh, ribbon_mesh};
pub use world::{
    AmbientOcclusion, AnimatedEntity, BloomSettings, CpuMeshes, EntityId, EyeAdaptation, Frame,
    GlobalIllumination, Haze, HitchSpan, Light, NavAgent, NavSettings, NavStats, NavStatus,
    OcclusionMode, OcclusionStats, RainBreach, RainBreachId, ShadowSettings, Sky, ToneMap,
    TorchLight, Weathering, World,
};

/// Entry point matching the planned `Engine::run` shape.
pub struct Engine;

impl Engine {
    pub fn run(
        title: impl Into<String>,
        update: impl FnMut(&mut World, &Frame) -> EngineResult<()> + 'static,
    ) -> EngineResult<()> {
        app::run(title, update)
    }

    pub fn run_with(
        title: impl Into<String>,
        limits: EngineLimits,
        update: impl FnMut(&mut World, &Frame) -> EngineResult<()> + 'static,
    ) -> EngineResult<()> {
        app::run_with(title, limits, update)
    }

    /// Run with startup [`Settings`]: window size, vsync, quality, TAA,
    /// MSAA, tone map, render scale, frame-rate target, view distance,
    /// audio, a fixed time step, limits.
    ///
    /// ```no_run
    /// use engine::prelude::*;
    /// let settings = Settings::default().window(1280, 720).vsync(false).quality(Quality::Medium);
    /// Engine::run_with_settings("my game", settings, |world, frame| Ok(()))
    /// # .unwrap();
    /// ```
    pub fn run_with_settings(
        title: impl Into<String>,
        settings: Settings,
        update: impl FnMut(&mut World, &Frame) -> EngineResult<()> + 'static,
    ) -> EngineResult<()> {
        app::run_with_settings(title, settings, update)
    }
}

#[cfg(test)]
mod anim_life_tests;
#[cfg(test)]
mod probe_teleport;
#[cfg(test)]
mod tests;
