//! The scene: what the renderer draws one frame from.
//!
//! The drawing code gets a [`Scene`], never the [`World`]. A scene is the
//! frame's [`View`] (camera and settings), its [`FrameLists`] (lamps,
//! decals, probes and other things copied out of the world once a frame)
//! and its [`Tables`]: lookups into the world's own tables. Nothing else of
//! the world reaches a pass, and nothing here changes the world: a pass
//! that draws another view than the camera's makes its own scene for it
//! ([`Scene::every_room`]).
//!
//! The lists are the scene's own data. The tables still read the world
//! through a reference, so a scene lives only as long as that borrow. Each
//! lookup there is on its way to being data the scene holds itself: a list
//! built once a frame or a part shared by reference (entity records,
//! terrain, water). A lookup added to [`Tables`] is one more thing that has
//! to make that step, so add one only for what a pass cannot draw without,
//! and make it a list when a frame's worth is small.
//!
//! The step that takes the world's changes (`Renderer::sync_world`) runs
//! before the lists exist (it finishes the poses they are built from). What
//! it shares with drawing takes [`Tables`], so it cannot read a list.

use crate::body_fx::BodyFx;
use crate::crowd::CrowdFrame;
use crate::decals::DecalImage;
use crate::error::EngineResult;
use crate::lamps::{Lamp, LampId};
use crate::portal::{Doorways, PortalPlane, SpaceId, VisiblePortal};
use crate::reflections::ReflectionProbe;
use crate::view::View;
use crate::world::{AnimatedEntity, DecalDraw, Entity, EntityId, World};
use glam::{Mat4, Vec3};
use std::sync::Arc;

/// Decals farther than this from the camera are not drawn (the reach of
/// the renderer's decal grid).
pub(crate) const DECAL_REACH_M: f32 = 60.0;

/// What a frame draws from lists, copied out of the world once a frame.
///
/// Filled after the world's changes are taken, when the poses that decals
/// on bones ride on are final. One value is kept and refilled, so a frame
/// allocates nothing once the lists have grown to their size.
#[derive(Default)]
pub(crate) struct FrameLists {
    /// The lamps of the space the camera is in. One that rides on an
    /// entity is not shadowed by it.
    lamps: Vec<(LampId, Lamp)>,
    /// Live reflection probes as (slot, probe, version).
    probes: Vec<(usize, ReflectionProbe, u64)>,
    /// Where else the land is drawn finely: the far sides of open doorways.
    far_views: Vec<(Vec3, SpaceId)>,
    /// Custom decal images, by custom index.
    decal_images: Vec<Arc<DecalImage>>,
    /// The decals near the camera, oldest first.
    decals: Vec<DecalDraw>,
    /// Every look on a body that shows.
    body_fx: Vec<BodyFx>,
    /// Every crowd, with a copy of its agents.
    crowds: Vec<CrowdFrame>,
    /// The spaces besides the default one that draw the sky and the land.
    environment_spaces: Vec<SpaceId>,
    /// Every portal with where its openings stand.
    doorways: Doorways,
    /// Every animated body, in the order the world keeps them.
    animated: Vec<AnimatedDraw>,
}

/// An animated body as the passes need it: which one, and where. Its pose
/// is on the GPU by the time a pass draws.
#[derive(Clone, Copy)]
pub(crate) struct AnimatedDraw {
    pub(crate) id: EntityId,
    space: SpaceId,
    transform: Mat4,
}

impl AnimatedDraw {
    pub(crate) fn space(&self) -> SpaceId {
        self.space
    }

    pub(crate) fn transform(&self) -> Mat4 {
        self.transform
    }
}

impl FrameLists {
    /// Refill from `world` for the frame `view` was taken for.
    pub(crate) fn fill(&mut self, world: &World, view: &View) {
        let live = view.living_in();
        self.lamps.clear();
        self.lamps
            .extend(
                world
                    .lamps()
                    .filter(|(_, _, space)| *space == live)
                    .map(|(id, lamp, _)| {
                        let mut lamp = *lamp;
                        lamp.shadow_ignore = lamp.shadow_ignore.or_else(|| world.lamp_carrier(id));
                        (id, lamp)
                    }),
            );
        self.probes.clear();
        self.probes
            .extend(world.reflection_probe_slots().map(|(i, p, v)| (i, *p, v)));
        self.far_views.clear();
        self.far_views.extend(world.far_views());
        self.decal_images.clear();
        self.decal_images
            .extend(world.decal_images().iter().cloned());
        self.decals.clear();
        world.decal_draws_into(view.scene_camera().eye(), DECAL_REACH_M, &mut self.decals);
        self.body_fx.clear();
        self.body_fx.extend(world.body_fx().visible().copied());
        CrowdFrame::fill(&mut self.crowds, world.crowds());
        self.environment_spaces.clear();
        self.environment_spaces.extend(world.environment_spaces());
        world.doorways_into(&mut self.doorways);
        self.animated.clear();
        self.animated
            .extend(world.animated_entities().map(|(&id, e)| AnimatedDraw {
                id,
                space: e.space(),
                transform: e.transform(),
            }));
    }
}

/// Lookups into the world's tables: what both the step that takes the
/// world's changes and the drawing code read.
#[derive(Clone, Copy)]
pub(crate) struct Tables<'w> {
    view: &'w View,
    world: &'w World,
    /// Rooms the camera cannot see into are drawn all the same.
    every_room: bool,
}

/// One frame as the passes draw it: its view, its lists and the tables.
#[derive(Clone, Copy)]
pub(crate) struct Scene<'w> {
    tables: Tables<'w>,
    lists: &'w FrameLists,
}

impl<'w> std::ops::Deref for Scene<'w> {
    type Target = Tables<'w>;
    fn deref(&self) -> &Tables<'w> {
        &self.tables
    }
}

impl<'w> Scene<'w> {
    /// `view` must be the one taken from `world` for this frame, and
    /// `lists` filled from both.
    pub(crate) fn new(world: &'w World, view: &'w View, lists: &'w FrameLists) -> Self {
        Self {
            tables: Tables::new(world, view),
            lists,
        }
    }

    /// The tables alone, for what drawing shares with the sync step.
    pub(crate) fn tables(&self) -> Tables<'w> {
        self.tables
    }

    /// The same scene for a view that is not the camera's (a reflection
    /// probe): rooms the camera cannot see into are drawn too.
    pub(crate) fn every_room(self) -> Self {
        Self {
            tables: self.tables.every_room(),
            ..self
        }
    }

    /// The lamps of the space the camera is in.
    pub(crate) fn lamps(&self) -> &'w [(LampId, Lamp)] {
        &self.lists.lamps
    }

    /// Live reflection probes as (slot, probe, version); the version
    /// changes whenever the probe should be captured again.
    pub(crate) fn reflection_probes(&self) -> &'w [(usize, ReflectionProbe, u64)] {
        &self.lists.probes
    }

    /// Where else the land is drawn finely, with the space each is in.
    pub(crate) fn far_views(&self) -> &'w [(Vec3, SpaceId)] {
        &self.lists.far_views
    }

    pub(crate) fn decal_images(&self) -> &'w [Arc<DecalImage>] {
        &self.lists.decal_images
    }

    /// The decals near the camera, oldest first.
    pub(crate) fn decals(&self) -> &'w [DecalDraw] {
        &self.lists.decals
    }

    /// Every crowd, with its agents as they stood when the lists were filled.
    pub(crate) fn crowds(&self) -> &'w [CrowdFrame] {
        &self.lists.crowds
    }

    /// Every animated body, in the order the world keeps them.
    pub(crate) fn animated(&self) -> &'w [AnimatedDraw] {
        &self.lists.animated
    }

    /// Every look on a body that shows.
    pub(crate) fn body_fx(&self) -> &'w [BodyFx] {
        &self.lists.body_fx
    }

    /// Whether `space` draws the outdoor sky and the land.
    pub(crate) fn space_draws_environment(&self, space: SpaceId) -> bool {
        space == SpaceId::DEFAULT || self.lists.environment_spaces.contains(&space)
    }

    /// All openings in `live` that a view from `eye` along `look` faces,
    /// nearest first.
    pub(crate) fn visible_portals(
        &self,
        eye: Vec3,
        look: Vec3,
        live: SpaceId,
    ) -> EngineResult<Vec<VisiblePortal>> {
        self.lists.doorways.visible_past(eye, look, live, None)
    }

    /// [`Self::visible_portals`] for a view that came out of an opening
    /// (`entry`: its centre and outward normal): openings at or behind
    /// that one's plane are left out.
    pub(crate) fn visible_portals_past(
        &self,
        eye: Vec3,
        look: Vec3,
        live: SpaceId,
        entry: Option<(Vec3, Vec3)>,
    ) -> EngineResult<Vec<VisiblePortal>> {
        self.lists.doorways.visible_past(eye, look, live, entry)
    }

    /// The rectangle of an opening of an open portal.
    pub(crate) fn portal_plane(&self, id: EntityId) -> EngineResult<PortalPlane> {
        self.lists.doorways.plane(id)
    }
}

impl<'w> Tables<'w> {
    /// `view` must be the one taken from `world` for this frame.
    pub(crate) fn new(world: &'w World, view: &'w View) -> Self {
        Self {
            view,
            world,
            every_room: false,
        }
    }

    pub(crate) fn view(&self) -> &'w View {
        self.view
    }

    /// The same tables as a view sees them that is not the camera's.
    pub(crate) fn every_room(self) -> Self {
        Self {
            every_room: true,
            ..self
        }
    }

    /// The world itself, for the renderer's self-checks only: they compare
    /// the renderer's records with the world those came from. The key can
    /// only be made in `render/audit.rs`, so no pass can call this.
    pub(crate) fn world_for(&self, _key: crate::render::Diagnostics) -> &'w World {
        self.world
    }

    /// Not drawn in this scene: unseen, or in a room nobody sees into.
    pub(crate) fn not_drawn(&self, id: EntityId) -> bool {
        self.world.is_unseen(id) || self.room_hidden(id)
    }

    /// In a room this scene's view cannot see into.
    pub(crate) fn room_hidden(&self, id: EntityId) -> bool {
        !self.every_room && self.world.room_hidden(id)
    }

    /// Changes whenever what [`Self::not_drawn`] says may have changed.
    /// A scene of every room never has the number of the camera's scene.
    pub(crate) fn draw_vis_rev(&self) -> u64 {
        self.world.draw_vis_rev() ^ (u64::from(self.every_room) << 63)
    }

    /// Whether an entity is drawn in `space` in this scene.
    pub(crate) fn draw_membership(&self, space: SpaceId) -> impl Fn(EntityId) -> bool + Sync + 'w {
        self.world.draw_membership(space, self.every_room)
    }
}

/// Lookups that pass straight through to the world's own.
macro_rules! lookups {
    ($($(#[$doc:meta])* fn $name:ident(&self $(, $arg:ident: $ty:ty)*) -> $ret:ty;)*) => {
        impl<'w> Tables<'w> {
            $($(#[$doc])* pub(crate) fn $name(&self $(, $arg: $ty)*) -> $ret {
                self.world.$name($($arg),*)
            })*
        }
    };
}

lookups! {
    // Entity records.
    fn entity(&self, id: EntityId) -> EngineResult<&'w Entity>;
    fn entities(&self) -> impl Iterator<Item = (EntityId, &'w Entity)>;
    // For the pose upload alone (the joints and morph weights of each
    // body): the passes take the frame's list, `Scene::animated`.
    fn animated_entities(&self) -> impl Iterator<Item = (&'w EntityId, &'w AnimatedEntity)>;

    // Doorways: an opening is never drawn as a mesh. (Which openings a
    // view looks through is asked of the frame's list, on the scene.)
    fn is_portal_surface(&self, id: EntityId) -> bool;
    // Materials.
    fn custom_material(
        &self,
        material: crate::custom_material::CustomMaterialId
    ) -> Option<&'w crate::custom_material::CustomMaterial>;

    // Land and water.
    fn voxel_terrain(&self) -> Option<&'w crate::voxel_terrain::VoxelTerrain>;
    fn proc_terrain(&self) -> Option<&'w crate::proc_terrain::ProcTerrain>;
    fn height_field(&self) -> Option<&'w crate::proc_terrain::HeightField>;
    fn water(&self) -> Option<&'w crate::water::Water>;
    fn still_waters(
        &self
    ) -> &'w [(crate::water::StillWaterId, std::sync::Arc<crate::water::StillWater>)];
}
