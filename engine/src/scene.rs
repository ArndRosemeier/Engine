//! The scene: what the renderer draws one frame from.
//!
//! The drawing code gets a [`Scene`], never the [`World`]: the frame's
//! [`View`] (camera and settings) and the lookups listed here, and nothing
//! else of the world. That list is the whole of what drawing depends on.
//!
//! Nothing here changes the world: a pass that draws another view than the
//! camera's makes its own scene for it ([`Scene::every_room`]).
//!
//! For now the lookups read the world's own tables through a reference, so
//! a scene lives only as long as the borrow it was made from. Each is on
//! its way to being data the scene holds itself: a list built once a frame
//! (lamps, decals, crowds, doorways) or a part shared by reference (entity
//! records, terrain, water). A lookup added here is one more thing that has
//! to make that step, so add one only for what a pass cannot draw without.

use crate::error::EngineResult;
use crate::portal::{PortalPlane, SpaceId, VisiblePortal};
use crate::view::View;
use crate::world::{AnimatedEntity, Entity, EntityId, World};
use glam::Vec3;

/// One frame's view and the world's tables the passes look things up in.
#[derive(Clone, Copy)]
pub(crate) struct Scene<'w> {
    view: &'w View,
    world: &'w World,
    /// Rooms the camera cannot see into are drawn all the same.
    every_room: bool,
}

impl<'w> Scene<'w> {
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

    /// The world itself, for the renderer's self-checks only: they compare
    /// the renderer's records with the world those came from. The key can
    /// only be made in `render/audit.rs`, so no pass can call this.
    pub(crate) fn world_for(&self, _key: crate::render::Diagnostics) -> &'w World {
        self.world
    }

    /// The same scene for a view that is not the camera's (a reflection
    /// probe): rooms the camera cannot see into are drawn too.
    pub(crate) fn every_room(self) -> Self {
        Self {
            every_room: true,
            ..self
        }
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
        impl<'w> Scene<'w> {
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
    fn animated_entities(&self) -> impl Iterator<Item = (&'w EntityId, &'w AnimatedEntity)>;

    // Spaces and doorways.
    fn space_draws_environment(&self, space: SpaceId) -> bool;
    fn portal_plane(&self, id: EntityId) -> EngineResult<PortalPlane>;
    fn is_portal_surface(&self, id: EntityId) -> bool;
    fn visible_portals(
        &self,
        eye: Vec3,
        look: Vec3,
        live: SpaceId
    ) -> EngineResult<Vec<VisiblePortal>>;
    fn visible_portals_past(
        &self,
        eye: Vec3,
        look: Vec3,
        live: SpaceId,
        entry: Option<(Vec3, Vec3)>
    ) -> EngineResult<Vec<VisiblePortal>>;
    fn far_views(&self) -> Vec<(Vec3, SpaceId)>;
    fn far_views_in(&self, space: SpaceId) -> Vec<Vec3>;
    // Lists.
    fn lamps(
        &self
    ) -> impl Iterator<Item = (crate::lamps::LampId, &'w crate::lamps::Lamp, SpaceId)>;
    fn lamp_carrier(&self, lamp: crate::lamps::LampId) -> Option<EntityId>;
    fn reflection_probe_slots(
        &self
    ) -> impl Iterator<Item = (usize, &'w crate::reflections::ReflectionProbe, u64)>;
    fn decal_images(&self) -> &'w [std::sync::Arc<crate::decals::DecalImage>];
    fn decal_draws(&self, eye: Vec3, reach: f32) -> Vec<crate::world::DecalDraw>;
    fn crowds(&self) -> impl Iterator<Item = (crate::crowd::CrowdId, &'w crate::crowd::Crowd)>;
    fn body_fx(&self) -> &'w crate::body_fx::BodyFxs;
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
