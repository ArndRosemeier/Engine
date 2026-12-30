//! The scene: what the renderer draws one frame from.
//!
//! The drawing code gets a [`Scene`], never the [`World`]. A scene is the
//! frame's [`View`] (camera and settings) and its [`FrameLists`]: lamps,
//! decals, probes, poses and other things copied out of the world, or
//! shared with it by reference, once a frame. Nothing else of the world
//! reaches a pass, and nothing here changes the world: a pass that draws
//! another view than the camera's makes its own scene for it
//! ([`Scene::every_room`]).
//!
//! There is no lookup into the world. What a pass needs of an entity (its
//! texture, material and space) the renderer keeps itself, in a record the
//! sync step writes beside the entity's mesh on the GPU
//! (`render::DrawRecord`); the lists of what each pass draws are brought up
//! to date by that step too (`Renderer::bring_sources_current`). The land
//! that is sculpted and the water are read by the sync phase as well
//! (`Renderer::sync_land_and_water`), which leaves the passes what they
//! draw. Only the sync phase takes the world. A scene made with
//! [`Scene::new`] keeps a reference to it for the renderer's self-checks
//! alone ([`Tables::world_for`]); one made with [`Scene::detached`] has
//! none, and that is the scene a frame is drawn from on the drawing thread
//! (`crate::draw_thread`). A pass that needs something new of the world
//! gets it as a list here or as a record of the renderer's, never as a
//! lookup.

use crate::body_fx::BodyFx;
use crate::crowd::CrowdFrame;
use crate::decals::DecalImage;
use crate::error::EngineResult;
use crate::fast_map::HashSet;
use crate::lamps::{BodySphere, Lamp, LampId};
use crate::portal::{Doorways, PortalPlane, SpaceId, VisiblePortal};
use crate::reflections::ReflectionProbe;
use crate::view::View;
use crate::world::{DecalDraw, EntityId, World};
use glam::{Mat4, Vec3};
use std::sync::Arc;

/// Decals farther than this from the camera are not drawn (the reach of
/// the renderer's decal grid).
pub(crate) const DECAL_REACH_M: f32 = 60.0;

/// A lamp of the frame, with the sphere round the carrier it lights evenly.
pub(crate) type FrameLamp = (LampId, Lamp, Option<BodySphere>);

/// What a frame draws from lists, copied out of the world once a frame.
///
/// Filled after the world's changes are taken, when the poses that decals
/// on bones ride on are final. One value is kept and refilled, so a frame
/// allocates nothing once the lists have grown to their size.
#[derive(Default)]
pub(crate) struct FrameLists {
    /// The lamps of the space the camera is in. One that rides on an
    /// entity is not shadowed by it. With each, the sphere round its
    /// carrier's body (centre, radius) when it lights its carrier evenly.
    lamps: Vec<FrameLamp>,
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
    /// The morph weights of all of them, one after the other.
    morph_weights: Vec<f32>,
    /// What the camera's view leaves out.
    hidden: Arc<Hidden>,
    /// The rules the land's heights come from, when the land is made by
    /// rule (a procedural terrain or a height field): shadows march them.
    land_rules: Option<crate::terrain::TerrainRules>,
}

/// What is not drawn: the things made unseen, and what stands in rooms the
/// camera cannot see into. Copied from the world only when one of the two
/// changed there (`World::draw_vis_rev`), which is seldom.
#[derive(Default)]
struct Hidden {
    /// The world (how often it was reset) and its `draw_vis_rev` the sets
    /// were copied at.
    made_for: Option<(u64, u64)>,
    /// Drawn in no pass of any view.
    unseen: HashSet<EntityId>,
    /// In a room the camera cannot see into.
    in_hidden_rooms: HashSet<EntityId>,
}

/// Each GPU table can miss frames independently (e.g. shadows off). Compare
/// with its own last published visibility, never the previous game tick.
/// No room count limit, and no work on frames with the same revision.
#[derive(Default)]
pub(crate) struct VisibilityChanges {
    previous: Option<(u64, Arc<Hidden>, bool)>,
}

impl VisibilityChanges {
    pub(crate) fn update(&mut self, sc: Scene<'_>, mut touch: impl FnMut(EntityId)) {
        let rev = sc.draw_vis_rev();
        let next = &sc.lists.hidden;
        let all = sc.tables.every_room;
        if let Some((old_rev, old, was_all)) = &self.previous {
            if *old_rev == rev && old.made_for == next.made_for && *was_all == all {
                return;
            }
            // Only ids in a changed set can have changed their final draw bit.
            let before = Sight {
                hidden: old,
                every_room: *was_all,
            };
            let after = sc.sight();
            let mut visit = |&id: &EntityId| {
                if before.not_drawn(id) != after.not_drawn(id) {
                    touch(id);
                }
            };
            old.unseen
                .symmetric_difference(&next.unseen)
                .for_each(&mut visit);
            match (*was_all, all) {
                (false, false) => old
                    .in_hidden_rooms
                    .symmetric_difference(&next.in_hidden_rooms)
                    .for_each(visit),
                (false, true) => old.in_hidden_rooms.iter().for_each(visit),
                (true, false) => next.in_hidden_rooms.iter().for_each(visit),
                (true, true) => {}
            }
        }
        self.previous = Some((rev, Arc::clone(next), all));
    }
}

/// Whether a thing is left out of a scene's view: what a frame worker
/// needs of the scene to choose what it draws.
#[derive(Clone, Copy)]
pub(crate) struct Sight<'w> {
    hidden: &'w Hidden,
    /// Rooms the camera cannot see into are drawn all the same.
    every_room: bool,
}

impl Sight<'_> {
    /// Not drawn in this scene: unseen, or in a room nobody sees into.
    pub(crate) fn not_drawn(&self, id: EntityId) -> bool {
        self.hidden.unseen.contains(&id) || self.room_hidden(id)
    }

    /// In a room this scene's view cannot see into.
    pub(crate) fn room_hidden(&self, id: EntityId) -> bool {
        !self.every_room && self.hidden.in_hidden_rooms.contains(&id)
    }
}

/// An animated body as the drawing code needs it: which one, where, and
/// its pose for the upload to the GPU.
#[derive(Clone)]
pub(crate) struct AnimatedDraw {
    pub(crate) id: EntityId,
    space: SpaceId,
    transform: Mat4,
    /// The final pose as skinning matrices: a part shared with the world,
    /// held by reference. `None` while the body has no final pose.
    joints: Option<Arc<Vec<Mat4>>>,
    /// Changes whenever the pose does.
    pose_rev: u64,
    /// Where its morph weights lie in the frame's list of them.
    morphs: std::ops::Range<usize>,
}

impl AnimatedDraw {
    pub(crate) fn space(&self) -> SpaceId {
        self.space
    }

    pub(crate) fn transform(&self) -> Mat4 {
        self.transform
    }
}

/// The pose of an animated body, as it goes to the GPU.
pub(crate) struct Pose<'w> {
    /// Skinning matrices, one per joint.
    pub(crate) joints: &'w [Mat4],
    pub(crate) morph_weights: &'w [f32],
    /// Changes whenever the pose does.
    pub(crate) rev: u64,
}

impl FrameLists {
    /// Refill from `world` for the frame `view` was taken for.
    pub(crate) fn fill(&mut self, world: &World, view: &View) {
        let live = view.living_in();
        self.lamps.clear();
        self.lamps.extend(
            world
                .lamps()
                .filter(|(id, _, space)| *space == live && world.lamp_visible(*id))
                .map(|(id, lamp, _)| {
                    let mut lamp = *lamp;
                    lamp.shadow_ignore = lamp.shadow_ignore.or_else(|| world.lamp_carrier(id));
                    lamp.walls = world.lamp_walls(id);
                    let carrier = lamp
                        .shadow_ignore
                        .filter(|_| lamp.even_on_carrier)
                        .and_then(|body| world.body_sphere(body));
                    (id, lamp, carrier)
                }),
        );
        // What a plume lights, as lamps with numbers no game's lamp gets to.
        self.lamps.extend(
            (world.plumes_shown())
                .filter(|(_, _, space)| *space == live)
                .filter_map(|(id, p, _)| {
                    let id = LampId(u32::MAX - (id.raw() % (1 << 20)) as u32);
                    Some((id, p.lamp()?, None))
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
        self.body_fx
            .extend(world.body_fx().drawn().map(|(_, look, _)| *look));
        CrowdFrame::fill(&mut self.crowds, world.crowds());
        self.environment_spaces.clear();
        self.environment_spaces.extend(world.environment_spaces());
        world.doorways_into(&mut self.doorways);
        self.land_rules = world
            .proc_terrain()
            .map(|p| &p.rules)
            .or_else(|| world.height_field().map(|h| h.rules()))
            .cloned();
        let made_for = Some((world.generation(), world.draw_vis_rev()));
        if self.hidden.made_for != made_for {
            // The GPU tables may still be using the last snapshot.
            let hidden = match Arc::get_mut(&mut self.hidden) {
                Some(h) => h,
                None => {
                    self.hidden = Arc::default();
                    Arc::get_mut(&mut self.hidden).unwrap()
                }
            };
            world.hidden_into(&mut hidden.unseen, &mut hidden.in_hidden_rooms);
            hidden.made_for = made_for;
        } else if crate::render::scene_check() {
            let (mut unseen, mut in_hidden_rooms) = (HashSet::default(), HashSet::default());
            world.hidden_into(&mut unseen, &mut in_hidden_rooms);
            assert!(
                unseen == self.hidden.unseen && in_hidden_rooms == self.hidden.in_hidden_rooms,
                "ENGINE_SCENE_CHECK: what is hidden changed in the world without a new \
                 draw_vis_rev"
            );
        }
        self.animated.clear();
        self.morph_weights.clear();
        for (&id, e) in world.animated_entities() {
            let from = self.morph_weights.len();
            self.morph_weights
                .extend_from_slice(&e.animator.shown_morph_weights());
            self.animated.push(AnimatedDraw {
                id,
                space: e.space(),
                transform: e.drawn(),
                joints: e.animator.shared_skin_matrices(),
                pose_rev: e.animator.pose_rev(),
                morphs: from..self.morph_weights.len(),
            });
        }
    }

    /// Let go of the parts shared with the world, once the frame is drawn:
    /// the world then writes the next poses in place, where a part still
    /// held would make it start a new one for each.
    pub(crate) fn release(&mut self) {
        self.animated.clear();
        self.morph_weights.clear();
    }
}

/// The frame's view, and what a view that is not the camera's changes.
#[derive(Clone, Copy)]
pub(crate) struct Tables<'w> {
    view: &'w View,
    /// The world the frame was taken from, for the renderer's self-checks
    /// in a frame drawn in step. None in a frame drawn beside the game:
    /// the world is a frame ahead by then.
    world: Option<&'w World>,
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
            tables: Tables::new(Some(world), view),
            lists,
        }
    }

    /// A frame's scene without its world: all that drawing needs, as the
    /// drawing thread gets it while the game computes the next frame.
    pub(crate) fn detached(view: &'w View, lists: &'w FrameLists) -> Self {
        Self {
            tables: Tables::new(None, view),
            lists,
        }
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
    pub(crate) fn lamps(&self) -> &'w [FrameLamp] {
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

    /// The pose of one of [`Self::animated`], or `None` while it has no
    /// final pose.
    pub(crate) fn pose(&self, body: &'w AnimatedDraw) -> Option<Pose<'w>> {
        Some(Pose {
            joints: body.joints.as_deref()?,
            morph_weights: &self.lists.morph_weights[body.morphs.clone()],
            rev: body.pose_rev,
        })
    }

    /// Every look on a body that shows.
    pub(crate) fn body_fx(&self) -> &'w [BodyFx] {
        &self.lists.body_fx
    }

    /// Whether `space` draws the outdoor sky and the land.
    pub(crate) fn space_draws_environment(&self, space: SpaceId) -> bool {
        space == SpaceId::DEFAULT || self.lists.environment_spaces.contains(&space)
    }

    /// The openings in `live` that a view from `eye` along `look` faces,
    /// nearest first, for a view that came out of an opening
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

    /// The rules the land's heights come from, when it is made by rule.
    pub(crate) fn land_rules(&self) -> Option<&'w crate::terrain::TerrainRules> {
        self.lists.land_rules.as_ref()
    }

    /// What this scene's view leaves out.
    pub(crate) fn sight(&self) -> Sight<'w> {
        Sight {
            hidden: &self.lists.hidden,
            every_room: self.tables.every_room,
        }
    }

    /// Not drawn in this scene: unseen, or in a room nobody sees into.
    pub(crate) fn not_drawn(&self, id: EntityId) -> bool {
        self.sight().not_drawn(id)
    }

    /// In a room this scene's view cannot see into.
    pub(crate) fn room_hidden(&self, id: EntityId) -> bool {
        self.sight().room_hidden(id)
    }

    /// Changes whenever what [`Self::not_drawn`] says may have changed.
    /// A scene of every room never has the number of the camera's scene.
    pub(crate) fn draw_vis_rev(&self) -> u64 {
        let (_, rev) = self
            .lists
            .hidden
            .made_for
            .expect("the frame's lists are filled");
        rev ^ (u64::from(self.tables.every_room) << 63)
    }
}

impl<'w> Tables<'w> {
    /// `view` must be the one taken from `world` for this frame.
    pub(crate) fn new(world: Option<&'w World>, view: &'w View) -> Self {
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
    /// only be made in `render/audit.rs`, so no pass can call this. None in
    /// a frame drawn beside the game (see [`Scene::detached`]).
    pub(crate) fn world_for(&self, _key: crate::render::Diagnostics) -> Option<&'w World> {
        self.world
    }
}
