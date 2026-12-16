//! The change meter: how much of the drawn scene changed this frame.
//!
//! Counted where the renderer takes the world's change lists, so it costs
//! a few lookups per changed entity. It answers one question: if the scene
//! were handed to another thread as shared parts, how many parts and how
//! many bytes would a frame have to make anew? A moved entity is one part;
//! an instanced entity whose list changed is its whole list; a character
//! whose pose changed is its joints.
//!
//! The numbers are in the hitch log (the `changes` line of a slow frame)
//! and in `ENGINE_CPU_TRACE` (average and most per frame).

use crate::place::MeshInstance;
use crate::world::{Departure, Entity, EntityId, World};

/// What changed in the drawn scene in one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneChanges {
    /// Everything was brought over anew (a change the lists do not carry,
    /// or a list that overflowed): the counts below say little then.
    pub full: bool,
    /// Entities that moved or changed how they are drawn.
    pub touched: u32,
    /// Entities that came, went, or got a new mesh.
    pub spawned: u32,
    pub despawned: u32,
    pub remeshed: u32,
    /// Touched entities that carry a list of places, and its bytes: lists
    /// the game set itself.
    pub lists: u32,
    pub list_bytes: u64,
    /// The same for the levels of model sets (`spawn_lod_at`), whose
    /// lists the engine rewrites as the camera moves.
    pub lod_lists: u32,
    pub lod_list_bytes: u64,
    /// Characters whose pose was written for drawing, and its bytes.
    pub poses: u32,
    pub pose_bytes: u64,
}

impl SceneChanges {
    /// Bytes of one entity's record without its geometry: what a moved
    /// entity would cost as a part of its own.
    pub const PART_BYTES: u64 =
        (std::mem::size_of::<Entity>() - std::mem::size_of::<crate::mesh::BuiltMesh>()) as u64;

    /// Count one frame's lists (already sorted and without repeats).
    pub(crate) fn count(
        world: &World,
        touched: &[EntityId],
        spawned: &[EntityId],
        despawned: &[Departure],
        remeshed: usize,
    ) -> Self {
        let mut c = Self {
            touched: count_u32(touched.len()),
            spawned: count_u32(spawned.len()),
            despawned: count_u32(despawned.len()),
            remeshed: count_u32(remeshed),
            ..Self::default()
        };
        for id in touched {
            let Ok(entity) = world.entity(*id) else {
                continue; // touched, then removed in the same frame
            };
            if !entity.instanced {
                continue;
            }
            let bytes = (entity.instances.len() * std::mem::size_of::<MeshInstance>()) as u64;
            if world.lod_members.contains_key(id) {
                c.lod_lists += 1;
                c.lod_list_bytes += bytes;
            } else {
                c.lists += 1;
                c.list_bytes += bytes;
            }
        }
        c
    }

    /// One more character's pose written: `joints` skin matrices.
    pub(crate) fn add_pose(&mut self, joints: usize) {
        self.poses += 1;
        self.pose_bytes += (joints * std::mem::size_of::<glam::Mat4>()) as u64;
    }

    /// Parts a frame would make anew: entities, lists and poses.
    pub fn parts(&self) -> u32 {
        self.touched + self.spawned + self.lists + self.lod_lists + self.poses
    }

    /// Bytes those parts hold.
    pub fn bytes(&self) -> u64 {
        u64::from(self.touched + self.spawned) * Self::PART_BYTES
            + self.list_bytes
            + self.lod_list_bytes
            + self.pose_bytes
    }

    /// The hitch log's line.
    pub fn line(&self) -> String {
        format!(
            "parts={} bytes={} full={} touched={} spawned={} despawned={} remeshed={} lists={} list_bytes={} lod_lists={} lod_list_bytes={} poses={} pose_bytes={}",
            self.parts(),
            self.bytes(),
            self.full,
            self.touched,
            self.spawned,
            self.despawned,
            self.remeshed,
            self.lists,
            self.list_bytes,
            self.lod_lists,
            self.lod_list_bytes,
            self.poses,
            self.pose_bytes
        )
    }

    /// The trace's rows: a name and this frame's number.
    pub(crate) fn rows(&self) -> [(&'static str, f64); 9] {
        const KB: f64 = 1024.0;
        [
            ("changes: parts", f64::from(self.parts())),
            ("changes: kB", self.bytes() as f64 / KB),
            ("changes: touched", f64::from(self.touched)),
            ("changes: spawned", f64::from(self.spawned)),
            ("changes: lists kB", self.list_bytes as f64 / KB),
            ("changes: lod lists", f64::from(self.lod_lists)),
            ("changes: lod lists kB", self.lod_list_bytes as f64 / KB),
            ("changes: poses", f64::from(self.poses)),
            ("changes: full", f64::from(u8::from(self.full))),
        ]
    }
}

fn count_u32(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}
