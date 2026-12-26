//! Prepare voxel ground before contact. Only Physics::update_ground inserts
//! colliders, in the same order and on the same step as without prefetch.
use super::{ground_mesh, ColliderBuilder, Tile};
use crate::fast_map::{HashMap, HashSet};
use crate::lands::Pose;
use crate::parallel::{frame_map_vec, Beside};
use crate::volume::{CollisionRegion, Volume};
use glam::{IVec3, Vec3};

type Built = Option<ColliderBuilder>;

fn build(region: &CollisionRegion) -> Built {
    let (verts, tris) = region.triangles();
    ground_mesh(verts, tris)
}

/// The colliders of one ground near bodies, by tile.
#[derive(Default)]
pub(super) struct TiledGround {
    pub tiles: HashMap<IVec3, Tile>,
    pub ahead: GroundAhead,
    /// Volume revision the tiles were built from.
    pub rev: u64,
    /// The body its colliders hang on; `None` for the world's own, which
    /// is not placed.
    pub placed: Option<LandBody>,
}

/// The body of a land set down in the world.
#[derive(Clone, Copy)]
pub(super) struct LandBody {
    pub body: rapier3d::prelude::RigidBodyHandle,
    /// Where it was before the last step, and is now.
    pub prev: Pose,
    pub cur: Pose,
    /// Where it is drawn, between the two: what the game asks about.
    pub seen: Pose,
}

impl LandBody {
    /// How it went in the last step of `h` seconds: metres a second at its
    /// middle, and its turning.
    pub fn speed(&self, h: f32) -> (Vec3, Vec3) {
        let turned = self.cur.turn * self.prev.turn.inverse();
        (
            (self.cur.at - self.prev.at) / h,
            turned.to_scaled_axis() / h,
        )
    }
}

/// Mutate only via GroundAhead::prepare and GroundAhead::resolve.
pub(super) struct GroundAhead {
    tiles: Beside<IVec3, (CollisionRegion, Built)>,
}

impl Default for GroundAhead {
    fn default() -> Self {
        Self::new()
    }
}

impl GroundAhead {
    pub(super) fn new() -> Self {
        Self {
            tiles: Beside::new(),
        }
    }

    /// Keep a bounded set, admitting at most one new job per step. A tile
    /// that is still in use needs no second copy for the return trip.
    pub(super) fn prepare(
        &mut self,
        v: &Volume,
        near: HashSet<IVec3>,
        live: &HashMap<IVec3, Tile>,
    ) {
        self.tiles
            .retain_or_pending(|key| near.contains(key) && !live.contains_key(key));
        if self.tiles.len() >= 8 || near.is_empty() || crate::verify::steady_frames() {
            return;
        }
        let next = near
            .into_iter()
            .filter(|k| !live.contains_key(k) && !self.tiles.contains(k) && v.has_chunk(*k))
            .min_by_key(|k| (k.x, k.y, k.z));
        if let Some(key) = next {
            let region = v.collision_region(key);
            self.tiles.ready(key, move || {
                let built = build(&region);
                (region, built)
            });
        }
    }

    /// An edit, teleport or late job must never leave a hole for one step.
    /// No waiting for background workers. Rebuild misses from the live volume.
    pub(super) fn resolve(&mut self, v: &Volume, missing: Vec<IVec3>) -> Vec<(IVec3, Built)> {
        if missing.is_empty() {
            return Vec::new();
        }
        let jobs = missing
            .into_iter()
            .map(|key| {
                self.tiles.poll(&key);
                let ready = self
                    .tiles
                    .take(&key)
                    .filter(|(region, _)| region.current(v))
                    .map(|(_, collider)| collider);
                (key, ready)
            })
            .collect();
        frame_map_vec(jobs, |(key, ready)| {
            let built = ready.unwrap_or_else(|| build(&v.collision_region(key)));
            (key, built)
        })
    }
}

#[test]
fn prepared_ground_rejects_changed_neighbours() {
    let mut v = Volume::new(1.0);
    let key = IVec3::ZERO;
    let side = IVec3::X;
    v.set(glam::Vec3::splat(1.0), 1.);
    let first = v.collision_region(key);
    v.set(glam::Vec3::splat(100.0), 1.);
    assert!(first.current(&v), "unrelated edits are harmless");
    let n = (crate::volume::CHUNK_SIZE as usize + 1).pow(3);
    assert!(v.insert_generated(side, vec![-1.; n]));
    assert!(!first.current(&v));
    let second = v.collision_region(key);
    v.evict(side);
    assert!(!second.current(&v));
    let third = v.collision_region(key);
    v.set(glam::Vec3::splat(1.0), -1.);
    assert!(!third.current(&v), "writing must unshare the samples");
}

#[test]
#[ignore = "full"]
fn prepared_ground_is_reused_and_an_edit_wins() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    struct Plane(AtomicUsize);
    impl crate::volume::VolumeSource for Plane {
        fn density(&self, p: glam::Vec3) -> f32 {
            self.0.fetch_add(1, Ordering::Relaxed);
            4.5 - p.y
        }
    }
    let source = Arc::new(Plane(AtomicUsize::new(0)));
    let mut v = Volume::new(1.0).with_source(source.clone());
    let key = IVec3::ZERO;
    v.generate_chunks(&[key], |p| 4.5 - p.y);
    let mut ahead = GroundAhead::new();
    for edit in [false, true] {
        ahead.prepare(&v, HashSet::from_iter([key]), &HashMap::default());
        let start = crate::platform::time::Instant::now();
        while !ahead.tiles.poll(&key) {
            assert!(start.elapsed().as_secs() < 5);
            crate::platform::thread::yield_now();
        }
        source.0.store(0, Ordering::Relaxed);
        if edit {
            v.remove_chunk_data(key);
        }
        let built = ahead.resolve(&v, vec![key]);
        assert_eq!(built[0].1.is_some(), !edit);
        assert_eq!(source.0.load(Ordering::Relaxed), 0);
    }
}
