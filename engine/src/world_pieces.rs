//! Very large things loaded in pieces ([`crate::pieces`]).
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::*;
use crate::physics::SolidMesh;
use crate::pieces::{lens_px, PieceHome, PieceSettings, PieceSource, Pieces, PiecesState};
use crate::platform::{thread, time::Duration, time::Instant};

/// The world as a thing's pieces see it.
struct Home<'a> {
    world: &'a mut World,
    root: EntityId,
    space: SpaceId,
    /// Somebody waits for all of it: no frame to be late for.
    awaited: bool,
}

impl PieceHome for Home<'_> {
    fn put(
        &mut self,
        mesh: CardReady,
        at: Vec3,
        material: Option<crate::custom_material::CustomMaterialId>,
        outside_curve: bool,
    ) -> EngineResult<EntityId> {
        let w = &mut *self.world;
        let before = std::mem::replace(&mut w.spawn_space, self.space);
        let id = w.spawn_card_ready(mesh);
        w.spawn_space = before;
        let dress = |w: &mut World| {
            if let Some(m) = material {
                w.set_custom_material(id, m)?;
            }
            w.set_outside_curve(id, outside_curve)?;
            w.set_unseen(id, true)?;
            w.attach(id, self.root, Place::new(at.x, at.y, at.z))
        };
        dress(w).inspect_err(|_| w.despawn(id))?;
        Ok(id)
    }

    fn show(&mut self, id: EntityId, on: bool) {
        // Only an entity the game took away itself is not there.
        let _ = self.world.set_unseen(id, !on);
    }

    fn stop_bodies(&mut self, id: EntityId, solid: Option<&SolidMesh>) {
        let Some(shape) = solid else {
            return self.world.remove_body(id);
        };
        let shape = crate::physics::BodyShape::Solid(shape.clone());
        let body = crate::physics::Body::kinematic().shape(shape);
        if let Err(e) = self.world.add_body(id, body) {
            eprintln!("engine: a piece cannot be solid: {e}");
        }
    }

    fn drop(&mut self, id: EntityId) {
        self.world.despawn(id);
    }

    fn time_to_spare(&mut self) -> bool {
        self.awaited || self.world.spare_ms("pieces") > 0.0
    }

    fn spent(&mut self, since: Instant) {
        self.world.spend_spare(since);
    }
}

impl World {
    /// Put a very large thing into the world that is loaded in pieces: fine
    /// near the eye, coarse far off, made on background threads
    /// ([`crate::pieces`]). It stands at the origin; move it, attach it and
    /// [`Self::despawn`] it as any entity. Leave its scale at 1 when its
    /// pieces are solid.
    pub fn spawn_in_pieces(
        &mut self,
        source: impl PieceSource,
        settings: PieceSettings,
    ) -> EngineResult<EntityId> {
        let made = Pieces::new(Arc::new(source), settings, self.spawn_space)?;
        let root = self.spawn_pivot(Place::default());
        self.pieces.push((root, made));
        Ok(root)
    }

    fn pieces_of(&mut self, id: EntityId) -> EngineResult<&mut Pieces> {
        (self.pieces.iter_mut())
            .find(|(root, _)| *root == id)
            .map(|(_, p)| p)
            .ok_or(EngineError::UnknownEntity)
    }

    /// Change how a thing is loaded in pieces while it is there: finer when
    /// it becomes what one looks at, coarser as a backdrop. What is solid
    /// or not, and drawn outside the curve, holds for pieces made from now on.
    pub fn set_piece_settings(
        &mut self,
        id: EntityId,
        settings: PieceSettings,
    ) -> EngineResult<()> {
        settings.validate()?;
        self.pieces_of(id)?.settings = settings;
        Ok(())
    }

    /// Choose the pieces of a thing for an eye at this place, in the thing's
    /// own metres, instead of the camera (`None`): when the picture shows it
    /// elsewhere than where it stands.
    pub fn set_piece_eye(&mut self, id: EntityId, eye: Option<Vec3>) -> EngineResult<()> {
        if let Some(p) = eye {
            crate::place::ensure_finite3(p, "piece eye")?;
        }
        self.pieces_of(id)?.eye = eye;
        Ok(())
    }

    /// How far a thing's loading has come; `None` for anything that is not
    /// loaded in pieces.
    pub fn pieces_state(&self, id: EntityId) -> Option<PiecesState> {
        let (_, p) = self.pieces.iter().find(|(root, _)| *root == id)?;
        Some(p.state())
    }

    /// Load all that the camera needs of a thing now and wait for it, at
    /// most `timeout_s` seconds. True when all is there. Set the camera and
    /// the thing's place first. For a start, a cut or a picture. On a page
    /// without threads it takes as long as it takes.
    pub fn prepare_pieces(&mut self, id: EntityId, timeout_s: f32) -> bool {
        if !crate::platform::THREADS {
            // No thread makes pieces while this waits: make them here.
            self.step_pieces(Some(id), true);
            return self.pieces_state(id).is_some_and(|s| s.waiting == 0);
        }
        let start = Instant::now();
        // Nobody plays meanwhile, so every core may work on it.
        let Ok(usual) = self.pieces_of(id).map(|p| p.settings) else {
            return false;
        };
        let cores = thread::available_parallelism().map_or(4, |n| n.get());
        let all = usual.workers(cores.max(usual.workers) * 2).per_frame(64);
        let mut there = false;
        while !there && start.elapsed().as_secs_f32() < timeout_s {
            let _ = self.set_piece_settings(id, all);
            self.step_pieces(Some(id), false);
            there = self.pieces_state(id).is_some_and(|s| s.waiting == 0);
            if !there {
                thread::sleep(Duration::from_millis(1));
            }
        }
        let _ = self.set_piece_settings(id, usual);
        there
    }

    /// Load and choose pieces for this frame. The engine calls this.
    pub fn tick_pieces(&mut self) {
        if !self.pieces.is_empty() {
            // A verify run never depends on how fast a thread was.
            self.step_pieces(None, crate::verify::steady_frames());
        }
    }

    fn step_pieces(&mut self, only: Option<EntityId>, at_once: bool) {
        let mut all = std::mem::take(&mut self.pieces);
        let eye = self.camera.eye();
        let lens = lens_px(self.camera.fov_y_degrees());
        for (root, pieces) in &mut all {
            if only.is_some_and(|id| id != *root) {
                continue;
            }
            let Some(m) = self.matrix_of(*root) else {
                continue;
            };
            let mut home = Home {
                space: pieces.space,
                root: *root,
                awaited: only.is_some(),
                world: &mut *self,
            };
            pieces.step(m.inverse().transform_point3(eye), lens, at_once, &mut home);
        }
        self.pieces = all;
    }
}
