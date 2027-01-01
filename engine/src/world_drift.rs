//! Drifting rocks ([`crate::drift`]) in the world.
//!
//! Part of `impl World`, split from `world.rs` by topic.

use super::*;
use crate::asteroid::Asteroid;
use crate::drift::{Drift, DriftField, DriftId, DriftKey, DriftRock, DriftState, Sight};
use crate::parallel::Job;
use crate::physics::{Body, BodyShape, SolidMesh};
use glam::{DQuat, DVec3};
use std::sync::Mutex;

/// Most rocks that stop bodies at once, and most that are whole asteroids.
const SOLID: usize = 48;
const LANDABLE: usize = 3;
/// A rock turns into a whole asteroid this many of its radii from the eye,
/// and back at half as many more.
const LAND_RADII: f32 = 7.0;

/// A rock on its way to being a whole asteroid.
enum Real {
    /// In a lock only so that the world can be read from many threads.
    Making(Mutex<Job<Asteroid>>),
    /// In the world; drawn in the rock's place once it has loaded.
    There(EntityId, bool),
}

/// A field, where it is, and what stands for it in the world.
pub(crate) struct PlacedDrift {
    pub id: DriftId,
    drift: Drift,
    middle: DVec3,
    turn: DQuat,
    /// For each model, one batch for each of its levels.
    batches: Vec<Vec<EntityId>>,
    /// Each model as something to bump into, at its own size.
    solid: HashMap<DriftKey, EntityId>,
    real: Vec<(DriftKey, Real)>,
}

impl std::fmt::Debug for PlacedDrift {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PlacedDrift({:?}, {:?})", self.id, self.drift.state)
    }
}

impl PlacedDrift {
    fn place(&self, s: &Sight, r: &DriftRock, scale: f32) -> Place {
        let at = s.to_world(r.at);
        Place::new(at.x, at.y, at.z)
            .with_rotation((self.turn.as_quat() * r.turn).normalize())
            .with_scale(scale)
    }
}

impl World {
    /// Put a field of drifting rocks into the world ([`crate::drift`]). Its
    /// zero stands at the world's until [`Self::place_drift`] says otherwise.
    pub fn add_drift(&mut self, field: DriftField) -> EngineResult<DriftId> {
        let drift = Drift::new(field)?;
        let material = self.asteroid_material()?;
        let mut batches = Vec::new();
        for n in 0..drift.lists.len() {
            let levels = drift.model(n).levels.clone();
            let mut ids = Vec::new();
            for (mesh, _) in levels.iter() {
                let id = self.spawn_instanced(mesh.clone());
                if drift.model(n).own_material {
                    self.set_custom_material(id, material)?;
                }
                ids.push(id);
            }
            batches.push(ids);
        }
        self.next_drift += 1;
        let id = DriftId(self.next_drift);
        self.drifts.push(PlacedDrift {
            id,
            drift,
            middle: DVec3::ZERO,
            turn: DQuat::IDENTITY,
            batches,
            solid: HashMap::default(),
            real: Vec::new(),
        });
        Ok(id)
    }

    fn drift_of(&self, id: DriftId) -> EngineResult<&PlacedDrift> {
        (self.drifts.iter().find(|d| d.id == id)).ok_or_else(no_drift)
    }

    /// Say where a field's zero is in the world, and how its axes are turned
    /// there: each frame, as the world moves along with a ship. From a
    /// [`crate::space_anchor::SpaceAnchor`]: `to_world` of the frame's zero.
    pub fn place_drift(&mut self, id: DriftId, middle: DVec3, turn: DQuat) -> EngineResult<()> {
        if !(middle.is_finite() && turn.is_finite() && turn.length_squared() > 0.5) {
            return Err(EngineError::InvalidValue("place_drift: not a place".into()));
        }
        let d = self
            .drifts
            .iter_mut()
            .find(|d| d.id == id)
            .ok_or_else(no_drift)?;
        d.middle = middle;
        d.turn = turn.normalize();
        Ok(())
    }

    /// Take a field away with all its rocks.
    pub fn remove_drift(&mut self, id: DriftId) -> EngineResult<()> {
        let at = self
            .drifts
            .iter()
            .position(|d| d.id == id)
            .ok_or_else(no_drift)?;
        let d = self.drifts.remove(at);
        for e in d.batches.into_iter().flatten().chain(d.solid.into_values()) {
            self.despawn(e);
        }
        for (_, real) in d.real {
            if let Real::There(e, _) = real {
                self.despawn(e);
            }
        }
        Ok(())
    }

    /// How many rocks of a field are there, drawn and solid.
    pub fn drift_state(&self, id: DriftId) -> Option<DriftState> {
        self.drift_of(id).ok().map(|d| d.drift.state)
    }

    /// The rocks of a field whose surface is within `reach_m` of a place in
    /// the world, the nearest first: to steer clear of them, to mine them, to
    /// pick one to land on. Knows only those near enough to the eye to show.
    pub fn drift_near(&self, id: DriftId, at: impl Into<Vec3>, reach_m: f32) -> Vec<DriftRock> {
        let Ok(d) = self.drift_of(id) else {
            return Vec::new();
        };
        let p = d.turn.conjugate() * (at.into().as_dvec3() - d.middle);
        d.drift.near(p, f64::from(reach_m), f64::from(self.time))
    }

    /// Where a rock is in the world now: its middle, turn and, as the scale,
    /// its radius.
    pub fn drift_place(&self, id: DriftId, rock: &DriftRock) -> EngineResult<Place> {
        let d = self.drift_of(id)?;
        Ok(d.place(&self.drift_sight(d), rock, rock.radius_m))
    }

    /// The whole asteroid a rock has become, once one is near enough to land
    /// on it ([`DriftField::land_from`]).
    pub fn drift_asteroid(&self, id: DriftId, key: DriftKey) -> Option<EntityId> {
        let (_, real) = self
            .drift_of(id)
            .ok()?
            .real
            .iter()
            .find(|(k, _)| *k == key)?;
        match real {
            Real::There(e, _) => Some(*e),
            Real::Making(_) => None,
        }
    }

    /// Take one rock out of a field for good: mined, or blown to pieces.
    pub fn take_drift_rock(&mut self, id: DriftId, key: DriftKey) -> EngineResult<()> {
        let d = self
            .drifts
            .iter_mut()
            .find(|d| d.id == id)
            .ok_or_else(no_drift)?;
        d.drift.gone.insert(key);
        d.drift.taken.remove(&key);
        let mut left: Vec<EntityId> = d.solid.remove(&key).into_iter().collect();
        d.real.retain(|(k, real)| {
            if let (true, Real::There(e, _)) = (*k == key, real) {
                left.push(*e);
            }
            *k != key
        });
        left.into_iter().for_each(|e| self.despawn(e));
        Ok(())
    }

    fn drift_sight(&self, d: &PlacedDrift) -> Sight {
        let camera = &self.camera;
        // Wide enough for any window.
        let half = (camera.fov_y_degrees().to_radians() * 0.5).tan() * 2.6;
        let angle = half.atan();
        Sight {
            middle: d.middle,
            turn: d.turn,
            eye: camera.eye(),
            ahead: (camera.target() - camera.eye()).normalize_or(Vec3::NEG_Z),
            cone: angle.sin_cos(),
            lens: crate::pieces::lens_px(camera.fov_y_degrees()),
            time: f64::from(self.time),
        }
    }

    /// Rocks for this frame. The engine calls this, after the game's own code
    /// and before the pieces.
    pub(crate) fn tick_drifts(&mut self) {
        let mut all = std::mem::take(&mut self.drifts);
        for d in &mut all {
            let sight = self.drift_sight(d);
            let first = d.drift.state.known == 0;
            d.drift
                .gather(sight.field_eye(), first || crate::verify::steady_frames());
            let reach = d
                .drift
                .field
                .solid_within_m
                .max(d.drift.field.most_m * LAND_RADII * 1.5);
            let near = match reach > 0.0 {
                true => d
                    .drift
                    .near(sight.field_eye(), f64::from(reach), sight.time),
                false => Vec::new(),
            };
            self.tend_real(d, &sight, &near);
            self.tend_solid(d, &sight, &near);
            d.drift.look(&sight);
            for (ids, lists) in d.batches.iter().zip(&mut d.drift.lists) {
                for (id, list) in ids.iter().zip(lists) {
                    self.swap_instances(*id, list);
                }
            }
        }
        self.drifts = all;
    }

    /// Large rocks near the eye become asteroids with real ground.
    fn tend_real(&mut self, d: &mut PlacedDrift, s: &Sight, near: &[DriftRock]) {
        let eye = s.field_eye();
        let radii = |r: &DriftRock| (r.at.distance(eye) / f64::from(r.radius_m)) as f32;
        let mut keep = Vec::new();
        for (key, real) in std::mem::take(&mut d.real) {
            let rock = d
                .drift
                .rock(key, s.time)
                .filter(|r| radii(r) < LAND_RADII * 1.5);
            let real = match (rock, real) {
                (None, Real::There(e, _)) => {
                    self.despawn(e);
                    d.drift.taken.remove(&key);
                    continue;
                }
                (None, Real::Making(_)) => continue,
                (Some(_), Real::Making(job)) => {
                    // A verify run must not depend on how fast a thread is.
                    let job = job.into_inner().unwrap_or_else(|e| e.into_inner());
                    let made = if crate::verify::steady_frames() {
                        job.wait()
                    } else if let Some(made) = job.poll() {
                        made
                    } else {
                        keep.push((key, Real::Making(Mutex::new(job))));
                        continue;
                    };
                    let body = match made {
                        Ok(body) => body,
                        Err(e) => {
                            eprintln!("engine: a drifting rock cannot be landed on: {e}");
                            continue;
                        }
                    };
                    match self.spawn_asteroid(&body) {
                        Ok(e) => Real::There(e, false),
                        Err(e) => {
                            eprintln!("engine: a drifting rock cannot be landed on: {e}");
                            continue;
                        }
                    }
                }
                (Some(_), there) => there,
            };
            if let (Some(r), Real::There(e, shown)) = (rock, real) {
                let _ = self.set_place(e, d.place(s, &r, 1.0));
                let there = shown || self.pieces_state(e).is_some_and(|p| p.shown > 0);
                if there {
                    d.drift.taken.insert(key);
                }
                keep.push((key, Real::There(e, there)));
            }
        }
        d.real = keep;
        let least = d.drift.field.land_from_m;
        for r in near {
            if d.real.len() >= LANDABLE {
                break;
            }
            if r.radius_m < least
                || radii(r) > LAND_RADII
                || d.real.iter().any(|(k, _)| *k == r.key)
            {
                continue;
            }
            let Some(body) = d.drift.model(r.model).body.clone() else {
                continue;
            };
            let radius = r.radius_m;
            match Job::start("asteroid", move || body.of_radius(radius)) {
                Ok(job) => d.real.push((r.key, Real::Making(Mutex::new(job)))),
                Err(e) => eprintln!("engine: a drifting rock cannot be landed on: {e}"),
            }
        }
        d.drift.state.landable = d.drift.taken.len();
    }

    /// Rocks near the eye stop bodies. At most one or two are made a frame.
    fn tend_solid(&mut self, d: &mut PlacedDrift, s: &Sight, near: &[DriftRock]) {
        let eye = s.field_eye();
        let within = f64::from(d.drift.field.solid_within_m);
        let close = |r: &&DriftRock, more: f64| {
            r.at.distance(eye) - f64::from(r.radius_m) < within * more
                && !d.drift.taken.contains(&r.key)
        };
        let stay: HashSet<DriftKey> = near
            .iter()
            .filter(|r| close(r, 1.3))
            .map(|r| r.key)
            .collect();
        let wanted: Vec<DriftRock> = near.iter().filter(|r| close(r, 1.0)).copied().collect();
        let gone: Vec<DriftKey> = d
            .solid
            .keys()
            .filter(|k| !stay.contains(k))
            .copied()
            .collect();
        for key in gone {
            if let Some(e) = d.solid.remove(&key) {
                self.despawn(e);
            }
        }
        let mut made = 0;
        for r in wanted {
            if made >= 2 || d.solid.len() >= SOLID {
                break;
            }
            if within <= 0.0 || d.solid.contains_key(&r.key) {
                continue;
            }
            made += 1;
            let model = d.drift.model(r.model);
            let scale = r.radius_m / model.radius_m;
            let Ok(shape) = SolidMesh::new(&model.solid, &Place::default().with_scale(scale))
            else {
                continue;
            };
            let e = self.spawn_pivot(d.place(s, &r, 1.0));
            match self.add_body(e, Body::kinematic().shape(BodyShape::Solid(shape))) {
                Ok(()) => drop(d.solid.insert(r.key, e)),
                Err(_) => self.despawn(e),
            }
        }
        let now: Vec<_> = (d.solid.iter())
            .filter_map(|(k, e)| Some((*e, d.place(s, &d.drift.rock(*k, s.time)?, 1.0))))
            .collect();
        for (e, at) in now {
            let _ = self.set_place(e, at);
        }
        d.drift.state.solid = d.solid.len();
    }
}

fn no_drift() -> EngineError {
    EngineError::InvalidValue("no such field of drifting rocks in this world".into())
}
