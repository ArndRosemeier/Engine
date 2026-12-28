//! Things that look solid and stop nobody, found in the World: see
//! [`crate::walk_through`].

use super::world_scan::{radius_from_env, reach, Watch};
use super::{EntityId, World, WorldScan};
use crate::color::rgb;
use crate::error::{EngineError, EngineResult};
use crate::fast_map::HashSet;
use crate::floating;
use crate::platform::time::Instant;
use crate::portal::SpaceId;
use crate::walk_through::{self, Options, Scene, Standing, WalkThroughReport, STEP_M, TALL_M};
use glam::Vec3;

/// What [`World::find_walk_through_with`] looks at.
#[derive(Clone, Copy, Default)]
pub struct WalkThroughScan<'a> {
    /// Which meshes: radius, centre, triangle budget, instanced ones too.
    pub world: WorldScan,
    pub options: Options,
    /// Where the ground is, for a scene whose land is not in the world.
    /// `None`: the voxel terrain and height field of the world.
    pub ground: Option<&'a floating::Solid<'a>>,
}

/// Posts and the `ENGINE_WALK_THROUGH` watcher.
#[derive(Debug, Default)]
pub(crate) struct WalkThroughState {
    pub(super) marks: Option<EntityId>,
    watch: Option<Watch>,
    /// What one passes on purpose. Mutate only via `World::set_passable`
    /// (and despawn).
    pub(super) passable: HashSet<EntityId>,
}

impl WalkThroughState {
    /// Whether one passes through `id` on purpose.
    pub(super) fn passable(&self, id: EntityId) -> bool {
        self.passable.contains(&id)
    }
}

impl World {
    /// Everything in the scene that looks solid and stops nobody. See
    /// [`crate::walk_through`].
    pub fn find_walk_through(&mut self) -> WalkThroughReport {
        self.find_walk_through_with(&WalkThroughScan::default())
    }

    /// [`Self::find_walk_through`] with a radius, tolerances or a ground of
    /// your own. In a streamed world keep the radius within the voxel
    /// ground round the camera (about 100 m).
    pub fn find_walk_through_with(&mut self, scan: &WalkThroughScan) -> WalkThroughReport {
        let started = Instant::now();
        // (Boxes and bodies put there since the last step count too.)
        self.physics.refresh_queries();
        let world = &*self;
        let mut found = world.scan_meshes(&scan.world);
        let ground = |p: Vec3| match scan.ground {
            Some(ground) => ground(p),
            None => {
                (world.height_field.as_ref()).is_some_and(|f| p.y <= f.height_at(p.x, p.z))
                    || (world.voxel_terrain.as_ref()).is_some_and(|t| t.is_solid(p))
                    || world.placed_lands().iter().any(|l| l.is_solid(p))
            }
        };
        let body = |p: Vec3, r: f32| {
            world.physics.stops_near(p, r)
                || (world.solids.near(p, r).iter()).any(|s| s.distance(p) < r)
        };
        let stops = |p: Vec3, r: f32| ground(p) || body(p, r);
        // Not under the feet, and not over the head of whoever stands there.
        let within_reach = |p: Vec3| {
            let floor = |down: f32| ground(p - Vec3::Y * down);
            if floor(0.0) || floor(STEP_M) {
                return false;
            }
            let wet = (world.water_level_at(p.x, p.y, p.z)).is_some_and(|level| level > p.y);
            let steps = ((TALL_M - STEP_M) / 0.2).ceil() as i32;
            wet || (1..=steps).any(|k| {
                let down = STEP_M + (TALL_M - STEP_M) * k as f32 / steps as f32;
                floor(down) || body(p - Vec3::Y * down, 0.1)
            })
        };
        let standing: Vec<Standing> = (found.standing.iter())
            .filter(|s| s.space == SpaceId::DEFAULT.raw() && !s.worn && !s.passable)
            .filter(|s| !floating::shines(s.mesh) && !s.cut_out(world))
            .map(|s| Standing {
                mesh: s.mesh,
                transform: s.transform,
                source: s.source,
            })
            .collect();
        let scene = Scene {
            stops: &stops,
            within_reach: &within_reach,
        };
        let (spots, cells) = walk_through::find(&standing, &scene, &scan.options);
        let sources = found.sources.remove(&SpaceId::DEFAULT.raw());
        WalkThroughReport {
            spots,
            cells,
            sources: sources.unwrap_or_default(),
            notes: found.notes,
            elapsed: started.elapsed(),
        }
    }

    /// Says that one passes through `id` on purpose (a curtain, a heap of
    /// straw, a cobweb, a fern): [`Self::find_walk_through`] leaves it out,
    /// and no foot is set down on it.
    pub fn set_passable(&mut self, id: EntityId, passable: bool) -> EngineResult<()> {
        if !self.entities.contains_key(&id) {
            return Err(EngineError::UnknownEntity);
        }
        let changed = if passable {
            self.walk_through.passable.insert(id)
        } else {
            self.walk_through.passable.remove(&id)
        };
        if changed {
            self.ground.mark_dirty(id);
        }
        Ok(())
    }

    /// Marks every spot of `report` with an orange post (replacing earlier
    /// ones) and returns how many there are.
    pub fn show_walk_through(&mut self, report: &WalkThroughReport) -> usize {
        self.clear_walk_through_marks();
        if !report.is_clean() {
            let at = report.spots.iter().map(|i| (i.centre(), Vec3::ZERO));
            self.walk_through.marks = Some(self.spawn_marks(at, rgb(255, 130, 0)));
        }
        report.spots.len()
    }

    /// Removes the posts placed by [`Self::show_walk_through`].
    pub fn clear_walk_through_marks(&mut self) {
        if let Some(id) = self.walk_through.marks.take() {
            self.despawn(id);
        }
    }

    pub(crate) fn walk_through_watching(&self) -> bool {
        self.walk_through.watch.is_some()
    }

    /// `ENGINE_WALK_THROUGH`: unset or `0` off, `1` 40 m around the camera,
    /// a number that many metres, `all` the whole world.
    pub(crate) fn watch_walk_through_from_env(&mut self) {
        let Some(radius) = radius_from_env("ENGINE_WALK_THROUGH", 40.0) else {
            return;
        };
        println!(
            "walk-through watch on ({}): what looks solid and stops nobody is marked with orange posts",
            reach(radius)
        );
        self.walk_through.watch = Some(Watch::new(WorldScan {
            radius,
            ..WorldScan::default()
        }));
    }

    pub(crate) fn tick_walk_through_watch(&mut self, dt: f32) {
        let (eye, epoch) = (self.camera.eye(), self.scene_epoch);
        let watch = self.walk_through.watch.as_mut();
        let Some(world) = watch.and_then(|w| w.due(dt, eye, epoch)) else {
            return;
        };
        let report = self.find_walk_through_with(&WalkThroughScan {
            world,
            ..Default::default()
        });
        let found = (self.show_walk_through(&report), report.cells);
        let epoch = self.scene_epoch;
        let watch = self.walk_through.watch.as_mut().expect("watch still on");
        if watch.done(eye, epoch, report.elapsed, found) {
            println!("{}", report.summary(15));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lod::LodLevel;
    use crate::mesh::Shape;
    use crate::place::Place;
    use crate::solids::{fit::fit, Solid};

    /// Four pillars: one with nothing, one with a collider box read off its
    /// mesh, one with a cheap solid and one passed on purpose. Only the
    /// first is told of. A slab over everybody's head and a kerb stop
    /// nobody and need not.
    #[test]
    fn a_pillar_without_a_body_is_found() {
        let mut world = World::new();
        let grey = rgb(120, 120, 120);
        let pillar = Shape::box_at((0.0, 1.0, 0.0), (0.4, 2.0, 0.4), grey).unwrap();
        let boxes = fit(&pillar.build(), 0.25);
        let set = world.spawn_instanced(pillar.clone());
        let places = [0.0, 5.0, 10.0].map(|x| Place::new(x, 0.0, 0.0));
        world.set_instances(set, &places).unwrap();
        for b in &boxes {
            let (at, half) = b.at(&places[1]);
            world.add_collider_box(at, half).unwrap();
        }
        world
            .add_solids(vec![Solid::post((10.0, 0.0, 0.0), 0.2, 2.0)])
            .unwrap();
        let curtain = world.spawn(pillar);
        world
            .set_place(curtain, Place::new(15.0, 0.0, 0.0))
            .unwrap();
        world.set_passable(curtain, true).unwrap();
        for (y, high) in [(3.0, 0.2), (0.1, 0.2)] {
            world.spawn(Shape::box_at((20.0, y, 0.0), (2.0, high, 2.0), grey).unwrap());
        }
        let level = |p: Vec3| p.y <= 0.0;
        let scan = WalkThroughScan {
            ground: Some(&level),
            ..Default::default()
        };
        let report = world.find_walk_through_with(&scan);
        assert_eq!(report.spots.len(), 1, "{report}");
        assert!(report.spots[0].centre().x.abs() < 0.1, "{report}");
        assert_eq!(world.show_walk_through(&report), 1);
        assert_eq!(world.find_walk_through_with(&scan).spots.len(), 1);
        world.set_passable(set, true).unwrap();
        assert!(world.find_walk_through_with(&scan).is_clean());
        // A stream's tile puts down copies of a model, which is named once.
        let pillar = Shape::box_at((0.0, 1.0, 0.0), (0.4, 2.0, 0.4), grey).unwrap();
        let model = world.spawn_lod(vec![LodLevel::new(pillar, 50.0)]).unwrap();
        let near = world.lod_levels(model).unwrap()[0];
        world.set_name(near, "pillar");
        let places = [Place::new(0.0, 0.0, 9.0)];
        world.spawn_tile_lod(model, &places, 50.0).unwrap();
        let report = world.find_walk_through_with(&scan);
        assert_eq!(report.source_name(report.spots[0].source), "pillar");
        world.set_passable(near, true).unwrap();
        assert!(world.find_walk_through_with(&scan).is_clean());
    }
}
