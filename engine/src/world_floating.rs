//! Things hanging in the air, found in the World: see [`crate::floating`].

use super::world_scan::{radius_from_env, reach, Watch};
use super::{EntityId, World, WorldScan};
use crate::color::rgb;
use crate::error::{EngineError, EngineResult};
use crate::floating::{self, FloatReport, Options, Standing};
use crate::portal::SpaceId;
use glam::Vec3;
use std::collections::HashSet;
use std::time::Instant;

/// What [`World::find_floating_with`] looks at.
#[derive(Clone, Copy)]
pub struct FloatScan<'a> {
    /// Which meshes: radius, centre, triangle budget, instanced ones too.
    pub world: WorldScan,
    pub options: Options,
    /// Where the ground is, for a scene whose land is not in the world (a
    /// dungeon's dressing without its rock). `None`: the voxel terrain and
    /// height field of the world.
    pub ground: Option<&'a floating::Solid<'a>>,
}

impl std::fmt::Debug for FloatScan<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FloatScan")
            .field("world", &self.world)
            .field("options", &self.options)
            .field("own_ground", &self.ground.is_some())
            .finish()
    }
}

impl Default for FloatScan<'_> {
    fn default() -> Self {
        Self {
            world: WorldScan::default(),
            options: Options::default(),
            ground: None,
        }
    }
}

/// Posts and the `ENGINE_FLOATING` watcher.
#[derive(Debug, Default)]
pub(crate) struct FloatState {
    pub(super) marks: Option<EntityId>,
    watch: Option<Watch>,
    /// What is in the air on purpose. Mutate only via `World::set_airborne`
    /// (and despawn).
    pub(super) airborne: HashSet<EntityId>,
}

impl World {
    /// Everything in the scene that hangs in the air. See [`crate::floating`].
    pub fn find_floating(&self) -> FloatReport {
        self.find_floating_with(&FloatScan::default())
    }

    /// [`Self::find_floating`] with a radius, tolerances or a ground of
    /// your own. In a streamed world keep the radius within the voxel
    /// ground round the camera (about 100 m).
    pub fn find_floating_with(&self, scan: &FloatScan) -> FloatReport {
        let started = Instant::now();
        let found = self.scan_meshes(&scan.world);
        let land = |p: Vec3| {
            (self.height_field.as_ref()).is_some_and(|f| p.y <= f.height_at(p.x, p.z))
                || (self.voxel_terrain.as_ref()).is_some_and(|t| t.is_solid(p))
        };
        let nothing = |_: Vec3| false;
        let mut report = FloatReport {
            notes: found.notes,
            ..Default::default()
        };
        for (space, sources) in found.sources {
            let standing: Vec<Standing> = (found.standing.iter())
                .filter(|s| s.space == space && !s.worn && !s.airborne)
                .map(|s| Standing {
                    mesh: s.mesh,
                    transform: s.transform,
                    source: s.source,
                    split: !s.copy,
                    glows: floating::shines(s.mesh),
                })
                .collect();
            // The land is in the default space; the others are rooms of
            // their own, which stand on whatever they are made of.
            let solid: &floating::Solid = match scan.ground {
                Some(ground) => ground,
                None if space == SpaceId::DEFAULT.raw() => &land,
                None => &nothing,
            };
            let mut one = floating::find(&standing, found.centre.as_dvec3(), solid, &scan.options);
            let base = report.sources.len() as u32;
            for i in &mut one.islands {
                i.sources.iter_mut().for_each(|s| *s += base);
            }
            report.bodies += one.bodies;
            report.islands.extend(one.islands);
            report.notes.extend(one.notes);
            report.sources.extend(sources);
        }
        (report.islands).sort_by(|a, b| b.size().total_cmp(&a.size()));
        report.elapsed = started.elapsed();
        report
    }

    /// Says that `id` is in the air on purpose (a bird, a hovering stone, a
    /// ghost's lamp): [`Self::find_floating`] leaves it out. Things it
    /// touches still have to stand on something else.
    pub fn set_airborne(&mut self, id: EntityId, airborne: bool) -> EngineResult<()> {
        if !self.entities.contains_key(&id) {
            return Err(EngineError::UnknownEntity);
        }
        if airborne {
            self.floating.airborne.insert(id);
        } else {
            self.floating.airborne.remove(&id);
        }
        Ok(())
    }

    /// Marks every island of `report` that does not shine by itself with a
    /// cyan post (replacing earlier ones) and returns how many there are.
    pub fn show_floating(&mut self, report: &FloatReport) -> usize {
        self.clear_floating_marks();
        let n = report.hanging().count();
        if n > 0 {
            let at = report.hanging().map(|i| (i.centre(), Vec3::ZERO));
            self.floating.marks = Some(self.spawn_marks(at, rgb(0, 230, 255)));
        }
        n
    }

    /// Removes the posts placed by [`Self::show_floating`].
    pub fn clear_floating_marks(&mut self) {
        if let Some(id) = self.floating.marks.take() {
            self.despawn(id);
        }
    }

    pub(crate) fn float_watching(&self) -> bool {
        self.floating.watch.is_some()
    }

    /// `ENGINE_FLOATING`: unset or `0` off, `1` 100 m around the camera
    /// (as far as the voxel ground surely reaches), a number that many
    /// metres, `all` the whole world.
    pub(crate) fn watch_floating_from_env(&mut self) {
        let Some(radius) = radius_from_env("ENGINE_FLOATING", 100.0) else {
            return;
        };
        println!(
            "floating watch on ({}): what hangs in the air is marked with cyan posts",
            reach(radius)
        );
        self.floating.watch = Some(Watch::new(WorldScan {
            radius,
            ..WorldScan::default()
        }));
    }

    pub(crate) fn tick_float_watch(&mut self, dt: f32) {
        let (eye, epoch) = (self.camera.eye(), self.scene_epoch);
        let Some(world) = (self.floating.watch.as_mut()).and_then(|w| w.due(dt, eye, epoch)) else {
            return;
        };
        let report = self.find_floating_with(&FloatScan {
            world,
            ..Default::default()
        });
        let found = (self.show_floating(&report), report.bodies);
        let epoch = self.scene_epoch;
        let watch = self.floating.watch.as_mut().expect("watch still on");
        if watch.done(eye, epoch, report.elapsed, found) {
            println!("{}", report.summary(15));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Shape;
    use crate::place::Place;

    /// Copies of a model count as one body each; two spaces do not hold
    /// each other's things, and the posts are never reported.
    #[test]
    fn copies_spaces_and_posts() {
        let mut world = World::new();
        let ball = Shape::ball((0.0, 0.0, 0.0), 0.5, rgb(120, 120, 120)).unwrap();
        let id = world.spawn_instanced(ball);
        let places = [0.4, 1.3, 4.0].map(|y| Place::new(0.0, y, 0.0));
        world.set_instances(id, &places).unwrap();
        let level = |p: Vec3| p.y <= 0.0;
        let scan = FloatScan {
            ground: Some(&level),
            ..Default::default()
        };
        let report = world.find_floating_with(&scan);
        assert_eq!((report.bodies, report.islands.len()), (3, 1), "{report}");
        assert!((report.islands[0].centre().y - 4.0).abs() < 1e-3);
        assert_eq!(world.show_floating(&report), 1);
        assert_eq!(world.find_floating_with(&scan).islands.len(), 1);
        assert_eq!(world.find_floating().islands.len(), 2, "no land at all");
        world.set_airborne(id, true).unwrap();
        assert!(world.find_floating().is_clean(), "it flies on purpose");
    }
}
