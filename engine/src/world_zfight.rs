//! Z-fighting checks on the World: see [`crate::zfight`].

use super::world_scan::Watch;
use super::{EntityId, World};
use crate::color::rgb;
use crate::fast_map::HashSet;
use crate::platform::time::Instant;
use crate::portal::SpaceId;
use crate::zfight::{self, Options, ZFightReport};
use glam::Vec3;

/// What [`World::find_z_fighting_with`] looks at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldScan {
    pub options: Options,
    /// Only meshes (or instances) reaching within this many metres of
    /// `centre`. `None` scans the whole world.
    pub radius: Option<f32>,
    /// Where `radius` is measured from; `None` is the camera.
    pub centre: Option<Vec3>,
    /// Take in this many triangles at most, the nearest to `centre` (the scan
    /// says so in its notes, and how far it got). Keeps a huge forest from
    /// stalling the frame.
    pub max_triangles: usize,
    /// Instanced meshes and LOD sets (forests, scattered props) too.
    pub instanced: bool,
    /// Leave out clashes buried under the terrain height field (the bottoms
    /// of rocks and trees sunk into the ground), which nobody can see.
    pub skip_under_terrain: bool,
}

impl Default for WorldScan {
    fn default() -> Self {
        Self {
            options: Options::default(),
            radius: None,
            centre: None,
            max_triangles: 4_000_000,
            instanced: true,
            skip_under_terrain: true,
        }
    }
}

impl WorldScan {
    /// Everything within `radius` metres of the camera.
    pub fn around_camera(radius: f32) -> Self {
        Self {
            radius: Some(radius),
            ..Self::default()
        }
    }
}

/// Most posts [`World::show_z_fighting`] puts up (the worst spots first).
pub const MAX_Z_FIGHTING_MARKS: usize = 500;

/// Z-fighting markers and the `ENGINE_ZFIGHT` watcher.
#[derive(Debug, Default)]
pub(crate) struct ZFightState {
    pub(super) marks: Option<EntityId>,
    watch: Option<Watch>,
}

impl World {
    /// Give an entity a name for debugging tools: z-fighting reports use
    /// it instead of "entity 12". Despawning forgets it.
    pub fn set_name(&mut self, id: EntityId, name: impl Into<String>) {
        self.entity_names.insert(id, name.into());
    }

    /// The name given with [`Self::set_name`].
    pub fn name(&self, id: EntityId) -> Option<&str> {
        self.entity_names.get(&id).map(String::as_str)
    }

    /// Every z-fighting clash in the scene: entities (with their instances
    /// and the detailed level of LOD sets), each space on its own. Water,
    /// terrain clipmaps, skinned characters and the markers themselves are
    /// left out. See [`crate::zfight`].
    pub fn find_z_fighting(&self) -> ZFightReport {
        self.find_z_fighting_with(&WorldScan::default())
    }

    /// [`Self::find_z_fighting`] with a radius, triangle budget or other
    /// options.
    pub fn find_z_fighting_with(&self, scan: &WorldScan) -> ZFightReport {
        let t = Instant::now();
        let super::world_scan::Found {
            standing: jobs,
            sources: per_space,
            notes,
            ..
        } = self.scan_meshes(scan);
        let mut notes = notes;

        use rayon::prelude::*;
        let mut report = ZFightReport::default();
        for (space, sources) in per_space {
            let tris: Vec<zfight::Tri> = jobs
                .par_iter()
                .filter(|j| j.space == space)
                .flat_map_iter(|j| {
                    zfight::triangles_tinted(j.mesh, j.transform, j.tint, j.look(), j.source)
                })
                .collect();
            let mut clashes = zfight::find(&tris, &scan.options);
            // Two see-through layers (a waterfall's core and its skin) write
            // no depth: they blend in the order they are drawn, every frame
            // the same.
            let blended: HashSet<u32> = (jobs.iter())
                .filter(|j| j.space == space && self.blends(j.material()))
                .map(|j| j.source)
                .collect();
            clashes.retain(|c| !c.sources.iter().all(|s| blended.contains(s)));
            if scan.skip_under_terrain && space == SpaceId::DEFAULT.raw() {
                if let Some(field) = &self.height_field {
                    let before = clashes.len();
                    // Under the surface by more than a centimetre: hidden.
                    clashes.retain(|c| {
                        let p = c.at.as_vec3();
                        p.y > field.height_at(p.x, p.z) - 0.01
                    });
                    let buried = before - clashes.len();
                    if buried > 0 {
                        notes.push(format!(
                            "{buried} clashes under the terrain left out (nobody sees them)"
                        ));
                    }
                }
            }
            report.merge(ZFightReport {
                triangles: tris.len(),
                clashes,
                sources,
                notes: Vec::new(),
                elapsed: Default::default(),
            });
        }
        report.notes = notes;
        report.elapsed = t.elapsed();
        report
    }

    /// Marks every flickering spot of `report` with a glowing magenta post
    /// (replacing earlier marks) and returns how many spots there are. Only
    /// the worst [`MAX_Z_FIGHTING_MARKS`] get a post, so a badly broken
    /// scene stays drawable. The posts are left out of later scans.
    pub fn show_z_fighting(&mut self, report: &ZFightReport) -> usize {
        self.clear_z_fighting_marks();
        let spots = report.spots(2.0);
        if spots.is_empty() {
            return 0;
        }
        let at = spots.iter().map(|s| (s.at.as_vec3(), s.normal.as_vec3()));
        let id = self.spawn_marks(at, rgb(255, 0, 255));
        self.zfight.marks = Some(id);
        spots.len()
    }

    /// Removes the posts placed by [`Self::show_z_fighting`].
    pub fn clear_z_fighting_marks(&mut self) {
        if let Some(id) = self.zfight.marks.take() {
            self.despawn(id);
        }
    }

    /// Finds z-fighting around the camera (250 m), prints the report and
    /// marks the spots. The one-line debugging call.
    pub fn check_z_fighting(&mut self) -> ZFightReport {
        let report = self.find_z_fighting_with(&WorldScan::around_camera(250.0));
        println!("{report}");
        self.show_z_fighting(&report);
        report
    }

    /// Keep checking while the app runs: scan with `scan` (its radius
    /// follows the camera) whenever the scene changes or the camera moves a
    /// quarter of the radius, print what changed and keep the marks up.
    /// `None` stops and removes the marks. `ENGINE_ZFIGHT=1` turns this on
    /// for any app.
    pub fn watch_z_fighting(&mut self, scan: Option<WorldScan>) {
        self.zfight.watch = scan.map(Watch::new);
        if self.zfight.watch.is_none() {
            self.clear_z_fighting_marks();
        }
    }

    /// Whether the z-fighting watcher runs (it reads every mesh, so CPU
    /// copies are kept meanwhile).
    pub(crate) fn zfight_watching(&self) -> bool {
        self.zfight.watch.is_some()
    }

    /// `ENGINE_ZFIGHT`: unset or `0` off, `1` 250 m around the camera, a
    /// number that many metres, `all` the whole world.
    pub(crate) fn watch_z_fighting_from_env(&mut self) {
        let Some(radius) = super::world_scan::radius_from_env("ENGINE_ZFIGHT", 250.0) else {
            return;
        };
        println!(
            "z-fighting watch on ({}): spots are marked with magenta posts",
            super::world_scan::reach(radius)
        );
        self.watch_z_fighting(Some(WorldScan {
            radius,
            ..WorldScan::default()
        }));
    }

    pub(crate) fn tick_zfight_watch(&mut self, dt: f32) {
        let (eye, epoch) = (self.camera.eye(), self.scene_epoch);
        let Some(scan) = (self.zfight.watch.as_mut()).and_then(|w| w.due(dt, eye, epoch)) else {
            return;
        };
        let report = self.find_z_fighting_with(&scan);
        let spots = self.show_z_fighting(&report);
        let found = (spots, report.doubled().count());
        let epoch = self.scene_epoch;
        let watch = self.zfight.watch.as_mut().expect("watch still on");
        if watch.done(eye, epoch, report.elapsed, found) {
            println!("{}", report.summary(15));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom_material::CustomMaterial;
    use crate::lod::LodLevel;
    use crate::mesh::Mesh;
    use crate::mesh::Shape;
    use crate::place::Place;

    fn ground() -> Mesh {
        Shape::box_at((0.0, -0.05, 0.0), (40.0, 0.1, 40.0), rgb(90, 120, 70)).unwrap()
    }

    fn rug(x: f32) -> Mesh {
        Shape::box_at((x, 0.0, 0.0), (2.0, 0.0001, 1.0), rgb(160, 30, 30)).unwrap()
    }

    #[test]
    fn finds_a_rug_on_the_ground_and_marks_it() {
        let mut world = World::new();
        world.spawn(ground());
        world.place(rug(0.0), Place::new(5.0, 0.0, 5.0)).unwrap();
        let report = world.find_z_fighting();
        assert!(!report.is_clean(), "{report}");
        let spot = report.spots(10.0)[0];
        assert!((spot.at.x - 5.0).abs() < 1.0, "{spot:?}");
        assert!((spot.area - 2.0).abs() < 1e-3, "{}", spot.area);

        assert_eq!(world.show_z_fighting(&report), 1);
        // The posts themselves are never reported, and replacing them keeps one.
        let again = world.find_z_fighting();
        assert_eq!(again.spots(10.0).len(), 1);
        world.show_z_fighting(&again);
        assert_eq!(world.entity_count(), 3);
        world.clear_z_fighting_marks();
        assert_eq!(world.entity_count(), 2);
    }

    #[test]
    fn instances_lods_and_radius() {
        let mut world = World::new();
        world.spawn(ground());
        // Two instances of one rug, overlapping each other and the ground.
        let id = world.spawn_instanced(rug(0.0));
        world
            .set_instances(
                id,
                &[Place::new(-10.0, 0.0, 0.0), Place::new(-9.0, 0.0, 0.0)],
            )
            .unwrap();
        // A LOD set whose levels stand in the same place: not a clash.
        let block = |c| Shape::box_at((0.0, 0.5, 0.0), (1.0, 1.0, 1.0), c).unwrap();
        world
            .spawn_lod_at(
                vec![
                    LodLevel::new(block(rgb(200, 200, 200)), 20.0),
                    LodLevel::new(block(rgb(100, 100, 100)), 80.0),
                ],
                &[Place::new(10.0, 0.0, 10.0)],
            )
            .unwrap();
        let report = world.find_z_fighting_with(&WorldScan {
            options: Options::ground_at(0.0),
            ..WorldScan::default()
        });
        let spots = report.spots(10.0);
        assert!(spots.iter().all(|s| s.at.x < 0.0), "{report}");
        assert!(!spots.is_empty());

        // Only 5 m around (10, 0, 10): the rugs are out of reach.
        let near = world.find_z_fighting_with(&WorldScan {
            options: Options::ground_at(0.0),
            radius: Some(5.0),
            centre: Some(Vec3::new(10.0, 0.0, 10.0)),
            ..WorldScan::default()
        });
        assert!(near.is_clean(), "{near}");
    }

    #[test]
    #[ignore = "full"]
    fn two_see_through_layers_do_not_fight_but_glass_on_a_wall_does() {
        let mut world = World::new();
        let code = "fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut { return base; }";
        let clear = CustomMaterial::new("clear", code).see_through();
        let clear = world.add_material(clear).unwrap();
        let floor = world.spawn(ground());
        let sheet = world.spawn(rug(0.0));
        world.set_custom_material(sheet, clear).unwrap();
        assert!(!world.find_z_fighting().is_clean());
        world.set_custom_material(floor, clear).unwrap();
        assert!(world.find_z_fighting().is_clean());
    }

    #[test]
    fn a_tiny_budget_says_what_it_skipped() {
        let mut world = World::new();
        world.spawn(ground());
        world.spawn(rug(0.0));
        let report = world.find_z_fighting_with(&WorldScan {
            max_triangles: 12,
            ..WorldScan::default()
        });
        assert_eq!(report.triangles, 12);
        assert!(
            report.notes.iter().any(|n| n.contains("stopped")),
            "{report}"
        );
    }

    /// What is at one's feet is looked at, whatever the world lists first.
    #[test]
    fn a_scan_over_its_budget_takes_the_nearest() {
        let mut world = World::new();
        world.spawn(ground());
        world.spawn(rug(0.0));
        let near = [world.spawn(ground()), world.spawn(rug(0.0))];
        for id in near {
            world.set_place(id, Place::new(200.0, 0.0, 0.0)).unwrap();
        }
        let scan = |x: f32, max_triangles| WorldScan {
            centre: Some(Vec3::new(x, 0.0, 0.0)),
            max_triangles,
            ..WorldScan::default()
        };
        let report = world.find_z_fighting_with(&scan(200.0, 24));
        let spots = report.spots(2.0);
        assert!(!spots.is_empty(), "the rug at x 200 clashes: {report}");
        assert!(spots.iter().all(|s| s.at.x > 100.0), "{report}");
        let whole = world.find_z_fighting_with(&scan(200.0, 48));
        assert!(whole.notes.is_empty(), "{whole}");
    }

    #[test]
    fn the_watch_rescans_after_changes() {
        let mut world = World::new();
        world.spawn(ground());
        world.watch_z_fighting(Some(WorldScan::default()));
        world.tick_zfight_watch(0.1);
        assert!(world.zfight.marks.is_none());
        let rug = world.spawn(rug(0.0));
        world.tick_zfight_watch(2.0);
        assert!(world.zfight.marks.is_some());
        world.despawn(rug);
        world.tick_zfight_watch(2.0);
        assert!(world.zfight.marks.is_none());
        world.watch_z_fighting(None);
    }

    #[test]
    #[ignore = "full"]
    fn a_badly_broken_scene_gets_a_limited_number_of_posts() {
        let mut world = World::new();
        world.spawn(
            Shape::box_at((0.0, -0.05, 0.0), (400.0, 0.1, 400.0), rgb(90, 120, 70)).unwrap(),
        );
        for i in 0..30 {
            for j in 0..30 {
                world
                    .place(
                        rug(0.0),
                        Place::new(i as f32 * 6.0 - 90.0, 0.0, j as f32 * 6.0 - 90.0),
                    )
                    .unwrap();
            }
        }
        let report = world.find_z_fighting();
        let spots = world.show_z_fighting(&report);
        assert!(spots > MAX_Z_FIGHTING_MARKS, "{spots}");
        let marks = world.zfight.marks.expect("posts");
        let all = world.entities[&marks].mesh.positions.len();
        // One spot's post, for scale.
        let mut one = report.clone();
        one.clashes.truncate(1);
        world.show_z_fighting(&one);
        let marks = world.zfight.marks.expect("post");
        let per_spot = world.entities[&marks].mesh.positions.len();
        assert_eq!(all, per_spot * MAX_Z_FIGHTING_MARKS);
    }

    #[test]
    fn clashes_buried_under_the_terrain_are_left_out() {
        let rules = crate::proc_terrain::demo_terrain_rules();
        let mut world = World::new();
        world.set_proc_terrain(crate::proc_terrain::ProcTerrain::gpu_clipmap(
            rules,
            Default::default(),
        ));
        let h = world.proc_height_at(5.0, 5.0);
        // Two rocks sunk into the ground with only their bottoms in one
        // plane, and two rugs of different colours on top of each other well
        // above it.
        world
            .place(
                Shape::box_at((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), rgb(120, 120, 120)).unwrap(),
                Place::new(5.0, h - 0.4, 5.0),
            )
            .unwrap();
        world
            .place(
                Shape::box_at((0.0, 0.1, 0.0), (1.0, 1.2, 1.0), rgb(140, 130, 120)).unwrap(),
                Place::new(5.4, h - 0.4, 5.3),
            )
            .unwrap();
        world
            .place(rug(0.0), Place::new(5.0, h + 3.0, 5.0))
            .unwrap();
        world
            .place(
                Shape::box_at((0.5, 0.0, 0.0), (2.0, 0.0001, 1.0), rgb(30, 30, 160)).unwrap(),
                Place::new(5.0, h + 3.0, 5.0),
            )
            .unwrap();
        let report = world.find_z_fighting();
        assert!(
            report.fighting().all(|c| c.at.y > h as f64 + 2.0),
            "{report}"
        );
        assert!(!report.is_clean(), "{report}");
        assert!(
            report.notes.iter().any(|n| n.contains("under the terrain")),
            "{report}"
        );
        let all = world.find_z_fighting_with(&WorldScan {
            skip_under_terrain: false,
            ..WorldScan::default()
        });
        assert!(all.fighting().count() > report.fighting().count(), "{all}");
    }
}
