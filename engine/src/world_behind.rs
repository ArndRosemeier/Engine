//! Faces seen from behind, found in the World: see [`crate::behind`].

use super::{World, WorldScan};
use crate::behind::{self, BehindReport, Options};
use crate::platform::time::Instant;
use crate::portal::SpaceId;
use crate::rng::SplitMix64;
use crate::zfight::{self, Tri};
use glam::{DVec3, Vec3};

impl World {
    /// What a person sees from behind, standing at any of the `eyes` in the
    /// default space: open walls, missing bottoms, roofs without a ceiling.
    /// See-through things are drawn from both sides and left out, as are
    /// the things [`Self::find_z_fighting`] leaves out. See
    /// [`crate::behind`].
    pub fn find_seen_from_behind(
        &self,
        scan: &WorldScan,
        eyes: &[Vec3],
        opt: &Options,
    ) -> BehindReport {
        let started = Instant::now();
        let found = self.scan_meshes(scan);
        let here = SpaceId::DEFAULT.raw();
        let tris: Vec<Tri> = (found.standing.iter())
            .filter(|s| s.space == here && !s.worn)
            .flat_map(|s| {
                let solid = s.mesh.opaque_index_count / 3;
                zfight::triangles_tinted(s.mesh, s.transform, s.tint, 0, s.source)
                    .into_iter()
                    .take(solid)
            })
            .collect();
        let land = |p: Vec3| {
            (self.height_field.as_ref()).is_some_and(|f| p.y <= f.height_at(p.x, p.z))
                || (self.voxel_terrain.as_ref()).is_some_and(|t| t.is_solid(p))
                || self.placed_lands().iter().any(|l| l.is_solid(p))
        };
        let at: Vec<DVec3> = eyes.iter().map(|e| e.as_dvec3()).collect();
        BehindReport {
            found: behind::find(&tris, &at, opt, land),
            triangles: tris.len(),
            eyes: eyes.len(),
            sources: (found.sources.into_iter())
                .find(|(space, _)| *space == here)
                .map_or_else(Vec::new, |(_, names)| names),
            notes: found.notes,
            elapsed: started.elapsed(),
        }
    }

    /// Up to `count` places for a person's eyes (`tall` metres over the
    /// ground) that one can walk to from `feet` without going farther than
    /// `radius`: a walk in short straight steps past everything solid, round
    /// corners and through open doors. The same `seed` gives the same walk.
    /// `feet` may be the player's own: the walk leaves the body it starts in.
    pub fn eyes_round(
        &self,
        feet: Vec3,
        tall: f32,
        radius: f32,
        count: usize,
        seed: u64,
    ) -> Vec<Vec3> {
        /// Room a person's head needs (m), and the longest step of a walk.
        const HEAD: f32 = 0.3;
        const STEP: f32 = 7.0;
        let mut rng = SplitMix64::new(seed);
        let mut unit = || rng.unit();
        let mut eyes = vec![feet + Vec3::Y * tall];
        // Whoever stands there: a cast from inside a body ends at once.
        let own = (self.cast_sphere(eyes[0], Vec3::X, HEAD, 0.01)).and_then(|h| h.entity);
        for _ in 0..count * 6 {
            if eyes.len() >= count {
                break;
            }
            let from = eyes[(unit() * eyes.len() as f32) as usize % eyes.len()];
            let (s, c) = (unit() * std::f32::consts::TAU).sin_cos();
            let way = Vec3::new(s, 0.0, c);
            let want = 1.5 + unit() * (STEP - 1.5);
            let free = (self.cast_sphere_ignoring(from, way, HEAD, want, own))
                .map_or(want, |h| h.distance - 0.05);
            let to = from + way * free;
            if free < 1.0 || to.distance(feet) > radius {
                continue;
            }
            // Ground within a storey below, and no eye there yet.
            let Some(floor) = self.cast_ray_ignoring(to, Vec3::NEG_Y, tall + 3.0, own) else {
                continue;
            };
            let eye = floor.point + Vec3::Y * tall;
            if eyes.iter().all(|e| e.distance(eye) > 1.2) {
                eyes.push(eye);
            }
        }
        eyes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::rgb;
    use crate::mesh::{Mesh, Shape};
    use crate::physics::{Body, BodyShape, Character};
    use crate::place::Place;

    #[test]
    fn a_walk_finds_the_wall_without_a_back() {
        let mut world = World::new();
        let ground =
            world.spawn(Shape::box_at((0., -0.1, 0.), (40., 0.2, 40.), rgb(90, 120, 70)).unwrap());
        world
            .add_body(ground, Body::fixed().shape(BodyShape::BoundingBox))
            .unwrap();
        let mut wall = Mesh::new();
        let p = [(-3., 0.), (3., 0.), (3., 3.), (-3., 3.)]
            .map(|(x, y)| wall.add_point((x, y, 0.)).unwrap());
        wall.add_quad(p[0], p[1], p[2], p[3]).unwrap();
        let wall = world.spawn(wall);
        world.set_place(wall, Place::new(0., 0., 5.)).unwrap();
        // Standing before it one sees its face; the walk gets round it.
        let feet = Vec3::new(0., 0., 9.);
        let scan = WorldScan {
            radius: Some(40.),
            centre: Some(feet),
            ..WorldScan::default()
        };
        let opt = Options {
            rays: 512,
            ..Options::default()
        };
        let front = world.find_seen_from_behind(&scan, &[feet + Vec3::Y * 1.6], &opt);
        assert!(front.found.is_empty(), "{:?}", front.found);
        let eyes = world.eyes_round(feet, 1.6, 12., 24, 7);
        assert!(eyes.len() > 12, "{} eyes", eyes.len());
        // The same from the feet of a player who stands there.
        let player =
            world.spawn(Shape::box_at((0., 0.9, 0.), (0.6, 1.8, 0.6), rgb(220, 160, 100)).unwrap());
        world.set_place(player, Place::new(0., 0., 9.)).unwrap();
        world.add_character(player, Character::default()).unwrap();
        world.tick_physics(1. / 60.); // a new body is met from the next step on
        let eyes = world.eyes_round(feet, 1.6, 12., 24, 7);
        assert!(eyes.len() > 12, "{} eyes from a player's feet", eyes.len());
        world.despawn(player);
        let all = world.find_seen_from_behind(&scan, &eyes, &opt);
        assert!(!all.found.is_empty() && all.found.iter().all(|b| b.eye.z < 5.));
    }
}
