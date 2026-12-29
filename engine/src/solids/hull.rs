//! The true shape of a cheap solid, for things that are neither a post nor a
//! box: above all rocks, which lie half in the ground.
//!
//! A post round a buried rock has a flat top as wide as the rock's widest
//! part. Where only the rounded crown looks out of the ground, that top is a
//! step in the air: a walker is lifted over ground that shows nothing. A
//! [`SolidHull`] is the skin round the model itself, so a walker meets the
//! rock where it is drawn and goes up its slope.

use super::{Solid, Solids, SolidsId};
use crate::error::{EngineError, EngineResult};
use crate::mesh::BuiltMesh;
use crate::place::Place;
use glam::Vec3;
use rapier3d::parry::transformation::try_convex_hull;
use rapier3d::prelude::SharedShape;
use std::sync::Arc;

/// The tightest skin without a hollow round a model, in the model's own
/// space. Make one per model on the loading thread and share it: copies hold
/// the same points. See [`Tile::add_hull`](crate::stream::Tile::add_hull).
#[derive(Clone, Debug, PartialEq, engine_shelf::Keep)]
pub struct SolidHull {
    points: Arc<[Vec3]>,
    faces: Arc<[[u32; 3]]>,
}

impl SolidHull {
    /// The skin round everything `mesh` shows. An error for a mesh that is
    /// flat or empty: it has no inside.
    pub fn new(mesh: &BuiltMesh) -> EngineResult<Self> {
        let (points, faces) = try_convex_hull(&mesh.positions).map_err(|e| {
            EngineError::InvalidValue(format!("a hull needs a mesh with a body: {e}"))
        })?;
        let hull = Self {
            points: points.into(),
            faces: faces.into(),
        };
        // What a place needs later must work now, while someone can hear it.
        hull.shape(Vec3::ONE).map(|_| hull)
    }

    /// Its corners, in the model's own space.
    pub fn points(&self) -> &[Vec3] {
        &self.points
    }

    /// The shape of a model of this size.
    pub(crate) fn shape(&self, size: Vec3) -> EngineResult<SharedShape> {
        let points = self.points.iter().map(|p| *p * size).collect();
        SharedShape::convex_mesh(points, &self.faces)
            .ok_or_else(|| EngineError::InvalidValue(format!("a hull of no size: scale {size}")))
    }
}

/// A solid with its true shape: a post or a box for the movers that ask the
/// index, the hull at its place for whoever has a body.
#[derive(Clone, Debug)]
pub(crate) struct Shaped {
    pub stands_for: Solid,
    pub hull: SolidHull,
    pub place: Place,
}

impl Shaped {
    /// How large the model stands there.
    pub fn size(&self) -> Vec3 {
        self.place.stretch * self.place.scale
    }

    pub fn is_valid(&self) -> bool {
        let size = self.size();
        self.stands_for.is_valid() && size.is_finite() && size.min_element() > 0.0
    }
}

impl Solids {
    /// [`Self::add`], each with a true shape for its collider.
    pub fn add_shaped(&mut self, shaped: Vec<Shaped>, has_collider: bool) -> SolidsId {
        let shaped: Vec<Shaped> = shaped.into_iter().filter(Shaped::is_valid).collect();
        let id = self.add(shaped.iter().map(|s| s.stands_for).collect(), has_collider);
        self.shaped.insert(id.0, shaped);
        id
    }

    /// The true shape of a solid that was given one.
    pub fn shaped(&self, key: super::SolidKey) -> Option<&Shaped> {
        self.shaped.get(&key.0)?.get(key.1 as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Mesh;
    use crate::physics::Character;
    use crate::rocks::rock_solid;
    use crate::world::World;

    /// Where a walker's feet are, tick by tick, from 4 m on one side of the
    /// middle towards the other.
    fn walk(world: &mut World) -> Vec<Vec3> {
        let me = world.spawn(Mesh::new());
        world.set_place(me, Place::new(-4.0, 0.05, 0.0)).unwrap();
        world.add_character(me, Character::default()).unwrap();
        (0..150)
            .map(|_| {
                world.walk(me, Vec3::X * 4.0).unwrap();
                world.tick_physics(1.0 / 60.0);
                world.character(me).unwrap().feet
            })
            .collect()
    }

    /// A rock that comes to a point, 2 m from its middle to its corners.
    fn pointed() -> BuiltMesh {
        let mut mesh = Mesh::new();
        let around = [Vec3::X, Vec3::NEG_Z, Vec3::NEG_X, Vec3::Z];
        for (k, a) in around.iter().enumerate() {
            let b = around[(k + 1) % 4];
            let corners = [*a * 2.0, b * 2.0, Vec3::Y * 2.0];
            let [a, b, top] = corners.map(|p| mesh.add_point(p).unwrap());
            mesh.add_triangle(a, b, top).unwrap();
        }
        mesh.build()
    }

    /// A rock sunk until only its tip looks out. The post round it reached
    /// out under bare ground, and who came by went up a step nobody saw.
    // Over budget: 9 to 14 ms; three walks of 2.5 s, and shorter ones never get past the rock.
    #[test]
    fn a_walker_meets_a_sunken_rock_where_it_shows() {
        let hull = SolidHull::new(&pointed()).unwrap();
        // (It stands at `out` metres out of the ground, sides at 45 degrees.)
        let sunk = |out: f32| Place::new(0.0, out - 2.0, 0.0);
        let post = |place: &Place| rock_solid(2.0, 2.0, place);
        let shows = 0.6;
        let place = sunk(shows);
        let clear = |p: &&Vec3| p.x.hypot(p.z) > shows + 0.35;
        let highest = |feet: &[Vec3]| feet.iter().filter(clear).map(|p| p.y).fold(0.0, f32::max);

        let mut posted = World::new();
        posted.add_solids(vec![post(&place)]).unwrap();
        let feet = walk(&mut posted);
        assert!(
            highest(&feet) > 0.12,
            "the step in the air this is about is gone: {} (rock shows to {shows})",
            highest(&feet)
        );

        let mut world = World::new();
        let id = world
            .add_hulls(vec![(post(&place), hull.clone(), place)])
            .unwrap();
        let feet = walk(&mut world);
        assert!(
            highest(&feet) < 0.08,
            "lifted to {} over bare ground",
            highest(&feet)
        );
        let over = feet.iter().map(|p| p.y).fold(0.0, f32::max);
        assert!(
            over > 0.1 && feet.last().unwrap().x > 3.0,
            "one walks over it: {over}"
        );
        assert_eq!(world.solid_count(), (1, 1));
        world.remove_solids(id);
        assert_eq!(world.solid_count(), (0, 0));

        // A steep one as high as a man still stops him.
        let place = Place::new(0.0, -0.5, 0.0).with_stretch(Vec3::new(0.5, 1.4, 0.5));
        world.add_hulls(vec![(post(&place), hull, place)]).unwrap();
        let feet = walk(&mut world);
        assert!(
            feet.iter().all(|p| p.y < 0.5 && p.x.hypot(p.z) > 0.5),
            "walked through or over a steep rock"
        );
    }
}
