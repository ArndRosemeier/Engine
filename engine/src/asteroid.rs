//! Asteroids and the cores of comets: small bodies of any shape, from a dot
//! in the distance down to the gravel under one's boots.
//!
//! An [`Asteroid`] is one rule worked out from a seed: lobes and broken
//! sides, craters of every size, dust in the hollows, and blocks from houses
//! to pebbles, each lying where it lies at every level of detail. Put it into
//! the world with [`crate::world::World::spawn_asteroid`]; it is loaded in
//! pieces ([`crate::pieces`]), moves and turns as one entity, and stops
//! whoever walks on it.
//!
//! ```no_run
//! # use engine::prelude::*;
//! # fn f(world: &mut World, player: EntityId) -> EngineResult<()> {
//! let rock = Asteroid::stony(7, 900.0);
//! let id = world.spawn_asteroid(&rock)?;
//! world.set_gravity_field(Some(rock.gravity(1.5, Place::default())));
//! let (feet, up) = rock.stand(Vec3::Y);
//! world.set_place(player, Place::new(feet.x, feet.y, feet.z))?;
//! world.add_character(player, Character::default().up(CharacterUp::field()))?;
//! # let _ = (id, up); Ok(()) }
//! ```
//!
//! For rocks by the thousand see [`crate::drift`].

mod blocks;
mod mesh;
mod shape;
#[cfg(test)]
mod tests;

use crate::color::{rgb, Color};
use crate::custom_material::{CustomMaterial, CustomMaterialId};
use crate::error::{EngineError, EngineResult};
use crate::mesh::{Mesh, SurfaceMaterial};
use crate::physics::{FieldProbe, SharedField};
use crate::pieces::PieceSettings;
use crate::place::Place;
use crate::star_system::GroundHeight;
use crate::world::{EntityId, World};
use blocks::Form;
use glam::{DVec3, Vec3};
use shape::Shape;
use std::sync::Arc;

/// The colours of an asteroid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    /// Dust and gravel.
    pub dust: Color,
    /// Bare blocks.
    pub rock: Color,
    /// What a new crater laid open.
    pub fresh: Color,
    /// 0 stone, 1 bare metal.
    pub metal: f32,
}

impl Look {
    /// Tells the shader how much of it is metal.
    fn metal_on(&self, mesh: &mut Mesh) {
        let was = mesh.surface_material();
        mesh.set_surface_material(SurfaceMaterial {
            metallic: self.metal,
            ..was
        });
    }

    fn rock_color(&self, tone: f32) -> Color {
        let by = 0.78 + 0.44 * tone;
        let c = self.rock;
        Color {
            r: c.r * by,
            g: c.g * by,
            b: c.b * by,
            a: 1.0,
        }
    }
}

/// A small body: an asteroid, a tiny moon, the core of a comet.
///
/// Start from one of the kinds ([`Asteroid::stony`], [`Asteroid::rubble`],
/// [`Asteroid::metal`], [`Asteroid::ice`], [`Asteroid::comet`]) and change
/// it with the builders.
#[derive(Clone, Debug)]
pub struct Asteroid {
    seed: u64,
    half_m: Vec3,
    waist: Option<f32>,
    facets: u32,
    lumps: f32,
    great_craters: u32,
    craters: f32,
    blocks: f32,
    dust: f32,
    terraces: f32,
    look: Look,
    /// How far the real ground may be from the smooth lobes.
    rough_m: f32,
    shape: Arc<Shape>,
    forms: Arc<Vec<Form>>,
}

impl Asteroid {
    fn made(mut self) -> Self {
        self.shape = Arc::new(Shape::new(&self));
        self.forms = Arc::new(blocks::forms(self.seed));
        // Measured, not guessed: how far the ground strays from the lobes.
        let mut rng = crate::rng::SplitMix64::new(self.seed ^ 3);
        let mut most = 0.0f32;
        for _ in 0..400 {
            let p = self.ground(shape::any_way(&mut rng));
            most = most.max(self.shape.smooth(p).abs());
        }
        self.rough_m = most * 1.25;
        self
    }

    fn plain(seed: u64, half_m: Vec3, look: Look) -> Self {
        Self {
            seed,
            half_m,
            waist: None,
            facets: 8,
            lumps: 0.16,
            great_craters: 26,
            craters: 0.4,
            blocks: 0.4,
            dust: 0.35,
            terraces: 0.0,
            look,
            rough_m: 0.0,
            shape: Arc::new(Shape::default()),
            forms: Arc::new(Vec::new()),
        }
    }

    /// A solid, stony one: broken sides, old craters, dust in the hollows.
    /// `radius_m` is about half its mean width; it is longer than wide.
    pub fn stony(seed: u64, radius_m: f32) -> Self {
        let mut rng = crate::rng::SplitMix64::new(seed ^ 0x57);
        let long = Vec3::new(
            rng.range(1.15, 1.7),
            rng.range(0.75, 0.95),
            rng.range(0.8, 1.0),
        );
        Self::plain(
            seed,
            long * radius_m,
            Look {
                dust: rgb(158, 146, 129),
                rock: rgb(150, 141, 129),
                fresh: rgb(196, 187, 170),
                metal: 0.0,
            },
        )
        .made()
    }

    /// A heap of rubble that only its own faint pull holds together: blocks
    /// everywhere, hardly any craters, dark.
    pub fn rubble(seed: u64, radius_m: f32) -> Self {
        let mut rng = crate::rng::SplitMix64::new(seed ^ 0x58);
        let long = Vec3::new(rng.range(0.95, 1.25), rng.range(0.8, 0.95), 1.0);
        let mut a = Self::plain(
            seed,
            long * radius_m,
            Look {
                dust: rgb(118, 113, 108),
                rock: rgb(130, 124, 117),
                fresh: rgb(150, 145, 137),
                metal: 0.0,
            },
        );
        a.facets = 4;
        a.lumps = 0.13;
        a.great_craters = 9;
        a.craters = 0.12;
        a.blocks = 0.72;
        a.dust = 0.12;
        a.made()
    }

    /// A lump of iron and nickel, sharp and bright.
    pub fn metal(seed: u64, radius_m: f32) -> Self {
        let mut a = Self::stony(seed, radius_m);
        a.look = Look {
            dust: rgb(112, 106, 99),
            rock: rgb(168, 160, 150),
            fresh: rgb(205, 198, 188),
            metal: 0.85,
        };
        a.facets = 13;
        a.lumps = 0.2;
        a.dust = 0.18;
        a.made()
    }

    /// The core of a comet: two lobes grown together, nearly black, of
    /// layers that break off in cliffs, with plains of dust between them.
    pub fn comet(seed: u64, radius_m: f32) -> Self {
        let mut a = Self::plain(
            seed,
            Vec3::new(1.5, 1.0, 1.05) * radius_m,
            Look {
                dust: rgb(78, 72, 66),
                rock: rgb(68, 63, 58),
                fresh: rgb(150, 156, 164),
                metal: 0.0,
            },
        );
        a.waist = Some(0.5);
        a.facets = 5;
        a.lumps = 0.1;
        a.great_craters = 7;
        a.craters = 0.06;
        a.blocks = 0.42;
        a.dust = 0.5;
        a.terraces = 0.6;
        a.made()
    }

    /// A chunk of ice, as in a planet's rings or far from any sun.
    pub fn ice(seed: u64, radius_m: f32) -> Self {
        let mut a = Self::stony(seed, radius_m);
        a.look = Look {
            dust: rgb(206, 211, 216),
            rock: rgb(186, 198, 208),
            fresh: rgb(232, 238, 244),
            metal: 0.0,
        };
        a.craters = 0.2;
        a.great_craters = 10;
        a.made()
    }

    /// Half its length along each axis, metres.
    pub fn size(mut self, half_m: impl Into<Vec3>) -> Self {
        self.half_m = half_m.into();
        self.made()
    }

    /// Two lobes with a neck between them: `thick` 0 barely touching, 1 one
    /// body with a dent.
    pub fn two_lobes(mut self, thick: f32) -> Self {
        self.waist = Some(thick.clamp(0.0, 1.0));
        self.made()
    }

    pub fn look(mut self, look: Look) -> Self {
        self.look = look;
        self
    }

    /// 0 to 1: how many of the small craters and of the blocks there are,
    /// and how much of it lies in dust.
    pub fn strewn(mut self, craters: f32, blocks: f32, dust: f32) -> Self {
        self.craters = craters.clamp(0.0, 1.0);
        self.blocks = blocks.clamp(0.0, 1.0);
        self.dust = dust.clamp(0.0, 1.0);
        self.made()
    }

    /// The same body in another size: its lobes, sides and great craters grow
    /// with it, its stones do not.
    pub fn of_radius(mut self, mean_radius_m: f32) -> Self {
        self.half_m *= mean_radius_m / self.mean_radius_m();
        self.made()
    }

    /// The radius of a ball as large as its three axes say, metres.
    pub fn mean_radius_m(&self) -> f32 {
        self.half_m.element_product().cbrt()
    }

    pub fn colors(&self) -> Look {
        self.look
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Nothing of it is farther from its middle, metres.
    pub fn reach_m(&self) -> f32 {
        self.shape.reach
    }

    fn validate(&self) -> EngineResult<()> {
        let fits = self.half_m.is_finite()
            && self.half_m.min_element() >= 1.0
            && self.shape.reach <= 40_000.0;
        fits.then_some(()).ok_or_else(|| {
            EngineError::InvalidValue(format!(
                "an asteroid measures 1 m to 40 km from its middle, not {} (larger: World::set_globe)",
                self.half_m
            ))
        })
    }

    /// Metres from `p` to the ground, about: below 0 inside. All places here
    /// are in the body's own metres, from its middle.
    pub fn altitude(&self, p: Vec3) -> f32 {
        self.shape.ground(self, p, 0.0).over
    }

    /// The outermost ground in a direction from the middle.
    pub fn ground(&self, toward: Vec3) -> Vec3 {
        let way = toward.normalize_or(Vec3::Y);
        let from = way * self.shape.reach * 1.05;
        self.shape
            .meet(self, from, -way, |p| self.shape.ground(self, p, 0.0).over)
            .unwrap_or(Vec3::ZERO)
    }

    /// Which way is up for one who stands at `p`: out of the body as a whole,
    /// not out of the next stone.
    pub fn up(&self, p: Vec3) -> Vec3 {
        let step = self.half_m.min_element() * 0.05;
        let at = |d: Vec3| self.shape.smooth(p + d * step);
        let n = Vec3::new(
            at(Vec3::X) - at(Vec3::NEG_X),
            at(Vec3::Y) - at(Vec3::NEG_Y),
            at(Vec3::Z) - at(Vec3::NEG_Z),
        );
        n.normalize_or(p.normalize_or(Vec3::Y))
    }

    /// The ground in a direction and which way is up there.
    pub fn stand(&self, toward: Vec3) -> (Vec3, Vec3) {
        let p = self.ground(toward);
        (p, self.up(p))
    }

    /// A pull of `mps2` down to its ground, fading with the distance: a real
    /// one of this size pulls hardly at all, so games choose the number (or
    /// boots that hold on). `at` is where the body stands; set the field
    /// again when it moves.
    pub fn gravity(&self, mps2: f32, at: Place) -> SharedField {
        let body = self.clone();
        let here = at.to_matrix();
        let back = here.inverse();
        Arc::new(move |probe: &FieldProbe| {
            let p = back.transform_point3(probe.position);
            let over = body.shape.smooth(p).max(0.0);
            let r = body.half_m.min_element();
            let less = (r / (r + over)).powi(2);
            here.transform_vector3(-body.up(p)).normalize_or_zero() * mps2 * less
        })
    }

    /// Its ground for [`crate::star_system::SpaceBody::ground`]: metres above
    /// `radius_m` in a direction.
    pub fn ground_height(&self, radius_m: f64) -> GroundHeight {
        let body = self.clone();
        Arc::new(move |way: DVec3| f64::from(body.ground(way.as_vec3()).length()) - radius_m)
    }

    /// The whole of it as one mesh whose details are as fine as `finest_m`:
    /// for rocks far away, and many of them ([`crate::drift`]).
    pub fn mesh(&self, finest_m: f32) -> EngineResult<Mesh> {
        self.validate()?;
        mesh::whole(self, finest_m)
    }

    /// How its surface is drawn. One material does for any number of them.
    pub fn material() -> CustomMaterial {
        CustomMaterial::new("asteroid", include_str!("asteroid/ground.wgsl"))
    }

    /// Dust and gravel for a point of the ground, as vertex colours.
    fn ground_color(&self, fresh: f32, steep: f32, tone: f32) -> Color {
        let l = &self.look;
        let mix = |a: Color, b: Color, t: f32| Color {
            r: a.r + (b.r - a.r) * t,
            g: a.g + (b.g - a.g) * t,
            b: a.b + (b.b - a.b) * t,
            a: 1.0,
        };
        let c = mix(
            mix(l.dust, l.rock, steep),
            l.fresh,
            fresh.clamp(0.0, 1.0) * 0.75,
        );
        let by = 1.0 + tone * 0.16;
        Color {
            r: c.r * by,
            g: c.g * by,
            b: c.b * by,
            a: 1.0,
        }
    }
}

/// One broken block of radius about 1 as a mesh, in three levels of detail;
/// `None`: for a look from right beside it.
pub(crate) fn block_mesh(seed: u64, level: Option<usize>, look: &Look) -> EngineResult<Mesh> {
    mesh::one_block(seed, level, look)
}

pub(crate) use shape::any_way;

impl World {
    /// Put an asteroid into the world ([`crate::asteroid`]): loaded in
    /// pieces, as fine as the eye can see, solid near the eye. Its middle
    /// stands at the origin; move and turn it as any entity. For a first
    /// picture wait with [`World::prepare_pieces`].
    pub fn spawn_asteroid(&mut self, body: &Asteroid) -> EngineResult<EntityId> {
        self.spawn_asteroid_with(body, PieceSettings::default().solid_within_m(14.0))
    }

    /// [`World::spawn_asteroid`] with settings of one's own: how fine, how
    /// many workers, how near it is solid.
    pub fn spawn_asteroid_with(
        &mut self,
        body: &Asteroid,
        settings: PieceSettings,
    ) -> EngineResult<EntityId> {
        body.validate()?;
        let material = self.asteroid_material()?;
        self.spawn_in_pieces(mesh::AsteroidPieces::new(body.clone(), material), settings)
    }

    /// The one material all asteroids share.
    pub(crate) fn asteroid_material(&mut self) -> EngineResult<CustomMaterialId> {
        // The same code is the same material.
        if let Some(id) = self
            .asteroid_look
            .filter(|id| self.custom_material(*id).is_some())
        {
            return Ok(id);
        }
        let id = self.add_material(Asteroid::material())?;
        self.asteroid_look = Some(id);
        Ok(id)
    }
}
