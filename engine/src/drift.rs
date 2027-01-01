//! Rocks that drift in space by the thousand: a belt of asteroids, the ice in
//! a planet's rings, the debris of a wreck.
//!
//! A [`DriftField`] is a rule, not a list: how many rocks there are, how
//! large, and where ([`DriftRule`]). Round the eye they are worked out from
//! the seed, the same ones at the same places each time one comes by. A rock
//! shows as far as it is a dot on the screen and no farther, so large ones
//! are seen from afar and gravel only near; each tumbles, and one can come
//! down on any of them that is large enough.
//!
//! ```no_run
//! # use engine::prelude::*;
//! # use engine::glam::{DQuat, DVec3};
//! /// A belt round a star, its zero in the star's middle.
//! struct Belt;
//! impl DriftRule for Belt {
//!     fn amount(&self, at: DVec3) -> f32 {
//!         let out = (at.x.hypot(at.z) - 4.0e11).abs() / 6.0e10;
//!         let up = at.y.abs() / 2.0e10;
//!         (1.0 - (out.hypot(up)) as f32).max(0.0)
//!     }
//! }
//! # fn f(world: &mut World) -> EngineResult<DriftId> {
//! let field = DriftField::stones(7, Belt)?.sizes(2.0, 400.0).per_km3(3.0);
//! let belt = world.add_drift(field)?;
//! // Every frame: where the field's zero is in the world, and how it is turned.
//! world.place_drift(belt, DVec3::new(-4.0e11, 0.0, 0.0), DQuat::IDENTITY)?;
//! # Ok(belt) }
//! ```

use crate::asteroid::{Asteroid, Look};
use crate::color::Color;
use crate::custom_material::CustomMaterial;
use crate::error::{EngineError, EngineResult};
use crate::fast_map::{HashMap, HashSet};
use crate::mesh::{Mesh, PreparedMesh};
use crate::place::MeshInstance;
use crate::rng::{mix64, SplitMix64};
use glam::{DQuat, DVec3, I64Vec3, Mat4, Quat, Vec3};
use std::sync::Arc;

/// Where the rocks of a field are. Asked in the field's own metres.
pub trait DriftRule: Send + Sync + 'static {
    /// 0 to 1: the share of the field's full number there is at a place.
    fn amount(&self, at: DVec3) -> f32;

    /// A quick no for a whole box without any. Right to say yes when unsure.
    fn holds(&self, _min: DVec3, _max: DVec3) -> bool {
        true
    }

    /// 0 to 1: how much of the sunlight on the scene reaches a place, where a
    /// planet's shadow lies across the field. Asked once for some rocks
    /// together.
    fn sunlight(&self, _at: DVec3) -> f32 {
        1.0
    }
}

/// The same everywhere.
#[derive(Clone, Copy, Debug)]
pub struct Everywhere;
impl DriftRule for Everywhere {
    fn amount(&self, _: DVec3) -> f32 {
        1.0
    }
}

/// How one form of rock looks, from near to far.
#[derive(Clone)]
pub struct DriftModel {
    /// Its meshes and how many times its own radius away each is used to.
    pub(crate) levels: Arc<Vec<(Mesh, f32)>>,
    /// The radius the meshes have, metres.
    pub(crate) radius_m: f32,
    /// What it becomes where one can land on it.
    pub(crate) body: Option<Asteroid>,
    /// What one bumps into: the second finest mesh, or the only one.
    pub(crate) solid: Arc<PreparedMesh>,
    /// Drawn as asteroids are, not by its mesh's own look.
    pub(crate) own_material: bool,
}

impl DriftModel {
    /// From meshes of a rock of `radius_m`, the finest first. Each is drawn
    /// out to so many times the rock's radius; the last one, to any distance.
    pub fn new(radius_m: f32, levels: Vec<(Mesh, f32)>) -> EngineResult<Self> {
        if levels.is_empty() || !(radius_m.is_finite() && radius_m > 0.0) {
            return Err(EngineError::InvalidValue(
                "a drifting rock needs a mesh and a radius above 0".into(),
            ));
        }
        let solid = levels[1.min(levels.len() - 1)].0.clone().prepare();
        Ok(Self {
            levels: Arc::new(levels),
            radius_m,
            body: None,
            solid: Arc::new(solid),
            own_material: false,
        })
    }

    /// A single broken block.
    pub fn block(seed: u64, look: Look) -> EngineResult<Self> {
        let level = |n: Option<usize>| crate::asteroid::block_mesh(seed, n, &look);
        let levels = vec![
            (level(None)?, 13.0),
            (level(Some(0))?, 45.0),
            (level(Some(1))?, 160.0),
            (level(Some(2))?, f32::INFINITY),
        ];
        Ok(Self {
            own_material: true,
            ..Self::new(1.0, levels)?
        })
    }

    /// A whole asteroid, which one can come down on where it is large.
    pub fn asteroid(body: &Asteroid) -> EngineResult<Self> {
        let r = body.mean_radius_m();
        let levels = vec![
            (body.mesh(r / 20.0)?, 22.0),
            (body.mesh(r / 9.0)?, 60.0),
            (body.mesh(r / 4.0)?, 200.0),
            (body.mesh(r / 2.0)?, f32::INFINITY),
        ];
        Ok(Self {
            body: Some(body.clone()),
            own_material: true,
            ..Self::new(r, levels)?
        })
    }
}

/// A field of drifting rocks. See the [module](self).
#[derive(Clone)]
pub struct DriftField {
    pub(crate) seed: u64,
    pub(crate) rule: Arc<dyn DriftRule>,
    pub(crate) least_m: f32,
    pub(crate) most_m: f32,
    pub(crate) per_km3: f32,
    pub(crate) steep: f32,
    pub(crate) blocks: Vec<DriftModel>,
    pub(crate) bodies: Vec<DriftModel>,
    pub(crate) bodies_from_m: f32,
    pub(crate) tumble: f32,
    pub(crate) solid_within_m: f32,
    pub(crate) land_from_m: f32,
    pub(crate) most: usize,
    pub(crate) material: Option<CustomMaterial>,
    pub(crate) before_light: bool,
}

impl DriftField {
    /// Rocks of these forms: `blocks` are the small ones, `bodies` those of
    /// [`Self::bodies_from`] metres and more. One of the two may be empty.
    pub fn new(
        seed: u64,
        rule: impl DriftRule,
        blocks: Vec<DriftModel>,
        bodies: Vec<DriftModel>,
    ) -> Self {
        Self {
            seed,
            rule: Arc::new(rule),
            least_m: 0.5,
            most_m: 200.0,
            per_km3: 1000.0,
            steep: 2.6,
            blocks,
            bodies,
            bodies_from_m: 12.0,
            tumble: 1.0,
            solid_within_m: 60.0,
            land_from_m: 15.0,
            most: 40_000,
            material: None,
            before_light: false,
        }
    }

    /// Stone: blocks, and whole asteroids from 12 m on. Takes a second or so:
    /// make it on a loading thread.
    pub fn stones(seed: u64, rule: impl DriftRule) -> EngineResult<Self> {
        let many: Vec<u64> = (0..5).collect();
        let bodies = crate::parallel::build_all(&many, |&k| {
            let s = mix64(seed ^ k);
            let body = match k {
                0 | 1 | 4 => Asteroid::stony(s, 60.0),
                2 => Asteroid::rubble(s, 60.0),
                _ => Asteroid::comet(s, 60.0).look(Asteroid::stony(s, 60.0).colors()),
            };
            DriftModel::asteroid(&body)
        })?;
        let look = Asteroid::stony(0, 60.0).colors();
        let blocks = (0..8)
            .map(|k| DriftModel::block(mix64(seed ^ k ^ 0xB10C), look))
            .collect::<EngineResult<_>>()?;
        Ok(Self::new(seed, rule, blocks, bodies))
    }

    /// The smallest and the largest radius, metres.
    pub fn sizes(mut self, least_m: f32, most_m: f32) -> Self {
        (self.least_m, self.most_m) = (least_m, most_m);
        self
    }

    /// How many rocks of all sizes a cubic kilometre holds where the rule
    /// says 1. Nearly all of them are of about the smallest size.
    pub fn per_km3(mut self, n: f32) -> Self {
        self.per_km3 = n;
        self
    }

    /// How much rarer large ones are: of twice the radius there are
    /// `2^steep` times fewer. 2.6 is what collisions make of a belt; 3 and
    /// more is mostly gravel.
    pub fn steep(mut self, v: f32) -> Self {
        self.steep = v;
        self
    }

    /// From which radius on a rock is one of the `bodies`.
    pub fn bodies_from(mut self, metres: f32) -> Self {
        self.bodies_from_m = metres;
        self
    }

    /// How fast they tumble, 1 the usual: a metre's block turns round in a
    /// minute or so, a large one in hours.
    pub fn tumble(mut self, v: f32) -> Self {
        self.tumble = v;
        self
    }

    /// Rocks nearer to the eye than this stop bodies and ships. 0: none do.
    pub fn solid_within(mut self, metres: f32) -> Self {
        self.solid_within_m = metres;
        self
    }

    /// The least radius of a rock that becomes a whole [`Asteroid`] with real
    /// ground when one comes near. `f32::INFINITY`: none does.
    pub fn land_from(mut self, metres: f32) -> Self {
        self.land_from_m = metres;
        self
    }

    /// About the most rocks to be seen round the eye. When the field holds
    /// more, all of them are seen a little less far. Those just out of sight are
    /// worked out ahead, which makes up to twice as many in memory.
    pub fn at_most(mut self, n: usize) -> Self {
        self.most = n;
        self
    }

    /// The field lies before something bright, such as a planet's rings: at
    /// the end of sight its rocks grow small there instead of dark.
    pub fn before_light(mut self, yes: bool) -> Self {
        self.before_light = yes;
        self
    }

    /// Draw every rock of the field with a material of its own instead of as
    /// dust and stone.
    pub fn material(mut self, material: CustomMaterial) -> Self {
        self.material = Some(material);
        self
    }

    pub(crate) fn validate(&self) -> EngineResult<()> {
        let fine = |v: f32| v.is_finite() && v > 0.0;
        let good = fine(self.least_m)
            && self.most_m.is_finite()
            && self.most_m >= self.least_m
            && self.per_km3.is_finite()
            && self.per_km3 >= 0.0
            && (1.0..=6.0).contains(&self.steep)
            && self.tumble.is_finite()
            && self.solid_within_m.is_finite()
            && self.solid_within_m >= 0.0
            && !(self.blocks.is_empty() && self.bodies.is_empty())
            && self.most > 0;
        good.then_some(()).ok_or_else(|| {
            EngineError::InvalidValue(
                "a drift field needs sizes above 0 (least, then most), a number per km³, \
                 steepness from 1 to 6, and at least one model"
                    .into(),
            )
        })
    }

    fn classes(&self) -> Vec<Class> {
        let n = ((self.most_m / self.least_m).log2().ceil() as u32).clamp(1, 24);
        let mut all: Vec<Class> = (0..n)
            .map(|j| {
                let least = self.least_m * (1u32 << j) as f32;
                let fewer = f64::from(2f32.powf(-self.steep));
                let share = if j + 1 == n { 1.0 } else { 1.0 - fewer };
                Class {
                    least,
                    most: (least * 2.0).min(self.most_m),
                    per_m3: f64::from(self.per_km3) * 1e-9 * fewer.powi(j as i32) * share,
                    sight: f64::from(least) * SIGHT,
                    cells: HashMap::default(),
                }
            })
            .collect();
        let ball = 4.0 / 3.0 * std::f64::consts::PI;
        let sum: f64 = all.iter().map(|c| c.per_m3 * ball * c.sight.powi(3)).sum();
        let less = (self.most as f64 / sum.max(1.0)).cbrt().min(1.0);
        for c in &mut all {
            c.sight *= less;
        }
        all
    }
}

/// How many of its radii away a rock is no more than a dot.
const SIGHT: f64 = 1900.0;
/// Cells from the eye to where a class ends.
const CELLS: f64 = 4.0;
/// Cells worked out a frame at most.
const A_FRAME: usize = 400;

/// Rocks of about one size.
struct Class {
    least: f32,
    most: f32,
    per_m3: f64,
    sight: f64,
    cells: HashMap<I64Vec3, Arc<Cell>>,
}

/// A cube of space and the rocks in it.
struct Cell {
    min: DVec3,
    sun: f32,
    rocks: Vec<Rock>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Rock {
    /// From the cell's corner.
    at: Vec3,
    radius: f32,
    /// Blocks first, then bodies.
    model: u16,
    axis: Vec3,
    turn: Quat,
    /// Radians a second.
    spin: f32,
    tone: f32,
}

/// Names one rock of a field for good.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DriftKey {
    class: u32,
    cell: I64Vec3,
    n: u32,
}

/// A rock of a field as it is now.
#[derive(Clone, Copy, Debug)]
pub struct DriftRock {
    pub key: DriftKey,
    /// Its middle, in the field's metres.
    pub at: DVec3,
    pub radius_m: f32,
    /// How it is turned in the field's axes.
    pub turn: Quat,
    /// The way it turns, radians a second about this axis.
    pub spin: Vec3,
    /// Which of the field's models it is: blocks first, then bodies.
    pub model: usize,
}

/// How a field stands ([`crate::world::World::drift_state`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DriftState {
    /// Rocks worked out round the eye.
    pub known: usize,
    /// Rocks drawn now.
    pub drawn: usize,
    /// Of those, the ones that stop bodies.
    pub solid: usize,
    /// Rocks that are whole asteroids now.
    pub landable: usize,
}

/// How a field lies in the world, and who looks at it.
pub(crate) struct Sight {
    pub middle: DVec3,
    pub turn: DQuat,
    pub eye: Vec3,
    pub ahead: Vec3,
    /// Sine and cosine of half the widest angle seen.
    pub cone: (f32, f32),
    /// Pixels a metre covers a metre away.
    pub lens: f32,
    pub time: f64,
}

impl Sight {
    pub fn field_eye(&self) -> DVec3 {
        self.turn.conjugate() * (self.eye.as_dvec3() - self.middle)
    }

    /// From a place in the field to one in the world.
    pub fn to_world(&self, p: DVec3) -> Vec3 {
        // By way of the eye: near it the numbers are small, however far off
        // the field's zero is.
        self.eye + (self.turn * (p - self.field_eye())).as_vec3()
    }

    fn sees(&self, from_eye: Vec3, radius: f32) -> bool {
        let along = from_eye.dot(self.ahead);
        let off = (from_eye.length_squared() - along * along).max(0.0).sqrt();
        // Outside the cone by more than its own size.
        off * self.cone.1 - along * self.cone.0 < radius
    }
}

/// A field in the world.
pub(crate) struct Drift {
    pub field: DriftField,
    classes: Vec<Class>,
    /// Where the eye was when nothing was left to work out.
    settled: Option<DVec3>,
    pub gone: HashSet<DriftKey>,
    /// Instances of each model's levels for this frame.
    pub lists: Vec<Vec<Vec<MeshInstance>>>,
    /// Rocks drawn by something else: not in the lists.
    pub taken: HashSet<DriftKey>,
    pub state: DriftState,
}

impl Drift {
    pub fn new(field: DriftField) -> EngineResult<Self> {
        field.validate()?;
        let classes = field.classes();
        let lists = (field.blocks.iter().chain(&field.bodies))
            .map(|m| vec![Vec::new(); m.levels.len()])
            .collect();
        Ok(Self {
            field,
            classes,
            settled: None,
            gone: HashSet::default(),
            lists,
            taken: HashSet::default(),
            state: DriftState::default(),
        })
    }

    pub fn model(&self, n: usize) -> &DriftModel {
        let blocks = &self.field.blocks;
        blocks
            .get(n)
            .unwrap_or_else(|| &self.field.bodies[n - blocks.len()])
    }

    /// Works out the cells round the eye that are new and forgets those left
    /// behind. `all`: however many they are.
    pub fn gather(&mut self, eye: DVec3, all: bool) {
        let least = self
            .classes
            .iter()
            .map(|c| c.sight)
            .fold(f64::MAX, f64::min);
        if self
            .settled
            .is_some_and(|at| at.distance(eye) < least * 0.01)
        {
            return;
        }
        let mut left = if all { usize::MAX } else { A_FRAME };
        // The large ones first: they are seen from the farthest.
        for (j, class) in self.classes.iter_mut().enumerate().rev() {
            let side = class.sight / CELLS;
            let reach = class.sight + side * 0.87;
            let middle_of = |c: I64Vec3| (c.as_dvec3() + 0.5) * side;
            class
                .cells
                .retain(|c, _| middle_of(*c).distance(eye) < reach + side);
            let n = CELLS as i64 + 1;
            let here = (eye / side).floor().as_i64vec3();
            for x in -n..=n {
                for y in -n..=n {
                    for z in -n..=n {
                        let c = here + I64Vec3::new(x, y, z);
                        if left == 0
                            || middle_of(c).distance(eye) > reach
                            || class.cells.contains_key(&c)
                        {
                            continue;
                        }
                        left -= 1;
                        let cell = self.field.fill(
                            j as u32,
                            c,
                            side,
                            class.least,
                            class.most,
                            class.per_m3,
                        );
                        class.cells.insert(c, Arc::new(cell));
                    }
                }
            }
        }
        self.settled = (left > 0).then_some(eye);
        self.state.known = self
            .classes
            .iter()
            .flat_map(|c| c.cells.values())
            .map(|c| c.rocks.len())
            .sum();
    }

    /// Fills [`Self::lists`] with what is seen.
    pub fn look(&mut self, s: &Sight) {
        for list in self.lists.iter_mut().flatten() {
            list.clear();
        }
        let eye = s.field_eye();
        let turn = s.turn.as_quat();
        let mut drawn = 0;
        for (j, class) in self.classes.iter().enumerate() {
            let side = class.sight / CELLS;
            for (at, cell) in &class.cells {
                let corner = (cell.min - eye).as_vec3();
                let middle = turn * (corner + side as f32 * 0.5);
                let wide = side as f32 * 0.87 + class.most;
                if !s.sees(middle, wide) && middle.length() > wide + class.most * 8.0 {
                    continue;
                }
                for (n, rock) in cell.rocks.iter().enumerate() {
                    let from_eye = turn * (corner + rock.at);
                    let near = from_eye.length();
                    // What lies behind may throw a shadow forward.
                    if !s.sees(from_eye, rock.radius) && near > rock.radius * 12.0 {
                        continue;
                    }
                    let end = class.sight as f32 * (rock.radius / class.least).min(1.0);
                    let fade = 1.0 - crate::ease::smoothstep(0.8, 1.0, near / end);
                    if fade <= 0.0 {
                        continue;
                    }
                    let key = || DriftKey {
                        class: j as u32,
                        cell: *at,
                        n: n as u32,
                    };
                    if (!self.gone.is_empty() && self.gone.contains(&key()))
                        || (!self.taken.is_empty() && self.taken.contains(&key()))
                    {
                        continue;
                    }
                    let form = {
                        let blocks = &self.field.blocks;
                        let n = rock.model as usize;
                        blocks
                            .get(n)
                            .unwrap_or_else(|| &self.field.bodies[n - blocks.len()])
                    };
                    let radii = near / rock.radius;
                    let level = form
                        .levels
                        .iter()
                        .position(|l| radii < l.1)
                        .unwrap_or(form.levels.len() - 1);
                    // Never less than a pixel wide: it grows dim instead.
                    let px = rock.radius * 2.0 * s.lens / near.max(1e-3);
                    let grow = (LEAST_PX / px).max(1.0);
                    let (grow, dim) = match self.field.before_light {
                        true => (fade, 1.0),
                        false => (grow, fade / (grow * grow)),
                    };
                    let light = dim * cell.sun * (0.82 + 0.36 * rock.tone);
                    let spun = turn * rock.turned(s.time, self.field.tumble);
                    self.lists[rock.model as usize][level].push(MeshInstance {
                        transform: Mat4::from_scale_rotation_translation(
                            Vec3::splat(rock.radius / form.radius_m * grow),
                            spun,
                            s.eye + from_eye,
                        ),
                        tint: Color {
                            r: light,
                            g: light,
                            b: light,
                            a: 1.0,
                        },
                    });
                    drawn += 1;
                }
            }
        }
        self.state.drawn = drawn;
    }

    /// The rocks whose surface is within `reach` metres of a place.
    pub fn near(&self, at: DVec3, reach: f64, time: f64) -> Vec<DriftRock> {
        let mut all = Vec::new();
        for (j, class) in self.classes.iter().enumerate() {
            let side = class.sight / CELLS;
            let far = reach + f64::from(class.most);
            let low = ((at - far) / side).floor().as_i64vec3();
            let high = ((at + far) / side).floor().as_i64vec3();
            // What is not worked out yet is too far off to matter.
            let (low, high) = (
                low.max((at / side).floor().as_i64vec3() - 6),
                high.min((at / side).floor().as_i64vec3() + 6),
            );
            for x in low.x..=high.x {
                for y in low.y..=high.y {
                    for z in low.z..=high.z {
                        let cell = I64Vec3::new(x, y, z);
                        let Some(c) = class.cells.get(&cell) else {
                            continue;
                        };
                        for (n, r) in c.rocks.iter().enumerate() {
                            let p = c.min + r.at.as_dvec3();
                            let key = DriftKey {
                                class: j as u32,
                                cell,
                                n: n as u32,
                            };
                            if p.distance(at) - f64::from(r.radius) > reach
                                || self.gone.contains(&key)
                            {
                                continue;
                            }
                            all.push(r.told(key, p, time, self.field.tumble));
                        }
                    }
                }
            }
        }
        all.sort_by(|a, b| {
            let d = |r: &DriftRock| r.at.distance(at) - f64::from(r.radius_m);
            d(a).total_cmp(&d(b))
        });
        all
    }

    pub fn rock(&self, key: DriftKey, time: f64) -> Option<DriftRock> {
        let cell = self.classes.get(key.class as usize)?.cells.get(&key.cell)?;
        let r = cell.rocks.get(key.n as usize)?;
        Some(r.told(key, cell.min + r.at.as_dvec3(), time, self.field.tumble))
    }
}

/// The least a rock is drawn wide, pixels.
const LEAST_PX: f32 = 1.3;

impl Rock {
    fn turned(&self, time: f64, tumble: f32) -> Quat {
        let angle = (time * f64::from(self.spin * tumble)).rem_euclid(std::f64::consts::TAU);
        Quat::from_axis_angle(self.axis, angle as f32) * self.turn
    }

    fn told(&self, key: DriftKey, at: DVec3, time: f64, tumble: f32) -> DriftRock {
        DriftRock {
            key,
            at,
            radius_m: self.radius,
            turn: self.turned(time, tumble),
            spin: self.axis * self.spin * tumble,
            model: self.model as usize,
        }
    }
}

impl DriftField {
    fn fill(&self, class: u32, at: I64Vec3, side: f64, least: f32, most: f32, per_m3: f64) -> Cell {
        let min = at.as_dvec3() * side;
        let mut cell = Cell {
            min,
            sun: 1.0,
            rocks: Vec::new(),
        };
        if !self.rule.holds(min, min + side) {
            return cell;
        }
        let name = at
            .to_array()
            .iter()
            .fold(self.seed ^ u64::from(class) << 56, |h, v| {
                mix64(h ^ *v as u64)
            });
        let mut rng = SplitMix64::new(name);
        let many = per_m3 * side * side * side;
        let n = many.floor() as usize + usize::from(f64::from(rng.unit()) < many.fract());
        for _ in 0..n {
            let at = Vec3::new(rng.unit(), rng.unit(), rng.unit()) * side as f32;
            // Within a class, too, small ones are the more common.
            let low = (least / most).powf(self.steep);
            let radius = most * (low + (1.0 - low) * rng.unit()).powf(1.0 / self.steep);
            // Every roll is made, so that a changed rule moves no other rock.
            let here = rng.unit();
            let axis = crate::asteroid::any_way(&mut rng);
            let turn = Quat::from_axis_angle(
                crate::asteroid::any_way(&mut rng),
                rng.range(0.0, std::f32::consts::TAU),
            );
            let spin = 0.16 / (1.0 + radius).powf(0.8) * rng.range(0.25, 1.5);
            let (form, tone) = (rng.unit(), rng.unit());
            if here >= self.rule.amount(min + at.as_dvec3()) {
                continue;
            }
            let body =
                !self.bodies.is_empty() && (radius >= self.bodies_from_m || self.blocks.is_empty());
            let (first, count) = match body {
                true => (self.blocks.len(), self.bodies.len()),
                false => (0, self.blocks.len()),
            };
            let model = (first + ((form * count as f32) as usize).min(count - 1)) as u16;
            cell.rocks.push(Rock {
                at,
                radius,
                model,
                axis,
                turn,
                spin,
                tone,
            });
        }
        if !cell.rocks.is_empty() {
            cell.sun = self.rule.sunlight(min + side * 0.5).clamp(0.0, 1.0);
        }
        cell
    }
}

/// A field added with [`crate::world::World::add_drift`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DriftId(pub(crate) u32);

#[cfg(test)]
mod tests {
    use super::*;

    fn field() -> DriftField {
        let ball = |n: f32| (Mesh::ball(Vec3::ZERO, 1.0, Color::WHITE).unwrap(), n);
        let model = DriftModel::new(1.0, vec![ball(20.0), ball(f32::INFINITY)]).unwrap();
        DriftField::new(1, Everywhere, vec![model], vec![])
            .sizes(1.0, 16.0)
            .per_km3(40.0)
    }

    fn sight(eye: DVec3) -> Sight {
        Sight {
            middle: -eye,
            turn: DQuat::IDENTITY,
            eye: Vec3::ZERO,
            ahead: Vec3::Z,
            cone: (0.6, 0.8),
            lens: 935.0,
            time: 0.0,
        }
    }

    #[test]
    fn the_same_rocks_are_there_when_one_comes_back() {
        // As far out as a belt is from its star.
        let far = DVec3::new(4.0e11, 2.0e9, -1.0e11);
        let mut d = Drift::new(field()).unwrap();
        d.gather(far, true);
        let first = d.near(far, 900.0, 0.0);
        assert!(first.len() > 20, "{}", first.len());
        d.gather(far + DVec3::X * 1.0e6, true);
        assert!(d.near(far, 100.0, 0.0).is_empty());
        d.gather(far, true);
        let again = d.near(far, 900.0, 0.0);
        assert_eq!(first.len(), again.len());
        assert!(first
            .iter()
            .zip(&again)
            .all(|(a, b)| a.key == b.key && a.at == b.at));
    }

    #[test]
    fn there_are_as_many_as_asked_for_and_fewer_large_ones() {
        let mut d = Drift::new(field()).unwrap();
        d.gather(DVec3::ZERO, true);
        let r = 1200.0;
        let all: Vec<_> = d.near(DVec3::ZERO, r, 0.0);
        let km3 = 4.0 / 3.0 * std::f64::consts::PI * (r * 1e-3).powi(3);
        let want = 40.0 * km3;
        assert!(
            (all.len() as f64) > want * 0.8 && (all.len() as f64) < want * 1.25,
            "{} {want}",
            all.len()
        );
        let large = all.iter().filter(|r| r.radius_m >= 2.0).count();
        let share = large as f32 / all.len() as f32;
        assert!((0.1..0.25).contains(&share), "{share}");
        assert!(all.iter().all(|r| (1.0..=16.0).contains(&r.radius_m)));
    }

    #[test]
    fn a_field_stays_within_its_number_and_a_rock_taken_away_is_gone() {
        let mut d = Drift::new(field().per_km3(1.0e6).at_most(5000)).unwrap();
        d.gather(DVec3::ZERO, true);
        assert!(d.state.known < 13_000, "{}", d.state.known);
        d.look(&sight(DVec3::ZERO));
        assert!(
            d.state.drawn > 200 && d.state.drawn < 5000,
            "{}",
            d.state.drawn
        );
        let one = d.near(DVec3::ZERO, 200.0, 0.0)[0];
        d.gone.insert(one.key);
        assert!(d
            .near(DVec3::ZERO, 200.0, 0.0)
            .iter()
            .all(|r| r.key != one.key));
    }

    #[test]
    fn a_rock_keeps_its_place_in_the_world_however_far_the_zero_is() {
        let far = DVec3::new(4.0e11, 0.0, 0.0);
        let mut d = Drift::new(field()).unwrap();
        d.gather(far, true);
        let s = sight(far);
        let r = d.near(far, 300.0, 0.0)[0];
        let want = (r.at - far).as_vec3();
        assert!((s.to_world(r.at) - want).length() < 1e-3);
    }
}
