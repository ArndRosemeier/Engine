//! A walking character: a capsule that slides along walls, climbs steps
//! and slopes, sticks to the ground going downhill, falls, jumps and
//! shoves crates.
//!
//! Part of `crate::physics`, split out by topic.

use super::physics_gameplay::body_groups;
use super::*;
use rapier3d::control::{CharacterAutostep, CharacterLength, KinematicCharacterController};
use rapier3d::parry::query::ShapeCastOptions;
use rapier3d::parry::shape::Capsule;
use rapier3d::prelude::QueryFilterFlags;

#[path = "physics_climb.rs"]
mod climb;
#[path = "physics_float.rs"]
mod float;
#[path = "physics_platform.rs"]
mod platform;
pub use climb::Climb;
use climb::Hold;
use float::Floating;
pub use float::{Float, FloatMove};

/// The gap the character controller keeps to everything around it.
const SKIN: f32 = 0.02;
/// Whoever gets less than this share of a step forward, with only walkable
/// floor in the way, has caught on an edge of it.
const CAUGHT_SHARE: f32 = 0.5;
/// How far such a one is lifted for the step, metres: out of the floor and
/// clear of it by more than the skin, also when it was put down a little too
/// deep. The snap to the ground takes the rest back.
const CAUGHT_GAP_M: f32 = SKIN + 0.005;
/// How far under the skin a resting character still finds its ground.
const GROUND_PROBE: f32 = 0.04;
/// One that should fall but is held between two things (a gap narrower than
/// itself, a steep-sided crack) stands on them after this long (s).
const WEDGED_S: f32 = 0.2;
/// Held: it came down by less than this share of its fall.
const WEDGED_SHARE: f32 = 0.1;
/// Who hangs in the air over a walk surface this long (s), slower than this
/// (m/s), cannot get away by any key and is put back on the ground.
const HANGS_S: f32 = 1.5;
const HANGS_MPS: f32 = 0.05;
/// Who goes this fast walks: there is a way on from where they are.
const WALKS_MPS: f32 = 0.5;

/// How fast a character turns to a new up on a walk surface.
const WALL_TURN_DEG_PER_S: f32 = 180.0;

/// How a character is built. `Character::default()` is a person: 1.8 m
/// tall, 0.35 m wide, climbs 0.35 m steps and 45 degree slopes.
///
/// ```ignore
/// world.add_character(player, Character::default())?;
/// // Every frame: walk where the keys say, jump on Space.
/// world.walk(player, frame.input.move_dir_xz(yaw) * 5.0)?;
/// if frame.input.pressed(Key::Space) { world.jump(player, 5.0)?; }
/// let grounded = world.character(player).is_some_and(|c| c.grounded);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Character {
    /// Total height in metres; the entity's place is the feet.
    pub height: f32,
    pub radius: f32,
    /// Ledges up to this high are stepped onto.
    pub step_height: f32,
    /// Steepest slope walked up, in degrees.
    pub max_slope_deg: f32,
    /// Going down slopes and steps up to this far, the feet stay on the
    /// ground instead of flying off.
    pub snap_to_ground: f32,
    /// Kilograms, for shoving dynamic bodies.
    pub mass: f32,
    /// 1 is normal gravity.
    pub gravity_scale: f32,
    /// Collision layer, as for [`Body::layer`].
    pub layer: u8,
    /// The layers it meets, as bits. It goes through bodies on the others.
    pub collides_with: u32,
    /// Which way is up: always +y, or against the gravity field.
    pub up: CharacterUp,
    /// Floats and swims in water deeper than its chest ([`Character::swims`]);
    /// `None` walks along the bottom.
    pub swim: Option<Swim>,
    /// Takes hold of walls it walks into and climbs them, and pulls itself
    /// up onto ledges ([`Character::climbs`]); `None` never climbs.
    pub climb: Option<Climb>,
    /// Moves about where nothing pulls: thrusters, holding on, pushing off,
    /// magnetic boots ([`Character::floats`]); `None` only drifts.
    pub float: Option<Float>,
}

/// How a character swims. Water comes from the world: the game's own level
/// ([`crate::world::World::set_water_level`]), the water simulation, or the
/// streamed world's [`crate::stream::WorldGenerator::water_level`].
///
/// In water deeper than `float_depth` it floats with its feet that far under
/// the surface: gravity is off, a `walk` with a y part dives (down) or rises
/// (up, never above the float line), and with no y part it drifts back up
/// to float at up to `rise_mps`. Waves carry it up and down with the
/// surface, and a river carries it along with its current
/// ([`crate::water::Water::river_current`]), at the surface and below, at up
/// to `carried_mps`. A jump at the surface lifts it out onto a
/// ledge. Falling in slows quickly and makes a splash. Where the bottom comes
/// up to its chest it stands and walks out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Swim {
    /// Feet this far under the surface when it floats (metres).
    pub float_depth: f32,
    /// Eyes this far above the feet: [`CharacterState::head_under`].
    pub eye_height: f32,
    /// Fastest drift back up to the float line (m/s).
    pub rise_mps: f32,
    /// The fastest a river carries it (m/s), however wild the water. Keep it
    /// well under the speed it swims at, so it can always swim back up; 0
    /// feels no current.
    pub carried_mps: f32,
}

impl Swim {
    /// For a body `height` tall: head and shoulders out of the water.
    pub fn for_height(height: f32) -> Self {
        Self {
            float_depth: height * 0.75,
            eye_height: height * 0.92,
            rise_mps: 1.2,
            carried_mps: 1.0,
        }
    }
}

/// Which way a character stands.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum CharacterUp {
    /// Upright in +y, whatever the gravity (the usual game). Only on a walk
    /// surface of the world ([`crate::World::add_walk_surface`]) it stands by
    /// that, on walls and ceilings too, and neither climbs nor swims there.
    #[default]
    Y,
    /// Feet towards the pull of the gravity field
    /// ([`crate::world::World::set_gravity_field`]): the character walks
    /// on walls and ceilings, falls along the field and drifts where it is
    /// weak. It turns to a new down at most `turn_deg_per_s` degrees a second;
    /// below `drift_below` m/s² it keeps its last up and is never grounded
    /// (it floats, carried by its own momentum).
    Field {
        turn_deg_per_s: f32,
        drift_below: f32,
    },
}

impl CharacterUp {
    /// Follow the field, turning up to 180 degrees a second, drifting below
    /// 0.05 g.
    pub fn field() -> Self {
        CharacterUp::Field {
            turn_deg_per_s: 180.0,
            drift_below: 0.05 * 9.81,
        }
    }
}

impl Default for Character {
    fn default() -> Self {
        Self {
            height: 1.8,
            radius: 0.35,
            step_height: 0.35,
            max_slope_deg: 45.0,
            snap_to_ground: 0.3,
            mass: 80.0,
            gravity_scale: 1.0,
            layer: 0,
            collides_with: u32::MAX,
            up: CharacterUp::Y,
            swim: None,
            climb: None,
            float: None,
        }
    }
}

impl Character {
    pub fn size(mut self, height: f32, radius: f32) -> Self {
        self.height = height;
        self.radius = radius;
        self
    }
    pub fn step_height(mut self, metres: f32) -> Self {
        self.step_height = metres;
        self
    }
    pub fn max_slope(mut self, degrees: f32) -> Self {
        self.max_slope_deg = degrees;
        self
    }
    pub fn mass(mut self, kg: f32) -> Self {
        self.mass = kg;
        self
    }
    pub fn gravity_scale(mut self, scale: f32) -> Self {
        self.gravity_scale = scale;
        self
    }
    pub fn layer(mut self, layer: u8) -> Self {
        self.layer = layer;
        self
    }
    /// Stand against the gravity field instead of upright in y; see
    /// [`CharacterUp::Field`] (`CharacterUp::field()` for the usual values).
    pub fn up(mut self, up: CharacterUp) -> Self {
        self.up = up;
        self
    }
    /// Float and swim in deep water, sized for this height (set the size
    /// first); see [`Swim`].
    pub fn swims(mut self) -> Self {
        self.swim = Some(Swim::for_height(self.height));
        self
    }
    pub fn swim(mut self, swim: Swim) -> Self {
        self.swim = Some(swim);
        self
    }
    /// Climbs walls and pulls itself up onto ledges ([`Climb::default`]).
    pub fn climbs(mut self) -> Self {
        self.climb = Some(Climb::default());
        self
    }
    pub fn climb(mut self, climb: Climb) -> Self {
        self.climb = Some(climb);
        self
    }
    /// Moves without weight ([`Float::default`]) and stands against the
    /// gravity field ([`CharacterUp::field`]) wherever something pulls.
    pub fn floats(self) -> Self {
        self.float(Float::default())
    }
    pub fn float(mut self, float: Float) -> Self {
        self.float = Some(float);
        if self.up == CharacterUp::Y {
            self.up = CharacterUp::field();
        }
        self
    }

    pub fn validate(&self) -> EngineResult<()> {
        let bad = |what: &str| Err(EngineError::InvalidValue(format!("character {what}")));
        if !(self.radius.is_finite() && self.radius > 0.0) {
            return bad("radius must be > 0");
        }
        if !(self.height.is_finite() && self.height >= self.radius * 2.0) {
            return bad("height must be at least twice the radius");
        }
        if !(self.step_height.is_finite() && self.step_height >= 0.0) {
            return bad("step_height must be >= 0");
        }
        if !(self.max_slope_deg.is_finite() && (0.0..90.0).contains(&self.max_slope_deg)) {
            return bad("max_slope_deg must be in 0..90");
        }
        if !(self.snap_to_ground.is_finite() && self.snap_to_ground >= 0.0) {
            return bad("snap_to_ground must be >= 0");
        }
        if !(self.mass.is_finite() && self.mass > 0.0) || !self.gravity_scale.is_finite() {
            return bad("mass must be > 0 and gravity_scale finite");
        }
        if let Some(w) = self.swim {
            let ok = |v: f32| v.is_finite() && v > 0.0;
            if !(ok(w.float_depth) && ok(w.eye_height) && ok(w.rise_mps)) {
                return bad("swim float_depth, eye_height and rise_mps must be > 0");
            }
            if !(w.carried_mps.is_finite() && w.carried_mps >= 0.0) {
                return bad("swim carried_mps must be >= 0");
            }
        }
        if self.climb.is_some_and(|c| !c.validate()) {
            return bad(
                "climb: min_steep_deg in 30..=90, grab_after_s >= 0, min_width and mantle_s > 0",
            );
        }
        if self.float.is_some_and(|f| !f.validate()) {
            return bad("float: speeds, turn rate and boots must be > 0, thrust and reach >= 0");
        }
        if self.float.is_some() && self.up == CharacterUp::Y {
            return bad("float needs CharacterUp::Field");
        }
        if self.layer > MAX_LAYER {
            return bad("layer is too high");
        }
        if let CharacterUp::Field {
            turn_deg_per_s,
            drift_below,
        } = self.up
        {
            if !(turn_deg_per_s.is_finite() && turn_deg_per_s > 0.0) {
                return bad("up turn rate must be > 0");
            }
            if !(drift_below.is_finite() && drift_below >= 0.0) {
                return bad("up drift_below must be >= 0");
            }
        }
        Ok(())
    }

    /// The capsule's centre for feet at `feet`. The capsule keeps a small
    /// gap (`SKIN`) to what it stands on, so it hangs that much lower and
    /// the feet touch the ground.
    fn center(&self, feet: Vec3, up: Vec3) -> Vec3 {
        feet + up * (self.height * 0.5 - SKIN)
    }

    fn half_height(&self) -> f32 {
        (self.height * 0.5 - self.radius).max(0.0)
    }

    fn controller(&self) -> KinematicCharacterController {
        KinematicCharacterController {
            offset: CharacterLength::Absolute(SKIN),
            autostep: (self.step_height > 0.0).then_some(CharacterAutostep {
                max_height: CharacterLength::Absolute(self.step_height),
                min_width: CharacterLength::Absolute(self.radius * 0.5),
                include_dynamic_bodies: false,
            }),
            max_slope_climb_angle: self.max_slope_deg.to_radians(),
            min_slope_slide_angle: self.max_slope_deg.to_radians(),
            snap_to_ground: (self.snap_to_ground > 0.0)
                .then_some(CharacterLength::Absolute(self.snap_to_ground)),
            ..KinematicCharacterController::default()
        }
    }
}

/// What a character did in the last physics step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CharacterState {
    /// Standing on something.
    pub grounded: bool,
    /// How fast it actually moved, m/s (after walls and slopes).
    pub velocity: Vec3,
    /// Where its feet are.
    pub feet: Vec3,
    /// Which way it stands (+y unless it follows the field).
    pub up: Vec3,
    /// Its own motion apart from walking (falling, a jump, drifting), m/s.
    pub fall: Vec3,
    /// The gravity acting on it in the last step, m/s².
    pub gravity: Vec3,
    /// How deep the feet are in water (surface minus feet, m; 0 when dry).
    pub water_depth: f32,
    /// Floating or swimming (a character that [`Character::swims`]).
    pub swimming: bool,
    /// The eyes are under the surface.
    pub head_under: bool,
    /// How a river carries it (m/s), part of `velocity`: what is left without
    /// it is its own swimming.
    pub carried: Vec3,
    /// Holding on to a wall ([`Climb`]).
    pub climbing: bool,
    /// Pulling itself up onto a ledge (a wall's top, a box).
    pub mantling: bool,
    /// While climbing or pulling up: the level direction out of the wall
    /// (face `-wall_normal`). Zero otherwise.
    pub wall_normal: Vec3,
    /// Let go of a wall ([`crate::world::World::let_go`]) or jumped off it,
    /// and not yet down on walkable ground or afloat: it takes no new hold
    /// on the way down, however it walks, so a fall from a wall is a fall.
    pub off_wall: bool,
    /// Weightless and moving by [`Float`] (a character that
    /// [`Character::floats`]).
    pub floating: bool,
    /// Holding on to something while floating ([`FloatMove::hold`]).
    pub holding: bool,
    /// Its magnetic boots have a floor ([`FloatMove::boots`]).
    pub boots: bool,
    /// While floating: something to hold or push off is in reach, and this
    /// points out of it.
    pub in_reach: Option<Vec3>,
    /// How often it hung in the air over a walk surface with no way out and
    /// was put back on the ground.
    pub put_back: u32,
    /// How the whole body is turned (+z ahead, +y to the head), for one that
    /// [`Character::floats`]; no turn for the others.
    pub attitude: Quat,
}

impl CharacterState {
    /// The rotation that turns +y into this character's up, for drawing
    /// it standing on a wall (multiply your yaw rotation on the right).
    pub fn up_rotation(&self) -> Quat {
        up_rotation(self.up)
    }
}

/// The rotation from +y to `up`, turning the short way.
pub(super) fn up_rotation(up: Vec3) -> Quat {
    if up.length_squared() < 1e-6 {
        return Quat::IDENTITY;
    }
    Quat::from_rotation_arc(Vec3::Y, up.normalize())
}

/// `from` turned towards `to` by at most `max_rad`.
pub(crate) fn turn_towards(from: Vec3, to: Vec3, max_rad: f32) -> Vec3 {
    let angle = from.angle_between(to);
    if !angle.is_finite() || angle <= max_rad {
        return to;
    }
    let axis = from.cross(to);
    let axis = if axis.length_squared() > 1e-10 {
        axis.normalize()
    } else {
        // Opposite: turn about any axis across `from`.
        from.any_orthonormal_vector()
    };
    (Quat::from_axis_angle(axis, max_rad) * from).normalize()
}

#[derive(Debug)]
pub(super) struct CharacterTracked {
    handle: RigidBodyHandle,
    collider: ColliderHandle,
    spec: Character,
    /// What the game asked for: speed along the ground, and a jump to start.
    walk: Vec3,
    support: Option<platform::Support>,
    jump: Option<f32>,
    /// Motion apart from walking: falling, jumping, drifting.
    fall: Vec3,
    up: Vec3,
    state: CharacterState,
    prev: Vec3,
    cur: Vec3,
    /// The feet position physics last gave the entity.
    written: Vec3,
    /// A piece of the flat floor under it, for its shape casts only.
    floor: Option<(ColliderHandle, Vec3)>,
    /// On a wall or pulling up onto a ledge.
    hold: Option<Hold>,
    /// Seconds it has walked into a wall (a grab once long enough).
    pressing_s: f32,
    /// Let go of a wall or pushed off it, and not down on walkable ground
    /// or afloat since: the hands take no new hold (a fall is a fall).
    loose: bool,
    /// Seconds it has hung between things that hold it ([`WEDGED_S`]).
    wedged_s: f32,
    /// Seconds it has hung over a walk surface ([`HANGS_S`]), where it last
    /// walked on one, and how often it was put back there.
    hangs_s: f32,
    walked: Option<Vec3>,
    put_back: u32,
    /// For one that floats.
    floating: Option<Floating>,
    /// The surface it swims at, while it swims.
    surface: Option<Surface>,
}

/// The water's surface over a swimmer, and how fast it rises or falls with
/// the waves (m/s), so that the swimmer goes with it, not after it.
#[derive(Clone, Copy, Debug)]
struct Surface {
    level: f32,
    rate: f32,
}

impl Surface {
    /// Faster than this no wave carries a swimmer up or down (m/s).
    const FASTEST: f32 = 3.0;
    /// A step of the level this high (m) is other water, not a wave.
    const OTHER_WATER_M: f32 = 0.5;
    /// The waves move once a frame, the character once a step: this evens
    /// the two out (a second).
    const SETTLES: f32 = 12.0;
    /// This far under its float line (m) a diver no longer feels the waves.
    const FELT_M: f32 = 1.0;

    /// The surface `h` seconds on, now at `level`.
    fn follow(was: Option<Self>, level: f32, h: f32) -> Self {
        let rate = match was {
            Some(w) if (level - w.level).abs() < Self::OTHER_WATER_M => {
                let now = ((level - w.level) / h).clamp(-Self::FASTEST, Self::FASTEST);
                w.rate + (now - w.rate) * (1.0 - (-Self::SETTLES * h).exp())
            }
            _ => 0.0,
        };
        Self { level, rate }
    }

    /// How fast it carries a swimmer `under` metres below the float line.
    fn carries(self, under: f32) -> f32 {
        self.rate * (1.0 - crate::rng::smoothstep(0.0, Self::FELT_M, under))
    }
}

/// How high the water stands near a point (the character's feet), measured
/// along its up from the origin, if there is any.
pub(crate) type WaterLevelFn<'a> = &'a (dyn Fn(Vec3, Vec3) -> Option<f32> + Sync);

/// The current that carries a swimmer whose feet are at a point, m/s.
pub(crate) type WaterCurrentFn<'a> = &'a (dyn Fn(Vec3) -> Vec3 + Sync);

/// How quickly a river takes hold of a swimmer (a second).
const RIVER_TAKES: f32 = 2.5;

/// Half the side of a character's floor piece, and how far it walks
/// before the piece is moved under it again.
const FLOOR_HALF: f32 = 32.0;
const FLOOR_RECENTER: f32 = 16.0;

impl Physics {
    /// Make the entity at `feet` a character. Replaces one it already has.
    pub fn add_character(
        &mut self,
        id: EntityId,
        spec: &Character,
        feet: Vec3,
    ) -> EngineResult<()> {
        spec.validate()?;
        crate::place::ensure_finite3(feet, "character place")?;
        if self.bodies.contains_key(&id) {
            return Err(EngineError::InvalidValue(format!(
                "character: entity {id} already has a body; remove_body first"
            )));
        }
        self.remove_character(id);
        let up = self.first_up(id, spec, feet);
        let handle = self.world.insert_body(
            RigidBodyBuilder::kinematic_position_based()
                .pose(pose(spec.center(feet, up), up_rotation(up)))
                .user_data(tag(id))
                .build(),
        );
        let collider = self.world.insert_collider(
            ColliderBuilder::capsule_y(spec.half_height(), spec.radius)
                .user_data(tag(id))
                .collision_groups(body_groups(spec.layer, spec.collides_with)),
            Some(handle),
        );
        self.characters.insert(
            id,
            CharacterTracked {
                handle,
                collider,
                spec: *spec,
                walk: Vec3::ZERO,
                support: None,
                jump: None,
                fall: Vec3::ZERO,
                up,
                state: CharacterState {
                    feet,
                    up,
                    ..CharacterState::default()
                },
                prev: feet,
                cur: feet,
                written: feet,
                floor: None,
                hold: None,
                pressing_s: 0.0,
                loose: false,
                wedged_s: 0.0,
                hangs_s: 0.0,
                walked: None,
                put_back: 0,
                floating: spec.float.map(|_| Floating::new()),
                surface: None,
            },
        );
        Ok(())
    }

    /// The up of the walk surface at these feet, for a character that stands
    /// by the world's up elsewhere.
    fn wall_up(&self, spec: &Character, feet: Vec3) -> Option<Vec3> {
        (spec.up == CharacterUp::Y)
            .then(|| self.walk_surfaces.underfoot(feet))?
            .map(|u| u.up)
    }

    /// The up a new character starts with: the field's or the walk surface's
    /// where it stands, so that one put onto a wall does not begin inside it.
    fn first_up(&self, id: EntityId, spec: &Character, feet: Vec3) -> Vec3 {
        let CharacterUp::Field { drift_below, .. } = spec.up else {
            return self.wall_up(spec, feet).unwrap_or(Vec3::Y);
        };
        let at = (spec.center(feet, Vec3::Y), Vec3::ZERO);
        let pull = self.gravity_for(id.raw(), FieldBody::Character, at, spec.mass);
        let strength = pull.length();
        if strength < drift_below.max(1e-6) {
            Vec3::Y
        } else {
            -pull / strength
        }
    }

    pub fn remove_character(&mut self, id: EntityId) {
        if let Some(c) = self.characters.remove(&id) {
            self.world.remove_body_with_colliders(c.handle, true);
            if let Some((floor, _)) = c.floor {
                self.world.remove_collider(floor);
            }
        }
    }

    /// Keep a piece of the flat floor (when the ground is a plane) under a
    /// character. It touches nothing (no interaction groups) and is ground
    /// for every query, so only the character's casts see it.
    fn place_floor(&mut self, id: EntityId) {
        let want = match self.source {
            GroundSource::Plane(y) => Some(y),
            _ => None,
        };
        let c = &self.characters[&id];
        let feet = c.cur;
        let keep = match (c.floor, want) {
            (Some((_, at)), Some(y)) => {
                at.y == y && Vec2::new(at.x - feet.x, at.z - feet.z).length() < FLOOR_RECENTER
            }
            (None, None) => true,
            _ => false,
        };
        if keep {
            return;
        }
        if let Some((old, _)) = self.characters.get_mut(&id).and_then(|c| c.floor.take()) {
            self.world.remove_collider(old);
        }
        if let Some(y) = want {
            let at = Vec3::new(feet.x, y, feet.z);
            let h = self.world.insert_collider(
                ColliderBuilder::cuboid(FLOOR_HALF, 5.0, FLOOR_HALF)
                    .translation(at - Vec3::Y * 5.0)
                    .user_data(GROUND_TAG)
                    .collision_groups(super::physics_gameplay::ground_groups()),
                None,
            );
            if let Some(c) = self.characters.get_mut(&id) {
                c.floor = Some((h, at));
            }
        }
    }

    pub fn is_character(&self, id: EntityId) -> bool {
        self.characters.contains_key(&id)
    }

    pub fn character_ids(&self) -> Vec<EntityId> {
        let mut ids: Vec<EntityId> = self.characters.keys().copied().collect();
        ids.sort_by_key(|id| id.raw());
        ids
    }

    /// Change the steepest slope a character walks up while it runs (a
    /// game whose pull changes strength can let it climb more in light
    /// pull and less in heavy).
    pub fn set_character_max_slope(&mut self, id: EntityId, degrees: f32) -> EngineResult<()> {
        if !(degrees.is_finite() && (0.0..90.0).contains(&degrees)) {
            return Err(EngineError::InvalidValue(format!(
                "max slope must be 0..90 degrees, got {degrees}"
            )));
        }
        let c = self.characters.get_mut(&id).ok_or_else(not_a_character)?;
        c.spec.max_slope_deg = degrees;
        Ok(())
    }

    pub fn character_spec(&self, id: EntityId) -> Option<Character> {
        self.characters.get(&id).map(|c| c.spec)
    }

    pub fn character_state(&self, id: EntityId) -> Option<CharacterState> {
        self.characters.get(&id).map(|c| CharacterState {
            put_back: c.put_back,
            ..c.state
        })
    }

    pub fn walk(&mut self, id: EntityId, velocity: Vec3) -> EngineResult<()> {
        crate::place::ensure_finite3(velocity, "walk velocity")?;
        let c = self.characters.get_mut(&id).ok_or_else(not_a_character)?;
        c.walk = velocity;
        Ok(())
    }

    /// Add to a character's own motion (a push off a wall while drifting,
    /// a blast, a pull it should follow). Grounded characters only keep the
    /// part that leaves the ground.
    pub fn push_character(&mut self, id: EntityId, velocity_change: Vec3) -> EngineResult<()> {
        crate::place::ensure_finite3(velocity_change, "character push")?;
        let c = self.characters.get_mut(&id).ok_or_else(not_a_character)?;
        c.fall += velocity_change;
        c.state.grounded = c.state.grounded && c.fall.dot(c.up) <= 0.0;
        Ok(())
    }

    /// What the character with this collider meets: no sensors, not itself, and only the layers it
    /// collides with. Every sweep and probe of a character starts from this.
    pub(super) fn meets(
        &self,
        own: ColliderHandle,
        without: QueryFilterFlags,
    ) -> QueryFilter<'static> {
        let filter = QueryFilter::from(without | QueryFilterFlags::EXCLUDE_SENSORS);
        let layers = self.world.colliders.get(own).map(|c| c.collision_groups());
        QueryFilter {
            groups: layers,
            ..filter.exclude_collider(own)
        }
    }

    /// Start a jump at `speed` m/s upwards. Only from the ground, or from
    /// the surface while swimming (to climb out); returns whether it jumped.
    pub fn jump(&mut self, id: EntityId, speed: f32) -> EngineResult<bool> {
        if !(speed.is_finite() && speed > 0.0) {
            return Err(EngineError::InvalidValue(format!(
                "jump speed must be > 0, got {speed}"
            )));
        }
        let c = self.characters.get_mut(&id).ok_or_else(not_a_character)?;
        let at_surface = c.state.swimming
            && c.spec
                .swim
                .is_some_and(|w| c.state.water_depth < w.float_depth + 0.25);
        let on_wall = matches!(c.hold, Some(Hold::Wall { .. }));
        let can = c.state.grounded || at_surface || on_wall;
        if can {
            c.jump = Some(speed);
        }
        Ok(can)
    }

    /// Follow the entity's place; `None` means it is gone. A place the
    /// game set (not the one physics wrote) teleports the character.
    pub fn sync_character(&mut self, id: EntityId, feet: Option<Vec3>) {
        let Some(feet) = feet.filter(|f| f.is_finite()) else {
            self.remove_character(id);
            return;
        };
        let Some(c) = self.characters.get(&id) else {
            return;
        };
        if feet.distance_squared(c.written) < 1e-10 {
            return;
        }
        // Put down on a wall, or taken off one: it stands by the ground there.
        let up = match c.spec.up {
            CharacterUp::Y => self.first_up(id, &c.spec, feet),
            CharacterUp::Field { .. } => c.up,
        };
        let c = self.characters.get_mut(&id).expect("character");
        c.up = up;
        c.state.up = up;
        c.hangs_s = 0.0;
        c.written = feet;
        c.support = None;
        c.state.grounded = false;
        c.state.carried = Vec3::ZERO;
        c.prev = feet;
        c.cur = feet;
        c.fall = Vec3::ZERO;
        c.hold = None;
        c.loose = false;
        c.wedged_s = 0.0;
        c.state.climbing = false;
        c.state.mantling = false;
        c.state.wall_normal = Vec3::ZERO;
        c.state.off_wall = false;
        c.state.feet = feet;
        let center = c.spec.center(feet, c.up);
        if let Some(b) = self.world.bodies.get_mut(c.handle) {
            b.set_position(pose(center, up_rotation(c.up)), true);
        }
    }

    /// One fixed step of every character, before the world steps.
    pub(super) fn step_characters(
        &mut self,
        h: f32,
        water_level: Option<WaterLevelFn>,
        water_current: Option<WaterCurrentFn>,
        splashes: &mut Vec<super::Splash>,
    ) {
        let has_platforms =
            self.moving_bodies.len() != self.dynamic_bodies.len() || self.has_moving_land();
        for id in self.character_ids() {
            let c = &self.characters[&id];
            let wall = self.wall_up(&c.spec, c.cur);
            if wall.is_some() {
                self.characters.get_mut(&id).expect("character").hold = None;
            } else if c.hold.is_some() && self.step_holding(id, h) {
                continue;
            }
            let c = &self.characters[&id];
            // On a walk surface it goes by the ground's up, and the hands and
            // the water of the upright world do not count.
            let spec = match wall {
                Some(_) => Character {
                    climb: None,
                    swim: None,
                    ..c.spec
                },
                None => c.spec,
            };
            let controller = spec.controller();
            let shape = Capsule::new_y(spec.half_height(), spec.radius);
            let mut gravity = self.gravity_for(
                id.raw(),
                FieldBody::Character,
                (spec.center(c.cur, c.up), c.fall),
                spec.mass,
            ) * spec.gravity_scale;
            if let Some(up) = wall {
                gravity = -up * gravity.length();
            }
            if let (Some(_), CharacterUp::Field { drift_below, .. }) = (spec.float, spec.up) {
                if gravity.length() < drift_below.max(1e-6) {
                    match self.step_boots(id, h) {
                        Some(pull) => {
                            gravity += pull;
                        }
                        None => {
                            self.go_along(id, true, h);
                            self.step_floating(id, h, gravity);
                            continue;
                        }
                    }
                } else {
                    self.boots_unneeded(id);
                }
            }
            let c = &self.characters[&id];
            // Which way is up now, and what pulls it along that up.
            let (up, pull, drifting) = match spec.up {
                CharacterUp::Y => {
                    let most = WALL_TURN_DEG_PER_S.to_radians() * h;
                    // Off every surface it is upright at once.
                    let up = wall.map_or(Vec3::Y, |up| turn_towards(c.up, up, most));
                    let pull = wall.map_or(Vec3::Y * gravity.y, |_| gravity);
                    (up, pull, false)
                }
                CharacterUp::Field {
                    turn_deg_per_s,
                    drift_below,
                } => {
                    let strength = gravity.length();
                    if strength < drift_below || strength < 1e-6 {
                        (c.up, gravity, true)
                    } else {
                        let target = -gravity / strength;
                        let up = turn_towards(c.up, target, turn_deg_per_s.to_radians() * h);
                        (up, gravity, false)
                    }
                }
            };
            self.go_along(id, drifting, h);
            let c = &self.characters[&id];
            let start = if wall.is_none() && spec.up == CharacterUp::Y && c.up != Vec3::Y {
                // Upright about its middle: the feet may have hung from a ceiling.
                c.cur + (c.up - up) * (spec.height * 0.5 - SKIN)
            } else {
                Self::turned_feet(c, up)
            };
            let center = spec.center(start, up);
            let rot = up_rotation(up);
            let mut fall = c.fall;
            // Water: how deep the feet are, and whether it floats.
            let level = match (spec.swim, water_level) {
                (Some(_), Some(f)) => f(c.cur, up),
                _ => None,
            };
            let feet_at = c.cur.dot(up);
            let depth = level.map_or(0.0, |l| (l - feet_at).max(0.0));
            let swim = spec.swim.filter(|w| {
                let was = c.state.swimming;
                // Once afloat it keeps swimming until the bottom is well
                // up (no flicker where the shore shelves).
                depth > w.float_depth - if was { 0.25 } else { 0.05 }
            });
            let swimming = swim.is_some() && c.jump.is_none();
            let surface = level
                .filter(|_| swimming)
                .map(|l| Surface::follow(c.surface, l, h));
            if let (Some(w), Some(l), Some(surface)) = (swim, level, surface) {
                let along = fall.dot(up);
                if !c.state.swimming && along < -3.0 {
                    splashes.push(super::Splash {
                        at: c.cur + up * (l - feet_at),
                        speed: -along,
                    });
                }
                // Dive or rise as asked, never above the float line; with
                // no wish, drift back up to it. Waves carry it along with
                // the surface. Water slows everything else.
                let float_y = l - w.float_depth;
                let carried = surface.carries(float_y - feet_at);
                let wish = c.walk.dot(up);
                let target = if wish.abs() > 0.01 {
                    (wish + carried).min((float_y - feet_at) / h)
                } else {
                    carried + ((float_y - feet_at) * 2.0).clamp(-w.rise_mps, w.rise_mps)
                };
                let k = 1.0 - (-6.0 * h).exp();
                let side = fall - up * along;
                fall = side - side * k + up * (along + (target - along) * k);
            }
            // A river takes it along, little by little.
            let mut carried = match (swim, water_current) {
                (Some(w), Some(f)) if swimming => {
                    let river = f(c.cur).clamp_length_max(w.carried_mps);
                    let river = river - up * river.dot(up);
                    let was = c.state.carried;
                    was + (river - was) * (1.0 - (-RIVER_TAKES * h).exp())
                }
                _ => Vec3::ZERO,
            };
            if let Some(speed) = c.jump {
                // A jump replaces the motion along up and keeps the rest.
                fall += up * (speed - fall.dot(up))
                    + self.character_platform(id).map_or(Vec3::ZERO, |(_, v)| v);
            }
            // Standing: no push into the ground (snapping keeps the feet on
            // it going downhill). Otherwise the pull. A pull away from the
            // ground (a field that turned, a magnet overhead) lifts it off.
            let lifting = pull.dot(up) > 0.0;
            // Held between two things it stands, and tries to fall on.
            let standing = c.state.grounded
                && c.wedged_s == 0.0
                && c.jump.is_none()
                && fall.dot(up) <= 0.0
                && !drifting
                && !lifting
                && !swimming;
            fall = if standing {
                Vec3::ZERO
            } else if swimming {
                fall
            } else if depth > 0.3 && fall.dot(up) < 0.0 {
                // Wading in or falling into water: it drags.
                (fall + pull * h) * (-2.0 * h).exp()
            } else {
                fall + pull * h
            };
            let walk = c.walk - up * c.walk.dot(up);
            let desired = (walk + carried + fall) * h;
            let near_platform = has_platforms && self.near_platform(c, desired);
            // Rapier applies the previous kinematic velocity as friction on
            // slides. We transport supported feet explicitly after walking.
            // At exactly the controller's skin a horizontal sweep can
            // repeatedly hit the floor at time zero. Give the walking
            // sweep 1 mm clearance across deck/landing seams, then let
            // the normal downward snap take up the gap. This never
            // removes the floor or changes the actual capsule.
            let mut clearance =
                if near_platform && standing && walk != Vec3::ZERO && spec.snap_to_ground > 0. {
                    0.001_f32.min(spec.snap_to_ground)
                } else {
                    0.
                };
            let friction_dt = if c.support.is_some() { 0. } else { h };
            let (own, jumping) = (c.collider, c.jump.is_some());
            // The flat floor is a box too big for exact shape casts: the
            // character walks on a smaller copy of it instead.
            self.place_floor(id);
            let skip_floor = self.plane;
            let not_floor =
                |h: ColliderHandle, _: &rapier3d::prelude::Collider| Some(h) != skip_floor;
            let mut hits = Vec::new();
            let mut ctl = controller;
            ctl.up = up;
            if jumping || drifting || lifting || swimming {
                // Leave the ground instead of snapping back to it.
                ctl.snap_to_ground = None;
            }
            let sweep = |clearance: f32, hits: &mut Vec<_>| {
                let filter = self
                    .meets(own, QueryFilterFlags::empty())
                    .predicate(&not_floor);
                let queries = self.world.query_pipeline_with_filter(filter);
                ctl.move_shape(
                    friction_dt,
                    &queries,
                    &shape,
                    &pose(center + up * clearance, rot),
                    desired,
                    |hit| hits.push(hit),
                )
            };
            let mut moved = sweep(clearance, &mut hits);
            // The same can happen on any floor of triangles, at their edges
            // and where two floors meet. Somebody held up by nothing but
            // what one can stand on is not held up: once more, with the gap.
            let walkable = spec.max_slope_deg.to_radians().cos();
            let gone = moved.translation - up * moved.translation.dot(up);
            if standing
                && walk != Vec3::ZERO
                && spec.snap_to_ground > CAUGHT_GAP_M
                && gone.length() < walk.length() * h * CAUGHT_SHARE
                && !hits.is_empty()
                && hits.iter().all(|hit| hit.hit.normal1.dot(up) >= walkable)
            {
                clearance = 0.0;
                hits.clear();
                moved = sweep(CAUGHT_GAP_M, &mut hits);
                if moved.grounded {
                    moved.translation += up * CAUGHT_GAP_M;
                }
            }
            if clearance > 0. && moved.grounded {
                // Undo only the clearance consumed by a downward snap.
                moved.translation += up * (-moved.translation.dot(up)).clamp(0., clearance);
            }
            // Shove the dynamic bodies it walked into.
            if !hits.is_empty() {
                let filter = self
                    .meets(own, QueryFilterFlags::empty())
                    .predicate(&not_floor);
                let w = &mut self.world;
                let dispatcher = w.narrow_phase.query_dispatcher();
                let mut queries = w.broad_phase.as_query_pipeline_mut(
                    dispatcher,
                    &mut w.bodies,
                    &mut w.colliders,
                    filter,
                );
                ctl.solve_character_collision_impulses(h, &mut queries, &shape, spec.mass, &hits);
            }
            let walls: Vec<Vec3> = hits.iter().map(|hit| hit.hit.normal1).collect();
            // Motion into whatever it hit is lost: a ceiling stops a jump,
            // a wall stops a drift.
            for hit in &hits {
                let n = hit.hit.normal1;
                let into = fall.dot(-n);
                if into > 0.0 && n.dot(up) < 0.7 {
                    fall += n * into;
                }
                // Against a rock or a bank the river holds it, no more.
                carried += n * carried.dot(-n).max(0.0);
            }
            // One walkable-floor probe for mesh edges, landing after a
            // climb and identifying a support under the new foot position.
            let can_land = !jumping && !drifting && !swimming && fall.dot(up) <= 0.;
            let loose = self.characters[&id].loose;
            let floor = if (can_land && (!moved.grounded || near_platform))
                || (loose && moved.grounded)
            {
                let filter = self
                    .meets(own, QueryFilterFlags::empty())
                    .predicate(&not_floor);
                self.world
                    .cast_shape(
                        &pose(center + moved.translation, rot),
                        -up,
                        &shape,
                        ShapeCastOptions::with_max_time_of_impact(SKIN + GROUND_PROBE),
                        filter,
                    )
                    .filter(|(_, hit)| hit.normal1.dot(up) >= spec.max_slope_deg.to_radians().cos())
                    .map(|(handle, _)| handle)
            } else {
                None
            };
            let grounded =
                (moved.grounded || (can_land && floor.is_some())) && !drifting && !swimming;
            let falls = -fall.dot(up) * h;
            let held = can_land
                && !lifting
                && !grounded
                && depth <= 0.0
                && falls > 0.0
                && -moved.translation.dot(up) < falls * WEDGED_SHARE;
            let wedged_s = if held {
                self.characters[&id].wedged_s + h
            } else {
                0.0
            };
            let grounded = grounded || wedged_s >= WEDGED_S;
            let support = if near_platform && can_land && !lifting {
                floor.and_then(|handle| self.support(handle))
            } else {
                None
            };
            if grounded && fall.dot(up) <= 0.0 {
                fall = Vec3::ZERO;
            }
            let loose = loose && !swimming && !(grounded && floor.is_some());
            let feet = start + moved.translation;
            let speed = moved.translation.length() / h;
            let hangs = wall.is_some() && !grounded && speed < HANGS_MPS;
            let walks = grounded && wedged_s == 0.0 && speed > WALKS_MPS;
            let water_depth = level.map_or(0.0, |l| (l - feet.dot(up)).max(0.0));
            let head_under = spec
                .swim
                .zip(level)
                .is_some_and(|(w, l)| feet.dot(up) + w.eye_height < l);
            let along =
                (self.characters[&id].support).filter(|s| !grounded && self.is_moving_land(s.body));
            let c = self.characters.get_mut(&id).expect("character");
            c.jump = None;
            c.support = support.or(along);
            c.fall = fall;
            c.loose = loose;
            c.wedged_s = wedged_s;
            c.hangs_s = if hangs { c.hangs_s + h } else { 0.0 };
            c.walked = match wall {
                Some(_) if walks => Some(feet),
                Some(_) => c.walked,
                None => None,
            };
            c.surface = surface;
            c.up = up;
            c.prev = c.cur;
            c.cur = feet;
            c.state = CharacterState {
                grounded,
                velocity: moved.translation / h,
                feet,
                up,
                fall,
                gravity,
                water_depth,
                swimming,
                head_under,
                carried,
                off_wall: loose,
                ..CharacterState::default()
            };
            if let Some(b) = self.world.bodies.get_mut(c.handle) {
                b.set_next_kinematic_position(pose(spec.center(feet, up), rot));
            }
            self.stand_attitude(id, h);
            if wall.is_none() {
                self.try_grab(id, h, &walls);
            } else if self.characters[&id].hangs_s >= HANGS_S {
                self.put_back(id);
            }
        }
        if has_platforms {
            self.carry_riders(h);
        }
    }

    /// Somebody hangs in the air over a walk surface: back onto its ground, by
    /// the way it knows or where they last walked.
    fn put_back(&mut self, id: EntityId) {
        let c = &self.characters[&id];
        let way = self.walk_surfaces.way_on(c.cur).or(c.walked);
        let Some(feet) = way.or_else(|| self.walk_surfaces.on_the_ground(c.cur)) else {
            return;
        };
        let up = self.first_up(id, &c.spec, feet);
        let c = self.characters.get_mut(&id).expect("character");
        c.hangs_s = 0.0;
        c.put_back += 1;
        (c.up, c.cur, c.prev, c.fall) = (up, feet, feet, Vec3::ZERO);
        (c.state.up, c.state.feet) = (up, feet);
        if let Some(b) = self.world.bodies.get_mut(c.handle) {
            b.set_position(pose(c.spec.center(feet, up), up_rotation(up)), true);
        }
    }

    /// Feet positions to draw, between the last two steps.
    pub(super) fn character_places(&mut self, alpha: f32) -> Vec<(EntityId, Vec3)> {
        let mut out = Vec::new();
        for id in self.character_ids() {
            let c = self.characters.get_mut(&id).expect("character");
            let feet = c.prev.lerp(c.cur, alpha);
            if feet != c.written {
                c.written = feet;
                out.push((id, feet));
            }
        }
        out
    }

    /// Rigid-body handles of characters, for building ground around them.
    pub(super) fn character_handles(&self) -> Vec<RigidBodyHandle> {
        let mut ids: Vec<(u64, RigidBodyHandle)> = self
            .characters
            .iter()
            .map(|(id, c)| (id.raw(), c.handle))
            .collect();
        ids.sort_by_key(|(id, _)| *id);
        ids.into_iter().map(|(_, h)| h).collect()
    }
}

fn not_a_character() -> EngineError {
    EngineError::InvalidValue("not a character: call add_character first".into())
}

#[cfg(test)]
#[path = "physics_platform_tests.rs"]
mod platforms;
