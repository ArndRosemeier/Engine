//! Small round worlds one can walk all the way round: a green moon, a hollow
//! one with its sun in the middle, and a drum ([`Round`], README "Ground that
//! is truly round").
//!
//! The ground is streamed, painted, grown over and dug like flat land, but
//! down is towards it everywhere. Trees and rocks are placed by
//! [`Round::stand`].
//!
//! It walks by itself until a key is touched. WASD to walk, right mouse to
//! look, Space to jump, G digs. Walk into a rock to climb it.
//! `SMALL_WORLDS=moon|hollow|drum` picks the place, `SMALL_WORLDS_VIEW=high`
//! looks from some metres up and `far` from away (the moon from outside),
//! `SMALL_WORLDS_PACE=12` walks by itself at so many metres a second.
use engine::ground_paint::MAX_GROUND_LAYERS;
use engine::prelude::*;
use engine::rng::{smoothstep, SplitMix64};
use engine::stream::{StreamSettings, WorldStream};

const EYE: f32 = 1.65;

/// The ground of a place: every question is asked at a point on it.
#[derive(Clone)]
struct Meadow {
    round: Round,
    noise: Noise,
}

impl Meadow {
    fn n(&self, at: Vec3, size_m: f32) -> f32 {
        self.noise
            .fbm3((at - self.round.centre) / size_m, 4, 2.0, 0.5)
    }
    /// Bare, stony earth: a track that wanders right round, and patches.
    fn worn(&self, at: Vec3) -> f32 {
        let track = self.n(at + 300.0, 46.0).abs();
        (1.0 - smoothstep(0.012, 0.04, track)).max(smoothstep(0.24, 0.36, self.n(at, 17.0)))
    }
    fn wood(&self, at: Vec3) -> f32 {
        smoothstep(-0.02, 0.12, self.n(at - 500.0, 38.0)) * (1.0 - self.worn(at))
    }
    fn stand(&self, at: Vec3, sunk: f32, yaw: f32) -> Place {
        let on = self.round.ground_under(at);
        self.round.stand(on, self.height(on) - sunk, yaw)
    }
}

impl RoundGenerator for Meadow {
    fn round(&self) -> Round {
        self.round
    }
    fn height(&self, at: Vec3) -> f32 {
        self.n(at, 40.0) * 7.0 + self.n(at + 90.0, 9.0) * 0.7 - self.worn(at) * 0.15
    }
    fn relief_m(&self) -> f32 {
        8.0
    }
    fn green(&self, at: Vec3) -> f32 {
        0.95 - 0.85 * self.worn(at)
    }
    fn wild(&self, at: Vec3) -> f32 {
        smoothstep(-0.2, 0.25, self.n(at - 70.0, 12.0)) * (1.0 - self.worn(at)) * 0.8
    }
    fn paint(&self, at: Vec3) -> [f32; MAX_GROUND_LAYERS] {
        let (wood, worn) = (self.wood(at), self.worn(at));
        let mut shares = [0.0; MAX_GROUND_LAYERS];
        shares[0] = (1.0 - worn) * (1.0 - wood * 0.7);
        shares[1] = worn;
        shares[2] = (1.0 - worn) * wood * 0.7;
        shares
    }
}

/// `count` points of the ground, at least `apart` metres from each other.
fn spots(round: &Round, seed: u64, count: usize, apart: f32) -> Vec<Vec3> {
    let mut rng = SplitMix64::new(seed);
    let mut out: Vec<Vec3> = Vec::new();
    for _ in 0..count * 20 {
        let dir = Vec3::new(
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        );
        if !(0.1..1.0).contains(&dir.length()) {
            continue;
        }
        let from = match round.drum {
            Some((axis, half)) => {
                let across = dir - axis * dir.dot(axis);
                axis * rng.range(6.0 - half, half - 6.0) + across.normalize_or(Vec3::X)
            }
            None => dir,
        };
        let at = round.ground_under(round.centre + from);
        if out.len() < count && out.iter().all(|p| p.distance(at) > apart) {
            out.push(at);
        }
    }
    out
}

/// Trees in the woods, rocks by the track, each with something to walk into.
fn plant(world: &mut World, land: &Meadow, start: Vec3) -> EngineResult<()> {
    let area = land.round.radius_m.powi(2);
    let kinds = [TreeSpecies::Oak, TreeSpecies::Birch, TreeSpecies::Pine];
    let trees = build_all(&[0usize, 1, 2], |&k| tree_model(kinds[k], k as u32))?;
    let woods: Vec<Vec3> = spots(&land.round, 5, (area / 14.0) as usize, 5.0)
        .into_iter()
        .filter(|at| land.wood(*at) > 0.45 && at.distance(start) > 14.0)
        .collect();
    for (k, tree) in trees.iter().enumerate() {
        let places: Vec<Place> = woods
            .iter()
            .skip(k)
            .step_by(trees.len())
            .enumerate()
            .map(|(i, at)| {
                land.stand(*at, 0.25, i as f32 * 77.0)
                    .with_scale(0.55 + 0.35 * (i % 5) as f32 / 4.0)
            })
            .collect();
        world.spawn_lod_at(tree.lod_levels(), &places)?;
        for at in &places {
            // The trunk alone, standing the way the tree does.
            let mid = land.round.altitude(at.position) + 2.0;
            let half = Vec3::new(tree.trunk_radius * 0.6, 2.2, tree.trunk_radius * 0.6);
            world.add_collider_box(land.round.stand(at.position, mid, 0.0), half)?;
        }
    }
    let rocks = build_all(&[0u32, 1], |&k| rock_model(RockShape::Block, k))?;
    let stones = spots(&land.round, 9, (area / 90.0) as usize, 9.0);
    for (k, rock) in rocks.iter().enumerate() {
        let places: Vec<Place> = stones
            .iter()
            .skip(k)
            .step_by(rocks.len())
            .enumerate()
            .map(|(i, at)| {
                land.stand(*at, 0.3, i as f32 * 53.0)
                    .with_scale(0.5 + 0.5 * (i % 4) as f32 / 3.0)
            })
            .collect();
        world.spawn_lod_at(rock.lod_levels(), &places)?;
        for at in &places {
            let size = 0.8 * at.scale;
            let mut solid = *at;
            solid.scale = 1.0;
            solid.position += land.round.up(at.position) * size * 0.6;
            world.add_collider_box(solid, Vec3::splat(size))?;
        }
    }
    Ok(())
}

fn space(moon: bool) -> EngineResult<SpaceSky> {
    let band = GalaxyGlow::new(23);
    let glow = SkyGlow::from_fn(256, |d| band.light(d) * 0.35)?;
    let stars = scattered_stars(4, 60_000, Some(&glow));
    let home =
        Planet::new((-6.0e7, 3.0e7, 9.4e7), 1.2e7, PlanetFace::living(3)).air(PlanetAir::default());
    Ok(SpaceSky::new(stars)
        .glow(glow)
        .sun(SkySun::new((0.75, 0.62, 0.2), 5600.0))
        .planet(home)
        // A breath of air on the moon: the light in it, not a blue sky. In a
        // closed place the light its air throws about, and its haze.
        .with_air(if moon { 0.12 } else { 1.0 }))
}

struct Walker {
    id: EntityId,
    ahead: Vec3,
    pitch: f32,
    by_hand: bool,
    /// Furthest from where it began, as the cosine between the two ups.
    turned: f32,
    first_up: Vec3,
}

fn build(world: &mut World, name: &str) -> EngineResult<Walker> {
    let round = match name {
        "hollow" => Round::hollow(Vec3::ZERO, 150.0),
        "drum" => Round::drum(Vec3::ZERO, Vec3::Z, 120.0, 420.0),
        _ => Round::moon(Vec3::ZERO, 75.0),
    };
    let land = Meadow {
        round,
        noise: Noise::new(11),
    };
    world.set_space_sky(Some(space(!round.inside)?))?;
    if round.inside {
        // No sun gets in: a light in the middle, and what the walls throw back.
        world.set_sun((0.0, 1.0, 0.0), 0.35);
        world.set_physical_sky(None);
        world.set_sun_color(Vec3::ZERO);
        let half = round.drum.map_or(0.0, |(_, half)| half - 40.0);
        let lamps = if half > 0.0 { 5 } else { 1 };
        for i in 0..lamps {
            let along = (i as f32 / (lamps - 1).max(1) as f32 * 2.0 - 1.0) * half;
            let at = round.centre + Vec3::Z * if lamps > 1 { along } else { 0.0 };
            let reach = round.radius_m * 2.2;
            let bright = round.radius_m.powi(2) * if lamps > 1 { 0.7 } else { 1.8 };
            world.add_lamp(Lamp::point(at, rgb(255, 222, 176), bright, reach))?;
            let mut ball = Shape::ball(Vec3::ZERO, 4.0, rgb(255, 240, 214))?;
            ball.set_surface_material(SurfaceMaterial {
                emission: 7.0,
                ..SurfaceMaterial::DEFAULT
            });
            let sun = world.spawn(ball);
            world.set_place(sun, Place::new(at.x, at.y, at.z))?;
        }
    }
    let layers = GroundLayers::new(vec![
        (*texture_layer(NaturalLayer::WildGrass)).clone(),
        (*texture_layer(GroundLayer::Dirt)).clone(),
        (*texture_layer(NaturalLayer::ForestFloor)).clone(),
    ])?
    .with_stones(1, Stones::new(0.6, 0.15, rgb(140, 134, 124)))?;
    let ground = WorldStream::round(land.clone(), StreamSettings::default());
    world.set_stream(Some(ground.with_terrain(move |t| {
        t.with_ground_layers(Some(layers.clone()))
            .with_flowers(0.35)
            .with_grass(Some(Grass {
                height: 0.34,
                density: 3.5,
                distance: 60.0,
            }))
    })))?;
    let start = if round.inside { -Vec3::Y } else { Vec3::Y };
    let at = land.stand(round.centre + start, -0.3, 0.0);
    plant(world, &land, at.position)?;

    world.set_gravity_field(Some(round.gravity(9.81)));
    let id = world.spawn_pivot(at);
    let body = Character::default().up(CharacterUp::field()).climbs();
    world.add_character(id, body)?;
    let up = round.up(at.position);
    world.look_first_person_up(at.position + up * EYE, Vec3::Z, up);
    world.prepare_stream(60.0);
    Ok(Walker {
        id,
        ahead: Vec3::Z,
        pitch: if round.inside { 12.0 } else { -4.0 },
        by_hand: false,
        turned: 1.0,
        first_up: up,
    })
}

fn main() -> EngineResult<()> {
    let name = engine::env::text("SMALL_WORLDS").unwrap_or_else(|| "moon".into());
    let view = engine::env::text("SMALL_WORLDS_VIEW").unwrap_or_default();
    let pace = engine::env::number("SMALL_WORLDS_PACE").unwrap_or(3.0);
    let mut walker = None;
    let settings = Settings::default().window(1280, 720).vsync(false);
    Engine::run_with_settings("small worlds", settings, move |world, frame| {
        if frame.first {
            walker = Some(build(world, &name)?);
        }
        let Some(w) = &mut walker else { return Ok(()) };
        let state = world.character(w.id).unwrap_or_default();
        let up = world.up_at(state.feet);
        // The way ahead stays level as the ground turns under it.
        let input = &frame.input;
        let look = if input.mouse_down(MouseButton::Right) {
            input.look_delta(0.12)
        } else {
            (0.0, 0.0)
        };
        let turn = Quat::from_axis_angle(
            up,
            -(look.0 + input.yaw_sign() * 70.0 * frame.dt).to_radians(),
        );
        w.ahead = turn * (w.ahead - up * w.ahead.dot(up)).normalize_or(up.any_orthonormal_vector());
        w.pitch = (w.pitch + look.1).clamp(-85.0, 85.0);
        let flat = input.move_xz();
        w.by_hand |= flat.length() > 0.0 || input.pressed(Key::Space);
        let right = w.ahead.cross(up);
        let walk = if w.by_hand {
            (w.ahead * flat.y + right * flat.x) * 4.0
        } else {
            w.ahead * pace
        };
        world.walk(w.id, walk)?;
        if input.pressed(Key::Space) {
            world.jump(w.id, 4.5)?;
        }
        let feet = world.world_transform(w.id)?.w_axis.truncate();
        let eye = feet + up * EYE;
        let forward = Quat::from_axis_angle(right, w.pitch.to_radians()) * w.ahead;
        if input.pressed(Key::G) {
            if let Some(hit) = world.cast_ray_ignoring(eye, forward, 8.0, w.id) {
                world.dig(hit.point, 1.2);
            }
        }
        match view.as_str() {
            "high" => {
                let over = eye + up * 5.0;
                world.look_first_person_up(over, w.ahead - up * 0.22, up);
            }
            "far" => {
                let middle = world.round().map_or(Vec3::ZERO, |r| r.centre);
                let over = middle
                    + (feet - middle)
                        * if up.dot(feet - middle) > 0.0 {
                            3.2
                        } else {
                            -0.5
                        };
                world.look_at_up(over, middle - w.ahead * 0.1, w.ahead);
            }
            _ => world.look_first_person_up(eye, forward, up),
        }

        w.turned = w.turned.min(up.dot(w.first_up));
        world.report(
            "turned, degrees",
            w.turned.clamp(-1.0, 1.0).acos().to_degrees(),
        );
        let on = world.round().map_or(0.0, |r| r.altitude(feet));
        world.check("it stays on the ground", on.abs() < 9.0);
        world.check(
            "it stands upright",
            (state.up - up).length() < 0.2 || frame.time < 0.5,
        );
        Ok(())
    })
}
