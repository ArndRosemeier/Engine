//! Several lands in one world ([`World::add_land`], README "Several lands in
//! one world"): three small moons near each other and a garden on a tilted
//! deck. Each is streamed, painted, grown over and dug by itself, and down is
//! towards the one that is nearest ([`World::land_gravity`]).
//!
//! They move ([`World::set_land_place`]): the green moon turns, the grey one
//! goes round it, the red one spins and the deck sways, each with its trees
//! and whoever walks on it. `MANY_WORLDS_STILL=1` keeps them where they are.
//!
//! It walks by itself until a key is touched. WASD to walk, right mouse to
//! look, Space to jump, G digs, F goes on to the next land.
//! `MANY_WORLDS=green|red|grey|deck` picks where it begins, and
//! `MANY_WORLDS_VIEW=far` looks at all of them from away.
use engine::glam::Vec2;
use engine::ground_paint::MAX_GROUND_LAYERS;
use engine::prelude::*;
use engine::rng::{smoothstep, SplitMix64};
use engine::stream::{StreamSettings, WorldGenerator, WorldStream};

const EYE: f32 = 1.65;
/// Half the deck, along its x and z.
const DECK: Vec2 = Vec2::new(32.0, 64.0);

/// What a land is made of. All of them ask the same noise, in their own metres.
#[derive(Clone, Copy)]
struct Kind {
    /// How green it is where nothing is worn.
    green: f32,
    /// How high its hills are, and how broken its ground.
    hills: f32,
    broken: f32,
    /// How much of it bears trees.
    wood: f32,
}

const GREEN: Kind = Kind {
    green: 0.95,
    hills: 6.0,
    broken: 0.5,
    wood: 0.08,
};
const RED: Kind = Kind {
    green: 0.0,
    hills: 7.0,
    broken: 2.2,
    wood: -1.0,
};
const GREY: Kind = Kind {
    green: 0.55,
    hills: 3.5,
    broken: 1.8,
    wood: 0.0,
};
const GARDEN: Kind = Kind {
    green: 0.95,
    hills: 2.4,
    broken: 0.25,
    wood: 0.2,
};

#[derive(Clone)]
struct Ground {
    kind: Kind,
    /// `None`: the deck.
    round: Option<Round>,
    noise: Noise,
}

impl Ground {
    fn n(&self, at: Vec3, size_m: f32) -> f32 {
        self.noise.fbm3(at / size_m, 4, 2.0, 0.5)
    }
    fn worn(&self, at: Vec3) -> f32 {
        let track = self.n(at + 300.0, 34.0).abs();
        (1.0 - smoothstep(0.012, 0.045, track)).max(smoothstep(0.2, 0.34, self.n(at, 15.0)))
    }
    fn wood(&self, at: Vec3) -> f32 {
        (smoothstep(-0.1, 0.1, self.n(at - 500.0, 30.0) + self.kind.wood - 0.2))
            * (1.0 - self.worn(at))
    }
    fn high(&self, at: Vec3) -> f32 {
        let hills = self.n(at, 34.0) * self.kind.hills + self.n(at + 90.0, 7.0) * self.kind.broken;
        match self.round {
            Some(_) => hills - self.worn(at) * 0.15,
            // The garden is level where the deck's edge holds it.
            None => {
                let inside = (DECK - Vec2::new(at.x, at.z).abs()).min_element();
                (hills + 0.8) * smoothstep(0.5, 9.0, inside)
            }
        }
    }
    fn shares(&self, at: Vec3) -> [f32; MAX_GROUND_LAYERS] {
        let (wood, worn) = (self.wood(at), self.worn(at));
        let mut shares = [0.0; MAX_GROUND_LAYERS];
        shares[0] = (1.0 - worn) * (1.0 - wood * 0.7);
        shares[1] = worn;
        shares[2] = (1.0 - worn) * wood * 0.7;
        shares
    }
    fn greenness(&self, at: Vec3) -> f32 {
        self.kind.green * (1.0 - 0.9 * self.worn(at))
    }
    fn drifts(&self, at: Vec3) -> f32 {
        smoothstep(-0.2, 0.25, self.n(at - 70.0, 12.0)) * (1.0 - self.worn(at)) * self.kind.green
    }
    /// Standing upright at the ground nearest `at`, `sunk` metres deep.
    fn stand(&self, at: Vec3, sunk: f32, yaw: f32) -> Place {
        match self.round {
            Some(r) => {
                let on = r.ground_under(at);
                r.stand(on, self.high(on) - sunk, yaw)
            }
            None => {
                let on = Vec3::new(at.x, 0.0, at.z);
                Place::new(at.x, self.high(on) - sunk, at.z).with_yaw_deg(yaw)
            }
        }
    }
    /// `count` points of it at least `apart` metres from each other.
    fn spots(&self, seed: u64, count: usize, apart: f32) -> Vec<Vec3> {
        let mut rng = SplitMix64::new(seed);
        let mut out: Vec<Vec3> = Vec::new();
        for _ in 0..count * 20 {
            let mut one = || rng.range(-1.0, 1.0);
            let dir = Vec3::new(one(), one(), one());
            let at = match self.round {
                Some(_) if !(0.1..1.0).contains(&dir.length()) => continue,
                Some(r) => r.ground_under(r.centre + dir),
                None => Vec3::new(dir.x * (DECK.x - 3.0), 0.0, dir.z * (DECK.y - 3.0)),
            };
            if out.len() < count && out.iter().all(|p| p.distance(at) > apart) {
                out.push(at);
            }
        }
        out
    }
    fn area(&self) -> f32 {
        self.round
            .map_or(DECK.x * DECK.y * 4.0, |r| 12.6 * r.radius_m.powi(2))
    }
}

impl RoundGenerator for Ground {
    fn round(&self) -> Round {
        self.round.expect("a moon")
    }
    fn height(&self, at: Vec3) -> f32 {
        self.high(at)
    }
    fn relief_m(&self) -> f32 {
        self.kind.hills + self.kind.broken
    }
    fn green(&self, at: Vec3) -> f32 {
        self.greenness(at)
    }
    fn wild(&self, at: Vec3) -> f32 {
        self.drifts(at)
    }
    fn paint(&self, at: Vec3) -> [f32; MAX_GROUND_LAYERS] {
        self.shares(at)
    }
}

/// The deck's garden: flat land like any other, in the deck's own metres.
struct Garden(Ground);

impl WorldGenerator for Garden {
    fn height(&self, x: f32, z: f32) -> f32 {
        self.0.high(Vec3::new(x, 0.0, z))
    }
    fn paint(&self, x: f32, z: f32) -> [f32; MAX_GROUND_LAYERS] {
        self.0.shares(Vec3::new(x, 0.0, z))
    }
    fn wild(&self, x: f32, z: f32) -> f32 {
        self.0.drifts(Vec3::new(x, 0.0, z))
    }
    fn ground_cover(&self, x: f32, z: f32) -> Option<GroundCover> {
        let green = self.0.greenness(Vec3::new(x, 0.0, z));
        Some(GroundCover {
            green,
            snow_line: 1.0e4,
            soil: 0.5,
        })
    }
}

/// How a land goes: round an axis through its middle (degrees a second),
/// round the green moon's middle, or swaying to and fro.
#[derive(Clone, Copy)]
enum Going {
    Turns(Vec3, f32),
    RoundAbout(f32),
    Sways(f32),
}

struct Site {
    going: Going,
    name: &'static str,
    ground: Ground,
    at: Place,
}

fn sites() -> Vec<Site> {
    let moon = |radius| Some(Round::moon(Vec3::ZERO, radius));
    let site = |name, kind, round, seed, at, going| Site {
        going,
        name,
        ground: Ground {
            kind,
            round,
            noise: Noise::new(seed),
        },
        at,
    };
    vec![
        site(
            "green",
            GREEN,
            moon(60.0),
            11,
            Place::new(0.0, 0.0, 0.0),
            Going::Turns(Vec3::new(0.8, 0.0, -0.6), 1.5),
        ),
        site(
            "red",
            RED,
            moon(34.0),
            5,
            Place::new(12.0, 116.0, 138.0),
            Going::Turns(Vec3::Y, 9.0),
        ),
        site(
            "grey",
            GREY,
            moon(22.0),
            8,
            Place::new(78.0, 94.0, 74.0).with_pitch_deg(40.0),
            Going::RoundAbout(5.0),
        ),
        site(
            "deck",
            GARDEN,
            None,
            3,
            Place::new(-92.0, 84.0, 100.0)
                .with_yaw_deg(25.0)
                .with_pitch_deg(-14.0)
                .with_roll_deg(-36.0),
            Going::Sways(9.0),
        ),
    ]
}

impl Site {
    /// Where it is after `t` seconds.
    fn at(&self, t: f32) -> Place {
        let about = |axis: Vec3, deg: f32| Quat::from_axis_angle(axis, deg.to_radians());
        let place = self.at.to_matrix();
        let (_, turn, at) = place.to_scale_rotation_translation();
        let (turn, at) = match self.going {
            Going::Turns(axis, speed) => (about(axis, speed * t) * turn, at),
            Going::RoundAbout(speed) => {
                let way = about(Vec3::new(0.761, -0.131, -0.636).normalize(), speed * t);
                (way * turn, way * at)
            }
            Going::Sways(deg) => (turn * about(Vec3::Z, deg * (t * 0.35).sin()), at),
        };
        Place::new(at.x, at.y, at.z).with_rotation(turn)
    }
}

/// Where copies of a model stand, and the boxes to walk into.
type Planted = (Vec<Place>, Vec<(Place, Vec3)>);

/// Trees in the woods and rocks about, upright on their land.
fn plant(
    world: &mut World,
    land: LandId,
    ground: &Ground,
    trees: &[TreeModel],
    rocks: &[RockModel],
) -> EngineResult<()> {
    // Where one begins stays open.
    let clear = start(ground).position;
    let small = ground.round.map_or(0.8, |r| (r.radius_m / 75.0).min(0.9));
    let woods: Vec<Vec3> = (ground
        .spots(5, (ground.area() / 45.0) as usize, 4.5)
        .into_iter())
    .filter(|at| ground.wood(*at) > 0.4 && at.distance(clear) > 13.0)
    .collect();
    let red = ground.kind.green == 0.0;
    let mut groups: Vec<Planted> = Vec::new();
    for k in 0..trees.len() + rocks.len() {
        let (mut places, mut solids) = (Vec::new(), Vec::new());
        if let Some(tree) = trees.get(k) {
            for (i, at) in woods.iter().skip(k).step_by(trees.len()).enumerate() {
                let scale = small * (0.55 + 0.35 * (i % 5) as f32 / 4.0);
                places.push(ground.stand(*at, 0.25, i as f32 * 77.0).with_scale(scale));
                let half = Vec3::new(tree.trunk_radius * 0.6, 2.2, tree.trunk_radius * 0.6);
                solids.push((ground.stand(*at, -2.0, 0.0), half));
            }
        } else {
            let k = k - trees.len();
            let mut stones = ground.spots(9, (ground.area() / 260.0) as usize, 6.0);
            stones.retain(|at| at.distance(clear) > 5.0);
            for (i, at) in stones.iter().skip(k).step_by(rocks.len()).enumerate() {
                let scale = 0.35 + 0.55 * (i % 4) as f32 / 3.0;
                places.push(
                    ground
                        .stand(*at, 0.3, i as f32 * 53.0)
                        .with_scale(scale)
                        .with_tint(if red {
                            rgb(255, 150, 110)
                        } else {
                            Color::WHITE
                        }),
                );
                let up = -0.6 * scale * 0.8;
                solids.push((
                    ground.stand(*at, up, i as f32 * 53.0),
                    Vec3::splat(0.8 * scale),
                ));
            }
        }
        groups.push((places, solids));
    }
    for (k, (places, solids)) in groups.into_iter().enumerate() {
        let levels = match trees.get(k) {
            Some(tree) => tree.lod_levels(),
            None => rocks[k - trees.len()].lod_levels(),
        };
        world.spawn_lod_on_land(land, levels, &places)?;
        world.add_land_boxes(land, &solids)?;
    }
    Ok(())
}

/// What holds the garden: a hull with ribs under it and a coping round it.
fn deck(world: &mut World, land: LandId) -> EngineResult<()> {
    let (steel, dark) = (rgb(96, 104, 114), rgb(52, 57, 64));
    let mut hull = Shape::box_at(
        (0.0, -3.2, 0.0),
        (DECK.x * 2.0 + 1.0, 4.4, DECK.y * 2.0 + 1.0),
        dark,
    )?;
    let mut boxes = Vec::new();
    for side in [-1.0, 1.0] {
        boxes.push((
            Vec3::new(side * (DECK.x + 0.5), -0.6, 0.0),
            Vec3::new(1.4, 3.4, DECK.y * 2.0 + 2.4),
        ));
        boxes.push((
            Vec3::new(0.0, -0.61, side * (DECK.y + 0.5)),
            Vec3::new(DECK.x * 2.0 + 2.38, 3.38, 1.4),
        ));
        for i in 0..13 {
            let along = (i as f32 / 6.0 - 1.0) * (DECK.y - 1.0);
            boxes.push((
                Vec3::new(side * (DECK.x + 1.0), -3.0, along),
                Vec3::new(1.2, 5.6, 0.9),
            ));
        }
    }
    for i in 0..9 {
        let along = (i as f32 / 4.0 - 1.0) * (DECK.y - 4.0);
        boxes.push((
            Vec3::new(0.0, -6.0, along),
            Vec3::new(DECK.x * 2.0 - 3.0, 1.8, 1.3),
        ));
    }
    boxes.push((Vec3::new(0.0, -7.2, 0.0), Vec3::new(7.0, 2.6, DECK.y * 1.7)));
    for (at, size) in &boxes {
        hull.add_box(*at, *size, steel)?;
    }
    hull.set_surface_material(SurfaceMaterial {
        roughness: 0.5,
        metallic: 0.7,
        ..SurfaceMaterial::DEFAULT
    });
    let (hull, at) = (hull.prepare(), Place::default());
    let solid = SolidMesh::new(&hull, &at)?;
    let id = world.spawn_prepared(hull);
    world.put_on_land(land, id, at, Some(&solid))
}

fn sky() -> EngineResult<SpaceSky> {
    let band = GalaxyGlow::new(23);
    let glow = SkyGlow::from_fn(256, |d| band.light(d) * 0.35)?;
    let stars = scattered_stars(4, 60_000, Some(&glow));
    let far =
        Planet::new((9.0e7, -1.0e7, 9.4e7), 1.0e7, PlanetFace::living(3)).air(PlanetAir::default());
    Ok(SpaceSky::new(stars)
        .glow(glow)
        .sun(SkySun::new((0.55, 0.6, -0.55), 5600.0))
        .planet(far)
        .with_air(0.1))
}

/// A texture set in another colour.
fn dyed(layer: NaturalLayer, by: [f32; 3]) -> TextureLayer {
    let mut set = (*texture_layer(layer)).clone();
    for texel in set.albedo.chunks_exact_mut(4) {
        for (c, by) in texel.iter_mut().zip(by) {
            *c = (f32::from(*c) * by).min(255.0) as u8;
        }
    }
    set
}

struct Walker {
    id: EntityId,
    lands: Vec<LandId>,
    on: usize,
    ahead: Vec3,
    pitch: f32,
    by_hand: bool,
}

/// Where one comes to stand on a land: the side the others can be seen from.
fn start(ground: &Ground) -> Place {
    let up = if ground.round.is_some() {
        Vec3::Y
    } else {
        Vec3::new(4.0, 0.0, -20.0)
    };
    ground.stand(up, -0.4, 0.0)
}

fn build(world: &mut World, sites: &[Site], first: usize) -> EngineResult<Walker> {
    world.set_space_sky(Some(sky()?))?;
    let layers = |base| -> EngineResult<GroundLayers> {
        GroundLayers::new(vec![
            (*texture_layer(base)).clone(),
            (*texture_layer(GroundLayer::Dirt)).clone(),
            (*texture_layer(NaturalLayer::ForestFloor)).clone(),
        ])?
        .with_stones(1, Stones::new(0.6, 0.15, rgb(140, 134, 124)))
    };
    // The green moon and the garden share their textures: one copy on the card.
    let meadow = layers(NaturalLayer::WildGrass)?;
    let grey = layers(NaturalLayer::RockFace)?;
    let red = GroundLayers::new(vec![
        dyed(NaturalLayer::RockFace, [1.3, 0.62, 0.42]),
        dyed(NaturalLayer::RockFace, [1.0, 0.4, 0.26]),
        dyed(NaturalLayer::RockFace, [1.2, 0.7, 0.5]),
    ])?
    .with_stones(1, Stones::new(0.8, 0.2, rgb(150, 74, 48)))?;
    let kinds = [TreeSpecies::Oak, TreeSpecies::Birch, TreeSpecies::Pine];
    let trees = build_all(&[0usize, 1, 2], |&k| tree_model(kinds[k], k as u32))?;
    let rocks = build_all(&[0u32, 1], |&k| rock_model(RockShape::Block, k))?;
    let mut lands = Vec::new();
    for site in sites {
        let ground = site.ground.clone();
        let stream = match ground.round {
            Some(_) => WorldStream::round(ground, StreamSettings::default()),
            None => {
                let within = StreamSettings {
                    land_within: Some((-DECK, DECK)),
                    // Fine blocks 32 m wide: the deck ends where one does.
                    voxel_size: 0.5,
                    voxel_lod: 1,
                    ..Default::default()
                };
                WorldStream::new(Garden(ground), within)
            }
        };
        let layers = match site.name {
            "red" => red.clone(),
            "grey" => grey.clone(),
            _ => meadow.clone(),
        };
        let green = site.ground.kind.green;
        let stream = stream.with_terrain(move |t| {
            let grass = Grass {
                height: 0.32,
                density: 3.5,
                distance: 50.0,
            };
            t.with_ground_layers(Some(layers.clone()))
                .with_flowers(0.35 * green)
                .with_grass((green > 0.0).then_some(grass))
        });
        let land = world.add_land(stream, site.at)?;
        plant(world, land, &site.ground, &trees, &rocks)?;
        if site.ground.round.is_none() {
            deck(world, land)?;
        }
        lands.push(land);
    }
    world.set_gravity_field(Some(world.land_gravity(9.81)));
    let id = world.spawn_pivot(Place::new(0.0, 0.0, 0.0));
    let body = Character::default().up(CharacterUp::field()).climbs();
    world.add_character(id, body)?;
    let mut walker = Walker {
        id,
        lands,
        on: first,
        ahead: Vec3::Z,
        pitch: 7.0,
        by_hand: false,
    };
    arrive(world, &mut walker, sites)?;
    world.prepare_stream(60.0);
    Ok(walker)
}

fn arrive(world: &mut World, w: &mut Walker, sites: &[Site]) -> EngineResult<()> {
    let Some(land) = world.land(w.lands[w.on]) else {
        return Ok(());
    };
    let at = land.place(start(&sites[w.on].ground));
    let up = land.up(at.position);
    world.set_place(w.id, at)?;
    // Towards the others.
    w.ahead = Vec3::new(-6.0, 90.0, 100.0) - at.position;
    if w.on > 0 {
        w.ahead = -at.position;
    }
    w.ahead = (w.ahead - up * w.ahead.dot(up)).normalize_or(up.any_orthonormal_vector());
    world.look_first_person_up(at.position + up * EYE, w.ahead, up);
    Ok(())
}

fn main() -> EngineResult<()> {
    let sites = sites();
    let name = engine::env::text("MANY_WORLDS").unwrap_or_else(|| "green".into());
    let first = sites.iter().position(|s| s.name == name).unwrap_or(0);
    let still = engine::env::flag("MANY_WORLDS_STILL", false);
    let far = engine::env::text("MANY_WORLDS_VIEW").is_some_and(|v| v == "far");
    let mut walker = None;
    let settings = Settings::default().window(1280, 720).vsync(false);
    Engine::run_with_settings("many worlds", settings, move |world, frame| {
        if frame.first {
            walker = Some(build(world, &sites, first)?);
        }
        let Some(w) = &mut walker else { return Ok(()) };
        let input = &frame.input;
        if input.pressed(Key::F) {
            w.on = (w.on + 1) % w.lands.len();
            arrive(world, w, &sites)?;
        }
        let feet = world.world_transform(w.id)?.w_axis.truncate();
        let up = world.up_at(feet);
        // One looks steadily at the land one stands on.
        let under = world.land_at(feet).map(|l| (l.id(), l.turned()));
        w.ahead = under.map_or(w.ahead, |(_, turned)| turned * w.ahead);
        world.set_camera_land(under.map(|(id, _)| id).filter(|_| !far));
        for (land, site) in w.lands.iter().zip(&sites).filter(|_| !still) {
            world.set_land_place(*land, site.at(frame.time))?;
        }
        let look = if input.mouse_down(MouseButton::Right) {
            input.look_delta(0.12)
        } else {
            (0.0, 0.0)
        };
        let turn = -(look.0 + input.yaw_sign() * 70.0 * frame.dt).to_radians();
        // The way ahead stays level as the ground turns under it.
        w.ahead = Quat::from_axis_angle(up, turn)
            * (w.ahead - up * w.ahead.dot(up)).normalize_or(up.any_orthonormal_vector());
        w.pitch = (w.pitch + look.1).clamp(-85.0, 85.0);
        let keys = input.move_xz();
        w.by_hand |= keys.length() > 0.0 || input.pressed(Key::Space);
        let right = w.ahead.cross(up);
        let walk = if w.by_hand {
            (w.ahead * keys.y + right * keys.x) * 4.0
        } else {
            w.ahead * 1.5
        };
        world.walk(w.id, walk)?;
        if input.pressed(Key::Space) {
            world.jump(w.id, 4.5)?;
        }
        let eye = feet + up * EYE;
        let forward = Quat::from_axis_angle(right, w.pitch.to_radians()) * w.ahead;
        if input.pressed(Key::G) {
            let hit = world.cast_ray_ignoring(eye, forward, 8.0, w.id);
            if let Some((hit, land)) = hit.and_then(|h| Some((h, world.land_at(h.point)?.id()))) {
                world.dig_land(land, hit.point, 1.2);
            }
        }
        if far {
            world.look_at_up(
                Vec3::new(120.0, 190.0, -110.0),
                Vec3::new(-8.0, 72.0, 74.0),
                Vec3::Y,
            );
        } else {
            world.look_first_person_up(eye, forward, up);
        }

        let (under, height) =
            (world.land_at(feet)).map_or((None, f32::MAX), |l| (Some(l.id()), l.altitude(feet)));
        world.report("height over the land's shape", height);
        world.check(
            "it stands on the land it began on",
            under == Some(w.lands[w.on]),
        );
        world.check("it stays on the ground", height.abs() < 9.0);
        let state = world.character(w.id).unwrap_or_default();
        world.check(
            "it stands upright",
            (state.up - up).length() < 0.2 || frame.time < 0.5,
        );
        Ok(())
    })
}
