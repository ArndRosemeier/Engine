//! Every star of the field has its own system, made up from its seed: what
//! kind of sun it is, and worlds of the kind its warmth allows.
use engine::prelude::*;
use engine::rng::SplitMix64;
use engine::star_system::AU;

/// One star's system, ready to be shown.
pub struct Reached {
    pub star: FieldStar,
    pub system: StarSystem,
    /// The stars as they stand in the sky here.
    pub stars: SpaceSky,
    /// The world the ship goes to.
    pub goal: BodyKey,
    /// How long it took to make, milliseconds: the system, the sky.
    pub took: [f32; 2],
}

/// Where the galaxy's middle is, and its pole.
const MIDDLE: DVec3 = DVec3::new(7_800.0, -1_500.0, 24_700.0);
/// At right angles to the way there: the zero of all places is in the disk.
const POLE: DVec3 = DVec3::new(0.30, 0.92, -0.038_87);

pub fn galaxy() -> StarField {
    StarField::new(11).disk(MIDDLE, POLE, 8_500.0, 1_000.0)
}

/// The light of all that is too faint to list, from `place`.
fn glow(place: DVec3) -> EngineResult<SkyGlow> {
    let mut band = GalaxyGlow::new(17);
    band.pole = POLE.as_vec3().normalize();
    band.centre = (MIDDLE - place).as_vec3().normalize();
    SkyGlow::from_fn(256, |d| band.light(d) * 0.55)
}

fn look(face: PlanetFace) -> Planet {
    Planet::new(DVec3::ZERO, 1.0, face)
}

/// A planet where a white wall gets `warmth` times the light it gets here.
fn world(rng: &mut SplitMix64, warmth: f32, name: String) -> SpaceBody {
    let seed = rng.int(1, 4000);
    let size = f64::from(rng.range(0.45, 1.25)) * 6.3e6;
    let pull = 9.6 * size / 6.3e6;
    let giant = warmth < 0.25 && rng.chance(0.65);
    let body = if giant {
        let size = f64::from(rng.range(2.4e7, 7.5e7));
        let mut face = look(PlanetFace::gas(seed));
        if rng.chance(0.55) {
            face = face.rings(
                PlanetRings::new(
                    1.3 + rng.range(0.0, 0.2),
                    1.9 + rng.range(0.0, 0.7),
                    rgb(186, 164, 138),
                )
                .density(rng.range(0.4, 0.95)),
            );
        }
        SpaceBody::gas(name, size, 18.0).planet(face)
    } else if warmth > 2.5 {
        SpaceBody::rock(name, size * 0.5, pull * 0.5).planet(look(PlanetFace::barren(seed)))
    } else if warmth > 1.35 {
        let rust =
            PlanetFace::desert(seed).colors(rgb(122, 62, 34), rgb(176, 96, 52), rgb(206, 150, 104));
        let air = PlanetAir {
            color: Vec3::new(1.0, 0.62, 0.36),
            density: 1.1,
            ..PlanetAir::default()
        };
        SpaceBody::rock(name, size, pull).planet(look(rust).air(air))
    } else if warmth > 0.5 {
        SpaceBody::rock(name, size, pull)
            .planet(look(PlanetFace::living(seed)).air(PlanetAir::default()))
    } else {
        SpaceBody::rock(name, size * 0.7, pull * 0.7).planet(look(PlanetFace::frozen(seed)))
    };
    body.day(f64::from(rng.range(4.0e4, 1.6e5))).tilt_deg(
        f64::from(rng.range(0.0, 30.0)),
        f64::from(rng.range(0.0, 360.0)),
    )
}

/// The system of a star. `warm` is how warm the world should be that the
/// ship goes to (1 as here, 2 a desert).
pub fn system_of(star: &FieldStar, warm: f32) -> EngineResult<(StarSystem, BodyKey)> {
    let mut rng = SplitMix64::new(star.id.seed());
    let light = star.suns_of_light().max(1e-4);
    // As wide as its light and its heat say.
    let wide = 6.96e8 * f64::from(light.sqrt() * (5800.0 / star.kelvin).powi(2));
    let mut system = StarSystem::new();
    let look = SkySun::new(Vec3::Y, star.kelvin);
    let sun = system.add(SpaceBody::star("sun", wide.clamp(6.0e7, 2.0e10), 270.0).sun(look))?;
    let mut best = None;
    let mut warmth = rng.range(6.0, 9.0);
    for n in 0..8 {
        let far = f64::from((light / warmth).sqrt()) * AU;
        let orbit = Orbit::circle(far)
            .eccentricity(f64::from(rng.range(0.0, 0.05)))
            .leaning(
                f64::from(rng.range(0.0, 2.5)),
                f64::from(rng.range(0.0, 360.0)),
            )
            .start_deg(f64::from(rng.range(0.0, 360.0)));
        let key =
            system.add(world(&mut rng, warmth, format!("world {}", n + 1)).orbits(sun, orbit))?;
        let off = (warmth / warm).ln().abs();
        if best.is_none_or(|(least, _)| off < least) {
            best = Some((off, key));
        }
        warmth /= rng.range(1.9, 3.4);
    }
    Ok((system, best.expect("eight worlds").1))
}

/// Everything about a star that the ship needs when it gets there.
pub fn reach(field: &StarField, star: FieldStar, warm: f32) -> EngineResult<Reached> {
    let began = engine::platform::time::Instant::now();
    let (system, goal) = system_of(&star, warm)?;
    let first = began.elapsed().as_secs_f32() * 1000.0;
    let mut stars = SpaceSky::new(field.sky_from(star.at, 8.5)).glow(glow(star.at)?);
    stars.star_light = 1.9;
    let second = began.elapsed().as_secs_f32() * 1000.0 - first;
    Ok(Reached {
        star,
        system,
        stars,
        goal,
        took: [first, second],
    })
}
