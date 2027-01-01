//! Open space behind the scene (`World::set_space_sky`): a star list, the
//! glow of a galaxy, suns, and planets drawn from a few numbers each.
//!
//! Keys 1 to 9, and the left and right arrows, choose what to look at, `DEEP_SPACE_VIEW=<name>` starts there
//! (`DEEP_SPACE_AT=<seconds>` that far into it, for a picture):
//!
//! 1. `orbit`: low over a living world with cities, rings and a moon
//! 2. `giant`: a giant of gas and its rings, seen from beside a bare moon
//! 3. `worlds`: six kinds of world side by side
//! 4. `band`: the band of the galaxy and its nebulae
//! 5. `eclipse`: from the shadow of a world, its air a ring of fire
//! 6. `climb`: from a meadow by day to orbit, without a cut
//! 7. `rush`: the stars as one flies among them
//! 8. `storm`: over the great storm of a giant of gas, its clouds on the move
//! 9. `dive`: down into that giant, past towers of cloud to its lower deck
//!
//! 10. `suns`: a red dwarf, a yellow sun, a red giant and a blue one
//! 11. `totality`: a moon slides over a sun until only its corona is left
//! 12. `nebula`: past a nursery of stars, its pillars shifting as one goes
//! 13. `relics`: a burst star, a dying star's ring and a dark cloud
//! 14. `rings`: down to the rings of a giant, to the ice they are made of
//!
//! Right mouse + move looks round.
use engine::glam::{DVec3, Quat, Vec3};
use engine::prelude::*;
use std::sync::Arc;

const VIEWS: [&str; 14] = [
    "orbit", "giant", "worlds", "band", "eclipse", "climb", "rush", "storm", "dive", "suns",
    "totality", "nebula", "relics", "rings",
];
/// Radius of the living world, metres.
const HOME: f64 = 6.2e6;
/// Seconds from the meadow to orbit.
const CLIMB_S: f32 = 10.0;

struct Look {
    sky: SpaceSky,
    eye: Vec3,
    yaw: f32,
    pitch: f32,
    fov: f32,
}

fn home(at: DVec3) -> Planet {
    Planet::new(at, HOME, PlanetFace::living(11).cities(0.7)).air(PlanetAir::default())
}

fn orbit(sky: SpaceSky, time: f32) -> Look {
    let rings = PlanetRings::new(1.45, 2.2, rgb(196, 176, 150)).density(0.85);
    let mut world = home(DVec3::new(-0.6e6, -7.6e6, 6.4e6))
        .rings(rings)
        .turn(Quat::from_rotation_z(0.30) * Quat::from_rotation_x(0.20));
    world.spin_deg = 262.0 + time * 0.06;
    world.drift_deg = time * 0.03;
    let moon = Planet::new((1.05e8, 5.2e7, 2.6e8), 1.05e7, PlanetFace::barren(5));
    Look {
        sky: sky
            .sun(SkySun::new((-0.86, 0.36, 0.30), 5700.0))
            .planet(world)
            .planet(moon),
        eye: Vec3::ZERO,
        yaw: 4.0,
        pitch: -14.0,
        fov: 62.0,
    }
}

fn giant(sky: SpaceSky, time: f32) -> Look {
    let world = Planet::new((-4.6e7, 3.0e7, 3.6e8), 7.0e7, PlanetFace::gas(9))
        .rings(PlanetRings::new(1.35, 2.5, rgb(178, 156, 132)).density(0.9))
        .turn(Quat::from_rotation_z(-0.16) * Quat::from_rotation_x(-0.17))
        .air(GAS_AIR)
        .spin_deg(time * 0.4);
    let near = Planet::new((1.25e6, -2.75e6, 1.75e6), 2.9e6, PlanetFace::barren(21));
    let small = Planet::new((6.6e7, 1.0e7, 3.4e8), 3.4e6, PlanetFace::frozen(3));
    Look {
        sky: sky
            .sun(SkySun::new((0.72, 0.62, 0.02), 9500.0).radius_deg(0.22))
            .planet(world)
            .planet(near)
            .planet(small),
        eye: Vec3::ZERO,
        yaw: 0.0,
        pitch: 1.0,
        fov: 50.0,
    }
}

fn worlds(sky: SpaceSky, time: f32) -> Look {
    let shroud = PlanetAir {
        color: Vec3::new(0.95, 0.62, 0.32),
        density: 2.6,
        height: 0.05,
    };
    let thin = PlanetAir {
        color: Vec3::new(0.75, 0.45, 0.30),
        density: 0.35,
        height: 0.025,
    };
    let faces = [
        (PlanetFace::living(2), Some(PlanetAir::default())),
        (PlanetFace::desert(4), Some(thin)),
        (
            PlanetFace::frozen(6),
            Some(PlanetAir {
                density: 0.4,
                ..PlanetAir::default()
            }),
        ),
        (PlanetFace::barren(8), None),
        (
            PlanetFace::gas(12).colors(rgb(120, 150, 176), rgb(70, 100, 140), rgb(170, 190, 200)),
            Some(PlanetAir {
                density: 0.8,
                ..PlanetAir::default()
            }),
        ),
        (
            PlanetFace {
                clouds: 0.9,
                ..PlanetFace::desert(15)
            },
            Some(shroud),
        ),
    ];
    let mut sky = sky.sun(SkySun::new((0.75, 0.35, -0.55), 5800.0));
    for (i, (face, air)) in faces.into_iter().enumerate() {
        let (x, y) = ((i % 3) as f64 - 1.0, 0.5 - (i / 3) as f64);
        let mut world = Planet::new((-x * 1.55e7, y * 1.5e7, 4.4e7), 6.4e6, face);
        world.air = air;
        world.spin_deg = 30.0 + time * 2.0;
        world.turn = Quat::from_rotation_z(0.3);
        sky = sky.planet(world);
    }
    Look {
        sky,
        eye: Vec3::ZERO,
        yaw: 0.0,
        pitch: 0.0,
        fov: 42.0,
    }
}

fn band(sky: SpaceSky) -> Look {
    Look {
        sky,
        eye: Vec3::ZERO,
        yaw: 25.0,
        pitch: 6.0,
        fov: 75.0,
    }
}

fn eclipse(sky: SpaceSky, time: f32) -> Look {
    let world = home(DVec3::new(0.0, -5.6e6, 1.55e7));
    let sun = Vec3::new(0.02, -0.02 + (time * 0.05).sin() * 0.01, 1.0);
    Look {
        sky: sky.sun(SkySun::new(sun, 5800.0)).planet(world),
        eye: Vec3::ZERO,
        yaw: 0.0,
        pitch: -10.0,
        fov: 58.0,
    }
}

/// The giant of the last two views, `up` metres under the eye.
fn jove(up: f64, spin_deg: f32, seconds: f64) -> Planet {
    let radius = 7.0e7;
    let mut world = Planet::new((0.0, -radius - up, 0.0), radius, PlanetFace::gas(9))
        .air(GAS_AIR)
        .turn(Quat::from_rotation_z(0.3) * Quat::from_rotation_x(-0.25))
        .spin_deg(spin_deg);
    // Three days a second: a storm turns once in a few.
    world.weather_s = 7.0e5 + seconds;
    world
}

const GAS_AIR: PlanetAir = PlanetAir {
    color: Vec3::new(0.42, 0.52, 0.72),
    density: 0.30,
    height: 0.012,
};

fn storm(sky: SpaceSky, time: f32) -> Look {
    let mut world = jove(0.0, 165.0, f64::from(time) * 2.6e4);
    world.at = DVec3::new(-1.2e7, 1.0e7, 1.35e8);
    Look {
        sky: sky
            .sun(SkySun::new((-0.75, 0.4, -0.55), 5800.0))
            .planet(world),
        eye: Vec3::ZERO,
        yaw: 0.0,
        pitch: 0.0,
        fov: 42.0,
    }
}

/// How high over the giant's clouds the eye is at `time`, metres.
fn depth(time: f32) -> f64 {
    let t = f64::from(time / 24.0).clamp(0.0, 1.0);
    1.5e6 * (1.0 - t).powi(4) + 9.0e4 * (1.0 - t) - 6.0e4 * t
}

fn dive(sky: SpaceSky, time: f32) -> Look {
    let up = depth(time);
    // Forward over the clouds as it goes down.
    let world = jove(up, 120.0 - time * 0.02, 0.0);
    Look {
        sky: sky
            .sun(SkySun::new((-0.5, 0.35, 0.8), 5800.0))
            .planet(world),
        eye: Vec3::ZERO,
        yaw: 0.0,
        pitch: -22.0 * ((up / 4.0e5).clamp(0.0, 1.0) as f32),
        fov: 65.0,
    }
}

/// Four kinds of sun, each through its own dark glass.
fn suns(sky: SpaceSky) -> Look {
    let sun = |x: f32, y: f32, wide: f32, kelvin: f32| {
        SkySun::new((-x, y, 1.0), kelvin)
            .radius_deg(wide)
            .light(0.5)
    };
    Look {
        sky: sky
            .sun(sun(-0.25, 0.04, 15.0, 5200.0))
            .sun(sun(0.52, 0.22, 8.0, 3500.0).face(SunFace::giant(3500.0)))
            .sun(sun(0.34, -0.28, 4.5, 3000.0))
            .sun(sun(0.78, -0.22, 6.0, 19_000.0)),
        eye: Vec3::ZERO,
        yaw: 0.0,
        pitch: 0.0,
        fov: 50.0,
    }
}

/// A moon a little larger than the sun in the sky, over a living world.
fn totality(sky: SpaceSky, time: f32) -> Look {
    let off = 0.022 * (1.0 - f64::from(time) / 10.0);
    let far = 3.8e8;
    let moon = Planet::new(
        (off * far, 0.3 * off * far, far),
        6.8e6,
        PlanetFace::barren(5),
    );
    Look {
        sky: sky
            .sun(SkySun::new(Vec3::Z, 5800.0).radius_deg(1.0))
            .planet(moon),
        eye: Vec3::ZERO,
        yaw: 0.0,
        pitch: 0.0,
        fov: 14.0,
    }
}

/// Past a cloud where stars are born, a hundred light years a minute.
fn nebula(mut sky: SpaceSky, time: f32) -> Look {
    let cloud = Nebula::new(NebulaKind::Nursery, 311, (0.0, 0.0, 1.0), 34.0).away(100.0);
    sky.moved = Vec3::new(time * 2.0, 0.0, 0.0);
    Arc::make_mut(&mut sky.stars).extend(cloud.stars(60));
    let side = (sky.moved.x / 100.0).atan().to_degrees();
    Look {
        sky: sky.nebula(cloud),
        eye: Vec3::ZERO,
        yaw: -side,
        pitch: 0.0,
        fov: 50.0,
    }
}

fn relics(sky: SpaceSky) -> Look {
    let burst = Nebula::new(NebulaKind::Remnant, 100, (0.34, 0.06, 1.0), 15.0);
    let ring = Nebula::new(NebulaKind::Ring, 5, (-0.45, -0.18, 1.0), 9.0)
        .turn(Quat::from_rotation_x(0.6) * Quat::from_rotation_y(0.25));
    let dark = Nebula::new(NebulaKind::Dark, 100, (-0.24, 0.24, 1.0), 11.0);
    Look {
        sky: sky.nebula(burst).nebula(ring).nebula(dark),
        eye: Vec3::ZERO,
        yaw: 0.0,
        pitch: 0.0,
        fov: 50.0,
    }
}

/// Down to the plane of the rings, two radii out, and then on between the
/// chunks of ice.
fn rings(sky: SpaceSky, time: f32) -> Look {
    let t = f64::from(time / 20.0).clamp(0.0, 1.0);
    let up = 6.0e6 * (1.0 - t).powi(6) + 90.0 * (1.0 - t) + 14.0;
    let radius = 6.0e7;
    // From 20 s on slowly forward.
    let on = f64::from((time - 20.0).max(0.0));
    let on = 12.0 * on * (on / (on + 4.0));
    let mut world = Planet::new(
        (-3.0e7 + on * 0.3, -up, 1.16e8 - on),
        radius,
        PlanetFace::gas(9),
    )
    .rings(PlanetRings::new(1.35, 2.4, rgb(206, 190, 168)))
    .air(GAS_AIR)
    .spin_deg(40.0);
    world.weather_s = 7.0e5;
    Look {
        sky: sky
            .sun(SkySun::new((0.75, 0.30, -0.12), 5800.0))
            .planet(world),
        eye: Vec3::ZERO,
        yaw: 0.0,
        pitch: -6.0 + 8.0 * t as f32,
        fov: 62.0,
    }
}

/// Up from the meadow: how high the eye is at `time`, metres.
fn height(time: f32) -> f32 {
    let t = engine::ease::smoothstep(0.1, 1.0, (time / CLIMB_S).min(1.0));
    8.0 + 6.0e5 * t.powi(5)
}

fn climb(sky: SpaceSky, time: f32, sun: Vec3) -> Look {
    let up = height(time);
    let mut world = home(DVec3::new(0.0, -HOME - 40.0, 0.0));
    world.turn = Quat::from_rotation_x(1.1);
    Look {
        sky: sky
            .sun(SkySun::new(sun, 5800.0))
            .planet(world)
            .with_air(SpaceSky::air_above(up, 12_000.0)),
        eye: Vec3::new(0.0, up, 0.0),
        yaw: 60.0,
        pitch: -4.0 - 16.0 * (up / 6.0e5).sqrt(),
        fov: 62.0,
    }
}

fn rush(sky: SpaceSky, time: f32) -> Look {
    let mut sky = sky;
    let to = Vec3::new(0.25, 0.1, 1.0).normalize();
    sky.rush = to * (0.35 + 0.55 * (time * 0.4).sin().abs());
    sky.moved = to * time * 3.0;
    Look {
        sky,
        eye: Vec3::ZERO,
        yaw: 14.0,
        pitch: 5.0,
        fov: 75.0,
    }
}

/// The galaxy of this example: its glow, and stars that crowd in its band.
fn galaxy() -> EngineResult<SpaceSky> {
    let mut g = GalaxyGlow::new(41);
    g.pole = Vec3::new(0.52, 0.80, -0.30);
    g.centre = Vec3::new(-0.35, 0.35, 0.85);
    g.nebulae = vec![(rgb(150, 34, 30), 0.34), (rgb(40, 70, 130), 0.22)];
    let glow = SkyGlow::from_fn(512, |d| g.light(d))?;
    let mut stars = scattered_stars(3, 140_000, Some(&glow));
    for (i, s) in stars.iter_mut().enumerate() {
        // Every third is near enough to shift as one travels.
        if i % 3 == 0 {
            s.away = 20.0 + (i % 97) as f32 * 3.0;
        }
    }
    Ok(SpaceSky::new(stars).glow(glow))
}

/// Which view a run starts with: a name from [`VIEWS`].
fn first_view() -> usize {
    let name = std::env::var("DEEP_SPACE_VIEW").unwrap_or_default();
    VIEWS.iter().position(|v| *v == name).unwrap_or(0)
}

fn main() -> EngineResult<()> {
    let mut view = first_view();
    let at = std::env::var("DEEP_SPACE_AT")
        .ok()
        .and_then(|s| s.parse::<f32>().ok());
    let mut since = -at.unwrap_or(0.0);
    let mut turned = (0.0f32, 0.0f32);
    let mut base: Option<Arc<SpaceSky>> = None;
    let mut meadow: Option<EntityId> = None;
    let mut ice: Option<DriftId> = None;
    let settings = Settings::default().window(1280, 720).vsync(false);
    Engine::run_with_settings("deep space", settings, move |world, frame| {
        if frame.first {
            base = Some(Arc::new(galaxy()?));
            let land = world.spawn(Shape::box_at(
                Vec3::ZERO,
                (6.0e4, 1.0, 6.0e4),
                rgb(70, 96, 48),
            )?);
            world.set_place(land, Place::new(0.0, -0.5, 0.0))?;
            meadow = Some(land);
        }
        let keys = [
            Key::Digit1,
            Key::Digit2,
            Key::Digit3,
            Key::Digit4,
            Key::Digit5,
            Key::Digit6,
            Key::Digit7,
            Key::Digit8,
            Key::Digit9,
        ];
        for (i, key) in keys.into_iter().enumerate() {
            if frame.input.pressed(key) {
                (view, since, turned) = (i, frame.time, (0.0, 0.0));
            }
        }
        let step = [(Key::Left, VIEWS.len() - 1), (Key::Right, 1)];
        for (key, by) in step {
            if frame.input.pressed(key) {
                let next = (view + by) % VIEWS.len();
                (view, since, turned) = (next, frame.time, (0.0, 0.0));
            }
        }
        if frame.input.mouse_down(MouseButton::Right) {
            let by = frame.input.mouse_delta() * 0.12;
            turned = (turned.0 - by.x, (turned.1 - by.y).clamp(-80.0, 80.0));
        }
        let Some(base) = &base else { return Ok(()) };
        let time = frame.time - since;
        let sky = SpaceSky::clone(base);
        let day = PhysicalSky::at_hour(10.0);
        let climbing = VIEWS[view] == "climb";
        let look = match VIEWS[view] {
            "orbit" => orbit(sky, time),
            "giant" => giant(sky, time),
            "worlds" => worlds(sky, time),
            "band" => band(sky),
            "eclipse" => eclipse(sky, time),
            "climb" => climb(sky, time, day.sun()),
            "storm" => storm(sky, time),
            "dive" => dive(sky, time),
            "nebula" => nebula(sky, time),
            "rings" => rings(sky, time),
            "relics" => relics(sky),
            "suns" => suns(sky),
            "totality" => totality(sky, time),
            _ => rush(sky, time),
        };
        // The meadow has a sky of its own; the rest is out in the open.
        world.set_physical_sky(climbing.then_some(day));
        world.set_atmosphere(climbing.then(|| Atmosphere::earth().haze(4.0)))?;
        if !climbing {
            world.set_sky(None);
            world.set_haze(None);
        }
        if let Some(land) = meadow {
            let near = climbing && look.eye.y < 4.0e4;
            world.set_place(
                land,
                Place::new(0.0, -0.5, 0.0).with_scale(if near { 1.0 } else { 1e-6 }),
            )?;
        }
        // The ice of the rings is there to fly between while one is near it.
        let ringed = look.sky.planets.first().filter(|_| VIEWS[view] == "rings");
        if let Some((planet, rings)) = ringed.and_then(|p| Some((p, p.rings?))) {
            if ice.is_none() {
                let sun = look.sky.suns[0].toward;
                ice = Some(world.add_drift(rings.ice(planet, sun.as_dvec3())?)?);
                world.set_shadows(Some(ShadowSettings {
                    cascade_end_m: [25.0, 120.0, 600.0],
                    far_end_m: 0.0,
                    ..ShadowSettings::default()
                }));
            }
            if let Some(id) = ice {
                world.place_drift(id, planet.at, rings.axes(planet))?;
                world.report("ice", format!("{:?}", world.drift_state(id)));
            }
        } else if let Some(old) = ice.take() {
            world.remove_drift(old)?;
            world.set_shadows(Some(ShadowSettings::default()));
        }
        world.report("air", look.sky.air);
        world.report("sun", look.sky.sun_seen_from(look.eye.as_dvec3()));
        world.set_space_sky(Some(look.sky))?;
        world.set_camera_lens(look.fov, 0.1);
        world.look_first_person(look.eye, look.yaw + turned.0, look.pitch + turned.1);
        world.check("space is set", world.space_sky().is_some());
        frame.ui.text_styled(
            Anchor::Bottom,
            format!("1 to 9, arrows: {}", VIEWS[view]),
            14.0,
            rgb(150, 156, 168),
        );
        Ok(())
    })
}
