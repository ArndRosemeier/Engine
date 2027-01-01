//! Asteroids, belts, airless moons and a comet, from a dot to under one's boots.
//!
//! `SPACE_ROCKS_VIEW=<name>` looks at one of them: `rock`, `near`, `walk`,
//! `rubble`, `metal`, `nucleus`, `belt`, `gravel`, `comet`, `coma`,
//! `comet_ground`, `moon`, `moon_orbit`, `moon_air`, `moon_low`, `moon_walk`,
//! `ice`, `scorched`. `all` shows one after the other. `hike` walks somebody
//! over an asteroid for ten seconds.
use engine::glam::DVec3;
use engine::prelude::*;
mod moon;

/// A view: what is there, the eye, and what it looks at.
struct Shot {
    body: Asteroid,
    eye: Vec3,
    at: Vec3,
    up: Vec3,
    sun: Vec3,
}

fn shot(name: &str) -> Shot {
    let far = |body: Asteroid, times: f32, sun: Vec3| {
        let r = body.reach_m();
        Shot {
            body,
            eye: Vec3::new(0.25, 0.3, 1.0).normalize() * r * times,
            at: Vec3::ZERO,
            up: Vec3::Y,
            sun,
        }
    };
    // Over the ground at a place, looking along it.
    let low = |body: Asteroid, toward: Vec3, high: f32, down: f32, sun: f32| {
        let (p, up) = body.stand(toward);
        let along = up.cross(Vec3::new(0.3, 0.1, 1.0)).normalize();
        let eye = p + up * high;
        let side = up.cross(along);
        Shot {
            eye,
            at: eye + along * 10.0 - up * down,
            up,
            sun: (side + along * 0.25 + up * sun).normalize(),
            body,
        }
    };
    let side = Vec3::new(-0.8, 0.45, 0.25);
    match name {
        "near" => low(
            Asteroid::stony(7, 900.0),
            Vec3::new(0.2, 1.0, 0.3),
            90.0,
            4.0,
            0.4,
        ),
        "walk" | "hike" => low(
            Asteroid::stony(7, 900.0),
            Vec3::new(0.2, 1.0, 0.3),
            1.7,
            1.4,
            0.3,
        ),
        "rubble" => far(Asteroid::rubble(3, 240.0), 2.2, side),
        "metal" => far(Asteroid::metal(4, 500.0), 2.0, side),
        "comet_ground" => low(
            Asteroid::comet(2, 1900.0),
            Vec3::new(-0.6, 0.1, 0.5),
            25.0,
            1.0,
            0.35,
        ),
        "nucleus" => far(Asteroid::comet(2, 1900.0), 1.9, Vec3::new(0.9, 0.5, -0.1)),
        _ => far(Asteroid::stony(7, 900.0), 2.0, side),
    }
}

/// Drifting rocks lie in banks with clear lanes between them.
struct Banks(Noise, f32);
impl DriftRule for Banks {
    fn amount(&self, at: DVec3) -> f32 {
        let p = (at / f64::from(self.1)).as_vec3();
        engine::rng::smoothstep(0.0, 0.45, self.0.fbm3(p, 3, 2.0, 0.5))
    }
}

/// Drifting rocks for the views that have them.
fn field(name: &str) -> EngineResult<Option<DriftField>> {
    Ok(match name {
        // Close together, as films have them; a true belt is all but empty.
        "belt" => Some(
            DriftField::stones(5, Banks(Noise::new(5), 9_000.0))?
                .sizes(2.0, 700.0)
                .per_km3(90.0)
                .steep(2.2),
        ),
        "gravel" => Some(
            DriftField::stones(9, Banks(Noise::new(8), 500.0))?
                .sizes(0.3, 20.0)
                .per_km3(2.0e5)
                .steep(2.3),
        ),
        _ => None,
    })
}

/// A comet seen from so many metres off, looking at it or along its ground.
fn comet(name: &str) -> Option<Comet> {
    let sun = Vec3::new(-0.72, -0.42, 0.35);
    let motion = Vec3::new(0.35, -0.8, -0.1);
    let at = match name {
        "comet" => DVec3::new(-2.6e9, -1.5e9, -7.5e9),
        "coma" => DVec3::new(-6.0e7, -3.0e7, -3.2e8),
        "nucleus" | "comet_ground" => DVec3::ZERO,
        _ => return None,
    };
    Some(Comet {
        body_m: 1900.0,
        ..Comet::great(at, sun, motion)
    })
}

/// The views one after the other, `HOLD` frames each.
const ALL: [&str; 18] = [
    "rock",
    "near",
    "walk",
    "rubble",
    "metal",
    "nucleus",
    "belt",
    "gravel",
    "comet",
    "coma",
    "comet_ground",
    "moon",
    "moon_orbit",
    "moon_air",
    "moon_low",
    "moon_walk",
    "ice",
    "scorched",
];
const HOLD: u32 = 5;

fn main() -> EngineResult<()> {
    let name = std::env::var("SPACE_ROCKS_VIEW").unwrap_or_default();
    let names: Vec<String> = match name.as_str() {
        "all" => ALL.iter().map(|n| n.to_string()).collect(),
        names => names.split(',').map(str::to_owned).collect(),
    };
    let mut rock: Option<EntityId> = None;
    let mut belt: Option<DriftId> = None;
    let mut hiker: Option<(EntityId, Asteroid, Vec3)> = None;
    let mut moon: Option<moon::Moon> = None;
    let mut view = None;
    let mut frames = 0;
    let settings = Settings::default().window(1280, 720).vsync(false);
    Engine::run_with_settings("space rocks", settings, move |world, frame| {
        if frame.first {
            world.set_sky(None);
            world.set_haze(None);
            world.set_ambient_occlusion(Some(AmbientOcclusion::default()));
            world.set_view_distance(60_000.0)?;
        }
        let now = (frames / HOLD) as usize % names.len();
        frames += 1;
        if view != Some(now) && (view.is_none() || names.len() > 1) {
            view = Some(now);
            if let Some(old) = rock.take() {
                world.despawn(old);
            }
            if let Some(old) = belt.take() {
                world.remove_drift(old)?;
            }
            if moon.take().is_some() {
                world.set_stream(None)?;
                world.set_land_curve(None)?;
                world.set_globe(None)?;
            }
            world.comets_mut().clear();
            if moon::height(&names[now]).is_some() {
                moon = Some(moon::Moon::new(world, &names[now])?);
                if let Some(m) = &mut moon {
                    return m.look(world, true);
                }
            }
            if let Some(comet) = comet(&names[now]) {
                world.comets_mut().spawn(comet)?;
                if comet.position != DVec3::ZERO {
                    let stars = scattered_stars(3, 30_000, None);
                    world.set_space_sky(Some(
                        SpaceSky::new(stars).sun(SkySun::new(comet.sun, 5800.0)),
                    ))?;
                    world.look_at_up(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
                    return Ok(());
                }
            }
            if let Some(field) = field(&names[now])? {
                let stars = scattered_stars(3, 30_000, None);
                let sun = SkySun::new((-0.75, 0.35, -0.2), 5800.0).light(2.0);
                world.set_space_sky(Some(SpaceSky::new(stars).sun(sun)))?;
                world.look_at_up((0.0, 0.0, 0.0), (1.0, -0.12, -1.0), Vec3::Y);
                world.set_shadows(Some(ShadowSettings {
                    cascade_end_m: [60.0, 400.0, 3000.0],
                    far_end_m: 0.0,
                    ..ShadowSettings::default()
                }));
                belt = Some(world.add_drift(field)?);
                return Ok(());
            }
            let shot = shot(&names[now]);
            let stars = scattered_stars(3, 30_000, None);
            world.set_space_sky(Some(
                SpaceSky::new(stars).sun(SkySun::new(shot.sun, 5800.0).light(2.0)),
            ))?;
            world.look_at_up(shot.eye, shot.at, shot.up);
            let far = shot.eye.length();
            let over = shot.body.altitude(shot.eye).max(1.0);
            world.set_shadows(Some(ShadowSettings {
                cascade_end_m: [over * 4.0 + 8.0, over * 20.0 + 40.0, far * 1.6],
                far_end_m: 0.0,
                ..ShadowSettings::default()
            }));
            let id = world.spawn_asteroid(&shot.body)?;
            let began = engine::platform::time::Instant::now();
            let there = world.prepare_pieces(id, 150.0);
            world.check("all pieces are there in time", there);
            world.report(
                format!("{}_pieces_s", names[now]),
                began.elapsed().as_secs_f32(),
            );
            rock = Some(id);
            if names[now] == "hike" {
                let (feet, up) = shot.body.stand(Vec3::new(0.2, 1.0, 0.3));
                let suit = Shape::box_at((0.0, 0.9, 0.0), (0.5, 1.8, 0.35), rgb(214, 208, 196))?;
                let id = world.place(
                    suit,
                    Place::new(feet.x, feet.y, feet.z).with_rotation(standing(up, 0.0)),
                )?;
                world.set_gravity_field(Some(shot.body.gravity(1.2, Place::default())));
                world.add_character(id, Character::default().up(CharacterUp::field()))?;
                hiker = Some((id, shot.body.clone(), feet));
            }
        }
        if let Some((id, body, from)) = &hiker {
            let feet = world.world_transform(*id)?.w_axis.truncate();
            let up = body.up(feet);
            let ahead = up.cross(Vec3::new(0.3, 0.1, 1.0)).normalize();
            world.walk(*id, ahead * 1.6)?;
            world.look_follow_entity_up(*id, up, ahead, 5.0, 2.2)?;
            let over = body.altitude(feet);
            world.check("the hiker stays on the ground", (-1.0..3.0).contains(&over));
            world.report("hiker_over_ground_m", over);
            world.report("hiked_m", feet.distance(*from));
        }
        if let Some(m) = &mut moon {
            m.look(world, false)?;
        }
        if let Some(state) = belt.and_then(|id| world.drift_state(id)) {
            world.check("rocks drift all round", state.drawn > 200);
            world.report(format!("{}_state", names[now]), format!("{state:?}"));
        }
        if let Some(state) = rock.and_then(|id| world.pieces_state(id)) {
            world.check("every piece could be made", state.problem.is_none());
            world.report(format!("{}_pieces", names[now]), state.shown);
        }
        Ok(())
    })
}
