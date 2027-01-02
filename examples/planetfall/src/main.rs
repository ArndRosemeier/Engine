//! Come down from orbit to the ground of a full-size planet and go back up,
//! without a break.
//!
//! `PLANETFALL_VIEW` holds one height: `far`, `orbit`, `edge` (day and night),
//! `high`, `air`, `low`, `coast`, `sea`, `waves`, `approach` or `ground`. Without it the camera flies the whole way
//! down and up again in `PLANETFALL_SECONDS` (60).
//!
//! `PLANETFALL_CITIES=400` puts so many cities and towns on the planet, and
//! the way down ends in the largest. `PLANETFALL_NIGHT=1` does it by night,
//! with a full moon up if `PLANETFALL_MOON=1`.

use engine::city::{CityPeople, GlobeCities, SettledGlobe};
use engine::glam::DVec3;
use engine::globe::{Chart, Globe, GlobeGenerator, GlobeGround, GroundAt, LivingGlobe};
use engine::prelude::*;
mod ground;
#[path = "../../city/src/people.rs"]
mod people;
use std::sync::Arc;

const SEED: u32 = 11;

/// One moment of the flight.
#[derive(Clone, Copy)]
struct Shot {
    /// Metres above the ground below.
    high: f64,
    /// Metres still to go to the landing place.
    far: f64,
    /// Degrees the view looks down.
    down: f32,
}

fn shot(view: &str) -> Option<Shot> {
    let (high, far, down) = match view {
        "far" => (1.6e7, 2.0e6, 78.0),
        "orbit" => (4.0e5, 1.6e6, 24.0),
        "edge" => (9.0e5, 7.4e6, 24.0),
        "high" => (7.0e4, 3.0e5, 14.0),
        "air" => (1.4e4, 6.0e4, 10.0),
        "low" => (1.5e3, 7.0e3, 7.0),
        // From a shore out over the open sea.
        "coast" => (250.0, 0.0, 3.0),
        "sea" => (4000.0, 0.0, 22.0),
        // Out at sea, as low as PLANETFALL_HIGH says.
        "waves" => {
            let high = engine::env::number("PLANETFALL_HIGH").unwrap_or(150.0);
            (high, -3000.0, 9.0)
        }
        "fast" => (400.0, 3.0e3, 7.0),
        // In to the city from afar, with PLANETFALL_SPEED and PLANETFALL_CITIES.
        "approach" => (430.0, 1.4e4, 6.0),
        "trees" => (60.0, 300.0, 8.0),
        "ground" => (2.0, 0.0, -1.0),
        // In the street of a city.
        "street" => (3.0, 0.0, 1.0),
        // In a village of the country, and over it.
        "village" => (1.8, 90.0, -2.0),
        // From the sea over the harbour of a city that has one.
        "harbour" => (110.0, 620.0, 7.0),
        "country" => (330.0, 1400.0, 11.0),
        _ => return None,
    };
    Some(Shot { high, far, down })
}

/// Down from orbit and up again: `t` from 0 to 1.
fn flight(t: f64) -> Shot {
    let way = 1.0 - (t * 2.0 - 1.0).abs();
    // Equal times for equal ratios of height, slowly off at both ends.
    let s = engine::ease::ease(way);
    let high = (4.0e5f64.ln() * (1.0 - s) + 2.0f64.ln() * s).exp();
    Shot {
        high,
        far: high * 4.0 * (1.0 - s * s),
        down: (24.0 * (1.0 - s).powf(0.8)) as f32,
    }
}

/// A place to land: a green coast with mountains inland, towards `ahead`.
fn landing(land: &LivingGlobe) -> (DVec3, f64) {
    let radius = land.radius_m();
    let mut best = (f64::MIN, DVec3::Z, 0.0);
    let turn = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    for i in 0..4000 {
        let y = (i as f64 + 0.5) / 4000.0 * 1.2 - 0.6;
        let (s, c) = (turn * i as f64).sin_cos();
        let r = (1.0 - y * y).sqrt();
        let d = DVec3::new(r * c, y, r * s);
        let h = land.height(d, 500.0);
        if !(6.0..120.0).contains(&h) {
            continue;
        }
        let climate = land.climate(d, h as f32, 500.0);
        for heading in [0.0, 60.0, 120.0, 180.0, 240.0, 300.0] {
            let chart = Chart::new(radius, d, heading);
            let at = |x: f64, z: f64| land.height(chart.direction(x, z), 500.0);
            let peaks = at(0.0, 16_000.0).min(3000.0) + at(6_000.0, 30_000.0).min(3000.0);
            let sea = if at(-4_000.0, 3_000.0) < 0.0 {
                900.0
            } else {
                0.0
            };
            let green = f64::from(climate.rain.min(0.6)) * 2500.0;
            let mild = -f64::from((climate.warmth - 15.0).abs()) * 60.0;
            // Open ground to stand on, with woods about.
            let wood = |x: f64, z: f64| {
                let direction = chart.direction(x, z);
                f64::from(land.woods(&GroundAt {
                    direction,
                    height: 50.0,
                    slope: 0.0,
                    finest_m: 20.0,
                }))
            };
            let open = (1.0 - wood(0.0, 0.0)) + (1.0 - wood(0.0, 60.0)) + (1.0 - wood(30.0, 200.0));
            let about = [
                (300.0, 700.0),
                (-400.0, 900.0),
                (-300.0, 300.0),
                (600.0, 1500.0),
            ];
            let about: f64 = about.iter().map(|&(x, z)| wood(x, z)).sum();
            let score = peaks + sea + green + mild + open * 500.0 + about * 300.0;
            if score > best.0 {
                best = (score, d, heading);
            }
        }
    }
    (best.1, best.2)
}

/// A low shore with open sea ahead, and its heading.
fn shore(land: &LivingGlobe) -> (DVec3, f64) {
    let turn = std::f64::consts::PI * (3.0 - 5f64.sqrt());
    for i in 0..20_000 {
        let y = (i as f64 + 0.5) / 20_000.0 * 1.2 - 0.6;
        let (s, c) = (turn * i as f64).sin_cos();
        let r = (1.0 - y * y).sqrt();
        let d = DVec3::new(r * c, y, r * s);
        if !(4.0..60.0).contains(&land.height(d, 100.0)) {
            continue;
        }
        for heading in [0.0, 90.0, 180.0, 270.0] {
            let chart = Chart::new(land.radius_m(), d, heading);
            let wet = |z: f64| land.height(chart.direction(0.0, z), 100.0) < -5.0;
            if [1.5e3, 3e3, 6e3, 1.2e4, 2.4e4, 4e4].into_iter().all(wet) {
                return (d, heading);
            }
        }
    }
    landing(land)
}

struct Game {
    land: Arc<LivingGlobe>,
    layers: GroundLayers,
    /// A map round the landing place: what the flight is planned on.
    home: Chart,
    sun: DVec3,
    settled: Option<Arc<SettledGlobe>>,
    cities: Option<GlobeCities>,
    night: bool,
    /// The ground Engine lays wherever the eye comes down.
    ground: Option<GlobeGround>,
    /// Seconds since the start.
    time: f32,
}

impl Game {
    fn new() -> EngineResult<Self> {
        let layers = ground::layers()?;
        let land = Arc::new(ground::planet(SEED, &layers));
        let many = engine::env::number::<usize>("PLANETFALL_CITIES").unwrap_or(0);
        let settled = (many > 0).then(|| ground::settled(&land, many));
        let great = settled.as_ref().and_then(|s| s.sites().next());
        let view = engine::env::text("PLANETFALL_VIEW").unwrap_or_default();
        let village = (settled.as_ref().zip(great))
            .filter(|_| matches!(view.as_str(), "village" | "country"))
            .and_then(|(s, g)| {
                let all = s.villages_near(g.direction, 30_000.0);
                all.into_iter().find(|v| v.spec.radius_m < 400.0)
            });
        let port = settled
            .as_ref()
            .filter(|_| view == "harbour")
            .and_then(|s| {
                s.sites().find_map(|s| {
                    let coast = s.spec.coast_m.filter(|c| *c < s.spec.radius_m - 300.0)?;
                    let inland = s.heading_deg + 270.0;
                    let there = Chart::new(land.radius_m(), s.direction, inland);
                    Some((there.direction(0.0, -f64::from(coast)), inland))
                })
            });
        // Down one of the wide streets of the largest city.
        let street = settled.as_ref().filter(|_| view == "street").and_then(|s| {
            let (site, city) = (s.sites().next()?, s.city(0)?);
            let wide = (city.plan_of().streets().iter())
                .filter(|s| s.width > 18.0 && s.path.len() > 8)
                .min_by(|a, b| {
                    let far = |p: &[Vec2]| (p[p.len() / 3].length() - 420.0).abs();
                    far(&a.path).total_cmp(&far(&b.path))
                })?;
            let i = wide.path.len() / 3;
            let (at, way) = (wide.path[i], wide.path[i + 1] - wide.path[i]);
            let there = Chart::new(land.radius_m(), site.direction, site.heading_deg);
            let heading = site.heading_deg + f64::from(engine::flat::yaw_of(way));
            Some((there.direction(f64::from(at.x), f64::from(at.y)), heading))
        });
        let port = port.or(street);
        let (place, heading) = match village.as_ref().or(great) {
            _ if port.is_some() => port.unwrap_or_default(),
            // Along its street.
            Some(s) if village.is_some() => (s.direction, s.heading_deg + 90.0),
            // Down over its roofs, towards the sea if it has one.
            Some(s) => (s.direction, s.heading_deg + 60.0),
            None if matches!(view.as_str(), "coast" | "sea" | "waves") => shore(&land),
            None => landing(&land),
        };
        let home = Chart::new(land.radius_m(), place, heading);
        // A mid-morning sun there, ahead and to the left.
        let night = engine::env::flag("PLANETFALL_NIGHT", false);
        let high = if night { -0.45 } else { 0.60 };
        let sun = home.turn_at(DVec3::ZERO) * DVec3::new(0.62, high, 0.42).normalize();
        Ok(Self {
            land,
            layers,
            home,
            sun,
            cities: settled
                .clone()
                .map(|s| GlobeCities::new(s, PieceSettings::default().solid_within_m(60.0))),
            settled,
            night,
            ground: None,
            time: 0.0,
        })
    }

    fn setup(&mut self, world: &mut World) -> EngineResult<()> {
        if let Some(cities) = self.cities.take() {
            let folk = CityPeople::new(people::crowds(world)?, 220.0, 300);
            self.cities = Some(cities.with_people(folk));
        }
        sky(world)?;
        world.set_globe(Some(match &self.settled {
            Some(s) => Globe::shared(s.clone()),
            None => Globe::shared(self.land.clone()),
        }))?;
        self.ground = Some(ground::ground(
            world,
            &self.land,
            self.settled.clone(),
            self.layers.clone(),
        )?);
        Ok(())
    }

    fn fly(&mut self, world: &mut World, s: Shot, first: bool) -> EngineResult<()> {
        let Some(ground) = self.ground.as_mut() else {
            return Ok(());
        };
        // Along a line that runs straight to the landing place.
        let below = self.home.direction(0.0, -s.far);
        let floor = world
            .globe()
            .map_or(0.0, |g| g.land().height(below, 0.0))
            .max(0.0);
        let now = ground.follow(world, below * (self.land.radius_m() + floor + s.high))?;
        let ahead = self.home.direction(0.0, 1000.0 - s.far) * self.land.radius_m();
        let ahead = now.chart.from_planet(ahead).as_vec3() - now.eye;
        let yaw = ahead.x.atan2(ahead.z).to_degrees();
        world.look_first_person(now.eye, yaw, -s.down);
        if let Some(cities) = &mut self.cities {
            let lamps = f32::from(u8::from(self.night));
            // (Flown in to, a city comes as it comes in a game.)
            if first && s.high < 420.0 {
                cities.prepare(world, ground, &now, lamps)?;
            }
            cities.follow(world, ground, &now, lamps)?;
            cities.live(world, 40.0 + self.time, 1.0 - 0.7 * lamps)?;
            world.report("cities_standing", cities.standing().count());
        }
        // Eyes open up in the shade of a wood, and not for the dark of space
        // beside a bright planet.
        let low = 1.0 - engine::ease::smoothstep(300.0, 6_000.0, s.high as f32);
        let dark = if self.night { 1.0 } else { 0.0 };
        let eyes = EyeAdaptation::default().range(1.0, (2.5 * low).max(dark))?;
        world.set_eye_adaptation(Some(eyes));
        let place = now.chart.place(now.eye);
        let sun = (place.turn * self.sun).as_vec3();
        let space = world.space_sky().cloned().unwrap_or_default();
        world.set_space_sky(Some(SpaceSky {
            suns: vec![SkySun::new(sun, 5800.0)],
            ..space
        }))
    }
}

fn sky(world: &mut World) -> EngineResult<()> {
    let band = GalaxyGlow::new(3);
    let glow = SkyGlow::from_fn(384, |d| band.light(d) * 0.05)?;
    let stars = scattered_stars(3, 12_000, Some(&glow));
    world.set_space_sky(Some(SpaceSky::new(stars).glow(glow)))?;
    // The moon goes by the hour: none is up, or a full one high.
    let moon = engine::env::flag("PLANETFALL_MOON", false);
    world.set_physical_sky(Some(PhysicalSky::at_hour(if moon { 0.0 } else { 10.0 })));
    if moon {
        world.set_moons(vec![MoonSpec {
            phase: 0.5,
            ..MoonSpec::default()
        }])?;
    }
    world.set_atmosphere(Some(Atmosphere::earth().haze(1.0)))?;
    world.set_light_shafts(1.0)?;
    world.set_weathering(Weathering::new(0.6, 0.7)?.edge_width(0.05)?);
    Ok(())
}

fn main() -> EngineResult<()> {
    let view = engine::env::text("PLANETFALL_VIEW");
    let held = view.as_deref().and_then(shot);
    let seconds = engine::env::number::<f64>("PLANETFALL_SECONDS").unwrap_or(60.0);
    let speed = engine::env::number::<f64>("PLANETFALL_SPEED").unwrap_or(0.0);
    let mut game = Game::new()?;
    let settings = Settings::default().window(1280, 720).vsync(false);
    Engine::run_with_settings("planetfall", settings, move |world, frame| {
        game.time = frame.time;
        if frame.first {
            // Drawn and stood on, nothing more: no copies kept in RAM.
            world.set_cpu_meshes(CpuMeshes::Release);
            game.setup(world)?;
        }
        let t = f64::from(frame.time) / seconds;
        // `PLANETFALL_SPEED`: a held view that flies on, in metres a second.
        let held = held.map(|s| Shot {
            far: s.far - speed * f64::from(frame.time),
            ..s
        });
        game.fly(
            world,
            held.unwrap_or_else(|| flight(t.min(1.0))),
            frame.first,
        )?;
        if frame.first {
            let began = engine::platform::time::Instant::now();
            // The land near by first: the globe then need not be fine there.
            if game.ground.as_ref().is_some_and(GlobeGround::is_laid) {
                world.prepare_stream(60.0);
            }
            let near = began.elapsed().as_secs_f32();
            world.prepare_globe();
            world.report("land_made_in_s", near);
            world.report("globe_made_in_s", began.elapsed().as_secs_f32() - near);
        }
        let high = world.globe_altitude().unwrap_or(0.0);
        world.check("the eye stays above the ground", high > 0.0);
        world.report("altitude_m", high);
        Ok(())
    })
}
