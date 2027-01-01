//! Come down from orbit to the ground of a full-size planet and go back up,
//! without a break.
//!
//! `PLANETFALL_VIEW` holds one height: `far`, `orbit`, `edge` (day and night),
//! `high`, `air`, `low` or `ground`. Without it the camera flies the whole way
//! down and up again in `PLANETFALL_SECONDS` (60).

use engine::glam::DVec3;
use engine::globe::{Chart, Globe, GlobeGenerator, GlobePlace, LivingGlobe};
use engine::prelude::*;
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
        "ground" => (2.0, 0.0, -1.0),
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
            let sea = if at(-4_000.0, 3_000.0) < 0.0 { 900.0 } else { 0.0 };
            let green = f64::from(climate.rain.min(0.6)) * 2500.0;
            let mild = -f64::from((climate.warmth - 15.0).abs()) * 60.0;
            let score = peaks + sea + green + mild;
            if score > best.0 {
                best = (score, d, heading);
            }
        }
    }
    (best.1, best.2)
}

struct Game {
    land: Arc<LivingGlobe>,
    /// The landing place, and the map round it.
    home: Chart,
    sun: DVec3,
    /// The map the world is laid out on now.
    chart: Chart,
    place: Option<GlobePlace>,
}

impl Game {
    fn new() -> Self {
        let land = Arc::new(LivingGlobe::new(SEED));
        let (place, heading) = landing(&land);
        let home = Chart::new(land.radius_m(), place, heading);
        // A mid-morning sun there, ahead and to the left.
        let sun = home.turn_at(DVec3::ZERO) * DVec3::new(0.62, 0.60, 0.42).normalize();
        Self {
            chart: home,
            land,
            home,
            sun,
            place: None,
        }
    }

    fn fly(&mut self, world: &mut World, s: Shot) -> EngineResult<()> {
        // Over the planet: on the home map's line, which runs straight to the
        // landing place.
        let below = self.home.direction(0.0, -s.far);
        let ground = self.land.height(below, 0.0).max(0.0);
        // Far up the map follows the eye; near the ground it stays.
        let near = s.far < 20_000.0;
        let (chart, z) = if near {
            (self.home, -s.far)
        } else {
            let ahead = self.home.direction(0.0, -s.far + 1000.0);
            (along(self.land.radius_m(), below, ahead), 0.0)
        };
        let eye = Vec3::new(0.0, (ground + s.high) as f32, z as f32);
        let place = chart.place(eye);
        if let Some(was) = self.place.filter(|_| chart != self.chart) {
            world.carry_view(was.moved_to(&place))?;
        }
        self.chart = chart;
        self.place = Some(place);
        world.place_globe(place)?;
        world.look_first_person(eye, 0.0, -s.down);
        let sun = (place.turn * self.sun).as_vec3();
        let space = world.space_sky().cloned().unwrap_or_default();
        world.set_space_sky(Some(SpaceSky {
            suns: vec![SkySun::new(sun, 5800.0)],
            ..space
        }))
    }
}

/// The map at `here` whose +Z runs towards `ahead`.
fn along(radius: f64, here: DVec3, ahead: DVec3) -> Chart {
    let north = Chart::new(radius, here, 0.0);
    let to = north.from_planet(ahead * radius);
    Chart::new(radius, here, to.x.atan2(to.z).to_degrees())
}

fn sky(world: &mut World) -> EngineResult<()> {
    let band = GalaxyGlow::new(3);
    let glow = SkyGlow::from_fn(384, |d| band.light(d) * 0.25)?;
    let stars = scattered_stars(3, 12_000, Some(&glow));
    world.set_space_sky(Some(SpaceSky::new(stars).glow(glow)))?;
    world.set_physical_sky(Some(PhysicalSky::at_hour(10.0)));
    world.set_atmosphere(Some(Atmosphere::earth().haze(1.0)))
}

fn main() -> EngineResult<()> {
    let view = engine::env::text("PLANETFALL_VIEW");
    let held = view.as_deref().and_then(shot);
    let seconds = engine::env::number::<f64>("PLANETFALL_SECONDS").unwrap_or(60.0);
    let mut game = Game::new();
    let settings = Settings::default().window(1280, 720).vsync(false);
    Engine::run_with_settings("planetfall", settings, move |world, frame| {
        if frame.first {
            sky(world)?;
            world.set_globe(Some(Globe::shared(game.land.clone())))?;
        }
        let t = f64::from(frame.time) / seconds;
        game.fly(world, held.unwrap_or_else(|| flight(t.min(1.0))))?;
        if frame.first {
            world.prepare_globe();
        }
        let high = world.globe_altitude().unwrap_or(0.0);
        world.check("the eye stays above the ground", high > 0.0);
        world.report("altitude_m", high);
        Ok(())
    })
}
