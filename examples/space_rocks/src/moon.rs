//! A whole moon without air, from space to a step above its dust.
use engine::glam::{DQuat, DVec3};
use engine::globe::{AirlessGlobe, Chart, Globe, GlobeGenerator, GlobeGround};
use engine::prelude::*;

pub struct Moon {
    land: AirlessGlobe,
    ground: GlobeGround,
    home: Chart,
    high: f64,
    down: f32,
}

/// Height over the ground and how far the view looks down.
pub fn height(name: &str) -> Option<(f64, f32)> {
    Some(match name {
        "moon" | "ice" | "scorched" => (5.2e6, 90.0),
        "moon_orbit" => (1.2e5, 22.0),
        "moon_air" => (4.0e3, 12.0),
        "moon_low" => (120.0, 10.0),
        "moon_walk" => (1.7, 6.0),
        _ => return None,
    })
}

impl Moon {
    pub fn new(world: &mut World, name: &str) -> EngineResult<Self> {
        let land = match name {
            "ice" => AirlessGlobe::ice(2),
            "scorched" => AirlessGlobe::scorched(6),
            _ => AirlessGlobe::moon(7),
        };
        let (high, down) = height(name).unwrap_or((1.0e4, 20.0));
        world.set_globe(Some(Globe::new(land.clone())))?;
        let ground = land.ground(world)?;
        let home = Chart::new(land.radius_m(), DVec3::new(-0.2, 0.5, 0.9), 40.0);
        let moon = Self {
            land,
            ground,
            home,
            high,
            down,
        };
        // The morning sun, low over the ground when one stands on it.
        let low = if high > 1.0e6 { 0.55 } else { 0.27 };
        let sun = DVec3::new(0.9, low, 0.35).normalize();
        // Bright ice needs less of it than dark dust.
        let light = if name == "ice" { 1.3 } else { 3.2 };
        let sky = SpaceSky::new(scattered_stars(3, 30_000, None));
        let sun = (DQuat::IDENTITY * sun).as_vec3();
        world.set_space_sky(Some(sky.sun(SkySun::new(sun, 5800.0).light(light))))?;
        world.set_shadows(Some(ShadowSettings::default()));
        Ok(moon)
    }

    /// Every frame.
    pub fn look(&mut self, world: &mut World, first: bool) -> EngineResult<()> {
        let below = self.home.direction(0.0, 0.0);
        let floor = self.land.height(below, 0.0);
        let eye = below * (self.land.radius_m() + floor + self.high);
        let now = self.ground.follow(world, eye)?;
        if self.down > 80.0 {
            world.look_at_up(now.eye, now.eye - Vec3::Y * 100.0, Vec3::Z);
        } else {
            world.look_first_person(now.eye, 0.0, -self.down);
        }
        if first {
            if self.ground.is_laid() {
                world.prepare_stream(60.0);
            }
            world.prepare_globe();
        }
        world.check(
            "the eye stays above the moon",
            world.globe_altitude().unwrap_or(0.0) > 0.0,
        );
        Ok(())
    }
}
