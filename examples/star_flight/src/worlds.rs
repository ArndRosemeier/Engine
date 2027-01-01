//! A solar system of this example's own: a yellow sun, a living world with
//! its moon, and far out a ringed giant with a moon of ice.
use engine::prelude::*;
use engine::star_system::AU;

/// The bodies one can fly to, in the order of the keys 1 to 4.
pub struct Worlds {
    pub system: StarSystem,
    pub goals: [BodyKey; 4],
}

impl Worlds {
    pub fn tarn(&self) -> BodyKey {
        self.goals[0]
    }
    pub fn flint(&self) -> BodyKey {
        self.goals[1]
    }
    pub fn halcyon(&self) -> BodyKey {
        self.goals[2]
    }
}

fn look(face: PlanetFace) -> Planet {
    Planet::new(DVec3::ZERO, 1.0, face)
}

pub fn worlds() -> EngineResult<Worlds> {
    let mut system = StarSystem::new();
    let sun =
        system.add(SpaceBody::star("Ember", 7.3e8, 260.0).sun(SkySun::new(Vec3::Y, 5600.0)))?;
    let tarn = system.add(
        SpaceBody::rock("Tarn", 6.2e6, 9.6)
            .orbits(sun, Orbit::circle(AU).eccentricity(0.03).start_deg(200.0))
            .day(81_000.0)
            .tilt_deg(19.0, 40.0)
            .air_top(8.0e4)
            .planet(look(PlanetFace::living(11).cities(0.7)).air(PlanetAir::default())),
    )?;
    let flint = system.add(
        SpaceBody::rock("Flint", 1.9e6, 1.9)
            .orbits(
                tarn,
                Orbit::circle(2.6e8).leaning(6.0, 20.0).start_deg(96.0),
            )
            .locked()
            .planet(look(PlanetFace::barren(21))),
    )?;
    let rings = PlanetRings::new(1.35, 2.4, rgb(186, 164, 138)).density(0.9);
    let halcyon = system.add(
        SpaceBody::gas("Halcyon", 6.6e7, 21.0)
            .orbits(
                sun,
                Orbit::circle(6.1 * AU).leaning(1.5, 80.0).start_deg(262.0),
            )
            .day(37_000.0)
            .tilt_deg(21.0, 300.0)
            .air_top(3.0e5)
            .planet(look(PlanetFace::gas(9)).rings(rings).air(PlanetAir {
                color: Vec3::new(0.42, 0.52, 0.72),
                density: 0.30,
                height: 0.012,
            })),
    )?;
    let mere = system.add(
        SpaceBody::rock("Mere", 2.3e6, 1.4)
            .orbits(
                halcyon,
                Orbit::circle(4.4e8).over_equator().start_deg(140.0),
            )
            .locked()
            .planet(look(PlanetFace::frozen(6))),
    )?;
    Ok(Worlds {
        system,
        goals: [tarn, flint, halcyon, mere],
    })
}
