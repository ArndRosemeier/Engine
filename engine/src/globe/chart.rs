use super::cube::upright;
use super::GlobePlace;
use glam::{DQuat, DVec3, Vec3};

/// A flat map of a planet round one place, in metres: what everything that
/// is flat (streamed land, physics, towns) works on while the eye is near
/// the ground.
///
/// The map's `x` and `z` are metres along the ground from `anchor`, `y` is
/// metres above the planet's radius. It is the same as the planet's own
/// ground to a centimetre 12 km from the anchor and to a third of a metre at
/// 40 km, as long as the land is drawn bent: [`Chart::curve`]. At heading 0
/// `+Z` is north and `+X` west; a heading turns `+Z` towards `+X`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chart {
    radius: f64,
    /// Turns the planet's own axes to the map's.
    turn: DQuat,
}

impl Chart {
    /// A map round the place under `direction` (from the planet's middle, on
    /// its own turning axes: +Y is the north pole).
    pub fn new(radius_m: f64, direction: DVec3, heading_deg: f64) -> Self {
        let up = direction.normalize();
        // On a pole north is anywhere: -Z keeps the turn steady there.
        let pole = if up.y.abs() > 1.0 - 1e-12 {
            DVec3::NEG_Z * up.y.signum()
        } else {
            DVec3::Y
        };
        let north = upright(up, pole);
        Self {
            radius: radius_m,
            turn: DQuat::from_rotation_y(-heading_deg.to_radians()) * north,
        }
    }

    /// A map round another place whose +Z goes on the way this one's runs
    /// there.
    pub fn carried_to(&self, direction: DVec3) -> Self {
        let here = self.turn * direction.normalize();
        let level = DQuat::from_rotation_arc(here, DVec3::Y);
        Self {
            radius: self.radius,
            turn: (level * self.turn).normalize(),
        }
    }

    /// Radius of the planet, metres.
    pub fn radius_m(&self) -> f64 {
        self.radius
    }

    /// Where the map was anchored, from the planet's middle.
    pub fn anchor(&self) -> DVec3 {
        self.turn.conjugate() * DVec3::Y
    }

    /// The direction from the planet's middle of a place on the map.
    pub fn direction(&self, x: f64, z: f64) -> DVec3 {
        self.turn.conjugate() * self.up_at(x, z)
    }

    /// Straight up at a place on the map, on the map's axes.
    fn up_at(&self, x: f64, z: f64) -> DVec3 {
        let far = DVec3::new(x, 0.0, z);
        let m = far.length();
        if m < 1e-9 {
            return DVec3::Y;
        }
        let angle = m / self.radius;
        DVec3::Y * angle.cos() + far / m * angle.sin()
    }

    /// A place on the map as a place on the planet, metres from its middle.
    pub fn to_planet(&self, p: DVec3) -> DVec3 {
        self.direction(p.x, p.z) * (self.radius + p.y)
    }

    /// A place on the planet (metres from its middle) on the map.
    pub fn from_planet(&self, p: DVec3) -> DVec3 {
        let far = p.length();
        let d = self.turn * (p / far);
        let flat = DVec3::new(d.x, 0.0, d.z);
        let side = flat.length();
        let out = if side < 1e-15 {
            DVec3::ZERO
        } else {
            flat / side * (side.atan2(d.y) * self.radius)
        };
        out + DVec3::Y * (far - self.radius)
    }

    /// How directions turn from the map's axes at `p` to the planet's own.
    pub fn turn_at(&self, p: DVec3) -> DQuat {
        self.turn.conjugate() * DQuat::from_rotation_arc(DVec3::Y, self.up_at(p.x, p.z))
    }

    /// Where the planet is, seen on the map from `eye`: what
    /// [`crate::world::World::place_globe`] takes while the game is on it.
    /// Ask again each frame: the map is flat and the planet is not, so it
    /// rolls along under the eye.
    pub fn place(&self, eye: Vec3) -> GlobePlace {
        let eye = eye.as_dvec3();
        GlobePlace {
            middle: DVec3::new(eye.x, -self.radius, eye.z),
            turn: self.turn_at(eye).conjugate(),
        }
    }

    /// How the land on the map is bent
    /// ([`crate::world::World::set_land_curve`]).
    pub fn curve(&self) -> crate::land_curve::LandCurve {
        crate::land_curve::LandCurve::planet(self.radius as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const R: f64 = 6_371_000.0;

    #[test]
    fn a_map_goes_to_the_planet_and_back() {
        for d in [DVec3::new(0.2, 0.9, -0.5), DVec3::Y, DVec3::NEG_Y] {
            let c = Chart::new(R, d, 30.0);
            assert!((c.anchor() - d.normalize()).length() < 1e-14);
            for p in [
                DVec3::new(0.0, 3.0, 0.0),
                DVec3::new(12_000.0, 800.0, -9_000.0),
            ] {
                assert!((c.from_planet(c.to_planet(p)) - p).length() < 1e-5);
            }
        }
    }

    #[test]
    fn north_lies_ahead_west_to_the_left_and_a_heading_turns_toward_it() {
        let d = DVec3::new(1.0, 0.3, 0.0);
        let c = Chart::new(R, d, 0.0);
        assert!(c.direction(0.0, 1000.0).y > c.anchor().y);
        // East is where the planet turns to: pole x up.
        let east = DVec3::Y.cross(c.anchor());
        assert!(c.direction(1000.0, 0.0).dot(east) < 0.0);
        let turned = Chart::new(R, d, 90.0);
        assert!(turned.direction(0.0, 1000.0).dot(east) < 0.0);
    }

    #[test]
    fn a_map_carried_on_looks_the_same_way() {
        let c = Chart::new(R, DVec3::new(0.4, 0.5, 0.6), 75.0);
        let there = c.direction(21_000.0, -12_000.0);
        let next = c.carried_to(there);
        assert!((next.anchor() - there).length() < 1e-12);
        // Ahead on the old map is ahead on the new one.
        let ahead = c.direction(21_000.0, -11_000.0) * R;
        let on_next = next.from_planet(ahead);
        assert!(
            (on_next - DVec3::new(0.0, 0.0, 1000.0)).length() < 0.1,
            "{on_next}"
        );
    }

    /// The flat map, bent as the land is drawn, lies on the planet.
    #[test]
    fn bent_land_lies_on_the_planet_round_the_eye() {
        let c = Chart::new(R, DVec3::new(0.4, 0.5, 0.6), 200.0);
        let eye = Vec3::new(3000.0, 400.0, -2000.0);
        let place = c.place(eye);
        for p in [
            Vec3::new(9000.0, 120.0, 4000.0),
            Vec3::new(3000.0, 5.0, -1990.0),
        ] {
            let drawn = c.curve().bend(eye, p);
            let real = place.to_world(c.to_planet(p.as_dvec3())).as_vec3();
            assert!((drawn - real).length() < 0.6, "{drawn} {real}");
        }
    }
}
