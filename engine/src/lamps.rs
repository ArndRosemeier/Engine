//! Lamps: point lights and spotlights placed in the world (fires, street
//! lamps, lanterns, torches on walls, headlights), with optional shadows.
//!
//! ```ignore
//! let fire = world.add_lamp(
//!     Lamp::point((4.0, 1.0, 2.0), rgb(255, 150, 70), 6.0, 12.0).shadows(true).flicker(0.4),
//! );
//! world.set_lamp_position(fire, (4.0, 1.2, 2.0))?; // carry it around
//! ```
//!
//! Hundreds of lamps are fine: each pixel only looks at the lamps whose reach
//! covers it. Shadows cost a little more, so only the lamps that ask for them
//! and matter most this frame (bright and near the camera) get them; see
//! [`crate::world::World::set_lamp_shadow_budget`].

use crate::color::Color;
use crate::error::{EngineError, EngineResult};
use crate::rooms::Room;
use crate::world::EntityId;
use glam::Vec3;

/// A sphere round a lamp's carrier's body (centre, radius in metres): the
/// part of the world a lamp that lights its carrier evenly
/// ([`Lamp::even_on_carrier`]) lights that way.
pub(crate) type BodySphere = (Vec3, f32);

/// Most lamps that can have shadows in one frame.
pub const MAX_SHADOW_LAMPS: usize = 8;

/// Handle to a lamp from [`crate::world::World::add_lamp`].
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[serde(transparent)]
pub struct LampId(pub(crate) u32);

/// Which way a lamp shines.
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub enum LampShape {
    /// Every direction: bulbs, fires, lanterns.
    Point,
    /// A cone: spotlights, headlights, flashlights. `angle_deg` is the full
    /// opening angle; `softness` (0..1) how much of it fades out at the rim.
    Spot {
        direction: Vec3,
        angle_deg: f32,
        softness: f32,
    },
}

/// A light placed in the world.
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct Lamp {
    pub position: Vec3,
    pub color: Color,
    /// Brightness one metre away, on the same scale as the sun's brightness
    /// (a midday sun is about 3; a camp fire 4 to 8, a street lamp 10 to 20).
    pub intensity: f32,
    /// Metres at which the light has faded to nothing. Smaller is cheaper.
    pub range: f32,
    pub shape: LampShape,
    /// Cast shadows (walls, trees, people block it). Costs a few draws per
    /// frame per lamp, so leave it off for small decorative lights.
    pub shadows: bool,
    /// 0 steady, 1 wildly flickering, like a fire in the wind.
    pub flicker: f32,
    /// A character whose own body does not block this lamp: whoever
    /// carries it (a lantern on a belt, a torch in a hand). Without it a
    /// lamp held close to a body throws that body's shadow over half the
    /// world. A lamp ridden on an animated character with
    /// [`crate::world::World::attach_lamp_to_bone`] or `attach_lamp`
    /// ignores its carrier by itself. Only the animated body is left out;
    /// everything else (walls, trees, other people) still blocks the light.
    #[keep(anew)]
    pub shadow_ignore: Option<EntityId>,
    /// Light its carrier evenly ([`Lamp::even_on_carrier`]).
    pub even_on_carrier: bool,
    /// The room whose walls hold this lamp's light, looked up for the frame
    /// from [`crate::world::World::set_lamp_room`] ([`Room::walled`]), and
    /// how much of what would fall outside they hold: 1 all, 0 none.
    pub(crate) walls: Option<(Room, f32)>,
}

/// The faint light a place under the land holds and the mist in its air
/// (`World::set_under_land_light`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnderLandLight {
    /// The colour of the light that comes from everywhere at once.
    pub fill: Color,
    /// How strong it is, on the scale of a lamp's intensity at a metre:
    /// 0.02 leaves a hall dark but readable, 0.1 is a dusk.
    pub strength: f32,
    /// The colour of the mist, what a far wall fades into.
    pub mist: Color,
    /// How bright the mist is where it is thick.
    pub mist_strength: f32,
    /// How much of the view a metre of mist takes away (0 none, 0.02 half a
    /// wall at 35 m).
    pub mist_per_m: f32,
}

impl UnderLandLight {
    pub(crate) fn fill_rgb(&self) -> Vec3 {
        Vec3::new(self.fill.r, self.fill.g, self.fill.b) * self.strength
    }

    pub(crate) fn mist_rgb(&self) -> Vec3 {
        Vec3::new(self.mist.r, self.mist.g, self.mist.b) * self.mist_strength
    }

    pub fn validate(&self) -> EngineResult<()> {
        let sound = |v: f32, most: f32| v.is_finite() && (0.0..=most).contains(&v);
        if sound(self.strength, 10.0)
            && sound(self.mist_strength, 10.0)
            && sound(self.mist_per_m, 1.0)
        {
            return Ok(());
        }
        Err(EngineError::InvalidValue(format!(
            "under-land light: strength {} and mist strength {} must be within 0..=10, mist per metre {} within 0..=1",
            self.strength, self.mist_strength, self.mist_per_m
        )))
    }
}

/// A floor that glows: a lake of lava, a sea of light. It lights what stands
/// in and over it from below, softly and without a lamp
/// (`World::set_floor_glow`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloorGlow {
    /// The middle of the floor, at its height.
    pub center: Vec3,
    /// How far it reaches from there, metres.
    pub radius_m: f32,
    pub color: Color,
    /// How bright a white thing facing straight down on it is, on the scale
    /// of the sun's brightness (a midday sun is about 3).
    pub strength: f32,
    /// Over how many metres upward the light falls to a third.
    pub rise_m: f32,
    /// How much of the light a metre of the air over it scatters to the eye,
    /// its glowing haze: 0 none, 0.002 a glow over some hundred metres.
    pub air_per_m: f32,
}

impl FloorGlow {
    pub(crate) fn rgb(&self) -> Vec3 {
        Vec3::new(self.color.r, self.color.g, self.color.b) * self.strength
    }

    pub fn validate(&self) -> EngineResult<()> {
        let sound = |v: f32, least: f32, most: f32| (least..=most).contains(&v);
        if self.center.is_finite()
            && sound(self.radius_m, 0.0, 100_000.0)
            && sound(self.strength, 0.0, 100.0)
            && sound(self.rise_m, 0.1, 10_000.0)
            && sound(self.air_per_m, 0.0, 1.0)
        {
            return Ok(());
        }
        Err(EngineError::InvalidValue(format!(
            "floor glow: radius {} must be within 0..=100000, strength {} within 0..=100, rise {} within 0.1..=10000, air {} within 0..=1, at a finite place",
            self.radius_m, self.strength, self.rise_m, self.air_per_m
        )))
    }
}

impl Lamp {
    /// A light shining in every direction.
    pub fn point(position: impl Into<Vec3>, color: Color, intensity: f32, range: f32) -> Self {
        Self {
            position: position.into(),
            color,
            intensity,
            range,
            shape: LampShape::Point,
            shadows: false,
            flicker: 0.0,
            shadow_ignore: None,
            even_on_carrier: false,
            walls: None,
        }
    }

    /// A cone of light along `direction`, `angle_deg` wide.
    pub fn spot(
        position: impl Into<Vec3>,
        direction: impl Into<Vec3>,
        angle_deg: f32,
        color: Color,
        intensity: f32,
        range: f32,
    ) -> Self {
        Self {
            shape: LampShape::Spot {
                direction: direction.into(),
                angle_deg,
                softness: 0.3,
            },
            ..Self::point(position, color, intensity, range)
        }
    }

    /// A camp fire: warm, flickering, casting shadows.
    pub fn fire(position: impl Into<Vec3>) -> Self {
        Self::point(position, Color::rgb(255, 147, 64), 6.0, 14.0)
            .shadows(true)
            .flicker(0.45)
    }

    /// A street lamp's bulb: a bright warm white with a long reach.
    pub fn street_lamp(position: impl Into<Vec3>) -> Self {
        Self::point(position, Color::rgb(255, 214, 170), 14.0, 18.0).shadows(true)
    }

    pub fn shadows(mut self, on: bool) -> Self {
        self.shadows = on;
        self
    }

    /// Carried by `body`: its own body does not shadow the light (see
    /// [`Lamp::shadow_ignore`]).
    pub fn carried_by(mut self, body: EntityId) -> Self {
        self.shadow_ignore = Some(body);
        self
    }

    /// Light its carrier evenly: a point lamp carried close to a body (a
    /// lantern on a belt, a torch in a hand) lights that body and what it
    /// wears all over at one strength, as a soft glow, with no lit and dark
    /// sides and no shadows. Strictly the light reaches only the side facing
    /// it, but a hero lit in patches that swing with every step is
    /// distracting. The world round the bearer is lit as before, shadows
    /// included. The carrier is [`Lamp::shadow_ignore`] or the character the
    /// lamp rides on; only animated characters' surfaces take the even light.
    pub fn even_on_carrier(mut self) -> Self {
        self.even_on_carrier = true;
        self
    }

    pub fn flicker(mut self, amount: f32) -> Self {
        self.flicker = amount;
        self
    }

    pub fn intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }

    pub fn range(mut self, range: f32) -> Self {
        self.range = range;
        self
    }

    pub fn validate(&self) -> EngineResult<()> {
        let bad = |what: &str| Err(EngineError::InvalidValue(format!("lamp {what}")));
        if !self.position.is_finite() {
            return bad("position must be finite");
        }
        if !self.intensity.is_finite() || self.intensity < 0.0 {
            return bad("intensity must be finite and >= 0");
        }
        if !self.range.is_finite() || !(0.1..=1000.0).contains(&self.range) {
            return bad("range must be in 0.1..=1000 metres");
        }
        if !self.flicker.is_finite() || !(0.0..=1.0).contains(&self.flicker) {
            return bad("flicker must be in 0..=1");
        }
        if let LampShape::Spot {
            direction,
            angle_deg,
            softness,
        } = self.shape
        {
            if !direction.is_finite() || direction.length_squared() < 1e-12 {
                return bad("spot direction must be a non-zero vector");
            }
            if !angle_deg.is_finite() || !(1.0..=170.0).contains(&angle_deg) {
                return bad("spot angle must be in 1..=170 degrees");
            }
            if !softness.is_finite() || !(0.0..=1.0).contains(&softness) {
                return bad("spot softness must be in 0..=1");
            }
        }
        Ok(())
    }

    /// Brightness this frame, with flicker applied (`time` in seconds, `seed`
    /// keeps neighbouring fires out of step).
    pub(crate) fn intensity_at(&self, time: f32, seed: u32) -> f32 {
        if self.flicker <= 0.0 {
            return self.intensity;
        }
        let s = seed as f32 * 1.618;
        // A few incommensurate waves read as a fire, not a strobe.
        let wave = (time * 7.3 + s).sin() * 0.45
            + (time * 13.1 + s * 2.3).sin() * 0.3
            + (time * 23.7 + s * 0.7).sin() * 0.25;
        self.intensity * (1.0 - self.flicker * 0.35 * (1.0 - wave))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_are_valid_and_flicker_stays_positive() {
        for lamp in [
            Lamp::fire(Vec3::ZERO),
            Lamp::street_lamp(Vec3::Y * 5.0),
            Lamp::spot(Vec3::ZERO, -Vec3::Y, 40.0, Color::WHITE, 10.0, 20.0),
        ] {
            lamp.validate().unwrap();
            for i in 0..200 {
                let v = lamp.intensity_at(i as f32 * 0.037, 3);
                assert!(v > 0.0 && v <= lamp.intensity * 1.01, "{v}");
            }
        }
        assert!(Lamp::point(Vec3::ZERO, Color::WHITE, 1.0, 0.0)
            .validate()
            .is_err());
    }
}
