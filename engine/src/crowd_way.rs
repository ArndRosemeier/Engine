//! How somebody of a crowd makes way for the player: they step round them
//! beside the place the game gives them, and come back to it afterwards.
//! [`crate::world::World::set_crowds_make_way`] turns it on.

use crate::ease::ease;
use glam::Vec3;

/// The middles of two people who pass each other are this far apart.
const PASSING_M: f32 = 0.9;
/// Nobody walks closer to the player than this.
const CLOSEST_M: f32 = 0.72;
/// How far a body keeps the player off, its radius.
pub(crate) const BODY_M: f32 = 0.28;
/// How quickly a step aside begins and ends (1/s).
const QUICK: f32 = 5.5;
/// The fastest step aside, and the fastest way back (m/s).
const FASTEST_MPS: f32 = 1.5;
/// How fast somebody feels their way round a player who stands close (m/s).
const SIDLE_MPS: f32 = 0.5;
/// Somebody further off their place than this is put back on it.
const LOST_M: f32 = 25.0;

/// Whom a crowd makes way for, this frame.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Passing {
    pub feet: Vec3,
    pub velocity: Vec3,
}

/// What the game asked of an agent, and how far off it they are.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Way {
    /// The place the game gave last.
    pub given: Vec3,
    /// From there to where they are.
    pub aside: Vec3,
    /// How fast that changes, in m/s.
    going: Vec3,
    /// The side they have chosen (1 their right, -1 their left, 0 none: there
    /// is no room), while the player is in reach.
    side: Option<f32>,
}

/// An agent's walk as the game has it this frame.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Walk {
    pub at: Vec3,
    pub ahead: Vec3,
    pub up: Vec3,
    pub speed: f32,
}

impl Way {
    pub fn at(given: Vec3) -> Self {
        Self {
            given,
            ..Self::default()
        }
    }

    /// A frame on. `room(offset)`: where the ground is for somebody who steps
    /// that far off their place, or `None` when something is in the way.
    /// Returns how fast they really go.
    pub fn step(
        &mut self,
        walk: Walk,
        player: Option<Passing>,
        dt: f32,
        mut room: impl FnMut(Vec3) -> Option<Vec3>,
    ) -> f32 {
        let moved = walk.at - self.given;
        self.given = walk.at;
        if dt <= 0.0 {
            return walk.speed;
        }
        // The game put them elsewhere (a new map under everything, say): they
        // go along as they stand.
        let put = moved.length() > 0.5 + walk.speed * dt * 3.0;
        let was = if put { walk.at } else { walk.at - moved } + self.aside;
        // Somebody who rests stays where they are.
        if walk.speed <= 0.05 {
            self.going = Vec3::ZERO;
            return 0.0;
        }
        let right = walk.ahead.cross(walk.up).normalize_or_zero();
        let mut to = Vec3::ZERO;
        let mut near = None;
        if let Some(p) = player {
            let off = p.feet - walk.at;
            let (along, across) = (off.dot(walk.ahead), off.dot(right));
            // How fast the two come together along the walk.
            let closing = (walk.speed - p.velocity.dot(walk.ahead)) * along.signum();
            let reach = (1.6 + closing.max(0.0) * 0.7).min(5.5);
            if off.dot(walk.up).abs() < 1.5 && off.length() < 8.0 {
                near = Some(p.feet);
                if along.abs() < reach && across.abs() < PASSING_M + 0.3 {
                    let past = |side: f32| right * (across + side * PASSING_M);
                    let side = *self.side.get_or_insert_with(|| {
                        let first = if across > 0.05 { -1.0 } else { 1.0 };
                        let free = [first, -first]
                            .into_iter()
                            .find(|s| room(past(*s)).is_some());
                        free.unwrap_or(0.0)
                    });
                    // Not across their own way to the other side of it.
                    if side != 0.0 && (across + side * PASSING_M) * side > 0.0 {
                        to = past(side);
                        // The ground there, while it is one they can step on.
                        to += walk.up * room(to).map_or(0.0, |ground| ground.dot(walk.up));
                    }
                } else if along.abs() > reach + 0.5 {
                    self.side = None;
                }
            } else {
                self.side = None;
            }
        } else {
            self.side = None;
        }
        if to == Vec3::ZERO && self.aside == Vec3::ZERO && near.is_none() {
            return walk.speed;
        }
        // A critically damped spring: it sets off and arrives softly.
        let dt = dt.min(0.05);
        self.going += ((to - self.aside) * QUICK - self.going * 2.0) * QUICK * dt;
        self.going = self.going.clamp_length_max(FASTEST_MPS);
        self.aside += self.going * dt;
        // Whatever the way: round the player, never into them.
        if let Some(player) = near {
            let flat = |v: Vec3| v - walk.up * v.dot(walk.up);
            let from = flat(walk.at + self.aside - player);
            let before = flat(was - player);
            if from.length() < CLOSEST_M && from.length() < before.length() {
                let out = before.normalize_or(-walk.ahead);
                let held = from + out * (before.length().min(CLOSEST_M) - from.dot(out)).max(0.0);
                // Where the player stands right in front, off to their right.
                self.aside += held - from + right * (SIDLE_MPS * dt);
                self.going -= out * self.going.dot(out).min(0.0);
            }
        }
        if self.aside.length() > LOST_M
            || (to == Vec3::ZERO && self.aside.length() < 0.005 && self.going.length() < 0.05)
        {
            (self.aside, self.going) = (Vec3::ZERO, Vec3::ZERO);
            return walk.speed;
        }
        let went = (walk.at + self.aside - was).length() / dt;
        // Softly, so that the steps do not stumble over a frame.
        if put {
            walk.speed
        } else {
            went
        }
    }

    /// How far somebody this far off their place turns to where they go.
    pub fn turned(&self, walk: Walk) -> f32 {
        let right = walk.ahead.cross(walk.up).normalize_or_zero();
        let across = self.going.dot(right);
        let turn = (across / walk.speed.max(0.8)).atan().to_degrees();
        // To the right is the smaller yaw.
        -turn.signum() * ease((turn.abs() / 45.0).min(1.0)) * 35.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    /// Somebody walks along +z past a player who begins at `from` and goes at
    /// `velocity`. Returns the closest they came and how far off they end.
    fn pass(from: Vec3, velocity: Vec3, free: impl Fn(Vec3) -> bool) -> (f32, f32, f32) {
        let mut way = Way::at(Vec3::ZERO);
        let (mut closest, mut fastest) = (f32::MAX, 0.0f32);
        for i in 0..900 {
            let t = i as f32 * DT;
            let walk = Walk {
                at: Vec3::Z * 1.35 * t,
                ahead: Vec3::Z,
                up: Vec3::Y,
                speed: 1.35,
            };
            let feet = from + velocity * t;
            let player = Some(Passing { feet, velocity });
            let speed = way.step(walk, player, DT, |to| free(to).then_some(Vec3::ZERO));
            closest = closest.min((walk.at + way.aside).distance(feet));
            fastest = fastest.max(speed);
        }
        (closest, way.aside.length(), fastest)
    }

    #[test]
    fn somebody_who_walks_goes_round_the_player_and_back_to_their_way() {
        for (from, velocity) in [
            (Vec3::new(0.0, 0.0, 6.0), Vec3::ZERO),
            (Vec3::new(0.1, 0.0, 20.0), Vec3::NEG_Z * 2.2),
            (Vec3::new(-0.2, 0.0, 30.0), Vec3::NEG_Z * 5.5),
            (Vec3::new(0.0, 0.0, -9.0), Vec3::Z * 5.5),
        ] {
            let (closest, off, fastest) = pass(from, velocity, |_| true);
            assert!(closest > 0.6, "{from} {velocity}: {closest} m apart");
            assert_eq!(off, 0.0, "{from} {velocity}: back on their way");
            assert!(fastest < 3.0, "{from} {velocity}: {fastest} m/s");
        }
    }

    #[test]
    fn with_a_wall_on_one_side_they_take_the_other() {
        let (closest, off, _) = pass(Vec3::new(0.0, 0.0, 6.0), Vec3::ZERO, |to| to.x > -0.1);
        assert!(closest > 0.6 && off == 0.0, "{closest} {off}");
        // No room at all: never through the player all the same.
        let (closest, off, _) = pass(Vec3::new(0.0, 0.0, 6.0), Vec3::ZERO, |_| false);
        assert!(closest > 0.6 && off < 1.0, "{closest} {off}");
    }

    #[test]
    fn a_new_map_under_everything_takes_them_along() {
        let mut way = Way::at(Vec3::ZERO);
        way.aside = Vec3::X * 0.4;
        let walk = Walk {
            at: Vec3::splat(5000.0),
            ahead: Vec3::Z,
            up: Vec3::Y,
            speed: 1.35,
        };
        let speed = way.step(walk, None, DT, |_| Some(Vec3::ZERO));
        assert_eq!(speed, 1.35);
        assert!((way.aside.x - 0.4).abs() < 0.05);
    }
}
