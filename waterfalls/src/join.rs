//! Match both ends of a waterfall to the still-water pass. A shelf may be
//! the receiving pool for one set of streams and feed another.
use super::*;
use engine::ease::ease as ramp;
use geometry::{flute, phase, APPROACH, RUNOUT};

struct Join {
    fall: Waterfall,
    across: Vec2,
    origin: Vec2,
    phase: f32,
}

impl Join {
    fn new(fall: Waterfall) -> EngineResult<Self> {
        let fall = fall.checked()?;
        Ok(Self {
            across: -fall.direction.perp(),
            origin: Vec2::new(fall.lip.x, fall.lip.z),
            phase: phase(fall.seed),
            fall,
        })
    }

    fn approach(&self, p: Vec2) -> (Vec2, f32, f32) {
        let s = self.fall;
        let d = p - self.origin;
        let upstream = -d.dot(s.direction) / geometry::reach(s);
        let x = d.dot(self.across);
        let bank = ramp((s.width * 0.5 - x.abs()) / 0.8);
        if !(0.0..=APPROACH + 3.).contains(&upstream) || bank == 0. {
            return (Vec2::ZERO, 0., 0.);
        }
        let rib = flute(x + self.phase);
        // Let individual currents reach the bend at slightly different
        // distances. Keep full coverage at the last metre of the pool.
        let reach = APPROACH - 1. + rib * 0.85;
        let blend = bank * ramp((reach - upstream) / (reach - 1.25));
        let pull = bank * ramp((reach + 2. - upstream) / (reach + 0.5));
        (s.direction * (s.speed * (1. + rib * 0.115)), pull, blend)
    }

    fn landing(&self, p: Vec2) -> f32 {
        let s = self.fall;
        let d = p - self.origin;
        let x = d.dot(self.across) / 1.08;
        let run = s.speed * s.duration();
        let along = d.dot(s.direction) - run;
        let back = (-along / run).clamp(0., 1.);
        let extra = back * geometry::return_spread(s) / 1.08;
        let bank = ramp((s.width * 0.5 + extra - x.abs()) / (1.2 + back));
        let runout = RUNOUT * geometry::reach(s);
        if bank == 0. || along < -run - 0.05 || along > runout + run * 0.115 + 0.65 {
            return 0.;
        }
        // Follow each column's actual contact, including the scalloped lip.
        let rib = flute(x + self.phase);
        let offset = along - rib * (run * 0.115 + (s.width * 0.032).min(0.65));
        bank * ramp((runout - offset) / runout)
    }
}

impl Waterfall {
    /// Bake currents, foam and visual transitions once per pool. Supply the
    /// falls that land in it, the falls that leave it, and its normal current.
    /// Upstream water should end within one metre of the spill.
    pub fn join_pool(
        pool: StillWater,
        incoming: &[Self],
        outgoing: &[Self],
        current: impl Fn(Vec2) -> (Vec2, f32),
    ) -> EngineResult<StillWater> {
        let mut wakes = Vec::new();
        for &s in incoming {
            wakes.push((Join::new(s)?, s.plunge_flow(&pool)?));
        }
        if outgoing.iter().any(|s| !s.ends.pool_above) {
            return Err(EngineError::InvalidValue(
                "a waterfall that leaves a pool needs Ends::pool_above".into(),
            ));
        }
        let outlets = outgoing
            .iter()
            .copied()
            .map(Join::new)
            .collect::<EngineResult<Vec<_>>>()?;
        pool.with_surface_overlay(|p| {
            let (mut velocity, mut foam) = current(p);
            let mut weight = 0_f32;
            for (join, wake) in &wakes {
                let (jet, f) = wake(p);
                velocity = velocity.lerp(jet, f);
                foam = foam.max(f);
                weight = weight.max(join.landing(p));
            }
            for join in &outlets {
                let (jet, pull, blend) = join.approach(p);
                velocity = velocity.lerp(jet, pull);
                // The pool shader already adds whitewater at high speed.
                // Hand authored foam to the sheet as the flow accelerates,
                // or the two sources form a stationary white band.
                foam *= 1. - pull;
                weight = weight.max(blend);
            }
            (velocity, foam, weight)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn both_joins_follow_the_rotated_mesh_and_leave_the_banks_alone() {
        for direction in [Vec2::Y, Vec2::NEG_Y, Vec2::new(-3., 4.)] {
            let join = Join::new(Waterfall {
                lip: Vec3::new(380., 35., -27.),
                direction,
                width: 21.,
                drop_m: 35.,
                speed: 5.2,
                seed: 300,
                ends: Ends::POOLS,
            })
            .unwrap();
            let s = join.fall;
            let turn = Place::at(s.lip.x, s.lip.y, s.lip.z)
                .unwrap()
                .yaw_deg(flat::yaw_of(s.direction))
                .unwrap()
                .to_matrix();
            let point = |x, z| {
                let v = turn.transform_point3(Vec3::new(x, 0., z));
                Vec2::new(v.x, v.z)
            };
            for x in [-8., -3., 0., 4., 8.] {
                let rib = flute(x + join.phase);
                let speed = s.speed * (1. + rib * 0.115);
                let (flow, pull, blend) = join.approach(point(x, -1.));
                assert!(flow.distance(s.direction * speed) < 0.001);
                assert!(pull > 0.999 && blend > 0.999);
                assert_eq!(join.approach(point(x, -APPROACH)).2, 0.);
                let landing = speed * s.duration() + rib * 0.65;
                assert!(join.landing(point(x * 1.08, landing)) > 0.999);
                assert!(join.landing(point(x * 1.08, 0.)) > 0.999);
                assert_eq!(join.landing(point(x * 1.08, -1.)), 0.);
                assert!(join.landing(point(x * 1.08, landing + RUNOUT)) < 0.001);
            }
            assert_eq!(join.approach(point(13., -1.)).2, 0.);
            assert_eq!(join.landing(point(13., s.speed * s.duration())), 0.);
            // Side views see the bank behind the arc through the curtain.
            assert!(join.landing(point(13., 0.)) > 0.99);
            assert_eq!(join.landing(point(18., 0.)), 0.);
        }
    }
}
