//! One survey controls the terrain cuts, the upstream shelves, the curtains
//! and the downstream pools. Water flows towards -Z, against the list order.
use engine::{architecture::FloorIndex, prelude::*};
use engine_waterfalls::{PreparedFall, Waterfall, WaterfallMaterial};

const LOW_WATER: f32 = -52.;
pub const MOUTH: i32 = -464;
pub const SOURCE: i32 = 684;

#[derive(Clone, Copy)]
pub struct Ledge {
    pub z: f32,
    pub rise: f32,
    pub width: f32,
    speed: f32,
    seed: u32,
    // Centre of a stone tooth measured from the channel centre.
    pub divide: Option<f32>,
}

pub const LEDGES: [Ledge; 4] = [
    Ledge {
        z: 64.,
        rise: 35.,
        width: 43.,
        speed: 5.2,
        seed: 754,
        divide: Some(6.),
    },
    Ledge {
        z: 168.,
        rise: 12.,
        width: 31.,
        speed: 3.8,
        seed: 447,
        divide: None,
    },
    Ledge {
        z: 198.,
        rise: 9.,
        width: 18.,
        speed: 3.2,
        seed: 300,
        divide: None,
    },
    Ledge {
        z: 316.,
        rise: 16.,
        width: 36.,
        speed: 4.3,
        seed: 970,
        divide: Some(-7.),
    },
];

pub fn center(z: f32) -> f32 {
    14. * (z * 0.029).sin()
}

pub fn level(z: f32) -> f32 {
    LEDGES
        .iter()
        .filter(|l| z >= l.z)
        .fold(LOW_WATER, |h, l| h + l.rise)
}

impl Ledge {
    pub fn streams(self) -> impl Iterator<Item = Waterfall> {
        let w = self.width * 0.5;
        let intervals = match self.divide {
            Some(x) => [Some((-w, x - 1.8)), Some((x + 1.8, w))],
            None => [Some((-w, w)), None],
        };
        intervals
            .into_iter()
            .flatten()
            .enumerate()
            .map(move |(i, (a, b))| Waterfall {
                lip: Vec3::new(center(self.z) + 0.5 * (a + b), level(self.z), self.z),
                direction: Vec2::NEG_Y,
                width: b - a,
                speed: self.speed * if i == 0 { 1. } else { 0.72 },
                seed: self.seed + i as u32,
                drop_m: self.rise,
            })
    }
}

pub struct River {
    pools: Vec<StillWater>,
    falls: Vec<PreparedFall>,
}

impl River {
    pub fn prepare(floor: &FloorIndex) -> EngineResult<Self> {
        let mut pools = Vec::new();
        let mut falls = Vec::new();
        let mut start = MOUTH as f32;
        // A separate pool at each elevation. Stop one metre short of the
        // next drop so the upstream return of the curtain overlaps the pool.
        for inlet in LEDGES.iter().copied().map(Some).chain([None]) {
            let end = inlet.map_or(SOURCE as f32, |l| l.z);
            let y = level(start);
            let mid = 0.5 * (start + end);
            let pool = StillWater::fill(
                y,
                Vec2::new(-56., start),
                Vec2::new(56., end),
                1.,
                |x, z| floor.height_at(x, z, -100., 300.),
            )?
            .joined_to(Vec2::new(center(mid), mid));
            let streams = inlet.into_iter().flat_map(Ledge::streams);
            let mut wakes = Vec::new();
            for s in streams {
                wakes.push(s.plunge_flow(&pool)?);
                falls.push(s.prepare()?);
            }
            pools.push(pool.with_surface_flow(|p| {
                let approach = if start > MOUTH as f32 {
                    (1. - (p.y - start) / 16.).max(0.)
                } else {
                    0.
                };
                let tangent = Vec2::new(center(p.y - 0.5) - center(p.y + 0.5), -1.);
                let mut velocity = tangent * (0.73 + 1.48 * approach);
                let mut foam = approach * approach * 0.55;
                for wake in &wakes {
                    let (jet, aeration) = wake(p);
                    velocity = velocity.lerp(jet, aeration);
                    foam = foam.max(aeration);
                }
                (velocity, foam)
            })?);
            start = end + 1.;
        }
        Ok(Self { pools, falls })
    }

    pub fn install(self, world: &mut World) -> EngineResult<()> {
        let material = WaterfallMaterial::register(world)?;
        let count = self.falls.len();
        let before = (world.particles_mut().running(), world.fx_volumes().len());
        for pool in self.pools {
            world.add_still_water(pool)?;
        }
        for fall in self.falls {
            // These live as long as this one-scene example's World.
            let _active = material.install(world, fall)?;
        }
        let spray = world.particles_mut().running() - before.0;
        world.check(
            "spray and mist at every landing",
            spray == 2 * count && world.fx_volumes().len() == before.1 + 2 * count,
        );
        world.report("waterfall curtains", count);
        Ok(())
    }
}
