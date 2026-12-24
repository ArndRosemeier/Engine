//! Running water: a river that quickens from a pool over a riffle into
//! rapids, and a brook running into it. Nothing is painted on: the bed is
//! the generator's, the current is the simulation's, and the ripples, the
//! standing waves and the threads of foam follow it.
//!
//! Right mouse + move to look, WASD to move, Space/E up, Ctrl/Q down.
//! `RUNNING_WATER_VIEW=riffle|rapids|pool|brook` picks a starting view.
use engine::prelude::*;
use engine::rng::smoothstep;
use engine::stream::{StreamSettings, Tile, WorldGenerator, WorldStream};
use engine::water::WaterBody;

/// Where the river's middle is at `z`, and the brook's at `x`.
fn river_x(z: f32) -> f32 {
    11.0 * (z / 31.0).sin() + 5.0 * (z / 13.0 + 1.0).sin()
}
fn brook_z(x: f32) -> f32 {
    52.0 + 5.0 * ((x - river_x(52.0)) / 9.0).sin()
}

/// One stream at a point: how far its middle is, half its width, how high
/// its water stands and how deep it is.
struct Near {
    off: f32,
    half: f32,
    surface: f32,
    depth: f32,
}

/// Pools and riffles by turns: 1 on a riffle, -1 in a pool.
fn beat(s: f32) -> f32 {
    (s / 9.5).sin()
}

fn river(x: f32, z: f32) -> Near {
    // Gentle, then rapids between z -8 and 34, then gentle again.
    let rapids = smoothstep(-8.0, 34.0, z);
    let steep = smoothstep(-12.0, 0.0, z) * (1.0 - smoothstep(26.0, 40.0, z));
    Near {
        off: (x - river_x(z)).abs(),
        half: 6.5 - 1.8 * steep + 0.9 * beat(z),
        surface: 20.0 - 0.006 * z - 2.6 * rapids,
        depth: 0.75 - 0.42 * beat(z) - 0.12 * steep,
    }
}

fn brook(x: f32, z: f32) -> Option<Near> {
    let s = river_x(52.0) - x;
    (s > 0.0).then(|| Near {
        off: (z - brook_z(x)).abs(),
        half: 1.1 + 0.2 * beat(s * 1.7),
        surface: river(x, 52.0).surface + 0.045 * (s - 5.0).max(0.0),
        depth: 0.3 - 0.12 * beat(s * 1.7),
    })
}

struct Valley {
    hills: Noise,
    rocks: Vec<(LodId, RockModel)>,
    reeds: LodId,
}

impl Valley {
    fn land(&self, x: f32, z: f32) -> f32 {
        let away = (x - river_x(z)).abs();
        river(x, z).surface
            + 0.7
            + 0.004 * away * away.min(60.0)
            + self.hills.fbm2(x * 0.05, z * 0.05, 3, 2.0, 0.5) * 0.7
    }

    /// The stream whose water covers a point.
    fn wet(&self, x: f32, z: f32) -> Option<Near> {
        let own = river(x, z);
        if own.off < own.half {
            return Some(own);
        }
        brook(x, z).filter(|b| b.off < b.half)
    }
}

impl WorldGenerator for Valley {
    fn height(&self, x: f32, z: f32) -> f32 {
        let mut h = self.land(x, z);
        for n in [Some(river(x, z)), brook(x, z)].into_iter().flatten() {
            let t = n.off / n.half;
            let bed = n.surface - n.depth * (1.0 - t * t);
            // Past the water's edge a bank, then the land as it is.
            let bank =
                n.surface + 0.35 * (n.off - n.half) + 0.1 * (n.off - n.half).max(0.0).powi(2);
            h = h.min(if t < 1.0 { bed } else { bank });
        }
        h
    }

    fn water_level(&self, x: f32, z: f32) -> Option<f32> {
        self.wet(x, z).map(|n| n.surface)
    }

    fn water_width(&self, x: f32, z: f32) -> f32 {
        self.wet(x, z).map_or(f32::INFINITY, |n| 2.0 * n.half)
    }

    fn perennial_channel(&self, _: f32, _: f32, _: f32) -> bool {
        true
    }

    fn populate(&self, tile: &mut Tile) -> EngineResult<()> {
        let (min, max) = (tile.min(), tile.max());
        // Stones in and beside the water, most on the riffles.
        let stony = |x: f32, z: f32| {
            let n = [Some(river(x, z)), brook(x, z)]
                .into_iter()
                .flatten()
                .any(|n| n.off < n.half + 1.6);
            n && z.abs() < 120.0 && x.abs() < 90.0
        };
        let stones = Scatter::new(tile.seed())
            .rect(min.x, min.y, max.x, max.y)
            .spacing(1.1)
            .density(0.5)
            .scale_range(0.05, 0.26)
            .on_ground(|x, z| self.height(x, z) - 0.03)
            .only_where(stony)
            .places()?;
        for (i, p) in stones.into_iter().enumerate() {
            // A few large ones break the surface.
            let large = if i % 9 == 0 { 2.4 } else { 1.0 };
            tile.place(
                self.rocks[i % self.rocks.len()].0,
                p.with_scale(p.scale * large),
            );
        }
        let reeds = Scatter::new(tile.seed() ^ 5)
            .rect(min.x, min.y, max.x, max.y)
            .spacing(1.4)
            .density(0.35)
            .patch_size(7.0)
            .scale_range(0.6, 1.0)
            .on_ground(|x, z| self.height(x, z) - 0.05)
            .only_where(|x, z| {
                let n = river(x, z);
                (n.off - n.half).abs() < 0.8 && z.abs() < 120.0
            })
            .places()?;
        for p in reeds {
            tile.place(self.reeds, p);
        }
        Ok(())
    }
}

/// Starting views: eye (metres over the water), yaw, pitch.
fn view(name: &str) -> (Vec3, f32, f32) {
    let from = |z: f32, aside: f32, up: f32| {
        let n = river(river_x(z), z);
        Vec3::new(river_x(z) + aside, n.surface + up, z)
    };
    match name {
        "rapids" => (from(46.0, 7.5, 2.2), 192.0, -12.0),
        "pool" => (from(-46.0, -7.5, 2.0), 25.0, -14.0),
        "brook" => (
            Vec3::new(river_x(52.0) - 17.0, river(0.0, 52.0).surface + 2.6, 57.5),
            130.0,
            -22.0,
        ),
        _ => (from(-24.0, -7.0, 2.2), 28.0, -13.0),
    }
}

fn main() -> EngineResult<()> {
    let (eye, yaw, pitch) = view(&std::env::var("RUNNING_WATER_VIEW").unwrap_or_default());
    let mut camera = FlyCamera::new(eye, yaw, pitch).with_speed(6.0);
    Engine::run("running water", move |world, frame| {
        if frame.first {
            world.set_vsync(false);
            let mut rocks = vec![];
            for k in 0..3 {
                for shape in [RockShape::Boulder, RockShape::Slab, RockShape::Block] {
                    let rock = rock_model(shape, k)?;
                    rocks.push((world.spawn_lod(rock.lod_levels_scaled(0.25))?, rock));
                }
            }
            let reeds = world.spawn_lod(reed_model(1)?.lod_levels())?;
            let valley = Valley {
                hills: Noise::new(4),
                rocks,
                reeds,
            };
            world.set_stream(Some(WorldStream::new(valley, StreamSettings::default())))?;
            world.prepare_stream(20.0);
            world.set_physical_sky(Some(PhysicalSky::at_hour(15.0)));
        }
        if let Some(water) = world.water_mut() {
            water.set_inland(Some(WaterBody::stream()));
        }
        if frame.time > 2.0 {
            let at = Vec3::new(river_x(-20.0), river(0.0, -20.0).surface - 0.1, -20.0);
            let runs = world
                .water()
                .and_then(|w| w.sample(at))
                .map(|s| s.current.y);
            world.report("current in the riffle", runs.unwrap_or(0.0));
            world.check(
                "the river runs down its bed",
                runs.is_some_and(|v| v > 0.05),
            );
        }
        camera.update(world, frame);
        Ok(())
    })
}
