//! Land that curves: the inside of a ring in space. The ground rises ahead
//! and behind, and the two meet overhead ([`LandCurve`], README "Land that
//! curves").
//!
//! The land is ordinary streamed land on a flat plane, x along the ring and
//! z across it, that repeats itself once round and ends at the two walls
//! ([`StreamSettings::land_within`]). The spindle in the middle of the ring
//! is round already, so it stands outside the curve.
//!
//! Right mouse + move to look, WASD to fly, Space/E up, Ctrl/Q down.
//! `RING_LAND_VIEW=meadow|lake|air|wall|up` picks a starting view,
//! `RING_LAND_SHADE=0` leaves out the shade of the walls,
//! `RING_LAND_FLY=80` flies round the ring at so many metres a second.
use engine::prelude::*;
use engine::rng::smoothstep;
use engine::stream::{FarFoliage, StreamSettings, Tile, WorldGenerator, WorldStream};
use std::f32::consts::{PI, TAU};

/// From the floor to the middle of the ring, metres.
const RADIUS: f32 = 2600.0;
/// From the middle of the land to either wall: whole voxel blocks.
const HALF_WIDTH: f32 = 640.0;
/// One piece of a wall, along the ring; a whole number of them go round.
const PIECES: i32 = 256;
const PIECE: f32 = TAU * RADIUS / PIECES as f32;
const WALL_UP: f32 = 120.0;
/// Where the lakes stand.
const LAKES: f32 = 0.0;

struct Ring {
    shape: Noise,
    hills: Noise,
    trees: Vec<LodId>,
    rocks: Vec<LodId>,
    crowns: Option<FarFoliage>,
}

impl Ring {
    /// A point on the ring itself, so that noise closes once round.
    fn on_ring(x: f32, z: f32) -> Vec3 {
        let (s, c) = (x / RADIUS).sin_cos();
        Vec3::new(RADIUS * c, RADIUS * s, z)
    }

    /// Where the woods stand: 0 open land, 1 under trees.
    fn wood(&self, x: f32, z: f32) -> f32 {
        let n = self
            .hills
            .fbm3(Self::on_ring(x, z) * 0.005 + 40.0, 4, 2.0, 0.5);
        smoothstep(0.0, 0.1, n) * smoothstep(1.2, 2.6, self.height(x, z) - LAKES)
    }

    fn slope(&self, x: f32, z: f32) -> f32 {
        let dx = self.height(x + 1.0, z) - self.height(x - 1.0, z);
        let dz = self.height(x, z + 1.0) - self.height(x, z - 1.0);
        dx.hypot(dz) * 0.5
    }
}

impl WorldGenerator for Ring {
    fn height(&self, x: f32, z: f32) -> f32 {
        let p = Self::on_ring(x, z);
        let low = self.shape.fbm3(p * 0.0021, 3, 2.0, 0.5);
        let hills = self.hills.fbm3(p * 0.008, 5, 2.0, 0.5);
        let inland = 1.0 - smoothstep(380.0, 600.0, z.abs());
        // Broad basins for the lakes, hills between, foothills by the walls.
        let mid = 9.0 + 62.0 * low + 13.0 * hills;
        mid * inland + (1.0 - inland) * (34.0 + 20.0 * hills)
    }

    fn ground_cover(&self, x: f32, z: f32) -> Option<GroundCover> {
        let dry = self
            .shape
            .fbm3(Self::on_ring(x, z) * 0.0035 + 90.0, 3, 2.0, 0.5);
        Some(GroundCover {
            green: smoothstep(-0.42, -0.12, dry),
            snow_line: 1.0e4,
            soil: 0.0,
        })
    }

    fn water_level(&self, x: f32, z: f32) -> Option<f32> {
        (self.height(x, z) < LAKES).then_some(LAKES)
    }

    fn has_water(&self) -> bool {
        true
    }

    /// The same woods from afar, as far as the land overhead.
    fn far_foliage(&self, x: f32, z: f32, _: f32, _: f32) -> Option<FarFoliage> {
        let coverage = self.wood(x, z);
        self.crowns
            .filter(|_| coverage > 0.05)
            .map(|crown| FarFoliage { coverage, ..crown })
    }

    fn populate(&self, tile: &mut Tile) -> EngineResult<()> {
        let (min, max) = (tile.min(), tile.max());
        let trees = Scatter::new(tile.seed())
            .rect(min.x, min.y, max.x, max.y)
            .spacing(9.0)
            .density(0.7)
            .scale_range(0.7, 1.25)
            .on_ground(|x, z| self.height(x, z) - 0.2)
            .only_where(|x, z| self.wood(x, z) > 0.4 && self.slope(x, z) < 0.6)
            .places()?;
        for (i, p) in trees.into_iter().enumerate() {
            tile.place(self.trees[i % self.trees.len()], p);
            tile.add_solid(Solid::trunk(&p, 0.4, 5.0));
        }
        let rocks = Scatter::new(tile.seed() ^ 0xA7)
            .rect(min.x, min.y, max.x, max.y)
            .spacing(21.0)
            .density(0.35)
            .scale_range(0.5, 1.9)
            .on_ground(|x, z| self.height(x, z) - 0.3)
            .places()?;
        for (i, p) in rocks.into_iter().enumerate() {
            tile.place(self.rocks[i % self.rocks.len()], p);
            tile.add_solid(engine::rocks::rock_solid(0.9, 1.2, &p));
        }
        Ok(())
    }
}

/// One piece of the wall that holds the air in, its inner face to +Z: ribs,
/// set-back panels in courses, a rail on top and a lit gallery.
fn wall() -> EngineResult<Mesh> {
    let (stone, dark, metal) = (rgb(186, 180, 168), rgb(112, 112, 114), rgb(150, 118, 78));
    let mut m = Mesh::new();
    let foot = -60.0;
    let tall = WALL_UP - foot;
    m.add_box((0.0, foot + tall * 0.5, -9.0), (PIECE, tall, 6.0), dark)?;
    for i in 0..4 {
        let x = (i as f32 - 1.5) * PIECE / 4.0;
        for course in 0..5 {
            let y = 8.0 + course as f32 * 21.0;
            let deep = 1.2 + 0.7 * ((i * 7 + course * 5) % 3) as f32;
            m.add_box(
                (x, y, -6.0 + deep * 0.5),
                (PIECE / 4.0 - 1.4, 18.6, deep),
                stone,
            )?;
        }
    }
    m.add_box((0.0, 26.0, -3.2), (5.0, 172.0, 6.4), stone)?;
    m.add_box((0.0, 26.0, 0.2), (1.6, 172.0, 0.7), metal)?;
    m.add_box((0.0, WALL_UP + 2.0, -5.0), (PIECE, 4.0, 15.0), stone)?;
    m.add_box((0.0, WALL_UP - 0.8, -1.0), (PIECE, 1.4, 5.0), metal)?;
    Ok(m)
}

/// The spindle in the middle, along z, and the stays that hold it, seen as
/// they truly stand: the floor under x = 0 is `RADIUS` below its middle.
fn spindle() -> EngineResult<Mesh> {
    let mut m = Mesh::new();
    m.append_translated(
        &Shape::cylinder(Vec3::ZERO, Vec3::Z, 46.0, 900.0, 24, rgb(178, 172, 160))?,
        Vec3::ZERO,
    )?;
    for z in [-430.0, -150.0, 150.0, 430.0] {
        m.append_translated(
            &Shape::cylinder(Vec3::ZERO, Vec3::Z, 74.0, 26.0, 24, rgb(150, 118, 78))?,
            Vec3::new(0.0, 0.0, z),
        )?;
    }
    for i in 0..6 {
        let (s, c) = (TAU * (i as f32 + 0.5) / 6.0).sin_cos();
        let out = Vec3::new(s, -c, 0.0);
        for side in [-1.0, 1.0] {
            let foot = out * (RADIUS - WALL_UP) + Vec3::Z * side * (HALF_WIDTH + 5.0);
            let head = out * 60.0 + Vec3::Z * side * 430.0;
            m.append_translated(
                &Shape::cylinder(
                    Vec3::ZERO,
                    foot - head,
                    3.2,
                    (foot - head).length(),
                    8,
                    rgb(196, 190, 178),
                )?,
                (foot + head) * 0.5,
            )?;
        }
    }
    Ok(m)
}

/// Where the pieces of both walls stand while the eye is at `x`: half the
/// ring on either side of it.
fn walls_round(x: f32) -> Vec<Place> {
    let here = (x / PIECE).round() as i32;
    (0..PIECES)
        .flat_map(|i| {
            let along = (here + i - PIECES / 2) as f32 * PIECE;
            [
                Place::new(along, 0.0, -HALF_WIDTH),
                Place::new(along, 0.0, HALF_WIDTH).with_yaw_deg(180.0),
            ]
        })
        .collect()
}

/// The shade of the two walls on the land, for a sun that stands there. They
/// are far too long for the shadow maps, and run along the whole ring, so
/// two places along it are enough.
fn shade(sun: Vec3) -> EngineResult<LandShade> {
    const ROWS: u32 = 1024;
    let row = |i: u32| {
        let z = ((i as f32 + 0.5) / ROWS as f32 * 2.0 - 1.0) * HALF_WIDTH;
        // How high the sun's ray is over the floor where it meets the wall.
        let high = (HALF_WIDTH - z * sun.z.signum()) / sun.z.abs().max(1e-3) * sun.y;
        let lit = smoothstep(WALL_UP - 6.0, WALL_UP + 6.0, high);
        [(lit * 255.0) as u8; 2]
    };
    let edge = Vec2::new(1.0e6, HALF_WIDTH);
    LandShade::new(
        -edge,
        edge,
        [2, ROWS],
        sun,
        (0..ROWS).flat_map(row).collect(),
    )
}

fn space() -> EngineResult<SpaceSky> {
    let band = GalaxyGlow::new(17);
    let glow = SkyGlow::from_fn(256, |d| band.light(d))?;
    let world =
        Planet::new((3.4e7, 5.2e7, 6.8e7), 1.9e7, PlanetFace::living(5)).air(PlanetAir::default());
    Ok(SpaceSky::new(scattered_stars(8, 60_000, Some(&glow)))
        .glow(glow)
        .planet(world))
}

/// Starting views: x, z, metres over the ground, yaw, pitch.
fn view(name: &str) -> [f32; 5] {
    match name {
        "up" => [-2600.0, 0.0, 12.0, 88.0, 38.0],
        "lake" => [-1240.0, 60.0, 5.0, 84.0, 9.0],
        "air" => [300.0, -140.0, 260.0, 82.0, 12.0],
        "wall" => [0.0, 560.0, 6.0, 118.0, 14.0],
        _ => [0.0, 0.0, 2.2, 80.0, 14.0],
    }
}

fn main() -> EngineResult<()> {
    let [x, z, up, yaw, pitch] = view(&std::env::var("RING_LAND_VIEW").unwrap_or_default());
    let mut camera = FlyCamera::new((x, 0.0, z), yaw, pitch).with_speed(30.0);
    let fly = std::env::var("RING_LAND_FLY")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.0);
    let mut fixed: Option<(EntityId, EntityId)> = None;
    let mut around = i32::MAX;
    let settings = Settings::default().window(1280, 720).vsync(false);
    Engine::run_with_settings("ring land", settings, move |world, frame| {
        if frame.first {
            world.set_land_curve(Some(LandCurve::ring(RADIUS)))?;
            // As far as the ground overhead.
            world.set_view_distance(2.5 * RADIUS)?;
            let kinds = [
                TreeSpecies::Oak,
                TreeSpecies::Birch,
                TreeSpecies::Linden,
                TreeSpecies::Maple,
            ];
            let mut trees = vec![];
            let mut crowns = None;
            for t in build_all(&[0usize, 1, 2, 3], |&k| tree_model(kinds[k], k as u32))? {
                crowns = crowns.or(t.far_foliage());
                trees.push(world.spawn_lod(t.lod_levels())?);
            }
            let mut rocks = vec![];
            for r in build_all(&[0usize, 1, 2], |&k| {
                rock_model(RockShape::ALL[k], k as u32)
            })? {
                rocks.push(world.spawn_lod(r.lod_levels_scaled(1.4))?);
            }
            let ring = Ring {
                shape: Noise::new(12),
                hills: Noise::new(13),
                trees,
                rocks,
                crowns,
            };
            camera.position.y = ring.height(x, z).max(LAKES) + up;
            let edge = Vec2::new(f32::INFINITY, HALF_WIDTH);
            let stream = StreamSettings {
                land_within: Some((-edge, edge)),
                // Half way round either way: there the two ends meet.
                view_distance: PI * RADIUS,
                ..StreamSettings::default()
            };
            let grass = Grass {
                height: 0.4,
                density: 1.5,
                distance: 50.0,
            };
            world.set_stream(Some(WorldStream::new(ring, stream).with_terrain(
                move |t| {
                    t.with_grass(Some(grass))
                        .with_flowers(0.7)
                        .with_painted_rock(0.15)
                },
            )))?;
            world.look_first_person(camera.position, camera.yaw_deg, camera.pitch_deg);
            world.prepare_stream(30.0);
            let spindle = world.spawn(spindle()?);
            world.set_outside_curve(spindle, true)?;
            fixed = Some((world.spawn_instanced(wall()?), spindle));

            let day = PhysicalSky::at_hour(14.5);
            world.set_physical_sky(Some(day));
            if std::env::var("RING_LAND_SHADE").as_deref() != Ok("0") {
                world.set_land_shade(Some(shade(day.sun())?));
            }
            world.set_atmosphere(Some(Atmosphere::earth().haze(1.5)))?;
            // A little less air than a wide world has: its planet and the
            // brightest stars show through the blue.
            world.set_space_sky(Some(space()?.with_air(0.75)))?;
        }
        camera.position.x += fly * frame.dt;
        camera.update(world, frame);
        let Some((walls, spindle)) = fixed else {
            return Ok(());
        };
        let x = camera.position.x;
        let here = (x / PIECE).round() as i32;
        if here != around {
            around = here;
            world.set_instances(walls, &walls_round(x))?;
        }
        // The spindle in the frame of the floor under the eye: overhead, and
        // turned back by as much as one has gone round.
        world.set_place(
            spindle,
            Place::new(x, RADIUS, 0.0).with_roll_deg(-(x / RADIUS).to_degrees()),
        )?;
        if fly == 0.0 {
            world.check(
                "the land is loaded",
                world.stream().is_some_and(|s| s.is_ready()),
            );
        }
        Ok(())
    })
}
