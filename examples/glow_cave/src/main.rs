//! Living lights and strange minerals in a dark cave: glow-jellies, wisps
//! over a pool, glowing veins, geodes, crystals and a glow-worm ceiling
//! ([`LivingLights`], [`grow_veins`], README "Living lights and minerals").
//!
//! A closed dome of rock at night: no light gets in but what lives inside.
//! Jellies drift through the air and light the wall they pass, three wisps
//! hang over the pool and one leads the walker to a geode in a niche, veins
//! with a travelling pulse branch over the walls, and the roof is hung with
//! glow-worms. The pool is still water ([`StillWater`]) in a hollow of the
//! floor, drawn by the same water pass as a lake.
//!
//! `GLOW_VIEW=wide` (default), `jellies`, `veins`, `wisps` or `ceiling`.
use engine::flat;
use engine::prelude::*;

/// The cave: an ellipsoid dome, 11 m across and 6.5 m high, a little lumpy.
const R: f32 = 11.0;
const H: f32 = 6.5;

fn lump(d: Vec3) -> f32 {
    1.0 + 0.05 * (d.x * 7.0 + d.z * 3.0).sin() * (d.y * 5.0 + d.z * 4.0).cos()
        + 0.03 * (d.x * 17.0 - d.y * 13.0).sin()
}

/// The rock point and inward normal in direction `d` (unit) from the middle.
fn wall_at(d: Vec3) -> (Vec3, Vec3) {
    let s = lump(d);
    let p = Vec3::new(d.x * R * s, d.y * H * s, d.z * R * s);
    // The ellipsoid's normal, pointing in.
    let n = -Vec3::new(p.x / (R * R), p.y / (H * H), p.z / (R * R)).normalize();
    (p, n)
}

/// Nearest rock to `p` (along the ray from the middle), for the veins.
fn surface(p: Vec3) -> Option<(Vec3, Vec3)> {
    let q = Vec3::new(p.x / R, p.y / H, p.z / R);
    if q.y < 0.04 || q.length() < 0.2 {
        return None; // the floor, or nowhere near a wall
    }
    let d = q.normalize();
    let (w, n) = wall_at(d);
    Some((w + n * 0.02, n))
}

/// Open air: inside the dome, over the floor and the pool.
fn air(p: Vec3) -> bool {
    let q = Vec3::new(p.x / R, p.y / H, p.z / R);
    p.y > 0.4 && q.length() < 0.9 * lump(q.normalize_or(Vec3::Y))
}

fn dome() -> EngineResult<Mesh> {
    let mut m = Mesh::new();
    let (rings, segs) = (18usize, 48usize);
    let rock = |d: Vec3| {
        let t = 0.5 + 0.5 * (d.x * 9.0 + d.y * 6.0).sin() * (d.z * 7.0).cos();
        rgb(44, 40, 38).lerp(rgb(70, 62, 56), t)
    };
    let at = |j: usize, k: usize| {
        let el = j as f32 / rings as f32 * std::f32::consts::FRAC_PI_2;
        let az = k as f32 / segs as f32 * std::f32::consts::TAU;
        Vec3::new(az.cos() * el.cos(), el.sin(), az.sin() * el.cos())
    };
    for j in 0..rings {
        for k in 0..segs {
            let d = [at(j, k), at(j, k + 1), at(j + 1, k + 1), at(j + 1, k)];
            let mut ids = vec![];
            for d in d {
                let id = m.add_point(wall_at(d).0)?;
                m.set_point_color(id, rock(d))?;
                ids.push(id);
            }
            // Seen from inside.
            m.add_quad(ids[0], ids[1], ids[2], ids[3])?;
        }
    }
    m.set_surface_material(SurfaceMaterial {
        roughness: 0.5, // damp rock
        ..SurfaceMaterial::DEFAULT
    });
    Ok(m)
}

/// The hollow in the floor and the level of the water in it.
const POOL: Vec2 = Vec2::new(-4.0, 3.0);
const POOL_LEVEL: f32 = -0.05;

/// The cave floor: flat but for a hollow a metre deep with a lumpy rim.
fn floor_y(x: f32, z: f32) -> f32 {
    let d = Vec2::new(x, z) - POOL;
    let rim = 2.6 + 0.35 * (d.y.atan2(d.x) * 3.0).sin() + 0.15 * (d.x * 1.7).cos();
    let t = (d.length() / rim).clamp(0.0, 1.0);
    let bowl = 1.0 - t * t * (3.0 - 2.0 * t);
    0.02 * (x * 2.3).sin() * (z * 1.9).cos() - 1.05 * bowl
}

fn floor() -> EngineResult<Mesh> {
    let mut m = Mesh::new();
    let cells = 88;
    let size = R * 2.04 / cells as f32;
    let mut ids = vec![];
    for j in 0..=cells {
        for i in 0..=cells {
            let (x, z) = (-R * 1.02 + i as f32 * size, -R * 1.02 + j as f32 * size);
            let y = floor_y(x, z);
            let id = m.add_point(Vec3::new(x, y, z))?;
            let mud = (-y).clamp(0.0, 1.0);
            m.set_point_color(id, rgb(52, 48, 44).lerp(rgb(30, 34, 28), mud))?;
            ids.push(id);
        }
    }
    let at = |i: usize, j: usize| ids[j * (cells + 1) + i];
    for j in 0..cells {
        for i in 0..cells {
            m.add_quad(at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j))?;
        }
    }
    m.set_surface_material(SurfaceMaterial {
        roughness: 0.22,
        ..SurfaceMaterial::DEFAULT
    });
    Ok(m)
}

#[derive(Default)]
struct Game {
    lights: Option<LivingLights>,
    jellies: Option<LivingId>,
    wisps: Option<LivingId>,
    view: String,
}

fn main() -> EngineResult<()> {
    let mut game = Game {
        view: std::env::var("GLOW_VIEW").unwrap_or_else(|_| "wide".into()),
        ..Default::default()
    };
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("glow cave", settings, move |world, frame| {
        if frame.first {
            world.set_physical_sky(Some(PhysicalSky::at_hour(1.0)));
            world.set_sun(Vec3::new(0.2, -1.0, 0.1), 0.0);
            // A cave stays dark: the eye may open up only a little.
            world.set_eye_adaptation(Some(EyeAdaptation::default().range(4.0, 0.8)?));
            // The rock, a floor with a hollow in it and still water in the
            // hollow, drawn by the water pass like a lake.
            let d = world.spawn(dome()?);
            world.set_casts_shadow(d, true)?;
            world.spawn(floor()?);
            let pool = StillWater::fill(
                POOL_LEVEL,
                Vec2::new(POOL.x - 4.0, POOL.y - 4.0),
                Vec2::new(POOL.x + 4.0, POOL.y + 4.0),
                0.25,
                |x, z| Some(floor_y(x, z)),
            )?
            .joined_to(POOL);
            world.add_still_water(pool)?;

            // Veins: braided green and violet over three walls.
            let look = VeinLook::default();
            let pulse = world.add_material(vein_material(&look))?;
            for (k, (az, el)) in [(0.3f32, 0.15f32), (2.2, 0.25), (4.0, 0.1)]
                .into_iter()
                .enumerate()
            {
                let d = Vec3::new(az.cos() * el.cos(), el.sin(), az.sin() * el.cos());
                let veins = grow_veins(
                    wall_at(d).0,
                    Vec3::new(0.3, 1.0, 0.2),
                    &look,
                    k as u64 + 1,
                    &surface,
                )?;
                let e = world.spawn(veins);
                world.set_custom_material(e, pulse)?;
            }
            // Geodes broken open on the floor, one in a niche the wisp leads to.
            let g = geode(
                &CrystalLook {
                    size_m: 0.9,
                    ..CrystalLook::default()
                },
                4,
            )?;
            let mut places = vec![];
            for (x, z, tilt, s) in [
                (3.0, -6.5, 20.0, 1.0),
                (4.2, -5.8, 35.0, 0.6),
                (-7.5, -4.0, 15.0, 1.4),
            ] {
                places.push(
                    Place::new(x, 0.18 * s, z)
                        .with_pitch_deg(tilt)
                        .with_yaw_deg(x * 40.0)
                        .with_scale(s),
                );
            }
            world.spawn_lod_at(vec![LodLevel::new(g.rind, 60.0)], &places)?;
            world.spawn_lod_at(vec![LodLevel::new(g.crystals, 60.0)], &places)?;
            world.add_lamp(
                Lamp::point(Vec3::new(-7.5, 0.8, -4.0), rgb(190, 150, 255), 0.6, 3.5)
                    .shadows(false),
            )?;
            // A crystal cluster by the pool.
            let look = CrystalLook {
                crystal: rgba(150, 235, 255, 210),
                size_m: 1.3,
                glow: 0.9,
                ..CrystalLook::default()
            };
            let c = world.spawn(crystal_cluster(&look, 11, 3)?);
            world.set_place(c, Place::new(-7.0, 0.0, 5.2))?;
            world.add_lamp(
                Lamp::point(Vec3::new(-7.0, 1.2, 5.2), rgb(150, 235, 255), 0.7, 5.0).shadows(false),
            )?;

            // Living lights: jellies in two colours, wisps over the pool,
            // and the glow-worm roof.
            let mut lights = LivingLights::new();
            let cyan = Swarm::new(Drifter::Jelly, Vec3::new(2.0, 3.0, -1.0))
                .reach(Vec3::new(6.0, 1.8, 5.0))
                .count(6)
                .lamps(4)
                .seed(1);
            game.jellies = Some(lights.add(world, cyan.prepare()?)?);
            let rose = Swarm::new(Drifter::Jelly, Vec3::new(-1.0, 2.6, -3.0))
                .reach(Vec3::new(4.0, 1.4, 3.0))
                .count(4)
                .lamps(2)
                .seed(2)
                .look(LivingLook::jelly(rgb(255, 120, 190), rgb(255, 170, 215)));
            lights.add(world, rose.prepare()?)?;
            let wisps = Swarm::new(Drifter::Wisp, Vec3::new(-4.0, 1.3, 3.0))
                .reach(Vec3::new(2.2, 0.6, 2.2))
                .count(3)
                .seed(3)
                .lead_to(Some(Vec3::new(-7.0, 1.0, -3.6)));
            game.wisps = Some(lights.add(world, wisps.prepare()?)?);
            let mut rng = 7u64;
            let mut next = || {
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (rng >> 40) as f32 / (1u64 << 24) as f32
            };
            let mut worms = vec![];
            while worms.len() < 1800 {
                let (az, el) = (next() * std::f32::consts::TAU, 0.55 + next() * 1.0);
                let d = Vec3::new(az.cos() * el.cos(), el.sin(), az.sin() * el.cos());
                let (p, n) = wall_at(d.normalize());
                // Gather in drifts: thin out where a slow wave is low.
                if (az * 3.0).sin() * (el * 5.0).cos() > -0.2 {
                    worms.push(p + n * 0.02);
                }
            }
            lights.add_ceiling(world, GlowCeiling::new(worms).prepare()?)?;
            game.lights = Some(lights);
        }
        // The walker wanders toward the pool, then on to the far wall.
        let t = frame.time;
        let walker = Vec3::new(6.0 - (t * 0.35).min(8.5), 0.0, 4.0 - (t * 0.12).min(1.0));
        let Some(lights) = game.lights.as_mut() else {
            return Ok(());
        };
        lights.update(world, &air, walker, &[walker], frame.dt)?;

        let (eye, look) = match game.view.as_str() {
            "jellies" => (Vec3::new(5.5, 1.6, 4.0), Vec3::new(1.0, 3.0, -2.0)),
            "veins" => (Vec3::new(4.0, 1.5, 0.5), Vec3::new(9.5, 2.0, 2.5)),
            "wisps" => (Vec3::new(0.0, 1.4, 5.0), Vec3::new(-5.0, 1.0, 2.5)),
            "ceiling" => (Vec3::new(0.0, 1.2, 0.0), Vec3::new(0.5, 6.0, -2.0)),
            _ => (Vec3::new(7.0, 1.7, 5.5), Vec3::new(-2.0, 2.2, -2.0)),
        };
        let d = look - eye;
        let yaw = flat::yaw_of(d);
        let pitch = (d.y / d.length()).asin().to_degrees();
        world.look_first_person(eye, yaw, pitch);

        let stats = lights.stats();
        let jelly_air = game
            .jellies
            .map(|j| lights.positions(j).iter().all(|p| air(*p)))
            .unwrap_or(false);
        let wisp_air = game
            .wisps
            .map(|w| lights.positions(w).iter().all(|p| air(*p)))
            .unwrap_or(false);
        world.check("jellies stay in the cave's air", jelly_air);
        world.check("wisps stay in the cave's air", wisp_air);
        world.check("living lights carry lamps", stats.lamps >= 8);
        world.report("living_drifters", stats.drifters);
        world.report("living_lamps", stats.lamps);
        world.report("turned_back", stats.turned_back);
        Ok(())
    })
}
