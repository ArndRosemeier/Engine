//! Small life: butterflies over a meadow, songbird flocks pecking in the
//! grass that lift off when someone walks up, midges in the light at the
//! wood edge, fireflies at dusk and moths round the lanterns at night
//! ([`Critters`], README "Small life").
//!
//! A walker crosses the downs towards the nearest flock; the camera follows
//! behind. The birds lift off, fly away from it in a loose bounding flock and
//! land again further on, and the walker goes for the next.
//!
//! `ENGINE_CRITTERS_VIEW=day` (default), `dusk` (fireflies, lanterns lit),
//! `night` (fireflies, moths at the lanterns), `birds` (side-on by a flock as
//! the walker flushes it) or `close` (low by a flower patch, butterflies up
//! close), `circle` (crows, vultures and gulls over a carcass 170 m away) or
//! `flush` (crows burst out of the wood). `ENGINE_CRITTERS=0.5` halves every count,
//! `0` turns small life off.
use engine::flat;
use engine::prelude::*;

fn setting(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// The land: the demo hills, woods where a slow noise is high.
struct Land {
    ground: HeightField,
    woods: Noise,
}

impl Land {
    fn wood(&self, x: f32, z: f32) -> f32 {
        self.woods.fbm2(x * 0.011, z * 0.011, 3, 2.0, 0.5)
    }
}

impl Land {
    /// An eye near `start` that sees over open ground to a place of the kind
    /// `wanted`, `far` metres off.
    fn clear_view(&self, start: Vec3, far: f32, wanted: Habitat) -> (Vec3, Vec3) {
        let on = |p: Vec3, up: f32| p.with_y(self.ground.height_at(p.x, p.z) + up);
        let open = |p: Vec3| self.habitat(p.x, p.z) == Habitat::Meadow;
        for i in 0..6000u32 {
            let (ring, turn) = (0.6 * (i as f32).sqrt(), i as f32 * 2.4);
            let eye = start + Vec3::new(ring * turn.sin(), 0.0, ring * turn.cos()) * 2.0;
            let way = Vec3::new((i as f32 * 0.7).sin(), 0.0, (i as f32 * 0.7).cos());
            let at = eye + way * far;
            let side = way.cross(Vec3::Y) * 9.0;
            let steps = (far / 6.0) as u32 - 2;
            let clear = (0..steps).all(|k| {
                let p = eye + way * (k as f32 * 6.0);
                open(p) && open(p + side) && open(p - side)
            });
            if clear && self.habitat(at.x, at.z) == wanted {
                return (on(eye, 1.7), on(at, 0.0));
            }
        }
        panic!("no clear view of {wanted:?} near {start}");
    }
}

impl CritterGround for Land {
    fn height(&self, x: f32, z: f32) -> f32 {
        self.ground.height_at(x, z)
    }
    fn habitat(&self, x: f32, z: f32) -> Habitat {
        if self.ground.sample(x, z).water_top.is_some() {
            return Habitat::Water;
        }
        match self.wood(x, z) {
            w if w > 0.26 => Habitat::Wood,
            w if w > 0.14 => Habitat::WoodEdge,
            _ => Habitat::Meadow,
        }
    }
    fn cover(&self, x: f32, z: f32) -> f32 {
        // The sward set on the terrain below (0.24 m), none in water.
        if self.ground.sample(x, z).water_top.is_some() {
            0.0
        } else {
            0.24
        }
    }
}

/// Daylight for the critters from the hour: 1 by day, 0 at night.
fn daylight(hour: f32) -> f32 {
    let sun = ((hour - 6.0) / 12.0 * std::f32::consts::PI).sin(); // -1..1
    ((sun + 0.12) / 0.35).clamp(0.0, 1.0)
}

fn main() -> EngineResult<()> {
    let view = setting("ENGINE_CRITTERS_VIEW").unwrap_or_else(|| "day".into());
    let hour = match view.as_str() {
        "dusk" => 19.6,
        "night" => 22.5,
        "close" | "birds" => 10.5,
        _ => 16.5,
    };
    let amount = setting("ENGINE_CRITTERS")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(1.0);
    let land = Land {
        ground: HeightField::new(demo_terrain_rules()),
        woods: Noise::new(7),
    };
    let start = Vec3::new(-40.0, 0.0, -70.0);
    let mut walker_at = start;
    let mut walker_yaw = 30.0f32;
    let mut walker = None;
    let mut placed = false;
    let mut watch: Option<Vec3> = None;
    let mut look_at: Option<Vec3> = None;
    let mut eye_at: Option<Vec3> = None;
    let mut critters = Critters::new(
        CritterSettings {
            flocks: 0.3,
            amount,
            ..Default::default()
        },
        11,
    )?;
    let lit = view == "dusk" || view == "night";

    Engine::run_with_settings(
        "critters",
        Settings::default().quality(Quality::High).vsync(false),
        move |world, frame| {
            if frame.first {
                world.set_view_distance(900.0)?;
                world.set_physical_sky(Some(PhysicalSky::at_hour(hour)));
                world.set_proc_terrain(
                    ProcTerrain::gpu_clipmap(demo_terrain_rules(), ClipmapConfig::default())
                        .with_focus(start)
                        // A grazed sward, so birds in the grass can be seen.
                        .with_grass(Some(Grass {
                            height: 0.24,
                            density: 2.6,
                            ..Default::default()
                        })),
                );
                // Woods where the noise is high, thinning out at their edges.
                let height = |x: f32, z: f32| land.ground.height_at(x, z) - 0.15;
                let trees = Scatter::new(1)
                    .disc(start.x, start.z, 300.0)
                    .spacing(9.0)
                    .density(0.8)
                    .scale_range(0.8, 1.15)
                    .on_ground(height)
                    .only_where(|x, z| {
                        land.wood(x, z) > 0.18 && land.ground.sample(x, z).water_top.is_none()
                    })
                    .places()?;
                let kinds = [TreeSpecies::Oak, TreeSpecies::Birch, TreeSpecies::Linden];
                let models = build_all(&[0usize, 1, 2], |&k| tree_model(kinds[k], k as u32))?;
                for (tree, places) in models.iter().zip(Scatter::split(&trees, 3, 1)) {
                    world.spawn_lod_at(tree.lod_levels(), &places)?;
                }
                // Lantern posts along the way.
                for i in 0..6 {
                    let x = start.x + 6.0 + i as f32 * 9.0;
                    let z = start.z + 10.0 + i as f32 * 7.0;
                    let y = land.ground.height_at(x, z);
                    let post = world.spawn(Shape::box_at(
                        (0.0, 1.1, 0.0),
                        (0.12, 2.2, 0.12),
                        rgb(70, 52, 38),
                    )?);
                    world.set_place(post, Place::new(x, y, z))?;
                    if lit {
                        world.add_lamp(Lamp::point(
                            Vec3::new(x, y + 2.3, z),
                            rgb(255, 196, 120),
                            6.0,
                            9.0,
                        ))?;
                    }
                }
                let body = world.spawn(Shape::box_at(
                    (0.0, 0.9, 0.0),
                    (0.5, 1.8, 0.35),
                    rgb(110, 84, 60),
                )?);
                walker = Some(body);
            }
            let Some(body) = walker else { return Ok(()) };

            // Once life is dealt: start 18 m short of the nearest flock (or
            // watch it side-on from 9 m in the `birds` view).
            if !placed && view == "birds" {
                // A flock of finches 9 m in front of a fixed camera, and
                // the walker coming in from the side, 16 m off.
                placed = true;
                let eye = start;
                let fwd = Vec3::new(0.6, 0.0, 0.8);
                let flock = eye + fwd * 9.0;
                let flock = flock.with_y(land.ground.height_at(flock.x, flock.z));
                critters.add_flock(&land, flock, Songbird::Finch, 14)?;
                let side = Vec3::new(-fwd.z, 0.0, fwd.x);
                walker_at = flock + side * 16.0;
                walker_yaw = (-side).x.atan2((-side).z).to_degrees();
                watch = Some(eye);
                look_at = Some(flock);
            }
            if view == "circle" || view == "flush" {
                return in_the_air(world, frame, &mut critters, &land, start, &view);
            }
            if !placed && frame.time > 0.05 {
                placed = true;
                if let Some(flock) = critters.bird_positions().min_by(|a, b| {
                    a.distance_squared(walker_at)
                        .total_cmp(&b.distance_squared(walker_at))
                }) {
                    let dir = (flock - walker_at).with_y(0.0).normalize_or(Vec3::Z);
                    walker_at = flock - dir * 18.0;
                    walker_yaw = flat::yaw_of(dir);
                    // Watch from behind the walker, off to the open side.
                    let side = Vec3::new(-dir.z, 0.0, dir.x) * 6.0;
                    let back = flock - dir * 24.0;
                    let open = |p: Vec3| land.habitat(p.x, p.z) == Habitat::Meadow;
                    watch = Some(if open(back + side) {
                        back + side
                    } else {
                        back - side
                    });
                    look_at = Some(flock);
                }
            }
            // The walker heads for the nearest flock on the ground, 3 m/s.
            let goal = critters.bird_positions().min_by(|a, b| {
                a.distance_squared(walker_at)
                    .total_cmp(&b.distance_squared(walker_at))
            });
            if view != "close" {
                if let Some(goal) = goal {
                    let to = (goal - walker_at).with_y(0.0);
                    if to.length() > 0.5 {
                        let want = flat::yaw_of(to);
                        let turn = engine::angle::turn_deg(walker_yaw, want);
                        walker_yaw += turn.clamp(-60.0 * frame.dt, 60.0 * frame.dt);
                    }
                }
                let yaw = walker_yaw.to_radians();
                walker_at += Vec3::new(yaw.sin(), 0.0, yaw.cos()) * 3.0 * frame.dt;
            }
            walker_at.y = land.ground.height_at(walker_at.x, walker_at.z);
            world.set_place(
                body,
                Place::new(walker_at.x, walker_at.y, walker_at.z).with_yaw_deg(walker_yaw),
            )?;
            world.set_proc_focus(walker_at);

            let movers = [walker_at];
            let scene = CritterScene {
                focus: walker_at,
                daylight: daylight(hour),
                movers: &movers,
            };
            critters.update(world, &land, &scene, frame.dt)?;

            if view == "close" {
                // Low beside one butterfly, following it.
                let prev = look_at.unwrap_or(walker_at);
                if let Some(b) = critters.butterfly_positions().min_by(|a, b| {
                    a.distance_squared(prev)
                        .total_cmp(&b.distance_squared(prev))
                }) {
                    let t = look_at.map_or(b, |l| l.lerp(b, 0.15));
                    look_at = Some(t);
                    let want = t + Vec3::new(-0.8, 0.25, -0.8);
                    let e = eye_at.map_or(want, |e| e.lerp(want, 0.05));
                    let e = e.with_y(e.y.max(land.ground.height_at(e.x, e.z) + 0.35));
                    eye_at = Some(e);
                    world.look_at_up(e, t, Vec3::Y);
                }
            } else if let (Some(eye), true) = (watch, view == "birds") {
                let eye = eye.with_y(land.ground.height_at(eye.x, eye.z) + 1.6);
                // Follow the flock: the birds nearest where we looked last.
                let prev = look_at.unwrap_or(walker_at);
                let mut near: Vec<Vec3> = critters.bird_positions().collect();
                near.sort_by(|a, b| {
                    a.distance_squared(prev)
                        .total_cmp(&b.distance_squared(prev))
                });
                near.truncate(8);
                if !near.is_empty() {
                    let mean = near.iter().copied().sum::<Vec3>() / near.len() as f32;
                    look_at = Some(prev.lerp(mean, 0.1));
                }
                world.look_at_up(eye, look_at.unwrap_or(prev) + Vec3::Y * 0.3, Vec3::Y);
            } else {
                world.look_follow(walker_at, walker_yaw, 5.0, 2.0);
            }

            let s = critters.stats();
            world.report("butterflies", s.butterflies as u32);
            world.report("moths", s.moths as u32);
            world.report("birds_on_ground", s.birds_on_ground as u32);
            world.report("birds_flying", s.birds_flying as u32);
            world.report("flocks", s.flocks as u32);
            world.report("takeoffs", s.takeoffs);
            world.report("midge_swarms", s.midge_swarms as u32);
            world.report("firefly_patches", s.firefly_patches as u32);
            if frame.time > 4.0 {
                match view.as_str() {
                    "day" | "close" | "birds" => {
                        world.check("butterflies live by day", s.butterflies > 0);
                        world.check("songbird flocks live by day", s.flocks > 0);
                    }
                    _ => {
                        world.check("fireflies glow after dusk", s.firefly_patches > 0);
                        world.check("no butterflies after dusk", s.butterflies == 0);
                    }
                }
                if view == "night" {
                    world.check("moths gather at the lanterns", s.moths > 0);
                }
            }
            if (view == "day" || view == "birds") && frame.time > 7.0 {
                world.check(
                    "a flock lifted off when the walker came near",
                    s.takeoffs > 0,
                );
            }
            Ok(())
        },
    )
}

/// Birds one reads from afar: over a carcass, or out of a wood.
fn in_the_air(
    world: &mut World,
    frame: &Frame,
    critters: &mut Critters,
    land: &Land,
    start: Vec3,
    view: &str,
) -> EngineResult<()> {
    // The carcass lies on open ground, the birds sit in a wood.
    let (eye, at) = match view {
        "circle" => land.clear_view(start, 170.0, Habitat::Meadow),
        _ => land.clear_view(start, 45.0, Habitat::Wood),
    };
    if view == "circle" {
        let circle = |kind, count, off: f32| BirdCircle {
            at: at + Vec3::X * off,
            kind,
            count,
            since_s: 90.0,
        };
        critters.set_circles(&[
            circle(Wheeler::Crow, 7, 0.0),
            circle(Wheeler::Vulture, 3, 5.0),
            circle(Wheeler::Gull, 4, -30.0),
        ])?;
    } else if frame.first {
        critters.flush(land, at, eye, Wheeler::Crow, 14)?;
    }
    let scene = CritterScene {
        focus: eye,
        daylight: 1.0,
        movers: &[],
    };
    critters.update(world, land, &scene, frame.dt)?;
    world.set_proc_focus(eye);
    world.look_at_up(eye, at + Vec3::Y * 16.0, Vec3::Y);
    let wheeling = critters.stats().wheeling;
    world.report("wheeling", wheeling as u32);
    if frame.time > 1.5 && frame.time < 8.0 {
        world.check("birds are in the air", wheeling > 6);
    }
    Ok(())
}
