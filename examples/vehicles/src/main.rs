//! Driving (README "Vehicles one drives"): a rover on six sprung wheels and a
//! hovering car, over broken hills (`VEHICLES=hills`), over a moon of full
//! size with a sixth of our weight (`moon`), and round a tiny moon that turns
//! under it and hardly pulls (`small`).
//!
//! The rover drives by itself until a key is touched. W S A D to drive, Space
//! to brake, F to get out and in (any vehicle near), V for the driver's own
//! view, R to help it up when it lies on its back, mouse to look.
//! `VEHICLES_VIEW=side|seat|car` changes the camera of a check run.
use engine::prelude::*;
use std::collections::VecDeque;
mod places;
mod rover;

const EYE: f32 = 1.65;
/// One can get in from so far off.
const REACH_M: f32 = 4.0;

enum Where {
    Hills,
    Moon(Box<places::Moon>),
    Small(LandId),
}

struct Game {
    at: Where,
    rover: EntityId,
    car: EntityId,
    player: EntityId,
    view: VehicleView,
    look: FreeLook,
    from_seat: bool,
    by_hand: bool,
    /// Where the rear wheels went, for the grass.
    tracks: [VecDeque<Vec2>; 2],
    dusty: f32,
    way: f32,
    was: Vec3,
    touched: f32,
}

fn hover_car(world: &mut World, at: Place) -> EngineResult<EntityId> {
    let id = world.spawn(engine::city::VehicleKind::Car.mesh(rgb(150, 34, 26), 2)?);
    world.set_place(id, at)?;
    let pads = [(-0.8, 1.6), (0.8, 1.6), (-0.8, -1.6), (0.8, -1.6)];
    let pads = pads.iter().map(|(x, z)| Vec3::new(*x, 0.3, *z)).collect();
    let car = Vehicle::hovering(pads, 0.6).mass(1300.0).seats(vec![
        Place::new(0.35, 0.1, 0.0),
        Place::new(-0.35, 0.1, 0.0),
    ]);
    world.add_vehicle(id, car)?;
    Ok(id)
}

fn build(world: &mut World, name: &str) -> EngineResult<Game> {
    // Hardly any weight on the small moon: the rover presses itself down.
    let (at, cling) = match name {
        "moon" => (Where::Moon(Box::new(places::Moon::new(world)?)), 0.0),
        "small" => (Where::Small(places::small(world)?), 4.0),
        _ => {
            places::hills(world)?;
            (Where::Hills, 0.0)
        }
    };
    let top = match &at {
        Where::Hills => 400.0,
        Where::Moon(moon) => moon.floor + 20.0,
        Where::Small(_) => 90.0,
    };
    world.look_first_person((places::track(0.0), top, 0.0), 0.0, 0.0);
    world.prepare_stream(90.0);
    let ground = |world: &World, x: f32, z: f32| -> EngineResult<Place> {
        let hit = world.cast_ray((x, top, z), Vec3::NEG_Y, 2.0 * top);
        let hit = hit.ok_or_else(|| EngineError::InvalidValue("no ground to start on".into()))?;
        Ok(Place::new(x, hit.point.y + 0.3, z))
    };
    let x = if matches!(at, Where::Hills) {
        places::track(0.0)
    } else {
        0.0
    };
    let rover = rover::put(world, ground(world, x, 0.0)?, cling)?;
    let car = hover_car(world, ground(world, x + 5.0, 5.0)?)?;
    let player = world.spawn_pivot(ground(world, x + 3.0, 0.0)?);
    let body = match at {
        Where::Small(_) => Character::default().up(CharacterUp::field()),
        _ => Character::default(),
    };
    world.add_character(player, body)?;
    world.board(player, rover, 0)?;
    Ok(Game {
        at,
        rover,
        car,
        player,
        view: VehicleView::new(8.5, 3.4),
        look: FreeLook::default(),
        from_seat: false,
        by_hand: false,
        tracks: Default::default(),
        dusty: 0.0,
        way: 0.0,
        was: world.world_transform(rover)?.w_axis.truncate(),
        touched: 1.0,
    })
}

impl Game {
    /// A driver of our own: the next point of the way, again every frame.
    fn by_itself(&self, world: &mut World) -> EngineResult<()> {
        let p = world.world_transform(self.rover)?.w_axis.truncate();
        match &self.at {
            Where::Hills => {
                let on = |z: f32| Vec3::new(places::track(z), p.y, z);
                world.drive_to(self.rover, on(p.z + 13.0), 11.0)?;
                world.drive_to(self.car, on(p.z + 34.0), 20.0)?;
            }
            Where::Moon(_) => {
                let z = p.z + 16.0;
                world.drive_to(self.rover, Vec3::new((z / 40.0).sin() * 12.0, p.y, z), 10.0)?;
            }
            Where::Small(land) => {
                // Right round, over both poles of the moon's own.
                let (up, turned) = (
                    world.up_at(p),
                    world.land(*land).map(|l| l.place(Place::default())),
                );
                let axis = turned
                    .unwrap_or_default()
                    .to_matrix()
                    .transform_vector3(Vec3::X);
                let on = p - axis * p.dot(axis) + axis.cross(up).normalize_or_zero() * 12.0;
                world.drive_to(self.rover, on, 7.0)?;
            }
        }
        Ok(())
    }

    /// Dust off the rear wheels, and the grass they lay down.
    fn stir(&mut self, world: &mut World, dt: f32) -> EngineResult<()> {
        let Some(state) = world.vehicle(self.rover).cloned() else {
            return Ok(());
        };
        let airless = !matches!(self.at, Where::Hills);
        self.dusty += dt * state.speed.abs() * 2.5;
        let puff = self.dusty > 1.0;
        self.dusty = self.dusty.fract();
        for (side, wheel) in state.wheels.iter().rev().take(2).enumerate() {
            let Some(at) = wheel.touches else { continue };
            if puff && state.speed.abs() > 1.5 {
                let (color, up) = if airless {
                    (rgb(150, 148, 144), 1.3)
                } else {
                    (rgb(172, 148, 116), 0.8)
                };
                let dust = ParticleEmitter::new(at + state.up * 0.1)
                    .with_silhouette(ParticleSilhouette::Puff)
                    .with_blend(ParticleBlend::Alpha)
                    .with_size_over_life(SizeOverLife::Expand)
                    .with_color(Color { a: 0.16, ..color })
                    .with_secondary_color(Color { a: 0.1, ..color })
                    .with_velocity(state.up * up - state.velocity * 0.12)
                    .with_velocity_jitter(Vec3::splat(0.5))
                    .with_spread(Vec3::splat(0.15))
                    // Without air it falls back like a stone.
                    .with_acceleration(if airless {
                        state.up * -1.0
                    } else {
                        Vec3::Y * 0.1
                    })
                    .with_drag(if airless { 0.0 } else { 0.9 })
                    .with_size(0.3)
                    .with_lifetime(1.6)
                    .with_seed((self.way * 7.0) as u32 + side as u32)
                    .with_burst_count(5);
                world.particles_mut().burst(dust)?;
            }
            let track = &mut self.tracks[side];
            let here = Vec2::new(at.x, at.z);
            if !airless && track.back().is_none_or(|p| p.distance(here) > 1.3) {
                track.push_back(here);
                if track.len() > 40 {
                    track.pop_front();
                }
            }
        }
        if !airless {
            let ways = self.tracks.iter().filter(|t| t.len() > 1);
            let ways = ways.map(|t| Trodden {
                line: t.iter().copied().collect(),
                half_width: 0.3,
                flat: 0.85,
            });
            world.set_trodden(&ways.collect::<Vec<_>>())?;
        }
        Ok(())
    }

    /// In and out.
    fn door(&mut self, world: &mut World) -> EngineResult<()> {
        if world.riding(self.player).is_some() {
            // No room beside it: stay in.
            world.leave(self.player)?;
            return Ok(());
        }
        let feet = world.world_transform(self.player)?.w_axis.truncate();
        for vehicle in [self.rover, self.car] {
            let far = world
                .world_transform(vehicle)?
                .w_axis
                .truncate()
                .distance(feet);
            if far < REACH_M {
                return world.board(self.player, vehicle, 0);
            }
        }
        Ok(())
    }

    fn frame(&mut self, world: &mut World, frame: &Frame, shot: &str) -> EngineResult<()> {
        let input = &frame.input;
        if let Where::Small(land) = self.at {
            // Once round in two minutes.
            world.set_land_place(land, Place::default().with_yaw_deg(frame.time * 3.0))?;
            world.set_camera_land(Some(land));
        }
        if input.pressed(Key::F) {
            self.by_hand = true;
            self.door(world)?;
        }
        if input.pressed(Key::V) {
            self.from_seat = !self.from_seat;
        }
        let look = input.look_delta(0.12);
        let wish = input.move_xz();
        self.by_hand |= wish != Vec2::ZERO;
        if let Some((vehicle, _)) = world.riding(self.player) {
            if self.by_hand {
                world.drive(vehicle, Drive::from_input(input))?;
            } else {
                self.by_itself(world)?;
            }
            if input.pressed(Key::R) {
                world.right_vehicle(vehicle)?;
            }
            self.view.look(look);
            if self.from_seat || shot == "seat" {
                let eye = if vehicle == self.rover {
                    rover::EYE
                } else {
                    Vec3::new(0.35, 1.25, 0.1)
                };
                self.view.ride(world, vehicle, eye)?;
            } else {
                self.view.follow(world, vehicle, frame.dt)?;
            }
            frame.ui.text(
                Anchor::Bottom,
                "WASD drive, Space brake, F get out, V view, R help it up",
            );
        } else {
            let up = world.up_at(world.world_transform(self.player)?.w_axis.truncate());
            self.look.turn(look.0, look.1, 0.0);
            self.look.settle(up, frame.dt);
            world.walk(self.player, self.look.direction(wish, 0.0) * 3.0)?;
            let eye = world.world_transform(self.player)?.w_axis.truncate() + up * EYE;
            world.look_first_person_up(eye, self.look.forward(), up);
            frame
                .ui
                .text(Anchor::Bottom, "WASD walk, F get into what is near");
        }
        self.stir(world, frame.dt)?;
        let m = world.world_transform(self.rover)?;
        let p = m.w_axis.truncate();
        if shot == "side" {
            let eye = m.transform_point3(Vec3::new(-5.0, 1.5, 4.0));
            world.look_at_up(eye, p + m.transform_vector3(Vec3::Y) * 0.9, world.up_at(p));
        } else if shot == "car" {
            self.view.follow(world, self.car, frame.dt)?;
        }
        if let Where::Moon(moon) = &mut self.at {
            moon.follow(world)?;
        }
        self.judge(world, frame, p);
        Ok(())
    }

    fn judge(&mut self, world: &mut World, frame: &Frame, p: Vec3) {
        let Some(state) = world.vehicle(self.rover).cloned() else {
            return;
        };
        self.way += p.distance(self.was);
        self.was = p;
        let on = state.touching() as f32 / 6.0;
        self.touched += (on - self.touched) * (frame.dt * 0.5).min(1.0);
        world.check("the rover stays on its wheels", state.upright > 0.5);
        world.check("its wheels keep to the ground", self.touched > 0.5);
        world.check(
            "it gets on",
            frame.time < 6.0 || self.by_hand || self.way > 12.0,
        );
        world.report("driven_m", self.way);
        world.report("speed_mps", state.speed);
        world.report("upright", state.upright);
        world.report("at", format!("{p:.1}"));
        world.report("wheels_on_the_ground", self.touched);
    }
}

fn main() -> EngineResult<()> {
    let name = engine::env::text("VEHICLES").unwrap_or_else(|| "hills".into());
    let shot = engine::env::text("VEHICLES_VIEW").unwrap_or_default();
    let mut game = None;
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("vehicles", settings, move |world, frame| {
        if frame.first {
            game = Some(build(world, &name)?);
        }
        let Some(game) = &mut game else { return Ok(()) };
        game.frame(world, frame, &shot)
    })
}
