//! Flying a ship through a whole solar system (`StarSystem`, `Ship`,
//! `SpaceAnchor`): from a low orbit to a moon, into an orbit round it, and by
//! a leap to a ringed giant a billion kilometres off.
//!
//! It flies by itself until one touches the stick.
//!
//! * W and S pitch, A and D yaw, Q and E roll; Up and Down set the throttle;
//!   Space and C lift and sink
//! * 1 to 4: the autopilot flies to Tarn, Flint, Halcyon or Mere
//! * O: into an orbit round the body whose pull rules here
//! * F: free flight, where nothing but the engines and the pull acts, and back
//! * T: let time fly while coasting, up to 1000 times
//!
//! `STAR_FLIGHT_VIEW=<name>` starts at `tarn`, `flint`, `cruise` or
//! `halcyon`, and `STAR_FLIGHT_AT=<seconds>` starts that far into the flight.
// The ship of the ship_drives example, on the hull of zero_g.
#[path = "../../zero_g/src/hull.rs"]
#[allow(dead_code)]
mod hull;
#[path = "../../ship_drives/src/stern.rs"]
#[allow(dead_code)]
mod stern;
mod worlds;

use engine::prelude::*;
use worlds::{worlds, Worlds};

const BAYS: usize = 5;
/// The game's clock at the start, seconds.
const START_S: f64 = 4.0e5;

/// Everything there is between frames.
struct Flight {
    worlds: Worlds,
    stars: SpaceSky,
    ship: Ship,
    anchor: SpaceAnchor,
    time: f64,
    warp: f64,
    throttle: f64,
    /// The autopilot's list, as long as nobody touched the stick.
    tour: Vec<ShipGoal>,
    body: EntityId,
    drives: Vec<PlumeId>,
    /// How the camera is turned: it follows the ship a little late.
    look: Quat,
    /// The last thing that happened, and for how long to show it.
    news: (String, f32),
}

fn galaxy() -> EngineResult<SpaceSky> {
    let mut band = GalaxyGlow::new(17);
    band.pole = Vec3::new(0.45, 0.82, -0.35);
    band.centre = Vec3::new(0.3, 0.2, 0.93);
    let glow = SkyGlow::from_fn(384, |d| band.light(d) * 0.35)?;
    let stars = scattered_stars(12, 60_000, Some(&glow));
    Ok(SpaceSky::new(stars).glow(glow))
}

/// In a round orbit over a body's day side, and the way it goes.
fn orbiting(w: &Worlds, body: BodyKey, altitude_m: f64, time: f64) -> (SpaceMotion, SpaceFrame) {
    let b = w.system.body(body);
    // The sun stands at the system's zero.
    let sun = -w.system.place(body, time).normalize();
    let side = sun.cross(DVec3::Y).normalize();
    let up = (sun * 0.75 + side * 0.5 + DVec3::Y * 0.35).normalize();
    let ahead = (-side - up * (-side).dot(up)).normalize();
    let r = b.radius_m + altitude_m;
    let turn = Quat::from_mat3(&engine::glam::Mat3::from_cols(
        up.cross(ahead).as_vec3(),
        up.as_vec3(),
        ahead.as_vec3(),
    ));
    let motion = SpaceMotion {
        at: up * r,
        velocity: ahead * (b.gm() / r).sqrt(),
        turn: turn.as_dquat().normalize(),
    };
    (motion, SpaceFrame::Around(body))
}

fn setup(world: &mut World, view: &str, skip_s: f64) -> EngineResult<Flight> {
    world.set_sky(None);
    world.set_haze(None);
    world.set_view_distance(90_000.0)?;
    world.set_ambient_occlusion(Some(AmbientOcclusion::default()));
    world.set_weathering(Weathering::new(0.9, 0.9)?.edge_width(0.05)?);
    let body = world.spawn_pivot(Place::new(0.0, 0.0, 0.0));
    let made = stern::build(BAYS)?;
    for mesh in made.meshes {
        let id = world.spawn(mesh);
        world.attach(id, body, Place::new(0.0, 0.0, 0.0))?;
    }
    let mut drives = Vec::new();
    for (i, mouth) in made.mouths.iter().enumerate() {
        let jet = Plume::drive(*mouth, Vec3::NEG_Z, stern::MOUTH)
            .seed(i as u32)
            .throttle(0.0);
        drives.push(world.plumes_mut().spawn_on(body, jet)?);
    }
    let w = worlds()?;
    let round = |body, altitude_m| ShipGoal::Orbit { body, altitude_m };
    let tour = match view {
        "halcyon" | "cruise" => vec![ShipGoal::Approach(w.halcyon())],
        _ => vec![
            round(w.flint(), 3.0e5),
            ShipGoal::Approach(w.halcyon()),
            round(w.goals[3], 4.0e5),
        ],
    };
    let (motion, frame) = match view {
        "flint" => orbiting(&w, w.flint(), 3.0e5, START_S),
        "halcyon" => {
            let (mut motion, frame) = orbiting(&w, w.halcyon(), 1.3e8, START_S);
            // Nose down, or the giant is under the floor.
            motion.turn *= Quat::from_rotation_x(1.1).as_dquat();
            (motion, frame)
        }
        _ => orbiting(&w, w.tarn(), 4.0e5, START_S),
    };
    let leap = Leap {
        seconds: 6.0,
        ..Leap::default()
    };
    let mut ship = Ship::new(ShipSpec::default().leap(leap), motion, frame);
    ship.set_mode(FlightMode::Free);
    let anchor = SpaceAnchor::new(frame, motion.at);
    let mut flight = Flight {
        worlds: w,
        stars: galaxy()?,
        ship,
        anchor,
        time: START_S,
        warp: 1.0,
        throttle: 0.0,
        tour,
        body,
        drives,
        look: motion.turn.as_quat(),
        news: (String::new(), 0.0),
    };
    let steps = (skip_s * 60.0) as u32;
    for _ in 0..steps {
        flight.fly(1.0 / 60.0, &Helm::default());
    }
    flight.anchor.near(
        &flight.worlds.system,
        flight.ship.motion(),
        flight.ship.frame(),
        0.0,
        flight.time,
    );
    let seen = flight.in_world();
    flight.look = seen.turn.as_quat();
    Ok(flight)
}

impl Flight {
    fn name(&self, body: BodyKey) -> &str {
        &self.worlds.system.body(body).name
    }

    fn in_world(&self) -> SpaceMotion {
        let (motion, frame) = (self.ship.motion(), self.ship.frame());
        self.anchor
            .to_world(&self.worlds.system, motion, frame, self.time)
    }

    /// Time passes for the ship and for the autopilot's list.
    fn fly(&mut self, dt: f64, helm: &Helm) {
        let steady = self.time - START_S > 4.0;
        if steady && self.ship.autopilot().is_none() && self.news.1 <= 0.0 && !self.tour.is_empty()
        {
            let goal = self.tour.remove(0);
            self.ship.go(goal);
        }
        let dt = dt * self.warp;
        self.ship.step(&self.worlds.system, self.time, dt, helm);
        self.time += dt;
        self.news.1 -= dt as f32;
        for event in self.ship.take_events() {
            let text = match event {
                ShipEvent::Arrived(goal) => format!("Arrived at {}", self.name(goal.body())),
                ShipEvent::Entered(body) => format!("{} pulls now", self.name(body)),
                ShipEvent::LeapBegan => "Leap".into(),
                ShipEvent::Struck(body, v) => format!("Struck {} at {v:.0} m/s", self.name(body)),
                ShipEvent::Touchdown(body, _) => format!("Landed on {}", self.name(body)),
                ShipEvent::Liftoff(_) | ShipEvent::LeapEnded => continue,
            };
            self.news = (text, 4.0);
        }
    }

    fn keys(&mut self, frame: &Frame) -> Helm {
        let input = &frame.input;
        let axis = |down, up| f64::from(input.axis(down, up));
        self.throttle =
            (self.throttle + axis(Key::Down, Key::Up) * f64::from(frame.dt) * 0.5).clamp(0.0, 1.0);
        let helm = Helm {
            pitch: axis(Key::S, Key::W),
            yaw: axis(Key::D, Key::A),
            roll: axis(Key::Q, Key::E),
            throttle: self.throttle,
            strafe: 0.0,
            lift: axis(Key::C, Key::Space),
        };
        if helm != Helm::default() {
            self.ship.take_over();
            self.tour.clear();
            self.warp = 1.0;
        }
        let keys = [Key::Digit1, Key::Digit2, Key::Digit3, Key::Digit4];
        let mut goal = None;
        for (key, body) in keys.into_iter().zip(self.worlds.goals) {
            if input.pressed(key) {
                goal = Some(ShipGoal::Approach(body));
            }
        }
        if input.pressed(Key::O) {
            goal = self.ship.body().map(|body| ShipGoal::Orbit {
                body,
                altitude_m: self.worlds.system.body(body).radius_m * 0.15,
            });
        }
        if let Some(goal) = goal {
            (self.throttle, self.warp) = (0.0, 1.0);
            self.tour.clear();
            self.ship.go(goal);
        }
        let free = self.ship.mode() == FlightMode::Free;
        if input.pressed(Key::F) {
            self.tour.clear();
            self.ship.set_mode(if free {
                FlightMode::Assisted
            } else {
                FlightMode::Free
            });
        }
        if input.pressed(Key::T) {
            self.warp = if self.warp >= 1000.0 {
                1.0
            } else {
                self.warp * 10.0
            };
        }
        if !free || self.ship.autopilot().is_some() {
            self.warp = 1.0;
        }
        helm
    }

    /// The sky, the ship and the camera of this frame.
    fn show(&mut self, world: &mut World, frame: &Frame) -> EngineResult<()> {
        let system = &self.worlds.system;
        let (motion, told) = (self.ship.motion(), self.ship.frame());
        self.anchor.near(system, motion, told, 0.0, self.time);
        let seen = self.in_world();
        let turn = seen.turn.as_quat();
        world.set_place(self.body, Place::new(0.0, 0.0, 0.0).with_rotation(turn))?;

        self.look = self
            .look
            .slerp(turn, 1.0 - (-frame.dt * 2.5).exp())
            .normalize();
        let eye = self.look * Vec3::new(-16.0, 17.0, -76.0);
        world.look_at_up(eye, turn * Vec3::new(0.0, 5.0, 30.0), self.look * Vec3::Y);

        let mut sky = self.anchor.sky(system, &self.stars, eye, self.time);
        // A leap is this example's own: the stars rush by.
        let leap = self.ship.leaping().unwrap_or(0.0) as f32;
        let rush = (leap * std::f32::consts::PI).sin().max(0.0);
        sky.rush = turn * Vec3::Z * (rush * 0.95);
        world.set_space_sky(Some(sky))?;

        let pushed = (self.ship.felt().z / 300.0).clamp(0.0, 1.0) as f32;
        let burn = pushed.max(self.throttle as f32).max(rush);
        for id in &self.drives {
            if let Some(p) = world.plumes_mut().get_mut(*id) {
                p.throttle += (burn - p.throttle) * (1.0 - (-frame.dt * 3.0).exp());
            }
        }
        Ok(())
    }

    /// Names and distances where the worlds stand, and the ship's numbers.
    fn hud(&self, world: &mut World, frame: &Frame) {
        let ui = &frame.ui;
        let pale = rgb(176, 190, 212);
        let system = &self.worlds.system;
        let zero = SpaceMotion::at(DVec3::ZERO);
        for key in self.worlds.goals {
            let to = self
                .anchor
                .to_world(system, zero, SpaceFrame::Around(key), self.time)
                .at;
            let b = system.body(key);
            let way = far(to.length() - b.radius_m);
            ui.text_styled(Anchor::TopRight, format!("{}  {way}", b.name), 15.0, pale);
        }
        let speed = far(self.ship.motion().velocity.length());
        let mode = match (self.ship.autopilot(), self.ship.mode()) {
            (Some((goal, stage)), _) => {
                format!("autopilot to {}: {stage:?}", self.name(goal.body()))
            }
            (None, FlightMode::Free) => "free flight".into(),
            (None, FlightMode::Assisted) => "assisted".into(),
        };
        let high = far(self.ship.altitude_m());
        let by = self.ship.body().map_or("", |b| self.name(b));
        ui.text_styled(
            Anchor::BottomLeft,
            format!("{speed}/s, {high} over {by}"),
            17.0,
            pale,
        );
        ui.text_styled(
            Anchor::BottomLeft,
            format!("{mode}  x{:.0}", self.warp),
            15.0,
            pale,
        );
        if self.news.1 > 0.0 {
            ui.text_styled(Anchor::Top, &self.news.0, 20.0, rgb(236, 214, 168));
        }
        world.report("altitude_m", self.ship.altitude_m());
        world.report("speed_mps", self.ship.motion().velocity.length());
        world.report("flight", mode);
        world.report("at", by.to_string());
    }
}

/// A length in the unit that suits it.
fn far(metres: f64) -> String {
    match metres.abs() {
        m if m < 1.0e4 => format!("{metres:.0} m"),
        m if m < 1.0e9 => format!("{:.0} km", metres / 1.0e3),
        _ => format!("{:.1} million km", metres / 1.0e9),
    }
}

fn main() -> EngineResult<()> {
    let view = engine::env::text("STAR_FLIGHT_VIEW").unwrap_or_default();
    let skip_s = engine::env::number("STAR_FLIGHT_AT").unwrap_or(0.0f32);
    let mut flight: Option<Flight> = None;
    let settings = Settings::default().window(1280, 720).vsync(false);
    Engine::run_with_settings("star flight", settings, move |world, frame| {
        if flight.is_none() {
            flight = Some(setup(world, &view, f64::from(skip_s))?);
        }
        let Some(f) = &mut flight else { return Ok(()) };
        let helm = f.keys(frame);
        f.fly(f64::from(frame.dt), &helm);
        f.show(world, frame)?;
        f.hud(world, frame);
        world.check("the ship stays over the ground", f.ship.altitude_m() > 0.0);
        world.check(
            "the ship is where the camera looks",
            f.in_world().at.length() < 1.0,
        );
        Ok(())
    })
}
