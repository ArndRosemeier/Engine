//! A city planned from a seed (`engine::city`): a river, a coast, an old town,
//! parks and towers, and every building down to its window frames and lit
//! rooms.
//!
//! WASD flies (right mouse button to look), Shift is fast, N is night.
//!
//! `CITY_VIEW=flight CITY_FLY=120` flies over it (metres a second);
//! `CITY_PX` is the error of its pieces in pixels.
//!
//! `CITY_VIEW=<name>` looks from a fixed place: `air`, `high`, `street`,
//! `quarter`, `old`, `river`, `roofs`, `vehicles`. `CITY_NIGHT=1` is a night,
//! `CITY_HOUR=17` another hour, `CITY_SEED=5` another city,
//! `CITY_RADIUS=1200` a smaller one.
mod land;
mod people;

use engine::city::{City, CityPeople, CitySpec, CityTraffic, VehicleKind, Zone};
use engine::glam::{Vec2, Vec3};
use engine::prelude::*;
use engine::stream::{StreamSettings, WorldStream};

fn number(name: &str) -> Option<f32> {
    engine::env::text(name)?.parse().ok()
}

fn light(world: &mut World, hour: f32) -> EngineResult<()> {
    // Eyes stay half shut at night, so that it looks like one.
    let dark = !(6.0..20.0).contains(&hour);
    let fair = SkyWeather {
        cover: 0.2,
        ..SkyWeather::CLEAR
    };
    world.set_physical_sky(Some(PhysicalSky::at_hour(hour).with_weather(fair)));
    world.set_atmosphere(Some(Atmosphere::earth().haze(2.5).distance_scale(2.0)))?;
    world.set_volumetric_clouds(Some(VolumetricClouds {
        shadows: 0.6,
        ..VolumetricClouds::cumulus()
    }))?;
    world.set_eye_adaptation(Some(
        EyeAdaptation::default()
            .speeds(20.0, 20.0)?
            .compensation(if dark { -1.5 } else { 0.45 })?
            .strength(if dark { 0.25 } else { 0.7 })?,
    ));
    world.set_weathering(Weathering::new(0.15, 0.55)?.edge_width(0.02)?);
    world.set_view_distance(30_000.0)
}

/// Where the eye is and what it looks at.
fn view(name: &str, city: &City, hour: f32) -> (Vec3, Vec3) {
    let plan = city.plan_of();
    let s = plan.spec();
    let on = |p: Vec2, up: f32| Vec3::new(p.x, plan.height(p) + up, p.y);
    // The middle of a street near a block of some kind, looking along it.
    let street = |zone: Zone, near: Vec2| {
        let mut all: Vec<_> = plan.blocks().iter().filter(|b| b.zone == zone).collect();
        all.sort_by(|a, b| a.middle.distance(near).total_cmp(&b.middle.distance(near)));
        let c = all.first().map_or(Vec2::ZERO, |b| b.middle);
        let mut best = (f32::MAX, Vec2::ZERO, Vec2::X);
        for st in plan.streets() {
            for w in st.path.windows(4) {
                let d = w[0].distance(c) - st.width * 1.5;
                if d < best.0 {
                    best = (d, w[0], (w[3] - w[0]).normalize_or(Vec2::X));
                }
            }
        }
        // With the sun in the back or beside, not in the eyes.
        let sun = PhysicalSky::at_hour(hour).sun();
        let away = if best.2.dot(Vec2::new(sun.x, sun.z)) > 0.0 {
            -1.0
        } else {
            1.0
        };
        (best.1, best.2 * away)
    };
    let walk = |zone: Zone, near: Vec2, aside: f32| {
        let (p, t) = street(zone, near);
        let eye = on(p + t.perp() * aside, 1.7);
        (
            eye,
            eye + Vec3::new(t.x * 30.0, 4.5, t.y * 30.0)
                - Vec3::new(t.perp().x, 0.0, t.perp().y) * aside * 1.3,
        )
    };
    let r = s.radius_m;
    match name {
        "street" => walk(Zone::Core, Vec2::new(0.0, s.core_m * 0.5), 5.0),
        "quarter" => walk(Zone::Homes, Vec2::new(0.0, s.core_m * 1.5), 4.0),
        "old" => {
            let old: Vec<Vec2> = plan
                .blocks()
                .iter()
                .filter(|b| b.zone == Zone::Old)
                .map(|b| b.middle)
                .collect();
            let c = old.iter().sum::<Vec2>() / old.len().max(1) as f32;
            walk(Zone::Old, c, 1.0)
        }
        "harbour" => {
            let c = s.coast_m.unwrap_or(r);
            let z = -(s.core_m * 0.55 + 60.0) + 260.0;
            (
                on(Vec2::new(c + 420.0, z - 330.0), 95.0),
                on(Vec2::new(c + 60.0, z), 0.0),
            )
        }
        "jetty" => {
            let c = s.coast_m.unwrap_or(r);
            let z = -(s.core_m * 0.55 + 60.0) + 260.0;
            (
                on(Vec2::new(c + 190.0, z - 120.0), 9.0),
                on(Vec2::new(c + 60.0, z + 40.0), 2.0),
            )
        }
        "church" => {
            let old: Vec<Vec2> = (plan.blocks().iter())
                .filter(|b| b.zone == Zone::Old)
                .map(|b| b.middle)
                .collect();
            let c = old.iter().sum::<Vec2>() / old.len().max(1) as f32;
            (on(c + Vec2::new(-150.0, -130.0), 75.0), on(c, 30.0))
        }
        "garden" => (on(Vec2::new(150.0, -120.0), 62.0), on(Vec2::ZERO, 40.0)),
        "village" => walk(Zone::Village, Vec2::new(-r * 0.5, 0.0), 2.0),
        "over" => (
            on(Vec2::new(-r * 1.1, -r * 0.5), r * 0.35),
            on(Vec2::ZERO, 0.0),
        ),
        "gardens" => walk(Zone::Gardens, Vec2::new(0.0, r * 0.8), 3.0),
        "river" => {
            let p = plan.bend(Vec2::new(-260.0, -(s.core_m * 0.55 + 60.0) + 6.0));
            (on(p, 4.0), on(p + Vec2::new(300.0, 30.0), 50.0))
        }
        // Straight over the middle (see `CITY_FLY`).
        "flight" => (
            Vec3::new(0.0, 450.0, -r * 0.9),
            Vec3::new(0.0, 250.0, -r * 0.9 + 1000.0),
        ),
        "vehicles" => (
            on(Vec2::new(0.0, -62.0), 2.2),
            on(Vec2::new(0.0, -40.0), 1.4),
        ),
        "roofs" => (Vec3::new(-420.0, 130.0, -250.0), Vec3::new(0.0, 60.0, 60.0)),
        "high" => (
            Vec3::new(-r * 1.1, r * 1.0, -r * 1.3),
            Vec3::new(r * 0.1, 0.0, 0.0),
        ),
        _ => {
            // From where the sun stands, a little to one side.
            let sun = PhysicalSky::at_hour(hour).sun();
            let from = Vec2::from_angle(0.7)
                .rotate(Vec2::new(sun.x, sun.z).normalize_or(Vec2::NEG_Y))
                * r
                * 0.85;
            (Vec3::new(from.x, 520.0, from.y), Vec3::new(0.0, 60.0, 0.0))
        }
    }
}

fn main() -> EngineResult<()> {
    let name = engine::env::text("CITY_VIEW").unwrap_or_default();
    let mut night = number("CITY_NIGHT").unwrap_or(0.0);
    let hour = number("CITY_HOUR").unwrap_or(if night > 0.0 { 20.6 } else { 14.5 });
    let spec = CitySpec {
        seed: number("CITY_SEED").unwrap_or(1.0) as u32,
        radius_m: number("CITY_RADIUS").unwrap_or(2600.0),
        bold: number("CITY_BOLD").unwrap_or(CitySpec::default().bold),
        ..CitySpec::default()
    };
    let spec = match spec.radius_m < 400.0 {
        true => CitySpec {
            river_m: 0.0,
            coast_m: None,
            ..spec
        },
        false => spec,
    };
    let city = City::plan(spec);
    let (mut eye, at) = view(&name, &city, hour);
    let d = (at - eye).normalize_or(Vec3::Z);
    let (mut yaw, mut pitch) = (d.x.atan2(d.z).to_degrees(), d.y.asin().to_degrees());
    let fly = number("CITY_FLY").unwrap_or(0.0);
    let ahead = Vec3::new(d.x, 0.0, d.z).normalize_or(Vec3::Z);
    let mut id = None;
    let mut traffic = None;
    let mut folk = None;
    let settings = Settings::default().window(1280, 720).vsync(false);
    Engine::run_with_settings("city", settings, move |world, frame| {
        if frame.input.mouse_down(MouseButton::Right) {
            let (a, b) = frame.input.look_delta(0.12);
            yaw += a;
            pitch = (pitch + b).clamp(-88.0, 88.0);
        }
        let fast = if frame.input.down(Key::Shift) {
            300.0
        } else {
            20.0
        };
        let way = frame.input.move_dir_xz(yaw) + Vec3::Y * frame.input.axis(Key::C, Key::Space);
        eye += (way * fast + ahead * fly) * frame.dt;
        world.look_first_person(eye, yaw, pitch);
        if frame.first {
            light(world, hour)?;
            let land = land::Land::new(world, city.plan_of().clone())?;
            let settings = StreamSettings {
                view_distance: 24_000.0,
                content_distance: land::FAR_M,
                ..StreamSettings::default()
            };
            world.set_stream(Some(
                WorldStream::new(land, settings).with_terrain(land::dress()?),
            ))?;
            world.prepare_stream(120.0);
            let pieces = city.spawn(
                world,
                PieceSettings::default()
                    .error_px(number("CITY_PX").unwrap_or(2.0))
                    .solid_within_m(60.0),
            )?;
            let ready = world.prepare_pieces(pieces, 120.0);
            world.report("pieces_ready", ready);
            city.set_night(world, night)?;
            id = Some(pieces);
            if name == "vehicles" {
                for (i, kind) in VehicleKind::ALL.into_iter().enumerate() {
                    let at = [
                        (-4.5, -54.0, 0.0),
                        (6.0, -50.0, 0.0),
                        (-13.0, -44.0, 2.5),
                        (9.0, -28.0, 9.0),
                        (-22.0, 10.0, 24.0),
                    ][i];
                    let y = city.plan_of().height(Vec2::new(at.0, at.1)) + at.2 + 0.14;
                    let id = world.spawn(kind.mesh(rgb(226, 224, 218), 2)?);
                    world.set_place(
                        id,
                        Place::new(at.0, y, at.1).with_yaw_deg(-145.0 + 30.0 * i as f32),
                    )?;
                }
            }
            folk = Some(CityPeople::new(people::crowds(world)?, 220.0, 400));
            traffic = Some(CityTraffic::new(world, city.plan_of(), 1.0)?);
        }
        if frame.input.pressed(Key::N) {
            night = 1.0 - night;
            city.set_night(world, night)?;
            world.set_physical_sky(Some(PhysicalSky::at_hour(if night > 0.0 {
                20.6
            } else {
                10.0
            })));
        }
        if let Some(t) = &traffic {
            t.update(world, 40.0 + frame.time)?;
        }
        city.light_streets(world, if night > 0.0 { 40 } else { 0 })?;
        if let Some(p) = &mut folk {
            p.update(world, city.plan_of(), 40.0 + frame.time, 1.0 - night * 0.6)?;
        }
        let Some(state) = id.and_then(|id| world.pieces_state(id)) else {
            return Ok(());
        };
        world.report("materials_ready", world.materials_ready());
        world.check("something of the city is always there", state.shown > 0);
        world.check("every piece could be made", state.problem.is_none());
        world.report("pieces_shown", state.shown);
        world.report("problem", format!("{:?}", state.problem));
        world.report("blocks", city.plan_of().blocks().len());
        world.report("building_parts", city.plan_of().building_parts());
        Ok(())
    })
}
