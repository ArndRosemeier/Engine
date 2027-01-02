//! A live camera on a mast, its picture on a monitor: land, trees, a pool
//! and a passing rover, ahead or straight down.
//!
//! The monitor is a mesh of its own shape with uv 0..1 and a custom
//! material that gives the picture back as light and draws a cross over it.
//! [`World::create_feed_texture`] makes the picture,
//! [`World::set_camera_feed`] says each frame where its camera is. Every
//! three seconds the camera turns from ahead to straight down and back.
use engine::prelude::*;
use engine::rng::smoothstep;

/// The picture, pixels.
const PICTURE: [u32; 2] = [1200, 400];

/// The picture as light, and a cross in its middle.
const MONITOR: &str = r#"
fn material(m: MaterialIn, base: MaterialOut) -> MaterialOut {
    var o = base;
    let p = abs(m.uv - vec2<f32>(0.5)) * vec2<f32>(3.0, 1.0);
    let w = fwidth(m.uv.y);
    let cross = step(min(p.x, p.y), w) * step(max(p.x, p.y), 0.06);
    o.color = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    o.emission = mix(base.color.rgb, vec3<f32>(1.0), cross);
    o.roughness = 0.8; o.metallic = 0.0;
    return o;
}
"#;

/// A monitor bent round whoever stands at the origin, `high` metres high.
fn monitor(radius: f32, half_deg: f32, high: f32) -> EngineResult<Mesh> {
    const STEPS: usize = 24;
    let mut mesh = Mesh::new();
    let mut last = None;
    for i in 0..=STEPS {
        let share = i as f32 / STEPS as f32;
        // +X is to the left of someone who looks along +Z.
        let (x, z) = ((0.5 - share) * 2.0 * half_deg).to_radians().sin_cos();
        let mut edge = |y: f32, v: f32| {
            let p = mesh.add_point(Vec3::new(x * radius, y, z * radius))?;
            mesh.set_point_uv(p, [share, v])?;
            Ok::<_, EngineError>(p)
        };
        let now = (edge(0.0, 1.0)?, edge(high, 0.0)?);
        if let Some((low, top)) = last.replace(now) {
            mesh.add_quad(low, now.0, now.1, top)?;
        }
    }
    Ok(mesh)
}

fn height(x: f32, z: f32) -> f32 {
    let bowl = 1.0 - smoothstep(9.0, 16.0, Vec2::new(x, z - 60.0).length());
    (x * 0.05).sin() * (z * 0.04).cos() * 1.5 - 2.2 * bowl
}

fn build(world: &mut World) -> EngineResult<TextureId> {
    world.set_physical_sky(Some(PhysicalSky::at_hour(16.0)));
    world.set_atmosphere(Some(Atmosphere::earth().haze(8.0).distance_scale(6.0)))?;
    world.set_volumetric_clouds(Some(VolumetricClouds::cumulus()))?;
    world.set_eye_adaptation(Some(EyeAdaptation::default()));
    let mut ground = Mesh::new();
    let side = 101;
    let mut points = Vec::new();
    for i in 0..side * side {
        let (x, z) = (
            (i % side) as f32 * 3.0 - 150.0,
            (i / side) as f32 * 3.0 - 60.0,
        );
        let p = ground.add_point(Vec3::new(x, height(x, z), z))?;
        ground.set_point_color(p, rgb(104, 118, 62))?;
        points.push(p);
    }
    for i in (0..side * (side - 1)).filter(|i| i % side + 1 < side) {
        ground.add_quad(
            points[i],
            points[i + side],
            points[i + side + 1],
            points[i + 1],
        )?;
    }
    ground.smooth_normals(60.0);
    world.spawn(ground);
    let pool = StillWater::fill(
        -1.0,
        Vec2::new(-20.0, 40.0),
        Vec2::new(20.0, 80.0),
        1.0,
        |x, z| Some(height(x, z)),
    )?;
    world.add_still_water(pool)?;
    let tree = tree_model(TreeSpecies::Birch, 3)?;
    let places = Scatter::new(5)
        .rect(-140.0, 15.0, 140.0, 230.0)
        .spacing(9.0)
        .on_ground(height)
        .only_where(|x, z| Vec2::new(x, z - 60.0).length() > 19.0 && x.abs() > 5.0)
        .places()?;
    world.spawn_lod_at(tree.lod_levels(), &places)?;

    let picture = world.create_feed_texture(PICTURE[0], PICTURE[1])?;
    let glass = world.add_material(CustomMaterial::new("monitor", MONITOR))?;
    let screen = world.spawn(monitor(3.0, 30.0, 1.05)?);
    world.set_place(screen, Place::new(0.0, 1.7, 0.0))?;
    world.set_entity_texture(screen, picture)?;
    world.set_custom_material(screen, glass)?;
    Ok(picture)
}

fn main() -> EngineResult<()> {
    let mut made = None;
    let settings = Settings::default()
        .window(1280, 720)
        .quality(Quality::High)
        .vsync(false);
    Engine::run_with_settings("camera feed", settings, move |world, frame| {
        if frame.first {
            let picture = build(world)?;
            let rover = world.spawn(Shape::box_at(
                Vec3::ZERO,
                (1.8, 1.2, 3.4),
                rgb(214, 96, 40),
            )?);
            made = Some((picture, rover));
        }
        let Some((picture, rover)) = made else {
            return Ok(());
        };
        let t = frame.time;
        let (x, z) = ((t * 0.7).sin() * 14.0, 34.0);
        world.set_place(
            rover,
            Place::new(x, height(x, z) + 0.6, z).with_yaw_deg(90.0),
        )?;

        // One camera on a mast 12 m high behind the monitor, one over the rover's track.
        let down = t % 6.0 > 3.0;
        let mast = Vec3::new(0.0, 12.0, if down { z } else { 6.0 });
        let feed = if down {
            CameraFeed::new(picture, mast, mast - Vec3::Y)
                .up(Vec3::Z)
                .fov(50.0)
        } else {
            CameraFeed::new(picture, mast, mast + Vec3::new(0.0, -0.28, 1.0)).fov(40.0)
        };
        world.set_camera_feed(Some(feed.smooth(true)))?;
        world.look_first_person((0.0, 2.0, 0.0), 0.0, 3.0);

        let wide = PICTURE[0] as f32 / PICTURE[1] as f32;
        let seen = feed.camera(1000.0).view_projection(wide);
        let at = seen.project_point3(Vec3::new(x, height(x, z), z));
        world.check(
            "the rover stays in the picture",
            at.x.abs() < 1.0 && at.y.abs() < 1.0,
        );
        frame.ui.text(
            Anchor::TopLeft,
            if down { "Straight down" } else { "Ahead" },
        );
        Ok(())
    })
}
