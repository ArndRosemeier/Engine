//! The rover's look: a hull of flat plates and wheels with lugs, made by code.
use engine::prelude::*;

type Rgb = [u8; 3];
const PALE: Rgb = [214, 212, 204];
const DARK: Rgb = [58, 61, 64];
const GLASS: Rgb = [13, 17, 21];
const TYRE: Rgb = [44, 41, 38];
const STEEL: Rgb = [128, 131, 134];
const ORANGE: Rgb = [214, 98, 30];
pub const RADIUS: f32 = 0.5;
pub const WIDTH: f32 = 0.36;
/// Half the track, and where the axles are. The origin is on the ground.
const SIDE: f32 = 1.02;
const AXLES: [f32; 3] = [1.75, -0.35, -1.75];

/// One cut across the hull: how far ahead, and (half width, height) upwards.
type Cut<const N: usize> = (f32, [(f32, f32); N]);

/// Parts of one surface after the other: a mesh takes its surface whole.
fn surface(all: &mut Mesh, part: &mut Mesh, now: [f32; 3]) -> EngineResult<()> {
    all.append_translated(part, Vec3::ZERO)?;
    *part = Mesh::new();
    let [roughness, metallic, emission] = now;
    part.set_surface_material(SurfaceMaterial {
        roughness,
        metallic,
        emission,
        ..SurfaceMaterial::DEFAULT
    });
    Ok(())
}

/// A flat end, with any number of corners.
fn cap(m: &mut Mesh, ring: &[engine::mesh::PointId]) -> EngineResult<()> {
    (ring[1..].windows(2)).try_for_each(|two| m.add_triangle(ring[0], two[0], two[1]))
}

/// Flat plates between cuts given from the nose back, closed at both ends.
fn plates<const N: usize>(m: &mut Mesh, cuts: &[Cut<N>], [r, g, b]: Rgb) -> EngineResult<()> {
    let mut ring = |(z, cut): &Cut<N>| -> EngineResult<Vec<_>> {
        let left = cut.iter().map(|(x, y)| (*x, *y));
        let right = cut.iter().rev().map(|(x, y)| (-*x, *y));
        (left.chain(right))
            .map(|(x, y)| {
                let p = m.add_point((x, y, *z))?;
                m.set_point_color(p, rgb(r, g, b))?;
                Ok(p)
            })
            .collect()
    };
    let rings = cuts
        .iter()
        .map(&mut ring)
        .collect::<EngineResult<Vec<_>>>()?;
    for two in rings.windows(2) {
        let n = two[0].len();
        for i in 0..n {
            let j = (i + 1) % n;
            // Two triangles: the four corners seldom lie in one plane.
            m.add_triangle(two[1][i], two[1][j], two[0][j])?;
            m.add_triangle(two[1][i], two[0][j], two[0][i])?;
        }
    }
    cap(m, &rings[0])?;
    let back: Vec<_> = rings[rings.len() - 1].iter().rev().copied().collect();
    cap(m, &back)
}

/// A box with its corners cut, turned by `turn` about its own middle.
fn block(m: &mut Mesh, at: Vec3, size: Vec3, turn: Quat, [r, g, b]: Rgb) -> EngineResult<()> {
    let (h, c) = (size * 0.5, size.min_element() * 0.22);
    let ring = |x: f32, y: f32| {
        [
            (x - c, -y),
            (x, c - y),
            (x, y - c),
            (x - c, y),
            (c - x, y),
            (-x, y - c),
            (-x, c - y),
            (c - x, -y),
        ]
    };
    let cuts = [(h.z, c), (h.z - c, 0.0), (c - h.z, 0.0), (-h.z, c)];
    let mut rings = Vec::new();
    for (z, less) in cuts {
        let mut ids = Vec::new();
        for (x, y) in ring(h.x - less, h.y - less) {
            let p = m.add_point(at + turn * Vec3::new(x, y, z))?;
            m.set_point_color(p, rgb(r, g, b))?;
            ids.push(p);
        }
        rings.push(ids);
    }
    for two in rings.windows(2) {
        for i in 0..8 {
            let j = (i + 1) % 8;
            m.add_quad(two[1][i], two[1][j], two[0][j], two[0][i])?;
        }
    }
    cap(m, &rings[0])?;
    let back: Vec<_> = rings[3].iter().rev().copied().collect();
    cap(m, &back)
}

/// Turned about X: (radius, x) from the inner side out.
fn turned(m: &mut Mesh, line: &[(f32, f32)], sides: usize, [r, g, b]: Rgb) -> EngineResult<()> {
    let mut rings = Vec::new();
    for (radius, x) in line {
        let mut ids = Vec::new();
        for i in 0..sides {
            let (s, c) = (i as f32 / sides as f32 * std::f32::consts::TAU).sin_cos();
            let p = m.add_point((*x, radius * c, radius * s))?;
            m.set_point_color(p, rgb(r, g, b))?;
            ids.push(p);
        }
        rings.push(ids);
    }
    for two in rings.windows(2) {
        for i in 0..sides {
            let j = (i + 1) % sides;
            m.add_quad(two[0][i], two[0][j], two[1][j], two[1][i])?;
        }
    }
    Ok(())
}

fn hull() -> EngineResult<Mesh> {
    let (mut all, mut m) = (Mesh::new(), Mesh::new());
    let no = Quat::IDENTITY;
    surface(&mut all, &mut m, [0.6, 0.5, 0.0])?;
    let belly = [
        (2.3, [(0.4, 0.78), (0.55, 0.9)]),
        (1.9, [(0.5, 0.56), (0.62, 0.95)]),
        (-2.2, [(0.5, 0.56), (0.62, 0.95)]),
        (-2.5, [(0.4, 0.78), (0.55, 0.95)]),
    ];
    plates(&mut m, &belly, DARK)?;
    surface(&mut all, &mut m, [0.42, 0.1, 0.0])?;
    plates(
        &mut m,
        &[
            (2.62, [(0.62, 0.86), (0.7, 0.96), (0.6, 1.08)]),
            (2.2, [(0.78, 0.84), (0.98, 1.06), (0.8, 1.26)]),
            (1.1, [(0.8, 0.84), (1.06, 1.18), (0.96, 1.42)]),
            (-1.9, [(0.8, 0.84), (1.08, 1.2), (0.98, 1.46)]),
            (-2.62, [(0.68, 0.9), (0.9, 1.2), (0.84, 1.42)]),
        ],
        PALE,
    )?;
    // The body behind the cabin, and a brow over the glass.
    plates(
        &mut m,
        &[
            (0.42, [(0.97, 1.38), (0.93, 1.6), (0.7, 2.14)]),
            (-0.3, [(0.98, 1.38), (0.95, 1.66), (0.74, 2.2)]),
            (-1.9, [(0.96, 1.38), (0.92, 1.66), (0.7, 2.1)]),
            (-2.56, [(0.82, 1.36), (0.8, 1.6), (0.62, 1.78)]),
        ],
        PALE,
    )?;
    plates(
        &mut m,
        &[
            (0.66, [(0.72, 2.07), (0.68, 2.12)]),
            (0.3, [(0.76, 2.1), (0.7, 2.17)]),
        ],
        PALE,
    )?;
    surface(&mut all, &mut m, [0.06, 0.0, 0.0])?;
    plates(
        &mut m,
        &[
            (2.0, [(0.6, 1.2), (0.56, 1.3)]),
            (1.5, [(0.82, 1.3), (0.7, 1.62)]),
            (0.9, [(0.9, 1.38), (0.7, 1.98)]),
            (0.4, [(0.91, 1.4), (0.7, 2.1)]),
        ],
        GLASS,
    )?;
    surface(&mut all, &mut m, [0.45, 0.15, 0.0])?;
    for s in [-1.0f32, 1.0] {
        let lean = |a: f32| Quat::from_rotation_z(s * a);
        // Posts over the glass, from the nose to the roof.
        let (a, b) = (
            Vec3::new(s * 0.57, 1.28, 1.98),
            Vec3::new(s * 0.71, 2.1, 0.5),
        );
        let along = Quat::from_rotation_arc(Vec3::Z, (b - a).normalize());
        block(
            &mut m,
            (a + b) * 0.5,
            Vec3::new(0.07, 0.07, a.distance(b)),
            along,
            PALE,
        )?;
        block(
            &mut m,
            Vec3::new(s * 0.83, 1.72, 0.86),
            Vec3::new(0.06, 0.78, 0.07),
            lean(0.33),
            PALE,
        )?;
        // Doors and lockers stand a little proud, each with its handle.
        for (z, long, high) in [(-0.1, 0.86, 0.46), (-0.95, 0.66, 0.4), (-1.62, 0.5, 0.36)] {
            block(
                &mut m,
                Vec3::new(s * 0.86, 1.88, z),
                Vec3::new(0.05, high, long),
                lean(0.38),
                PALE,
            )?;
            block(
                &mut m,
                Vec3::new(s * 0.965, 1.7, z),
                Vec3::new(0.04, 0.035, 0.2),
                no,
                ORANGE,
            )?;
        }
        // Guards over the wheels: three plates each.
        for z in AXLES {
            // The arm a wheel hangs on.
            let arm = Quat::from_rotation_z(s * -0.28);
            block(
                &mut m,
                Vec3::new(s * 0.7, 0.58, z),
                Vec3::new(0.56, 0.09, 0.2),
                arm,
                STEEL,
            )?;
            for (dz, y, tip) in [(0.48, 1.0, 0.75), (0.0, 1.2, 0.0), (-0.48, 1.0, -0.75)] {
                let tip = Quat::from_rotation_x(tip);
                block(
                    &mut m,
                    Vec3::new(s * 1.06, y, z + dz),
                    Vec3::new(0.42, 0.05, 0.56),
                    tip,
                    DARK,
                )?;
            }
        }
        block(
            &mut m,
            Vec3::new(s * 0.98, 0.72, 0.7),
            Vec3::new(0.14, 0.07, 1.0),
            no,
            DARK,
        )?;
        block(
            &mut m,
            Vec3::new(s * 0.62, 2.24, -0.85),
            Vec3::new(0.05, 0.05, 1.7),
            no,
            DARK,
        )?;
        for z in [-0.1, -0.85, -1.6] {
            block(
                &mut m,
                Vec3::new(s * 0.62, 2.18, z),
                Vec3::new(0.05, 0.12, 0.05),
                no,
                DARK,
            )?;
        }
    }
    // On the roof: a cooler with slats, a hatch, a mast; bumpers; a back door.
    block(
        &mut m,
        Vec3::new(0.0, 2.2, -1.1),
        Vec3::new(0.8, 0.16, 0.9),
        no,
        STEEL,
    )?;
    for i in 0..7 {
        let z = -0.76 - 0.11 * i as f32;
        block(
            &mut m,
            Vec3::new(0.0, 2.29, z),
            Vec3::new(0.68, 0.03, 0.05),
            no,
            DARK,
        )?;
    }
    block(
        &mut m,
        Vec3::new(0.0, 2.2, -0.2),
        Vec3::new(0.62, 0.08, 0.6),
        no,
        PALE,
    )?;
    block(
        &mut m,
        Vec3::new(-0.42, 2.55, -1.75),
        Vec3::new(0.03, 0.95, 0.03),
        no,
        DARK,
    )?;
    block(
        &mut m,
        Vec3::new(0.42, 2.32, -1.72),
        Vec3::new(0.2, 0.3, 0.2),
        no,
        STEEL,
    )?;
    block(
        &mut m,
        Vec3::new(0.0, 0.8, 2.62),
        Vec3::new(1.3, 0.16, 0.14),
        no,
        DARK,
    )?;
    block(
        &mut m,
        Vec3::new(0.0, 0.8, -2.66),
        Vec3::new(1.5, 0.16, 0.14),
        no,
        DARK,
    )?;
    block(
        &mut m,
        Vec3::new(0.0, 1.38, -2.62),
        Vec3::new(0.9, 0.66, 0.08),
        no,
        STEEL,
    )?;
    surface(&mut all, &mut m, [0.4, 0.0, 4.0])?;
    for s in [-1.0f32, 1.0] {
        block(
            &mut m,
            Vec3::new(s * 0.5, 1.0, 2.62),
            Vec3::new(0.22, 0.08, 0.05),
            no,
            [255, 246, 226],
        )?;
        block(
            &mut m,
            Vec3::new(s * 0.68, 1.14, -2.64),
            Vec3::new(0.14, 0.07, 0.05),
            no,
            [255, 40, 20],
        )?;
    }
    all.append_translated(&m, Vec3::ZERO)?;
    Ok(all)
}

/// Its origin is the hub; `s` is the side it is on, which the disc faces.
fn wheel(s: f32) -> EngineResult<Mesh> {
    let (mut all, mut m) = (Mesh::new(), Mesh::new());
    let (r, w) = (RADIUS, WIDTH * 0.5);
    // Seen from the other side a line runs the other way.
    let side = |line: &[(f32, f32)]| -> Vec<(f32, f32)> {
        let mut line: Vec<_> = line.iter().map(|(r, x)| (*r, x * s)).collect();
        if s < 0.0 {
            line.reverse();
        }
        line
    };
    surface(&mut all, &mut m, [0.9, 0.0, 0.0])?;
    let tyre = [
        (0.24, -w + 0.03),
        (0.4, -w),
        (r - 0.05, -w + 0.05),
        (r - 0.03, 0.0),
        (r - 0.05, w - 0.05),
        (0.4, w),
        (0.29, w - 0.02),
    ];
    turned(&mut m, &side(&tyre), 40, TYRE)?;
    for i in 0..36 {
        let a = Quat::from_rotation_x(i as f32 / 36.0 * std::f32::consts::TAU);
        let (x, skew) = if i % 2 == 0 {
            (w * 0.52, 0.35)
        } else {
            (-w * 0.52, -0.35)
        };
        let turn = a * Quat::from_rotation_y(skew);
        block(
            &mut m,
            a * Vec3::new(x, r - 0.03, 0.0),
            Vec3::new(w * 1.05, 0.06, 0.05),
            turn,
            TYRE,
        )?;
    }
    surface(&mut all, &mut m, [0.45, 0.6, 0.0])?;
    turned(
        &mut m,
        &side(&[
            (0.29, w - 0.02),
            (0.27, w - 0.06),
            (0.2, w - 0.02),
            (0.12, w - 0.01),
            (0.1, w + 0.03),
            (0.0, w + 0.03),
        ]),
        32,
        STEEL,
    )?;
    turned(
        &mut m,
        &side(&[(0.0, -w + 0.06), (0.24, -w + 0.06), (0.24, -w + 0.03)]),
        32,
        DARK,
    )?;
    for i in 0..6 {
        let a = Quat::from_rotation_x(i as f32 / 6.0 * std::f32::consts::TAU);
        block(
            &mut m,
            a * Vec3::new(s * (w - 0.02), 0.19, 0.0),
            Vec3::new(0.05, 0.13, 0.05),
            a,
            ORANGE,
        )?;
    }
    all.append_translated(&m, Vec3::ZERO)?;
    Ok(all)
}

/// The eye of whoever drives, in the rover's metres.
pub const EYE: Vec3 = Vec3::new(0.36, 1.82, 0.95);

/// Spawned, driving, with its lamps on.
pub fn put(world: &mut World, at: Place, cling: f32) -> EngineResult<EntityId> {
    let id = world.spawn(hull()?);
    world.set_place(id, at)?;
    let mut wheels = Vec::new();
    for z in AXLES {
        for s in [-1.0, 1.0] {
            let model = world.spawn(wheel(s)?);
            let w = Wheel::new((s * SIDE, RADIUS, z), RADIUS)
                .width(WIDTH)
                .model(model);
            // Ahead and astern they steer, the middle ones only push.
            wheels.push(if z.abs() > 1.0 { w.steers() } else { w });
        }
    }
    let seats = vec![Place::new(0.36, 0.9, 0.8), Place::new(-0.36, 0.9, 0.8)];
    let rover = Vehicle::wheeled(wheels)
        .mass(2600.0)
        .centre((0.0, 0.85, 0.0))
        .top_speed(17.0)
        .springs(1.3, 0.24)
        .clings(cling)
        .seats(seats);
    world.add_vehicle(id, rover)?;
    for x in [-0.5, 0.5] {
        let beam = Lamp::spot(
            Vec3::ZERO,
            Vec3::new(0.0, -0.12, 1.0),
            50.0,
            rgb(255, 244, 224),
            20.0,
            45.0,
        );
        let lamp = world.add_lamp(beam)?;
        world.attach_lamp(lamp, id, (x, 1.0, 2.75))?;
    }
    Ok(id)
}
