//! The stern: a plated wall with a frame round it, four engine bells with
//! their pipes and struts, and small thrusters on the sides.
use crate::hull::{self, Hull};
use engine::glam::{Vec2, Vec3};
use engine::prelude::*;
use std::f32::consts::TAU;

/// Radius of a drive's mouth.
pub const MOUTH: f32 = 2.45;
/// From the wall to the mouths.
const LONG: f32 = 5.2;
/// Half the hull's width and height, and its cut corners (see hull.rs).
const HALF: Vec2 = Vec2::new(9.0, 6.0);
const CUT: f32 = 3.2;

/// The hull with its stern, and where jets come out of it.
pub struct Ship {
    pub meshes: Vec<Mesh>,
    pub mouths: Vec<Vec3>,
    pub thrusters: Vec<(Vec3, Vec3)>,
}

/// One ring of a turned piece: how far along, how wide, its colour.
type Ring = (f32, f32, Color);

/// A piece turned on an axis from `at` along `way`. Every ring has its own
/// points, so edges stay sharp. `inside` turns the faces inwards.
fn turned(
    mesh: &mut Mesh,
    at: Vec3,
    way: Vec3,
    rings: &[Ring],
    sides: u32,
    inside: bool,
) -> EngineResult<()> {
    let z = way.normalize();
    let x = z.any_orthonormal_vector();
    let y = z.cross(x);
    let mut lay = |(along, wide, color): Ring| -> EngineResult<Vec<_>> {
        (0..sides)
            .map(|i| {
                let a = i as f32 / sides as f32 * TAU;
                let p = at + z * along + (x * a.cos() + y * a.sin()) * wide;
                let id = mesh.add_point(p)?;
                mesh.set_point_color(id, color)?;
                Ok(id)
            })
            .collect()
    };
    let mut bands = Vec::new();
    for pair in rings.windows(2) {
        bands.push((lay(pair[0])?, lay(pair[1])?));
    }
    for (a, b) in bands {
        for i in 0..sides as usize {
            let j = (i + 1) % sides as usize;
            if inside {
                mesh.add_quad(a[i], b[i], b[j], a[j])?;
            } else {
                mesh.add_quad(a[i], a[j], b[j], b[i])?;
            }
        }
    }
    Ok(())
}

/// Metal that has been hot: straw, bronze and blue bands on dark steel.
fn stained(heat: f32, dark: f32) -> Color {
    let bands = [
        (0.0, [66.0, 62.0, 60.0]),
        (0.35, [104.0, 86.0, 62.0]),
        (0.55, [122.0, 78.0, 56.0]),
        (0.72, [84.0, 70.0, 98.0]),
        (0.88, [70.0, 88.0, 116.0]),
        (1.0, [112.0, 112.0, 112.0]),
    ];
    let i = bands.iter().rposition(|b| b.0 <= heat).unwrap_or(0).min(4);
    let (a, b) = (bands[i], bands[i + 1]);
    let t = ((heat - a.0) / (b.0 - a.0)).clamp(0.0, 1.0);
    let c = |k: usize| ((a.1[k] + (b.1[k] - a.1[k]) * t) * dark) as u8;
    rgb(c(0), c(1), c(2))
}

/// The bell's width `s` of the way from its neck to its mouth.
fn bell(s: f32) -> f32 {
    MOUTH * (0.44 + 0.56 * (1.0 - (1.0 - s).max(0.0).powf(1.9)))
}

/// A drive with its bell's mouth `LONG` behind the wall.
fn drive(solid: &mut Mesh, bright: &mut Mesh, wall: Vec3) -> EngineResult<()> {
    let way = Vec3::NEG_Z;
    // The chamber: a stepped drum the bell grows out of.
    let iron = rgb(74, 70, 68);
    let drum: Vec<Ring> = vec![
        (0.0, 2.3, iron),
        (0.5, 2.3, iron),
        (0.62, 2.05, rgb(120, 112, 98)),
        (1.05, 2.05, rgb(120, 112, 98)),
        (1.15, 1.45, iron),
        (1.6, 1.2, stained(0.2, 0.8)),
    ];
    turned(solid, wall, way, &drum, 40, false)?;
    // The bell: hoops round it, close together near the neck.
    let from = 1.5;
    let long = LONG - from;
    let mut skin: Vec<Ring> = Vec::new();
    let hoops = 15;
    for i in 0..hoops {
        let s = (i as f32 / hoops as f32).powf(0.85);
        let next = ((i + 1) as f32 / hoops as f32).powf(0.85);
        let hoop = s + (next - s) * 0.34;
        let heavy = i % 5 == 4 || i == hoops - 1;
        let up = if heavy { 0.2 } else { 0.085 };
        let c = stained(1.0 - s, if heavy { 0.75 } else { 1.0 });
        let low = stained(1.0 - s, 0.62);
        for (at, more, color) in [
            (s, 0.0, low),
            (hoop, 0.0, low),
            (hoop, up, c),
            (next, up, c),
        ] {
            skin.push((from + long * at, bell(at) + 0.07 + more, color));
        }
    }
    let lip = skin[skin.len() - 1];
    skin.push((LONG + 0.05, lip.1, lip.2));
    skin.push((LONG + 0.05, MOUTH, stained(0.1, 1.0)));
    turned(solid, wall, way, &skin, 48, false)?;
    // The inside, smooth but for the channels that cool it.
    let mut lining: Vec<Ring> = Vec::new();
    for i in 0..=14 {
        let s = i as f32 / 14.0;
        lining.push((from + long * s, bell(s), rgb(196, 192, 188)));
    }
    turned(bright, wall, way, &lining, 48, true)?;
    let c = rgb(230, 230, 230);
    turned(
        bright,
        wall,
        way,
        &[(from, 0.0, c), (from, bell(0.0), c)],
        48,
        false,
    )?;
    for i in 0..48 {
        let a = i as f32 / 48.0 * TAU;
        let out = Vec3::new(a.cos(), a.sin(), 0.0);
        for k in 0..6 {
            let (s0, s1) = (k as f32 / 6.0, (k + 1) as f32 / 6.0);
            let p = |s: f32| wall + way * (from + long * s) + out * (bell(s) - 0.015);
            rod(bright, p(s0), p(s1), 0.035, rgb(150, 146, 144))?;
        }
    }
    // Rods that steer the bell, from the wall to a hoop.
    for i in 0..4 {
        let a = (i as f32 + 0.5) / 4.0 * TAU;
        let out = Vec3::new(a.cos(), a.sin(), 0.0);
        let foot = wall + out * 2.62;
        let head = wall + way * 3.2 + out * (bell(0.46) + 0.2);
        let elbow = foot + (head - foot) * 0.55;
        rod(solid, foot, elbow, 0.15, rgb(132, 124, 110))?;
        rod(solid, elbow, head, 0.08, rgb(176, 170, 160))?;
        rod(solid, foot, foot + way * 0.3, 0.26, iron)?;
    }
    Ok(())
}

fn rod(mesh: &mut Mesh, a: Vec3, b: Vec3, r: f32, color: Color) -> EngineResult<()> {
    let rod = Mesh::cylinder((a + b) * 0.5, b - a, r, (b - a).length(), 12, color)?;
    mesh.append_translated(&rod, Vec3::ZERO)
}

/// A thick pipe with hoops that leaves the wall, bends and goes back in.
fn pipe(mesh: &mut Mesh, a: Vec3, b: Vec3, out: f32, r: f32, color: Color) -> EngineResult<()> {
    let at = |s: f32| {
        let arc = (s * std::f32::consts::PI).sin().max(0.0).powf(0.45);
        a.lerp(b, s) + Vec3::NEG_Z * out * arc
    };
    let n = 14;
    for i in 0..n {
        let (p, q) = (at(i as f32 / n as f32), at((i + 1) as f32 / n as f32));
        rod(mesh, p, q, r, color)?;
        let way = (q - p).normalize();
        rod(
            mesh,
            q - way * 0.06,
            q + way * 0.06,
            r * 1.22,
            rgb(70, 66, 64),
        )?;
    }
    Ok(())
}

/// The wall that closes the hull, and the heavy frame round it.
fn wall(out: &mut Hull, back: f32) -> EngineResult<()> {
    let (w, h) = (HALF.x, HALF.y);
    let ring = [
        Vec2::new(w - CUT, h),
        Vec2::new(w, h - CUT),
        Vec2::new(w, CUT - h),
        Vec2::new(w - CUT, -h),
        Vec2::new(CUT - w, -h),
        Vec2::new(-w, CUT - h),
        Vec2::new(-w, h - CUT),
        Vec2::new(CUT - w, h),
    ];
    let dark = rgb(38, 36, 36);
    let mesh = &mut out.solid;
    let mut ids = Vec::new();
    for p in ring {
        let id = mesh.add_point(Vec3::new(p.x, p.y, back))?;
        mesh.set_point_color(id, dark)?;
        ids.push(id);
    }
    // Clockwise seen from the front of the ship is right from behind.
    for i in 1..7 {
        mesh.add_triangle(ids[0], ids[i], ids[i + 1])?;
    }
    for i in 0..8 {
        let (a, b) = (ring[i], ring[(i + 1) % 8]);
        let p = |v: Vec2, z: f32| Vec3::new(v.x, v.y, back - z);
        rod(mesh, p(a, 0.1), p(b, 0.1), 0.42, rgb(96, 90, 82))?;
        rod(
            mesh,
            p(a * 0.955, 0.2),
            p(b * 0.955, 0.2),
            0.16,
            rgb(142, 96, 58),
        )?;
        rod(mesh, p(a, -0.7), p(a, 0.7), 0.6, rgb(64, 60, 58))?;
    }
    let inside = |p: Vec2| p.x.abs() + p.y.abs() < w + h - CUT - 0.5;
    let size = Vec2::new(w - 0.6, h - 0.6) * 2.0;
    let keep = move |a: Vec2, b: Vec2| {
        [a, b, Vec2::new(a.x, b.y), Vec2::new(b.x, a.y)]
            .into_iter()
            .all(inside)
    };
    hull::end_wall(out, Vec3::new(0.0, 0.0, back), size, 31, keep)
}

/// A hull of `bays` bays with its stern on.
pub fn build(bays: usize) -> EngineResult<Ship> {
    let mut ship = hull::hull(bays, 5, &[])?;
    let back = -hull::length(bays) * 0.5;
    wall(&mut ship, back)?;
    let mut bright = Mesh::new();
    let mut mouths = Vec::new();
    for (x, y) in [(-4.4, 2.9), (4.4, 2.9), (-4.4, -2.9), (4.4, -2.9)] {
        let at = Vec3::new(x, y, back);
        drive(&mut ship.solid, &mut bright, at)?;
        mouths.push(at + Vec3::NEG_Z * LONG);
    }
    let rust = rgb(126, 88, 62);
    let bone = rgb(150, 140, 122);
    for (a, b, out, r, c) in [
        ((-1.1, 4.9), (-1.1, -4.9), 1.0, 0.24, bone),
        ((-0.4, 5.2), (-0.4, -4.2), 1.5, 0.3, rust),
        ((0.45, 4.4), (0.45, -5.2), 1.2, 0.34, bone),
        ((1.2, 5.0), (1.2, -3.6), 0.8, 0.18, rust),
        ((-7.6, 0.35), (7.6, 0.35), 0.7, 0.2, bone),
        ((-7.4, -0.3), (7.4, -0.3), 0.9, 0.26, rgb(92, 88, 84)),
    ] {
        let p = |v: (f32, f32)| Vec3::new(v.0, v.1, back);
        pipe(&mut ship.fine, p(a), p(b), out, r, c)?;
    }
    // Thrusters in pairs on housings, up and down at both sides.
    let mut thrusters = Vec::new();
    for side in [-1.0, 1.0] {
        for (y, way) in [(1.6, Vec3::Y), (-1.6, Vec3::NEG_Y)] {
            let foot = Vec3::new(side * 9.5, y, back + 2.4);
            let house = Mesh::box_at(foot, (1.3, 1.5, 2.3), bone)?;
            ship.solid.append_translated(&house, Vec3::ZERO)?;
            for z in [-0.55, 0.55] {
                let out = (way + Vec3::X * side * 0.9).normalize();
                let at = foot + Vec3::new(side * 0.35, way.y * 0.6, z);
                let cone: Vec<Ring> = vec![
                    (0.0, 0.1, rgb(80, 76, 74)),
                    (0.35, 0.2, rgb(120, 104, 90)),
                    (0.62, 0.25, rgb(150, 146, 140)),
                ];
                turned(&mut ship.fine, at, out, &cone, 20, false)?;
                turned(&mut bright, at, out, &cone, 20, true)?;
                thrusters.push((at + out * 0.62, out));
            }
        }
    }
    let mut meshes = hull::dress(ship.solid, ship.fine, ship.glow)?.to_vec();
    meshes.push(hull::metal(bright, 0.45)?);
    Ok(Ship {
        meshes,
        mouths,
        thrusters,
    })
}

/// Radius of the rocket's nozzle.
pub const ROCKET_MOUTH: f32 = 1.25;

/// A tall old rocket, its mouth at the origin.
pub fn rocket() -> EngineResult<Vec<Mesh>> {
    let (bone, dark, rust) = (rgb(206, 198, 180), rgb(70, 66, 64), rgb(150, 84, 52));
    let mut body = Mesh::new();
    let mut rings: Vec<Ring> = vec![(1.9, 0.6, dark), (2.0, 2.0, dark), (2.6, 2.2, dark)];
    for i in 0..9 {
        let z = 2.6 + i as f32 * 2.6;
        let c = if i % 4 == 1 { rust } else { bone };
        rings.extend([
            (z, 2.1, c),
            (z + 2.4, 2.1, c),
            (z + 2.4, 2.18, dark),
            (z + 2.6, 2.18, dark),
        ]);
    }
    for i in 0..=10 {
        let s = i as f32 / 10.0;
        rings.push((26.0 + 6.5 * s, 2.1 * (1.0 - s * s).sqrt().max(0.01), bone));
    }
    turned(&mut body, Vec3::ZERO, Vec3::Y, &rings, 40, false)?;
    let bell: Vec<Ring> = (0..=8)
        .map(|i| {
            let s = i as f32 / 8.0;
            (
                2.0 * s,
                ROCKET_MOUTH * (1.0 - 0.55 * s * s),
                stained(s, 1.0),
            )
        })
        .collect();
    turned(&mut body, Vec3::ZERO, Vec3::Y, &bell, 36, false)?;
    let mut inside = Mesh::new();
    turned(&mut inside, Vec3::ZERO, Vec3::Y, &bell, 36, true)?;
    for i in 0..4 {
        let a = i as f32 / 4.0 * TAU + 0.4;
        let out = Vec3::new(a.cos(), 0.0, a.sin());
        let side = Vec3::Y.cross(out) * 0.1;
        // Swept back: root and tip, both sides.
        let edge = [(1.9, 1.2), (4.2, 0.4), (4.2, 2.4), (1.9, 6.4)];
        let mut lay = |s: f32| -> EngineResult<Vec<_>> {
            (edge.iter())
                .map(|(r, y)| {
                    let id = body.add_point(out * *r + Vec3::Y * *y + side * s)?;
                    body.set_point_color(id, rust)?;
                    Ok(id)
                })
                .collect()
        };
        let (l, r) = (lay(1.0)?, lay(-1.0)?);
        body.add_quad(l[0], l[3], l[2], l[1])?;
        body.add_quad(r[0], r[1], r[2], r[3])?;
        for k in 0..4 {
            let n = (k + 1) % 4;
            body.add_quad(l[k], l[n], r[n], r[k])?;
        }
    }
    Ok(vec![hull::metal(body, 0.7)?, hull::metal(inside, 0.5)?])
}
