//! A long hull to float along: an eight-sided spine under plates of every
//! size, with ribs, pipes, hatches, vents, rails and lamps, from a seed.
use engine::glam::{Mat3, Quat, Vec2, Vec3};
use engine::prelude::*;
use engine::rng::SplitMix64;

/// Half the width and height of a hull, and how far its corners are cut.
const HALF: Vec2 = Vec2::new(9.0, 6.0);
const CUT: f32 = 3.2;

pub struct Hull {
    /// What one can touch, and what is only seen (rails, bolts, thin pipes).
    pub solid: Mesh,
    pub fine: Mesh,
    pub glow: Mesh,
    /// Where lamps hang, and which way they light.
    pub lamps: Vec<(Vec3, Vec3)>,
}

/// One face of the spine: `at` its middle, `x` across, `n` out, z along.
struct Face {
    at: Vec3,
    turn: Mat3,
    across: f32,
}

fn faces() -> Vec<Face> {
    let (w, h) = (HALF.x, HALF.y);
    let ring = [
        Vec2::new(-w + CUT, h),
        Vec2::new(w - CUT, h),
        Vec2::new(w, h - CUT),
        Vec2::new(w, -h + CUT),
        Vec2::new(w - CUT, -h),
        Vec2::new(-w + CUT, -h),
        Vec2::new(-w, -h + CUT),
        Vec2::new(-w, h - CUT),
    ];
    (0..8)
        .map(|i| {
            let (a, b) = (ring[i], ring[(i + 1) % 8]);
            let x = (b - a).normalize();
            let x = Vec3::new(x.x, x.y, 0.0);
            // Out of the ring, which runs clockwise seen from +z.
            let n = Vec3::Z.cross(x);
            let mid = (a + b) * 0.5;
            Face {
                at: Vec3::new(mid.x, mid.y, 0.0),
                turn: Mat3::from_cols(x, n, x.cross(n)),
                across: (b - a).length(),
            }
        })
        .collect()
}

/// Lays pieces on a face in its own metres: x across, y out, z along.
struct Lay<'a> {
    mesh: &'a mut Mesh,
    face: &'a Face,
}

impl Lay<'_> {
    /// A block with its upper edges broken by `bevel`.
    fn block(&mut self, at: Vec3, size: Vec3, bevel: f32, color: Color) -> EngineResult<()> {
        let h = size * 0.5;
        let b = bevel.min(h.x * 0.8).min(h.z * 0.8).min(size.y * 0.9);
        let ring = |x: f32, y: f32, z: f32| {
            [
                Vec3::new(-x, y, -z),
                Vec3::new(-x, y, z),
                Vec3::new(x, y, z),
                Vec3::new(x, y, -z),
            ]
        };
        let rings = [
            ring(h.x, 0.0, h.z),
            ring(h.x, size.y - b, h.z),
            ring(h.x - b, size.y, h.z - b),
        ];
        let mut ids = Vec::new();
        for p in rings.iter().flatten() {
            let p = self.face.at + self.face.turn * (at + *p);
            let id = self.mesh.add_point(p)?;
            self.mesh.set_point_color(id, color)?;
            ids.push(id);
        }
        for r in 0..2 {
            for i in 0..4 {
                let j = (i + 1) % 4;
                let (a, b) = (r * 4, r * 4 + 4);
                self.mesh
                    .add_quad(ids[a + i], ids[a + j], ids[b + j], ids[b + i])?;
            }
        }
        self.mesh.add_quad(ids[8], ids[9], ids[10], ids[11])
    }

    fn rod(&mut self, from: Vec3, to: Vec3, radius: f32, color: Color) -> EngineResult<()> {
        let to_world = |p: Vec3| self.face.at + self.face.turn * p;
        let (a, b) = (to_world(from), to_world(to));
        let rod = Mesh::cylinder((a + b) * 0.5, b - a, radius, (b - a).length(), 10, color)?;
        self.mesh.append_translated(&rod, Vec3::ZERO)
    }
}

/// Paint worn by a very long time outside: bone, slate, iron, some rust.
fn paint(rng: &mut SplitMix64) -> Color {
    let k = 0.82 + 0.3 * rng.unit();
    let c = match rng.unit() {
        x if x < 0.42 => [176.0, 164.0, 142.0],
        x if x < 0.72 => [122.0, 118.0, 112.0],
        x if x < 0.93 => [74.0, 70.0, 68.0],
        _ => [142.0, 80.0, 52.0],
    };
    let c = c.map(|v: f32| (v * k).min(255.0) as u8);
    rgb(c[0], c[1], c[2])
}

/// Cut a rectangle (min, max) into panels until they are small enough.
fn split(min: Vec2, max: Vec2, rng: &mut SplitMix64, out: &mut Vec<(Vec2, Vec2)>) {
    let size = max - min;
    let small = 0.9 + 2.5 * rng.unit();
    if size.max_element() < small * 1.5 || size.max_element() < 2.0 {
        out.push((min, max));
        return;
    }
    let share = 0.3 + 0.4 * rng.unit();
    if size.x > size.y {
        let x = min.x + size.x * share;
        split(min, Vec2::new(x, max.y), rng, out);
        split(Vec2::new(x, min.y), max, rng, out);
    } else {
        let y = min.y + size.y * share;
        split(min, Vec2::new(max.x, y), rng, out);
        split(Vec2::new(min.x, y), max, rng, out);
    }
}

/// How far apart the ribs stand.
const BAY: f32 = 11.0;

/// A hull of `bays` lengths, its middle at the origin, along z. A share of
/// `calm` faces (by number) keeps the big boxes off.
pub fn hull(bays: usize, seed: u64, calm: &[usize]) -> EngineResult<Hull> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Hull {
        solid: Mesh::new(),
        fine: Mesh::new(),
        glow: Mesh::new(),
        lamps: Vec::new(),
    };
    let half = bays as f32 * BAY * 0.5;
    let faces = faces();
    for (number, face) in faces.iter().enumerate() {
        // The spine under the plates, dark in the seams.
        let core = Vec3::new(face.across + 0.1, 2.0, half * 2.0);
        Lay {
            mesh: &mut out.solid,
            face,
        }
        .block(Vec3::new(0.0, -2.0, 0.0), core, 0.02, rgb(34, 32, 32))?;
        for bay in 0..bays {
            let z0 = -half + bay as f32 * BAY;
            let mut panels = Vec::new();
            let w = face.across * 0.5 - 0.12;
            let channel = w - 0.75;
            split(
                Vec2::new(-w, z0 + 0.5),
                Vec2::new(channel, z0 + BAY - 0.5),
                &mut rng,
                &mut panels,
            );
            for (a, b) in panels {
                let calm = calm.contains(&number);
                panel(&mut out, face, a, b, calm, &mut rng)?;
            }
            channel_run(&mut out, face, channel, w, z0, &mut rng)?;
            rib(&mut out, face, z0, &mut rng)?;
        }
    }
    Ok(out)
}

/// One plate and what is on it.
fn panel(
    out: &mut Hull,
    face: &Face,
    a: Vec2,
    b: Vec2,
    calm: bool,
    rng: &mut SplitMix64,
) -> EngineResult<()> {
    let gap = 0.035;
    let (mid, size) = ((a + b) * 0.5, b - a - Vec2::splat(gap * 2.0));
    let up = 0.05 + 0.07 * rng.unit();
    let color = paint(rng);
    let mut solid = Lay {
        mesh: &mut out.solid,
        face,
    };
    let at = Vec3::new(mid.x, 0.0, mid.y);
    solid.block(at, Vec3::new(size.x, up, size.y), 0.03, color)?;
    let what = rng.unit();
    let top = at + Vec3::Y * up;
    if what < 0.12 && !calm {
        // A box of machinery, stepped.
        let share = 0.55 + 0.3 * rng.unit();
        let tall = 0.25 + 0.9 * rng.unit().powi(2);
        let s = Vec3::new(size.x * share, tall, size.y * share);
        solid.block(top, s, 0.09, paint(rng))?;
        let s2 = Vec3::new(s.x * 0.6, 0.14, s.z * 0.7);
        solid.block(top + Vec3::Y * tall, s2, 0.05, paint(rng))?;
        return Ok(());
    }
    let mut fine = Lay {
        mesh: &mut out.fine,
        face,
    };
    let dark = rgb(48, 46, 45);
    if what < 0.34 {
        // A vent: slats in a frame.
        let (w, l) = (size.x * 0.62, size.y * 0.62);
        fine.block(top, Vec3::new(w + 0.16, 0.05, l + 0.16), 0.02, color)?;
        let n = (l / 0.13) as usize;
        for i in 0..n {
            let z = (i as f32 + 0.5) / n as f32 - 0.5;
            let p = top + Vec3::new(0.0, 0.05, z * l);
            fine.block(p, Vec3::new(w, 0.05, 0.055), 0.02, dark)?;
        }
    } else if what < 0.5 && size.min_element() > 1.0 {
        // A hatch with its hinges, handle and marks.
        let s = size.min_element().min(1.7) * 0.7;
        fine.block(top, Vec3::new(s, 0.05, s), 0.04, paint(rng))?;
        fine.block(
            top + Vec3::Y * 0.05,
            Vec3::new(s * 0.78, 0.03, s * 0.78),
            0.03,
            color,
        )?;
        for side in [-1.0, 1.0] {
            let hinge = top + Vec3::new(side * s * 0.3, 0.05, s * 0.46);
            fine.block(hinge, Vec3::new(0.16, 0.07, 0.12), 0.02, dark)?;
        }
        let grip = top + Vec3::new(0.0, 0.17, -s * 0.2);
        let reach = Vec3::X * s * 0.16;
        fine.rod(grip - reach, grip + reach, 0.018, rgb(188, 128, 40))?;
        for side in [-1.0, 1.0] {
            let foot = grip + reach * side;
            fine.rod(foot - Vec3::Y * 0.12, foot, 0.018, rgb(188, 128, 40))?;
        }
    } else if what < 0.72 {
        // Smaller plates and a seam of stiffeners laid on the big one.
        for _ in 0..2 + rng.next_u64() % 3 {
            let s = Vec2::new(rng.unit(), rng.unit()) * 0.4 + 0.12;
            let s = s * size;
            let p = Vec2::new(rng.unit(), rng.unit()) - 0.5;
            let p = p * (size - s) * 0.92;
            let up = 0.015 + 0.03 * rng.unit();
            fine.block(
                top + Vec3::new(p.x, 0.0, p.y),
                Vec3::new(s.x, up, s.y),
                0.012,
                paint(rng),
            )?;
        }
    }
    // Bolts along two edges.
    let n = (size.y / 0.32) as usize;
    for i in 0..n {
        let z = ((i as f32 + 0.5) / n as f32 - 0.5) * size.y;
        for side in [-1.0, 1.0] {
            let p = top + Vec3::new(side * (size.x * 0.5 - 0.09), 0.0, z);
            fine.block(p, Vec3::new(0.045, 0.014, 0.045), 0.012, dark)?;
        }
    }
    Ok(())
}

/// The gap between the plates and the face's edge: pipes and a handrail.
fn channel_run(
    out: &mut Hull,
    face: &Face,
    from: f32,
    to: f32,
    z0: f32,
    rng: &mut SplitMix64,
) -> EngineResult<()> {
    let mut fine = Lay {
        mesh: &mut out.fine,
        face,
    };
    let (a, b) = (z0 + 0.3, z0 + BAY - 0.3);
    let mut x = from + 0.1;
    while x < to - 0.2 {
        let r = 0.04 + 0.05 * rng.unit();
        let c = paint(rng);
        fine.rod(Vec3::new(x, r, a), Vec3::new(x, r, b), r, c)?;
        for i in 0..5 {
            let z = a + (b - a) * (i as f32 + 0.5) / 5.0;
            let clamp = Vec3::new(r * 2.6, r * 2.3, 0.09);
            fine.block(Vec3::new(x, 0.0, z), clamp, 0.01, rgb(60, 58, 56))?;
        }
        x += r * 2.0 + 0.06;
    }
    if rng.unit() < 0.6 {
        // A rail to hold on to.
        let (x, y) = (from - 0.05, 0.42);
        let c = rgb(176, 118, 38);
        fine.rod(Vec3::new(x, y, a + 0.4), Vec3::new(x, y, b - 0.4), 0.022, c)?;
        for i in 0..7 {
            let z = a + 0.4 + (b - a - 0.8) * i as f32 / 6.0;
            fine.rod(Vec3::new(x, 0.0, z), Vec3::new(x, y, z), 0.018, c)?;
        }
    }
    Ok(())
}

/// A rib across a face, in blocks, with now and then a lamp on it.
fn rib(out: &mut Hull, face: &Face, z0: f32, rng: &mut SplitMix64) -> EngineResult<()> {
    let mut solid = Lay {
        mesh: &mut out.solid,
        face,
    };
    let n = (face.across / 1.6).ceil() as usize;
    let step = face.across / n as f32;
    for i in 0..n {
        let x = (i as f32 + 0.5) * step - face.across * 0.5;
        let tall = 0.2 + 0.06 * rng.unit();
        let size = Vec3::new(step - 0.04, tall, 0.62 + 0.1 * rng.unit());
        solid.block(Vec3::new(x, 0.0, z0), size, 0.06, paint(rng))?;
    }
    if rng.unit() < 0.62 {
        let x = (rng.unit() - 0.5) * face.across * 0.7;
        let foot = Vec3::new(x, 0.18, z0);
        solid.block(foot, Vec3::new(0.26, 0.34, 0.26), 0.05, rgb(52, 50, 48))?;
        let mut glow = Lay {
            mesh: &mut out.glow,
            face,
        };
        let warm = rgb(255, 176, 92);
        glow.block(foot + Vec3::Y * 0.34, Vec3::new(0.2, 0.1, 0.2), 0.04, warm)?;
        let n = face.turn * Vec3::Y;
        out.lamps
            .push((face.at + face.turn * (foot + Vec3::Y * 0.75), n));
    }
    Ok(())
}

/// How long a hull of so many bays is, metres.
pub fn length(bays: usize) -> f32 {
    bays as f32 * BAY
}

/// A flat wall under plates, `across` wide and `tall` high, its middle at
/// `at` and facing back (-z). `keep` says which plates belong to it.
pub fn end_wall(
    out: &mut Hull,
    at: Vec3,
    size: Vec2,
    seed: u64,
    keep: impl Fn(Vec2, Vec2) -> bool,
) -> EngineResult<()> {
    let mut rng = SplitMix64::new(seed);
    let turn = Mat3::from_cols(Vec3::X, Vec3::NEG_Z, Vec3::Y);
    let across = size.x;
    let face = Face { at, turn, across };
    let mut panels = Vec::new();
    split(size * -0.5, size * 0.5, &mut rng, &mut panels);
    for (a, b) in panels.into_iter().filter(|(a, b)| keep(*a, *b)) {
        panel(out, &face, a, b, false, &mut rng)?;
    }
    Ok(())
}

/// Metal under old paint, pale and stained, tinted by each point's colour.
pub fn metal(mut mesh: Mesh, roughness: f32) -> EngineResult<Mesh> {
    texture_layer(FacadeLayer::Plaster).apply_scaled(&mut mesh, 2.3)?;
    mesh.set_surface_material(SurfaceMaterial {
        roughness,
        metallic: 0.25,
        ..SurfaceMaterial::DEFAULT
    });
    Ok(mesh)
}

/// The meshes in their surfaces: solid, fine and glowing.
pub fn dress(solid: Mesh, fine: Mesh, mut glow: Mesh) -> EngineResult<[Mesh; 3]> {
    glow.set_surface_material(SurfaceMaterial {
        emission: 6.0,
        ..SurfaceMaterial::DEFAULT
    });
    Ok([metal(solid, 0.8)?, metal(fine, 0.7)?, glow])
}

/// Dress the meshes, put them at `at` and make them stop whoever floats in.
pub fn place(world: &mut World, hull: Hull, at: Vec3, turn: Quat) -> EngineResult<EntityId> {
    let pose = Place::new(at.x, at.y, at.z).with_rotation(turn);
    let meshes = dress(hull.solid, hull.fine, hull.glow)?;
    let mut ids = Vec::new();
    for mesh in meshes {
        let id = world.spawn(mesh);
        world.set_place(id, pose)?;
        ids.push(id);
    }
    world.add_body(ids[0], Body::fixed().shape(BodyShape::Mesh))?;
    for (p, n) in hull.lamps {
        let p = at + turn * (p + n * 0.35);
        world.add_lamp(Lamp::point(p, rgb(255, 170, 96), 3.2, 10.0))?;
    }
    Ok(ids[0])
}
