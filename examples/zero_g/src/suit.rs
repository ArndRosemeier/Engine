//! A figure in a padded suit, of jointed parts that hang on the character's
//! entity: loose and bent when it floats, striding when it walks.
use engine::glam::Vec3;
use engine::prelude::*;

/// A part turned on a lathe: rings (height, half width, half depth) with
/// a colour each, closed at both ends.
fn turned(rings: &[(f32, f32, f32, Color)]) -> EngineResult<Mesh> {
    const SIDES: usize = 28;
    let mut mesh = Mesh::new();
    let mut last: Vec<PointId> = Vec::new();
    for &(y, w, d, color) in rings {
        let mut ring = Vec::new();
        for i in 0..SIDES {
            let a = i as f32 / SIDES as f32 * std::f32::consts::TAU;
            let id = mesh.add_point(Vec3::new(a.sin() * w, y, a.cos() * d))?;
            mesh.set_point_color(id, color)?;
            ring.push(id);
        }
        for i in 0..last.len() {
            let j = (i + 1) % SIDES;
            mesh.add_quad(last[i], last[j], ring[j], ring[i])?;
        }
        if last.is_empty() {
            cap(&mut mesh, &ring, true)?;
        }
        last = ring;
    }
    cap(&mut mesh, &last, false)?;
    Ok(mesh)
}

fn cap(mesh: &mut Mesh, ring: &[PointId], under: bool) -> EngineResult<()> {
    for i in 1..ring.len() - 1 {
        let (a, b) = if under { (i + 1, i) } else { (i, i + 1) };
        mesh.add_triangle(ring[0], ring[a], ring[b])?;
    }
    Ok(())
}

fn canvas() -> Color {
    rgb(206, 198, 180)
}

fn rust() -> Color {
    rgb(150, 82, 54)
}

fn dark() -> Color {
    rgb(58, 56, 56)
}

/// A padded sleeve or trouser leg hanging down from its joint: folds where
/// it bends, a band of colour, and what is at its end.
fn limb(length: f32, r: (f32, f32), band: Option<f32>, end: f32) -> EngineResult<Mesh> {
    let n = 34;
    let mut rings = Vec::new();
    for i in 0..=n {
        let t = 1.0 - i as f32 / n as f32;
        let base = r.0 + (r.1 - r.0) * t;
        // Deep folds near the joints, few along the middle.
        let slack = 0.35 + 0.65 * (t * 2.0 - 1.0).abs();
        let fold = (t * length * 95.0).sin() * 0.05 * slack;
        let round = 1.0 - (1.0 - 2.0 * t).abs().powi(14) * 0.45;
        let r = base * (1.0 + fold) * round;
        let color = match band {
            Some(b) if (t - b).abs() < 0.09 => rust(),
            _ if t > 1.0 - end => dark(),
            _ => canvas(),
        };
        rings.push((-t * length, r, r * 1.04, color));
    }
    turned(&rings)
}

/// The joints that move: parent, where on it, and the pose each wants.
pub struct Suit {
    joints: Vec<EntityId>,
    at: Vec<Vec3>,
    pose: Vec<[f32; 2]>,
    stride: f32,
}

const ARM: usize = 0;
const FOREARM: usize = 2;
const LEG: usize = 4;
const SHIN: usize = 6;

fn cloth(mut mesh: Mesh) -> EngineResult<Mesh> {
    texture_layer(MedievalLayer::Canvas).apply_scaled(&mut mesh, 0.35)?;
    mesh.smooth_normals(50.0);
    Ok(mesh)
}

fn hard(mut mesh: Mesh, metallic: f32, roughness: f32) -> Mesh {
    mesh.smooth_normals(40.0);
    mesh.set_surface_material(SurfaceMaterial {
        metallic,
        roughness,
        ..SurfaceMaterial::DEFAULT
    });
    mesh
}

impl Suit {
    pub fn new(world: &mut World, body: EntityId) -> EngineResult<Self> {
        let mut hang = |mesh: Mesh, on: EntityId, at: Vec3| -> EngineResult<EntityId> {
            let id = world.spawn(mesh);
            world.attach(id, on, Place::new(at.x, at.y, at.z))?;
            Ok(id)
        };
        // Trunk: hips, waist with folds, chest, collar.
        let trunk: Vec<_> = (0..=40)
            .map(|i| {
                let t = i as f32 / 40.0;
                let y = 0.86 + t * 0.62;
                let waist = 1.0 - 0.14 * (-((t - 0.32) / 0.16).powi(2)).exp();
                let neck = 1.0 - 0.5 * ((t - 0.86) / 0.14).max(0.0).powi(2);
                let foot = 1.0 - 0.4 * (1.0 - t / 0.1).max(0.0).powi(2);
                let fold = 1.0 + 0.025 * (t * 60.0).sin() * (1.0 - t);
                let k = waist * neck * foot * fold;
                let c = if (0.3..0.36).contains(&t) {
                    dark()
                } else {
                    canvas()
                };
                (y, 0.215 * k, 0.165 * k, c)
            })
            .collect();
        hang(cloth(turned(&trunk)?)?, body, Vec3::ZERO)?;
        // The neck ring and the helmet with its gilded visor.
        let ring = [(0.0, 0.135), (0.02, 0.15), (0.05, 0.15), (0.07, 0.135)];
        let ring = ring.map(|(y, r)| (y, r, r, rgb(120, 116, 110)));
        let neck = Vec3::new(0.0, 1.455, 0.0);
        hang(hard(turned(&ring)?, 0.7, 0.45), body, neck)?;
        let head = Vec3::new(0.0, 1.655, 0.0);
        let mut shell = Mesh::ball(Vec3::ZERO, 0.168, rgb(214, 206, 190))?;
        // A keel over the crown, and a lamp and a hinge at each ear.
        for i in 0..9 {
            let a = (i as f32 * 17.0 - 60.0).to_radians();
            let at = Vec3::new(0.0, a.cos(), -a.sin()) * 0.166;
            let bead = Mesh::ball(at, 0.022, rust())?;
            shell.append_translated(&bead, Vec3::ZERO)?;
        }
        for x in [-1.0, 1.0] {
            let ear = Vec3::new(x * 0.165, 0.01, 0.0);
            let hinge = Mesh::cylinder(ear, Vec3::X, 0.05, 0.035, 20, dark())?;
            shell.append_translated(&hinge, Vec3::ZERO)?;
            let lamp = Vec3::new(x * 0.168, 0.075, 0.05);
            let lamp = Mesh::cylinder(lamp, Vec3::Z, 0.024, 0.08, 16, dark())?;
            shell.append_translated(&lamp, Vec3::ZERO)?;
        }
        hang(hard(shell, 0.0, 0.55), body, head)?;
        let mut visor = Mesh::ball(Vec3::ZERO, 0.142, rgb(150, 104, 44))?;
        visor.smooth_normals(60.0);
        let visor = hard(visor, 0.95, 0.12);
        hang(visor, body, head + Vec3::new(0.0, 0.004, 0.042))?;
        pack(&mut hang, body)?;
        // Arms and legs: upper part on the body, lower part on the upper.
        let mut joints = Vec::new();
        let mut at = Vec::new();
        for (length, radius, band, end, joint) in [
            (
                0.31,
                (0.082, 0.070),
                Some(0.3),
                0.0,
                Vec3::new(0.235, 1.37, 0.0),
            ),
            (
                0.40,
                (0.070, 0.056),
                None,
                0.30,
                Vec3::new(0.0, -0.285, 0.0),
            ),
            (0.45, (0.112, 0.090), None, 0.0, Vec3::new(0.105, 0.91, 0.0)),
            (
                0.43,
                (0.092, 0.078),
                Some(0.2),
                0.32,
                Vec3::new(0.0, -0.42, 0.0),
            ),
        ] {
            for side in 0..2 {
                let mesh = cloth(limb(length, radius, band, end)?)?;
                let upper = joints.len() % 4 < 2;
                let on = if upper {
                    body
                } else {
                    joints[joints.len() - 2]
                };
                let sign = 1.0 - 2.0 * side as f32;
                let p = Vec3::new(joint.x * sign, joint.y, joint.z);
                let id = hang(mesh, on, p)?;
                joints.push(id);
                at.push(p);
            }
        }
        // Boots.
        for side in 0..2 {
            let boot = [
                (0.0, 0.060, 0.135, dark()),
                (0.03, 0.066, 0.145, dark()),
                (0.05, 0.062, 0.140, canvas()),
                (0.09, 0.054, 0.105, canvas()),
                (0.13, 0.046, 0.070, canvas()),
            ];
            let boot = cloth(turned(&boot)?)?;
            hang(boot, joints[SHIN + side], Vec3::new(0.0, -0.49, 0.05))?;
        }
        let pose = vec![[0.0; 2]; joints.len()];
        Ok(Self {
            joints,
            at,
            pose,
            stride: 0.0,
        })
    }

    /// Move the limbs: `speed` over the floor when it stands, `time` for the
    /// slow drift of the limbs when it does not.
    pub fn animate(
        &mut self,
        world: &mut World,
        state: &CharacterState,
        time: f32,
        dt: f32,
    ) -> EngineResult<()> {
        let along = state.velocity - state.up * state.velocity.dot(state.up);
        let speed = along.length();
        self.stride += speed * dt * 3.6;
        let mut want = vec![[0.0f32; 2]; self.joints.len()];
        for side in 0..2 {
            let sign = 1.0 - 2.0 * side as f32;
            if state.grounded {
                // Slow and heavy, one boot always down.
                let swing = (self.stride + side as f32 * std::f32::consts::PI).sin();
                let go = (speed / 1.6).min(1.0);
                want[LEG + side] = [-swing * 26.0 * go, sign * 3.0];
                let lift = (self.stride + side as f32 * std::f32::consts::PI).cos();
                want[SHIN + side] = [8.0 * go + lift.max(0.0) * 34.0 * go, 0.0];
                want[ARM + side] = [swing * 16.0 * go - 8.0, sign * 15.0];
                want[FOREARM + side] = [-24.0, 0.0];
            } else {
                // Limbs come to rest half bent and trail a little.
                let s = side as f32;
                let sway = (time * 0.6 + s * 2.1).sin();
                let reach = if state.holding { -62.0 } else { 0.0 };
                want[ARM + side] = [-34.0 + sway * 7.0 + reach, sign * (30.0 + 5.0 * sway)];
                want[FOREARM + side] = [-48.0 + sway * 8.0 - reach * 0.3, 0.0];
                want[LEG + side] = [-14.0 - s * 13.0 + sway * 4.0, sign * 7.0];
                want[SHIN + side] = [30.0 + s * 20.0 - sway * 5.0, 0.0];
            }
        }
        let share = 1.0 - (-5.0 * dt).exp();
        for i in 0..self.joints.len() {
            for (have, want) in self.pose[i].iter_mut().zip(want[i]) {
                *have += (want - *have) * share;
            }
            let (p, [pitch, roll]) = (self.at[i], self.pose[i]);
            let place = Place::new(p.x, p.y, p.z)
                .with_pitch_deg(pitch)
                .with_roll_deg(roll);
            world.set_place(self.joints[i], place)?;
        }
        Ok(())
    }
}

/// The pack on its back: a case, two tanks, nozzles at the corners.
fn pack(
    hang: &mut impl FnMut(Mesh, EntityId, Vec3) -> EngineResult<EntityId>,
    body: EntityId,
) -> EngineResult<()> {
    let mut case = Mesh::new();
    let back = Vec3::new(0.0, 1.22, -0.235);
    let boxes = [
        (Vec3::ZERO, Vec3::new(0.38, 0.52, 0.16), rgb(196, 188, 172)),
        (
            Vec3::new(0.0, 0.03, -0.09),
            Vec3::new(0.24, 0.3, 0.05),
            rust(),
        ),
        (
            Vec3::new(0.0, -0.2, -0.085),
            Vec3::new(0.3, 0.05, 0.04),
            dark(),
        ),
        (
            Vec3::new(0.0, 0.225, -0.085),
            Vec3::new(0.3, 0.03, 0.03),
            dark(),
        ),
    ];
    for (at, size, color) in boxes {
        case.append_translated(&Mesh::box_at(at, size, color)?, Vec3::ZERO)?;
    }
    for x in [-1.0, 1.0] {
        let tank = Vec3::new(x * 0.215, -0.02, -0.02);
        let steel = rgb(132, 128, 122);
        let body = Mesh::cylinder(tank, Vec3::Y, 0.055, 0.42, 18, steel)?;
        case.append_translated(&body, Vec3::ZERO)?;
        for y in [-1.0, 1.0] {
            let end = tank + Vec3::Y * y * 0.21;
            case.append_translated(&Mesh::ball(end, 0.054, steel)?, Vec3::ZERO)?;
            let nozzle = Vec3::new(x * 0.2, y * 0.27, -0.06);
            let out = Vec3::new(x, y * 0.6, -0.5);
            let cone = Mesh::cylinder(nozzle, out, 0.026, 0.08, 12, dark())?;
            case.append_translated(&cone, Vec3::ZERO)?;
        }
    }
    texture_layer(MedievalLayer::Canvas).apply_scaled(&mut case, 0.5)?;
    hang(hard(case, 0.1, 0.7), body, back)?;
    Ok(())
}
