//! Each fork ends on the same station that sets the rail and the deck.
use engine::{
    architecture::{sweep, FloorIndex, Section, Walkway},
    prelude::*,
};
use std::f32::consts::{PI, TAU};

fn rib(mesh: &mut Mesh, path: &[Section], color: Color) -> EngineResult<()> {
    let profile: [Vec2; 8] = std::array::from_fn(|i| Vec2::from_angle(TAU * i as f32 / 8.));
    mesh.append_translated(&sweep(&profile, path, Vec3::Y, color)?, Vec3::ZERO)
}

fn knot(center: Vec3, size: f32) -> Section {
    Section {
        center,
        scale: Vec2::splat(size),
    }
}

fn quadratic(a: Vec3, control: Vec3, b: Vec3, t: f32) -> Vec3 {
    a.lerp(control, t).lerp(control.lerp(b, t), t)
}

fn fork(frame: &mut Mesh, start: Vec3, end: Vec3) -> EngineResult<()> {
    let shoulder = Vec3::new(start.x, end.y, start.z);
    let path: [_; 13] = std::array::from_fn(|i| {
        let t = i as f32 / 12.;
        let p = quadratic(start, shoulder, end, t);
        knot(p, 0.12 + 0.24 * (1. - t).powi(2))
    });
    rib(frame, &path, rgb(170, 186, 202))
}

fn supports(frame: &mut Mesh, edge: &[Vec3]) -> EngineResult<()> {
    for center in [6, 26] {
        let shoulder = edge[center].with_y(1.6);
        let foot = shoulder.with_y(-0.2);
        rib(
            frame,
            &[knot(foot, 0.65), knot(shoulder, 0.34)],
            rgb(116, 137, 156),
        )?;
        for index in [center - 6, center - 2, center + 2, center + 6] {
            let at = edge[index] - Vec3::Y * 0.25;
            fork(frame, shoulder, at)?;
        }
    }
    Ok(())
}

fn rails(frame: &mut Mesh, edge: &[Vec3]) -> EngineResult<()> {
    let brass = rgb(202, 157, 86);
    let silver = rgb(194, 208, 222);
    for (height, size, color) in [
        (-0.21, 0.11, brass),
        (0.14, 0.055, silver),
        (1.05, 0.075, brass),
    ] {
        let rail: Vec<_> = edge
            .iter()
            .map(|p| knot(*p + Vec3::Y * height, size))
            .collect();
        rib(frame, &rail, color)?;
    }
    for bay in edge.windows(3).step_by(2) {
        for base in [bay[0], bay[2]] {
            let tip = bay[1] + Vec3::Y;
            let ctrl = base + Vec3::Y * 0.8;
            let path: [_; 7] = std::array::from_fn(|i| {
                let t = i as f32 / 6.;
                knot(quadratic(base, ctrl, tip, t), 0.065 - t * 0.032)
            });
            rib(frame, &path, silver)?;
        }
    }
    Ok(())
}

pub struct Bridge {
    pub deck: PreparedMesh,
    pub frame: PreparedMesh,
    pub floors: FloorIndex,
}

pub fn build() -> EngineResult<Bridge> {
    let path: [_; 33] = std::array::from_fn(|i| {
        let arch = (i as f32 * PI / 32.).sin();
        (
            Vec3::new(i as f32 - 16., 5. + 2. * arch, 3. * arch),
            3.2 + 1.8 * arch.powi(6),
        )
    });
    let upper = Walkway::new(&path)?;
    let lower = Walkway::new(&[(Vec3::NEG_Z * 17., 3.), (Vec3::Z * 17., 3.)])?;
    let mut deck = upper.mesh(0.3, rgb(239, 231, 201))?;
    deck.append_translated(&lower.mesh(0.25, rgb(171, 172, 166))?, Vec3::ZERO)?;
    let mut frame = Mesh::new();
    for side in 0..2 {
        let edge: Vec<_> = upper.edges().map(|pair| pair[side]).collect();
        supports(&mut frame, &edge)?;
        rails(&mut frame, &edge)?;
    }
    let deck = deck.prepare();
    let floors =
        FloorIndex::new(&deck).ok_or_else(|| EngineError::InvalidMesh("no deck".into()))?;
    Ok(Bridge {
        deck,
        frame: frame.prepare(),
        floors,
    })
}
