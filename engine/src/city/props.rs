//! Small things in a city's streets: benches, tables, chairs, parasols.
use super::facade::{paint, quad, Frame, Parts};
use super::plan::{Seat, SeatKind};
use crate::color::{rgb, Color};
use crate::error::EngineResult;
use crate::mesh::Mesh;
use crate::rng::SplitMix64;
use glam::{Vec2, Vec3};

/// A closed box in a seat's own frame: along, up, ahead.
fn block(
    m: &mut Mesh,
    f: &Frame,
    s: [f32; 2],
    y: [f32; 2],
    o: [f32; 2],
    c: Color,
) -> EngineResult<()> {
    f.bar(m, s, y, o, c)?;
    let p = [f.at(s[1], y[0], o[0]), f.at(s[0], y[0], o[0]), f.at(s[0], y[1], o[0]), f.at(s[1], y[1], o[0])];
    quad(m, p, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], c)
}

/// The frame of something at `at` that looks `ahead`.
fn facing(at: Vec3, ahead: Vec2) -> Frame {
    // `out` of an edge that runs along `t` is (-t.y, t.x).
    let t = Vec2::new(ahead.y, -ahead.x);
    let a = Vec2::new(at.x, at.z);
    Frame::new(a, a + t, at.y, Vec3::ZERO)
}

pub fn seat(seat: &Seat, at: Vec3, parts: &mut Parts) -> EngineResult<()> {
    let mut rng = SplitMix64::new(seat.seed);
    match seat.kind {
        SeatKind::Bench => bench(&facing(at, seat.ahead), &mut rng, parts),
        SeatKind::Cafe => table(at, seat.ahead, &mut rng, parts),
    }
}

/// Slats of wood on two legs of cast metal.
fn bench(f: &Frame, rng: &mut SplitMix64, parts: &mut Parts) -> EngineResult<()> {
    let m = &mut parts.metal;
    let wood = paint([158, 112, 74], rng.range(0.8, 1.08));
    let iron = rgb(70, 70, 72);
    let half = 1.0;
    for i in 0..5 {
        let o = -0.24 + i as f32 * 0.1;
        block(m, f, [-half, half], [0.42, 0.455], [o, o + 0.085], wood)?;
    }
    for i in 0..3 {
        let y = 0.56 + i as f32 * 0.12;
        let o = -0.28 - i as f32 * 0.025;
        block(m, f, [-half, half], [y, y + 0.1], [o, o + 0.03], wood)?;
    }
    for s in [-0.72, 0.68] {
        block(m, f, [s, s + 0.05], [0.0, 0.42], [-0.22, -0.16], iron)?;
        block(m, f, [s, s + 0.05], [0.0, 0.42], [0.14, 0.2], iron)?;
        block(m, f, [s, s + 0.05], [0.37, 0.42], [-0.24, 0.25], iron)?;
        block(m, f, [s, s + 0.05], [0.4, 0.9], [-0.33, -0.28], iron)?;
    }
    Ok(())
}

/// A round table, chairs pushed about it, often a parasol.
fn table(at: Vec3, ahead: Vec2, rng: &mut SplitMix64, parts: &mut Parts) -> EngineResult<()> {
    let iron = rgb(64, 64, 66);
    let wood = paint([172, 128, 86], rng.range(0.8, 1.1));
    let m = &mut parts.metal;
    let up = |y: f32| at + Vec3::Y * y;
    for (y, r, h, c) in [(0.735, 0.36, 0.03, wood), (0.37, 0.03, 0.72, iron), (0.012, 0.22, 0.024, iron)] {
        m.append_translated(&Mesh::cylinder(up(y), Vec3::Y, r, h, 14, c)?, Vec3::ZERO)?;
    }
    let many = rng.int(2, 4);
    let cloth = paint([[196, 92, 64], [226, 214, 190], [88, 116, 108], [216, 174, 96]][rng.int(0, 3) as usize], 1.0);
    for i in 0..many {
        let a = i as f32 / many as f32 * std::f32::consts::TAU + rng.range(-0.25, 0.25);
        let to = Vec2::from_angle(a).rotate(ahead);
        let far = rng.range(0.55, 0.85);
        let c = Vec3::new(at.x + to.x * far, at.y, at.z + to.y * far);
        let f = facing(c, -to);
        block(m, &f, [-0.2, 0.2], [0.44, 0.47], [-0.2, 0.2], wood)?;
        block(m, &f, [-0.2, 0.2], [0.66, 0.84], [-0.235, -0.21], wood)?;
        for (s, o) in [(-0.19, -0.2), (0.165, -0.2), (-0.19, 0.17), (0.165, 0.17)] {
            let tall = if o < 0.0 { 0.84 } else { 0.44 };
            block(m, &f, [s, s + 0.025], [0.0, tall], [o - 0.025, o], iron)?;
        }
    }
    if rng.chance(0.55) {
        m.append_translated(&Mesh::cylinder(up(1.2), Vec3::Y, 0.022, 2.4, 8, rgb(190, 180, 160))?, Vec3::ZERO)?;
        let n = 8;
        let p = |i: usize, r: f32, y: f32| {
            let a = i as f32 / n as f32 * std::f32::consts::TAU;
            up(y) + Vec3::new(a.cos() * r, 0.0, a.sin() * r)
        };
        let uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        for i in 0..n {
            let (a, b, top) = (p(i, 1.25, 2.05), p(i + 1, 1.25, 2.05), up(2.5));
            quad(m, [b, a, top, top], uv, cloth)?;
            quad(m, [a, b, top - Vec3::Y * 0.02, top - Vec3::Y * 0.02], uv, cloth)?;
            let low = Vec3::NEG_Y * 0.16;
            quad(m, [b + low, a + low, a, b], uv, cloth)?;
            quad(m, [a + low, b + low, b, a], uv, cloth)?;
        }
    }
    Ok(())
}
