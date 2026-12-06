//! A town's fixtures out of doors: what stops a walker, where a user stands,
//! and whether a fixture and its users keep clear of the buildings.

use super::geom2::Poly;
use super::town::{Fixture, FixtureKind};

/// A bench's seat, metres above the ground (a sitter's hips go there).
pub const BENCH_SEAT: f64 = 0.45;

/// How far round its middle a fixture stops a walker (m, a box: along its
/// yaw, across it). None: walked through or over.
pub fn fixture_solid(kind: FixtureKind) -> Option<(f64, f64)> {
    use FixtureKind::*;
    Some(match kind {
        Well => (0.85, 0.85),
        Stall => (0.5, 1.25),
        Table => (0.42, 0.82),
        Barrel => (0.32, 0.32),
        Forge => (0.6, 0.65),
        Anvil => (0.3, 0.2),
        Quench => (0.28, 0.48),
        Oven => (0.65, 0.65),
        Workbench => (0.32, 0.92),
        Trough => (0.28, 0.92),
        Woodpile => (0.35, 0.85),
        Chickens => (0.45, 0.55),
        Offering => (0.35, 0.35),
        Hayrack => (0.4, 0.9),
        Washline => (0.08, 0.08),
        Crane => (0.9, 0.9),
        Cargo => (1.1, 1.45),
        Nets => (0.12, 1.7),
        Fishstall => (0.5, 1.25),
        _ => return None,
    })
}

/// Does a body of radius `r` at (x, z) run into this fixture?
pub fn fixture_blocks(f: &Fixture, x: f64, z: f64, r: f64) -> bool {
    let Some(s) = fixture_solid(f.kind) else { return false };
    let (dx, dz) = (x - f.x, z - f.z);
    if dx.abs() > 2.0 + r || dz.abs() > 2.0 + r {
        return false;
    }
    let (c, n) = (f.yaw.cos(), f.yaw.sin());
    if f.kind == FixtureKind::Washline {
        return [-1.5, 1.5].iter().any(|b| (dx + n * b).hypot(dz - c * b) < 0.08 + r);
    }
    (dx * c + dz * n).abs() < s.0 + r && (-dx * n + dz * c).abs() < s.1 + r
}

/// Where a fixture's user stands (x, z) and the way they face: a step before
/// it, facing it (a stall's buyer in front, facing the seller); on a bench, on it.
pub fn fixture_stand(f: &Fixture) -> [f64; 3] {
    let stall = matches!(f.kind, FixtureKind::Stall | FixtureKind::Fishstall);
    let dir = if stall { f.yaw + std::f64::consts::PI } else { f.yaw };
    let back = match f.kind {
        FixtureKind::Stall | FixtureKind::Fishstall => 1.4,
        FixtureKind::Bench => 0.0,
        FixtureKind::Crane => 1.2,
        FixtureKind::Cargo => 1.6,
        _ => 0.9,
    };
    [f.x - dir.cos() * back, f.z - dir.sin() * back, dir]
}

/// A body's room round where a fixture's user stands (m), and how far to each
/// side a second or third user stands.
const STAND_R: f64 = 0.45;
const SIDE: f64 = 0.75;
const SIDE_R: f64 = 0.35;
/// A fixture's own clearance off a wall (m).
const WALL_GAP: f64 = 0.15;

/// Whether a fixture and the people using it stay out of every footprint in
/// `polys`: its solid box with a little gap, where its user stands with room
/// for a body, and the places beside that for a second and third user.
pub fn fixture_clear(f: &Fixture, polys: &[&Poly], inside: impl Fn(&[f64], f64, f64) -> bool, dist: impl Fn(&[f64], f64, f64) -> f64) -> bool {
    let (c, n) = (f.yaw.cos(), f.yaw.sin());
    let mut pts: Vec<(f64, f64, f64)> = Vec::with_capacity(14);
    if let Some(s) = fixture_solid(f.kind) {
        for i in [-1.0, 0.0, 1.0] {
            for j in [-1.0, 0.0, 1.0] {
                pts.push((f.x + c * s.0 * i - n * s.1 * j, f.z + n * s.0 * i + c * s.1 * j, WALL_GAP));
            }
        }
    } else {
        pts.push((f.x, f.z, WALL_GAP));
    }
    let [sx, sz, dir] = fixture_stand(f);
    let (ac, an) = (-dir.sin(), dir.cos());
    pts.push((sx, sz, STAND_R));
    for k in [-SIDE, -SIDE / 2.0, SIDE / 2.0, SIDE] {
        pts.push((sx + ac * k, sz + an * k, SIDE_R));
    }
    polys.iter().all(|p| { let p: &[f64] = p; pts.iter().all(|&(x, z, r)| !inside(p, x, z) && dist(p, x, z) >= r) })
}
