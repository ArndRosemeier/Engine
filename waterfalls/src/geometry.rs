//! Local +Z points downstream. Time of flight is interpolated over the
//! ballistic surface so that one moving feature accelerates with the water.
use super::*;
use engine::rng::SplitMix64;

struct Vertex {
    position: Vec3,
    normal: Vec3,
    uv: [f32; 2],
    data: Color,
}

fn grid(
    mesh: &mut Mesh,
    cols: usize,
    rows: usize,
    sample: impl Fn(f32, f32) -> Vertex,
) -> EngineResult<()> {
    let mut previous = Vec::new();
    for j in 0..=rows {
        let mut row = Vec::with_capacity(cols + 1);
        for i in 0..=cols {
            let v = sample(i as f32 / cols as f32, j as f32 / rows as f32);
            let id = mesh.add_point(v.position)?;
            mesh.set_point_normal(id, v.normal)?;
            mesh.set_point_uv(id, v.uv)?;
            mesh.set_point_color(id, v.data)?;
            if i > 0 && j > 0 {
                mesh.add_quad(previous[i - 1], row[i - 1], id, previous[i])?;
            }
            row.push(id);
        }
        previous = row;
    }
    Ok(())
}

pub(super) fn build(s: Waterfall, distant: bool) -> EngineResult<Mesh> {
    let mut mesh = Mesh::new();
    let mut rng = SplitMix64(s.seed.into());
    let phase = rng.range(0., 125.);
    let time = s.duration();

    let rows = (time * 24.).ceil().clamp(24., 132.) as usize;
    let columns = (s.width * 3.1).ceil().clamp(12., 256.) as usize;
    let (columns, rows) = if distant {
        ((columns / 4).max(10), (rows / 3).max(12))
    } else {
        (columns, rows)
    };
    // A continuous core and a lighter broken skin. The same crest feeds both.
    for layer in [0., 0.4].into_iter().take(if distant { 1 } else { 2 }) {
        grid(&mut mesh, columns, rows, |u, f| {
            let x = (u - 0.5) * s.width;
            let rib = flute(x + phase);
            let edge = (u.min(1. - u) * s.width * 1.6).min(1.);
            curtain(s, x, phase, f, edge, layer, 1. + rib * 0.115 + layer * 0.21)
        })?;
    }
    // Individual fans break away from the face. Vary their initial speed,
    // starting width and expansion but keep their contact times coherent.
    let count = (s.width * 0.59).ceil().clamp(3., 46.) as usize;
    for _ in 0..if distant { 0 } else { count } {
        let mid = rng.range(-0.49, 0.49) * s.width;
        let width = rng.range(0.55, 2.25).min(s.width * 0.35);
        let speed = rng.range(1.05, 1.31);
        let seed = rng.range(0., 140.);
        grid(&mut mesh, 6, rows, |u, f| {
            let x = mid + (u - 0.5) * width * (0.45 + f * 1.8);
            curtain(
                s,
                x,
                seed,
                f,
                4. * u * (1. - u),
                0.72,
                speed + 0.035 * flute(x + phase),
            )
        })?;
    }

    Ok(mesh)
}

fn flute(x: f32) -> f32 {
    0.63 * (x * 0.99 + 1.6 * (x * 0.43).sin()).sin()
        + 0.26 * (x * 2.7).cos()
        + 0.11 * (x * 6.4).sin()
}

fn curtain(s: Waterfall, x: f32, phase: f32, f: f32, edge: f32, layer: f32, speed: f32) -> Vertex {
    let t = (1.1 * f - 0.085) * s.duration();
    let a = t.max(0.) / s.duration();
    let vz = s.speed * speed;
    let v = GRAVITY * t.max(0.);
    let drape = flute(x + phase);
    let run = if t < 0. {
        t * vz.max(2. / (0.085 * s.duration()))
    } else {
        t * vz
    };
    let z = run + drape * (s.width * 0.022).min(0.68) * (a * 4.).min(1.);
    let y = -0.5 * v * t + (0.06 + 0.19 * a) * drape;
    Vertex {
        position: Vec3::new(x * (1. + 0.08 * a * a), y, z),
        normal: Vec3::new(0., vz, v).normalize(),
        uv: [x + phase, t],
        data: Color::rgb01_unchecked(edge, a, layer),
    }
}
