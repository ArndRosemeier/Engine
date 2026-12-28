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
    [head, foot]: [usize; 2],
    sample: impl Fn(f32, f32) -> Vertex,
) -> EngineResult<()> {
    let mut previous = Vec::new();
    // Include the exact crest and contact rows at both levels of detail.
    for j in 0..=head + rows + foot {
        let f = if j < head {
            CREST * j as f32 / head as f32
        } else if j <= rows + head {
            CREST + (HIT - CREST) * (j - head) as f32 / rows as f32
        } else {
            HIT + (1. - HIT) * (j - rows - head) as f32 / foot as f32
        };
        let mut row = Vec::with_capacity(cols + 1);
        for i in 0..=cols {
            let v = sample(i as f32 / cols as f32, f);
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
    // A recirculating shelf under the arc. Draw this before the curtain:
    // the later flat-water pass would otherwise paint the far edge of the
    // basin over the falling water when seen from above.
    let back_rows = (time * s.speed * 1.6).ceil().clamp(4., 32.) as usize;
    let rim = |u: f32| (u.min(1. - u) * rim_slope(s)).min(1.);
    if s.ends.pool_below {
        grid(
            &mut mesh,
            columns,
            if distant { 3 } else { back_rows },
            [0, 0],
            |u, f| {
                let x = (u - 0.5) * s.width;
                let back = ((HIT - f) / (HIT - CREST)).clamp(0., 1.);
                backwash(s, x, phase, back, rim(u))
            },
        )?;
    }
    // A continuous core and a lighter broken skin. The same crest feeds both.
    for layer in [0., 0.4].into_iter().take(if distant { 1 } else { 2 }) {
        let apron = if distant || layer != 0. { 4 } else { 14 };
        let ends = [s.ends.pool_above, s.ends.pool_below].map(|pool| if pool { apron } else { 0 });
        grid(&mut mesh, columns, rows, ends, |u, f| {
            let x = (u - 0.5) * s.width;
            let speed = 1. + flute(x + phase) * 0.115 + layer * 0.21;
            curtain(s, x, phase, f, rim(u), layer, speed)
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
        grid(&mut mesh, 6, rows, [0, 0], |u, f| {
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

pub(super) fn phase(seed: u32) -> f32 {
    SplitMix64(seed.into()).range(0., 125.)
}

pub(super) fn flute(x: f32) -> f32 {
    0.63 * (x * 0.99 + 1.6 * (x * 0.43).sin()).sin()
        + 0.26 * (x * 2.7).cos()
        + 0.11 * (x * 6.4).sin()
}

// Only the core continues along the receiving pool. The upper skin
// and detached fans disappear into the spray at contact.
const CREST: f32 = 0.2;
const HIT: f32 = 0.8;
pub(super) const APPROACH: f32 = 6.;
pub(super) const RUNOUT: f32 = 5.;

// A narrow spill has a short approach and wake. Join's pool weights
// and the moving surface must cover the same distance at either end.
pub(super) fn reach(s: Waterfall) -> f32 {
    // A trickle runs out sooner than its height says.
    (s.width.max(s.drop_m) / 4.).min(1.) * s.width.min(1.).powi(2)
}

// How fast the sheet gains body from its rims in. A narrow stream reaches
// full strength in its middle all the same.
fn rim_slope(s: Waterfall) -> f32 {
    (s.width * 1.6).max(2.)
}

// Alpha carries displacement amplitude, independent of coverage. Keep the
// broken skin and detached fans close to the sheet on low falls.
fn motion(s: Waterfall) -> f32 {
    (s.width.min(s.drop_m) / 6.).min(1.)
}

// Behind the fall the return current fans out towards both banks.
// At contact its width must still match the bottom of the curtain.
pub(super) fn return_spread(s: Waterfall) -> f32 {
    (s.speed * s.duration() * 1.15).min(7.).min(s.width * 0.24)
}

fn backwash(s: Waterfall, x: f32, phase: f32, back: f32, edge: f32) -> Vertex {
    let speed = 1. + flute(x + phase) * 0.115;
    let mut v = curtain(s, x, phase, HIT, edge, 0., speed);
    let distance = back * v.position.z.max(0.);
    v.position.x += (x * 2. / s.width) * back * return_spread(s);
    v.position.z -= distance;
    v.position.y -= (s.drop_m + v.position.y) * (distance * 0.55).min(1.);
    v.uv[1] += distance / 2.9;
    v.normal = v.normal.lerp(Vec3::Y, (distance * 1.5).min(1.)).normalize();
    v.data = Color::rgb01_unchecked(edge, HIT * (1. - back), 0.).with_alpha(motion(s));
    v
}

fn curtain(s: Waterfall, x: f32, phase: f32, f: f32, edge: f32, layer: f32, speed: f32) -> Vertex {
    let upstream = (1. - f / CREST).max(0.);
    let a = ((f - CREST) / (HIT - CREST)).clamp(0., 1.);
    let wake = ((f - HIT) / (1. - HIT)).max(0.);
    let drape = flute(x + phase);
    let flight = s.duration();
    let vz = s.speed * speed;
    // Keep the entire overlap horizontal. Shift the takeoff point by
    // column, easing the offset in over the approach, never folding back.
    let scallop = drape * (s.width * 0.032).min(0.65);
    let advance = 1. - upstream;
    let scale = reach(s);
    let z = -APPROACH * scale * upstream
        + scallop * engine::ease::s_curve(advance)
        + vz * flight * a
        + RUNOUT * scale * wake;
    let lip_wave = (0.03 + 0.075 * drape) * advance;
    let roller = s.drop_m.sqrt().mul_add(0.07, 0.09).min(0.65);
    // No water heaps up where there is none to fall into.
    let roller = if s.ends.pool_below { roller } else { 0. };
    let lift = roller * (1. + 0.4 * drape) * a.powi(8) * (1. - wake).powi(2);
    let y = lip_wave * (1. - a) - s.drop_m * a * a + lift;
    // Signed travel time is continuous. Fast whitewater decelerates
    // into the spreading wake instead of restarting a texture at contact.
    let t = -APPROACH * scale * upstream / vz
        + a * flight
        + RUNOUT * scale * wake * (0.21 + 0.13 * wake);
    let v = GRAVITY * a * flight;
    let normal = Vec3::new(0., vz, v)
        .normalize()
        .lerp(Vec3::Y, (wake * 6.).min(1.))
        .normalize();
    // One narrower than a metre is a trickle, threadbare from early on: a
    // whole sheet of that width reads as a plank.
    let trickle = 1. - 0.6 * (1. - s.width).max(0.) * a.sqrt();
    let envelope = if layer == 0. {
        // Where no pool carries on, the sheet comes and goes in the air.
        let head = if s.ends.pool_above {
            advance * 3.
        } else {
            a * 14.
        };
        let foot = if s.ends.pool_below {
            (1. - wake) * 1.6
        } else {
            (1. - a) * 9.
        };
        // A stream that no river feeds tears into strands on its way.
        let torn = if s.ends.pool_above { 0. } else { a * 0.5 };
        head.min(1.) * foot.min(1.) * (1. - torn) * trickle
    } else {
        (a * 8.).min(1.) * ((1. - a) * 9.).min(1.) * trickle
    };
    Vertex {
        position: Vec3::new(x * (1. + 0.08 * a * a + 0.06 * wake), y, z),
        normal,
        uv: [x + phase, t],
        data: Color::rgb01_unchecked(edge * envelope, a * HIT + wake * (1. - HIT), layer)
            .with_alpha(motion(s)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn recirculation_meets_the_curtain_at_the_same_position_and_time() {
        let s = Waterfall {
            lip: Vec3::ZERO,
            direction: Vec2::NEG_Y,
            width: 31.,
            drop_m: 12.,
            speed: 3.8,
            seed: 353,
            ends: Ends::POOLS,
        };
        let phase = phase(s.seed);
        for col in -30..=30 {
            let x = col as f32 * 0.5;
            let speed = 1. + flute(x + phase) * 0.115;
            let hit = curtain(s, x, phase, HIT, 1., 0., speed);
            let start = backwash(s, x, phase, 0., 1.);
            assert_eq!(hit.position, start.position);
            assert!(hit.normal.distance(start.normal) < 1e-6);
            assert_eq!(hit.uv, start.uv);
            assert_eq!(hit.data, start.data);
            let end = backwash(s, x, phase, 1., 1.);
            assert!(end.uv[1] > hit.uv[1]);
            assert_eq!(end.position.z, 0.);
        }
    }

    #[test]
    #[ignore = "full"]
    fn a_fall_without_pools_stays_between_its_lip_and_its_foot() {
        for (width, drop_m) in [(1.6, 1.05), (1.5, 7.), (0.5, 9.)] {
            let ends = Ends {
                pool_above: false,
                pool_below: false,
            };
            let s = Waterfall {
                lip: Vec3::ZERO,
                direction: Vec2::Y,
                speed: 0.7,
                seed: 5,
                width,
                drop_m,
                ends,
            };
            let run = s.speed * s.duration();
            for distant in [false, true] {
                let mesh = build(s, distant).unwrap();
                let (lo, hi) = mesh.bounds().unwrap();
                assert!(lo.z >= -0.1 && hi.z <= run * 1.5 + 0.1, "{lo} {hi}");
                assert!(lo.y >= -drop_m - 0.01 && hi.y <= 0.12, "{lo} {hi}");
            }
            // Its middle holds together the longer the wider it is, and both ends thin out.
            let at = |f| {
                curtain(s, 0., 0., f, (0.5 * rim_slope(s)).min(1.), 0., 1.)
                    .data
                    .r
            };
            assert_eq!([at(CREST), at(HIT)], [0., 0.]);
            let whole = if width < 1. { 0.55..0.65 } else { 0.74..0.76 };
            assert!(whole.contains(&at(0.5)), "{width}: {}", at(0.5));
        }
    }

    #[test]
    #[ignore = "full"]
    fn approach_and_runout_reach_beyond_both_pool_blends() {
        for drop_m in [1., 9., 12., 35., 60., 300.] {
            let s = Waterfall {
                lip: Vec3::ZERO,
                direction: Vec2::Y,
                width: 30.,
                speed: 4.,
                seed: 11,
                ends: Ends::POOLS,
                drop_m,
            };
            let at = |f| curtain(s, 0., 0., f, 1., 0., 1.);
            assert!(at(0.).position.z <= -5.9);
            assert!(at(1.).position.z >= s.impact().unwrap().z + 3.);
            let mut last = at(0.);
            for i in 1..=200 {
                let v = at(i as f32 / 200.);
                assert!(v.uv[1] > last.uv[1]);
                assert!(v.position.z > last.position.z);
                last = v;
            }
        }
    }
}
