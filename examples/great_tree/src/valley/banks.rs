//! Rock and undergrowth grow out of the triangulated banks, including
//! between falls. No scattering on the pool floor.
use super::*;

pub(super) fn prepare(floor: &FloorIndex) -> EngineResult<Vec<Scatter>> {
    let mut rng = SplitMix64(6481);
    let mut places: [Vec<Place>; 3] = Default::default();
    let mut brush = Vec::new();
    for sign in [-1., 1.] {
        for j in -95..370 {
            let z = j as f32 + rng.unit();
            let level = river::level(z);
            let center = river::center(z);
            // Find the bank from outside the central island.
            let Some(shore) = (7..40).find(|&r| {
                floor
                    .height_at(center + sign * r as f32, z, level - 1., 150.)
                    .is_some()
            }) else {
                continue;
            };
            for k in 0..3 {
                let x = center + sign * (shore as f32 + k as f32 * 4.2 + rng.range(-0.45, 2.5));
                let Some(y) = floor.height_at(x, z, level - 6., 150.) else {
                    continue;
                };
                let size = rng.range(1.2, 4.4);
                // Keep the full sheet clear where the banks narrow at the lip.
                if LEDGES.iter().any(|l| {
                    (l.z - z).abs() < 1.5 * size
                        && (x - river::center(l.z)).abs() < 0.5 * l.width + size
                }) {
                    continue;
                }
                let height = size * rng.range(0.85, 1.55);
                let tint = rgb(127, 149, 143).lerp(rgb(206, 216, 191), rng.unit());
                let p = Place::new(x, y - height * 0.81, z)
                    .stretch(Vec3::new(size, height, 1.34 * size))?
                    .yaw_deg(rng.range(-43., 43.))?
                    .roll_deg(rng.range(-11., 11.))?
                    .tint(tint)?;
                places[rng.next_u64() as usize % places.len()].push(p);
                if y > level + 0.5 && rng.unit() < 0.22 {
                    brush.push(
                        Place::new(x, y - 0.32, z)
                            .scale(rng.range(0.78, 2.4))?
                            .yaw_deg(rng.range(0., 360.))?,
                    );
                }
            }
        }
    }
    // Expose an irregular wedge between the two branches of a fork.
    for l in LEDGES {
        let Some(offset) = l.divide else { continue };
        let x = river::center(l.z) + offset;
        let top = river::level(l.z);
        for (dx, dz, span) in [(0., -1.5, 1.), (1.2, -3., 0.77), (-1., -6., 0.56)] {
            let foot = Place::new(x + dx, top - l.rise - 2., l.z + dz);
            places[0].push(
                foot.stretch(Vec3::new(4.5, span * l.rise * 0.48, 6.))?
                    .yaw_deg(rng.range(-20., 20.))?
                    .tint(rgb(163, 176, 154))?,
            );
        }
        if let Some(y) = floor.height_at(x, l.z, top, top + 10.) {
            brush.push(Place::new(x, y - 0.32, l.z).scale(2.4)?);
        }
    }
    let mut batches = Vec::new();
    for (places, shape) in
        places
            .into_iter()
            .zip([RockShape::Spire, RockShape::Boulder, RockShape::Block])
    {
        let model = rock_model(shape, 87 + batches.len() as u32)?;
        batches.push(Scatter {
            levels: vec![(model.mid.prepare(), 115.), (model.far.prepare(), 390.)],
            places,
        });
    }
    let shrub = shrub_model(25)?;
    batches.push(Scatter {
        levels: vec![(shrub.mid.prepare(), 90.), (shrub.far.prepare(), 265.)],
        places: brush,
    });
    Ok(batches)
}
