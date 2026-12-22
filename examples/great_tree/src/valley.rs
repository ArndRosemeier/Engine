//! A ravine and a stand of ordinary trees for scale.
use crate::river::{self, River, LEDGES};
use engine::{
    architecture::FloorIndex,
    prelude::*,
    rng::SplitMix64,
    texgen::{natural_layer, NaturalLayer},
};
mod banks;

struct Scatter {
    levels: Vec<(PreparedMesh, f32)>,
    places: Vec<Place>,
}

pub struct Valley {
    ground: PreparedMesh,
    river: River,
    scatter: Vec<Scatter>,
}

impl Valley {
    pub fn install(self, world: &mut World) -> EngineResult<()> {
        world.spawn_prepared(self.ground);
        self.river.install(world)?;
        for batch in self.scatter {
            let id = world.spawn_lod_prepared(batch.levels)?;
            world.set_lod_places(id, &batch.places)?;
        }
        Ok(())
    }
}

pub struct Relief(Noise);

pub const TREE_OFFSET: f32 = 67.;

impl Relief {
    pub fn new() -> Self {
        Self(Noise::new(27))
    }

    pub fn height(&self, x: f32, z: f32) -> f32 {
        let p = Vec3::new(x, 0., z);
        let crags = self.0.fbm3(p * 0.012, 6, 2.2, 0.55);
        let rim = (((p - Vec3::Z * 170.).length() - 256.) / 175.).clamp(0., 1.)
            * ((z + 360.) / 320.).clamp(0., 1.);
        let rough = ((z.abs() + (x.abs() - TREE_OFFSET).abs() - 41.) / 60.).clamp(0., 1.);
        let mut ground = rough * crags * 19. + rim * (99. + 121. * crags) + z.max(0.) * 0.108;
        for &(tx, ty, tz, _, _) in &crate::city::TREES {
            let t = ((64. - (tx - x).hypot(tz - z)) / 43.).clamp(0., 1.);
            ground += (ty - ground) * engine::ease::s_curve(t);
        }
        self.carve(x, z, crags, ground)
    }

    fn carve(&self, x: f32, z: f32, crags: f32, ground: f32) -> f32 {
        let lateral = x - river::center(z);
        let edge = lateral.abs();
        if edge > 49. {
            return ground;
        }
        let y = river::level(z);
        let mut radius = 20. + 8. * crags;
        let mut bed = y - 10. - 6. * crags;
        let mut tooth = 0_f32;
        for l in LEDGES {
            let dz = z - l.z;
            // Keep the drop sheer. Flare the receiving pool, then pinch
            // the head race to the full width of the outgoing curtain.
            let upstream = dz >= 0.;
            let weight = (1. - dz.abs() / if upstream { 16. } else { 28. }).clamp(0., 1.);
            let spread = if upstream { 0. } else { 6. };
            radius += (0.5 * l.width + spread - radius) * weight;
            if upstream && dz < 5. {
                bed += (y - 0.36 - bed) * (1. - dz / 5.).powi(2);
            }
            if let Some(at) = l.divide {
                let rock = (lateral - at).hypot(dz * 0.42);
                let ridge = (1. - rock / 3.8).clamp(0., 1.);
                tooth = tooth.max(ridge * (if upstream { 8. } else { l.rise + 14. }));
            }
        }
        let rim = ((edge - radius + 1.) / 14.).clamp(0., 1.);
        // Cross-cut shelves interrupt the banks, retaining both the bed
        // and the original footing of the trees on the plateau.
        let uneven = self.0.fbm3(Vec3::new(x * 0.15, 0., z * 0.12), 4, 2.1, 0.51);
        let rim = rim + rim * (1. - rim) * (uneven * 0.62 + (rim * 23. + z * 0.24).sin() * 0.13);
        let bank = ground.max(y + 5.5) + 2. * crags;
        let bank = bank + (ground - bank) * ((edge - 37.) / 12.).clamp(0., 1.);
        bed + (bank - bed) * rim + tooth
    }

    fn terrain(&self) -> EngineResult<(PreparedMesh, FloorIndex)> {
        let mut mesh = Mesh::new();
        let mut prev = Vec::new();
        // Smaller cells along the river and at the lips. The rest of the
        // valley keeps its original four-metre spacing.
        let xs: Vec<_> = (-480_i32..=480)
            .filter(|x| x.abs() <= 46 || x % 4 == 0)
            .collect();
        for j in river::MOUTH..=river::SOURCE {
            let z = j as f32;
            if j % 4 != 0 && !LEDGES.iter().any(|l| (l.z - z).abs() <= 16.) {
                continue;
            }
            let mut row = Vec::new();
            let heights: Vec<_> = xs.iter().map(|&x| self.height(x as f32, z)).collect();
            for (k, &i) in xs.iter().enumerate() {
                let x = i as f32;
                let y = heights[k];
                let pt = mesh.add_point((x, y, z))?;
                let hue = self.0.fbm3(Vec3::new(x, y, z) * 0.07, 3, 2., 0.6);
                let green = rgb(112, 149, 83).lerp(rgb(213, 238, 148), hue + 0.34);
                let rock = rgb(108, 121, 127).lerp(rgb(230, 233, 226), hue + 0.45);
                let lo = k.saturating_sub(1);
                let hi = (k + 1).min(xs.len() - 1);
                let slope = (heights[hi] - heights[lo]).abs() / (xs[hi] - xs[lo]) as f32;
                let cliff = ((slope - 0.3) * 1.6)
                    .max((river::level(z) + 4. - y) / 6.)
                    .clamp(0., 1.);
                mesh.set_point_color(pt, green.lerp(rock, cliff))?;
                if k > 0 && !prev.is_empty() {
                    mesh.add_quad(prev[k - 1], row[k - 1], pt, prev[k])?;
                }
                row.push(pt);
            }
            prev = row;
        }
        mesh.set_surface_material(SurfaceMaterial::STONE);
        natural_layer(NaturalLayer::RockFace).apply_scaled(&mut mesh, 11.)?;
        let ground = mesh.prepare();
        let floor = FloorIndex::new(&ground)
            .ok_or_else(|| EngineError::InvalidMesh("valley floor".into()))?;
        Ok((ground, floor))
    }

    pub fn build(&self) -> EngineResult<Valley> {
        let (ground, floor) = self.terrain()?;
        let river = River::prepare(&floor)?;
        let mut scatter = Self::forest(&floor)?;
        scatter.extend(banks::prepare(&floor)?);
        Ok(Valley {
            ground,
            river,
            scatter,
        })
    }

    fn forest(floor: &FloorIndex) -> EngineResult<Vec<Scatter>> {
        let mut rng = SplitMix64(99);
        let mut forest = Vec::new();
        for species in [TreeSpecies::Oak, TreeSpecies::Pine, TreeSpecies::Linden] {
            let model = tree_model(species, 31)?;
            let mut places = Vec::new();
            for _ in 0..1230 {
                let x = rng.range(-300., 300.);
                let z = rng.range(-170., 480.);
                let Some(y) = floor.height_at(x, z, -9., 110.) else {
                    continue;
                };
                if y < river::level(z) + 1. {
                    continue;
                }
                if crate::city::TREES
                    .iter()
                    .any(|&(tx, _, tz, _, _)| (tx - x).hypot(tz - z) < 34.)
                {
                    continue;
                }
                places.push(
                    Place::new(x, y - 1.5, z)
                        .scale(rng.range(6., 18.) / model.height)?
                        .yaw_deg(rng.range(0., 360.))?,
                );
            }
            forest.push(Scatter {
                levels: vec![(model.mid.prepare(), 110.), (model.far.prepare(), 1250.)],
                places,
            });
        }
        // Banks of undergrowth between the exposed roots. Keep scatter on
        // the actual triangular surface, including where the ravine drops away.
        for (mesh, count, low, high) in [
            (shrub_model(13)?.mid, 72, 1.1, 2.4),
            (fern_model(4)?.mid, 260, 1.1, 2.7),
        ] {
            let mut places = Vec::new();
            for side in [-1., 1.] {
                for _ in 0..count {
                    let angle = rng.range(0., std::f32::consts::TAU);
                    let radius = rng.range(13., 35.);
                    let x = TREE_OFFSET * side + radius * angle.cos();
                    let z = radius * angle.sin();
                    if let Some(y) = floor.height_at(x, z, -2., 2.) {
                        places.push(
                            Place::new(x, y - 0.09, z)
                                .scale(rng.range(low, high))?
                                .yaw_deg(rng.range(0., 360.))?,
                        );
                    }
                }
            }
            forest.push(Scatter {
                levels: vec![(mesh.prepare(), 190.)],
                places,
            });
        }
        Ok(forest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "full"]
    fn ledges_connect_the_real_channels_without_a_water_ramp() -> EngineResult<()> {
        let (_, floor) = Relief::new().terrain()?;
        let mut world = World::new();
        River::prepare(&floor)?.install(&mut world)?;
        let pools = world.still_waters();
        assert_eq!(pools.len(), LEDGES.len() + 1);
        for (i, l) in LEDGES.iter().enumerate() {
            let below = &pools[i].1;
            let above = &pools[i + 1].1;
            for stream in l.streams() {
                let lip = stream.lip;
                let at = stream.impact()?;
                for side in [-0.3, 0., 0.3] {
                    let x = lip.x + side * stream.width;
                    assert_eq!(
                        above.surface_at(x, lip.z + 1.5),
                        Some(lip.y),
                        "source {lip:?}, x {x}"
                    );
                    assert_eq!(
                        below.surface_at(x, at.z),
                        Some(at.y),
                        "impact {at:?}, x {x}"
                    );
                    assert!(above.surface_at(x, at.z).is_none());
                    assert!(below.surface_at(x, lip.z + 1.5).is_none());
                }
            }
        }
        let count = LEDGES.into_iter().flat_map(|l| l.streams()).count();
        assert_eq!(world.particles_mut().running(), 2 * count);
        assert_eq!(world.fx_volumes().len(), 2 * count);
        Ok(())
    }
}
