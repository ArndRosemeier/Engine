//! A ravine and a stand of ordinary trees for scale.
use engine::{architecture::FloorIndex, prelude::*, rng::SplitMix64};

pub struct Valley {
    ground: PreparedMesh,
    river: StillWater,
    forest: Vec<(Mesh, Vec<Place>)>,
}

impl Valley {
    pub fn install(self, world: &mut World) -> EngineResult<()> {
        world.spawn_prepared(self.ground);
        world.add_still_water(self.river)?;
        for (mesh, places) in self.forest {
            world.spawn_many(mesh, places)?;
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
        let channel = (x - 14. * (z * 0.029).sin()).abs();
        let crags = self.0.fbm3(p * 0.012, 6, 2.2, 0.55);
        let rim = (((p - Vec3::Z * 170.).length() - 256.) / 175.).clamp(0., 1.)
            * ((z + 360.) / 320.).clamp(0., 1.);
        let gorge = ((33. - channel + 11. * crags) / 17.).clamp(0., 1.);
        let rough = ((z.abs() + (x.abs() - TREE_OFFSET).abs() - 41.) / 60.).clamp(0., 1.);
        let mut ground = rough * crags * 19. + rim * (99. + 121. * crags) + z.max(0.) * 0.108;
        for &(tx, ty, tz, _, _) in &crate::city::TREES {
            let t = ((64. - (tx - x).hypot(tz - z)) / 43.).clamp(0., 1.);
            ground += (ty - ground) * t * t * (3. - 2. * t);
        }
        let bed = Self::level(z) - 10. - crags * 7.;
        ground + (bed - ground) * gorge
    }

    fn level(z: f32) -> f32 {
        // A chain of basins descending from the high groves.
        -32. + [53., 173., 318.]
            .into_iter()
            .map(|step| 14. * ((z - step) / 5.).clamp(0., 1.))
            .sum::<f32>()
    }

    pub fn build(&self) -> EngineResult<Valley> {
        let mut mesh = Mesh::new();
        let mut prev = Vec::new();
        for j in -116..=171 {
            let z = j as f32 * 4.;
            let mut row = Vec::new();
            for i in -120..=120 {
                let x = i as f32 * 4.;
                let y = self.height(x, z);
                let pt = mesh.add_point((x, y, z))?;
                let hue = self.0.fbm3(Vec3::new(x, y, z) * 0.07, 3, 2., 0.6);
                let green = rgb(50, 77, 41).lerp(rgb(129, 141, 65), hue + 0.34);
                let rock = rgb(68, 64, 59).lerp(rgb(147, 143, 132), hue + 0.45);
                let cliff = ((y.abs() - 4.) / 19.).clamp(0., 1.);
                mesh.set_point_color(pt, green.lerp(rock, cliff))?;
                let k = row.len();
                if k > 0 && !prev.is_empty() {
                    mesh.add_quad(prev[k - 1], row[k - 1], pt, prev[k])?;
                }
                row.push(pt);
            }
            prev = row;
        }
        let ground = mesh.prepare();
        let floor = FloorIndex::new(&ground)
            .ok_or_else(|| EngineError::InvalidMesh("valley floor".into()))?;
        let river =
            StillWater::shaped(Vec2::new(-63., -464.), Vec2::new(63., 684.), 2., |x, z| {
                floor
                    .height_at(x, z, -100., 300.)
                    .map(|bed| (Self::level(z), bed))
            })?;
        Ok(Valley {
            ground,
            river,
            forest: Self::forest(&floor)?,
        })
    }

    fn forest(floor: &FloorIndex) -> EngineResult<Vec<(Mesh, Vec<Place>)>> {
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
                if y < Self::level(z) + 1. {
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
            forest.push((model.far, places));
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
            forest.push((mesh, places));
        }
        Ok(forest)
    }
}
