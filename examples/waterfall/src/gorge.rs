//! A stepped bed. Each lower pool meets the next spill at exactly lip height.
use engine::{
    prelude::*,
    rng::SplitMix64,
    texgen::{natural_layer, NaturalLayer},
};
use engine_waterfalls::{Ends, PreparedFall, Waterfall, WaterfallMaterial};

pub const DISTANCE: f32 = 490.;

pub struct Gorge {
    walls: PreparedMesh,
    pools: Vec<StillWater>,
    falls: Vec<PreparedFall>,
    dressing: Vec<(PreparedMesh, Vec<Place>)>,
}

impl Gorge {
    pub fn install(self, world: &mut World, mat: &WaterfallMaterial) -> EngineResult<()> {
        world.spawn_prepared(self.walls);
        for (mesh, places) in self.dressing {
            let set = world.spawn_lod_prepared(vec![(mesh, 360.)])?;
            world.set_lod_places(set, &places)?;
        }
        for pool in self.pools {
            world.add_still_water(pool)?;
        }
        let count = self.falls.len();
        for f in self.falls {
            let _active = mat.install(world, f)?;
        }
        let running = world.particles_mut().running();
        world.check("two spray emitters per drop", running == count * 2);
        world.check("mist at each impact", world.fx_volumes().len() == count * 2);
        world.check("one shared shader", world.custom_material_count() == 1);
        Ok(())
    }
}

fn spill(x: f32, y: f32, z: f32, width: f32, drop_m: f32, speed: f32, seed: u32) -> Waterfall {
    Waterfall {
        lip: Vec3::new(x, y, z),
        width,
        drop_m,
        speed,
        direction: Vec2::Y,
        seed,
        ends: Ends::POOLS,
    }
}

pub fn build() -> EngineResult<Gorge> {
    let mut walls = Mesh::new();
    let mut pools = vec![];
    let mut falls = vec![];
    let mut dress = Dressing::new();
    let sites = [
        spill(0., 60., 0., 27., 60., 4.6, 14),
        spill(-DISTANCE - 2., 24., 0., 11., 9., 3., 86),
        spill(-DISTANCE + 3., 15., 12., 16., 7., 3.7, 62),
        spill(-DISTANCE - 1., 8., 24., 20., 8., 3.2, 77),
        spill(DISTANCE, 18., 0., 64., 18., 4.8, 25),
    ];
    for (i, s) in sites.into_iter().enumerate() {
        let bottom = s.lip.y - s.drop_m;
        let deep = bottom == 0.;
        let end = if deep { 104. } else { s.lip.z + 12. };
        let radius = if deep { 90. } else { 20. };
        let start = -80.;
        let x = s.lip.x;
        if deep {
            walls.add_box((x, -8., 34.), (185., 4., 164.), rgb(34, 66, 65))?;
        }
        let pool = StillWater::fill(
            bottom,
            Vec2::new(x - radius, s.lip.z),
            Vec2::new(x + radius, end - 1.),
            1.,
            |_, _| Some(bottom - 6.),
        )?;
        let outgoing = if deep { &[][..] } else { &sites[i + 1..i + 2] };
        pools.push(Waterfall::join_pool(pool, &[s], outgoing, |_| {
            (Vec2::ZERO, 0.)
        })?);
        if s.lip.z == 0. {
            pools.push(Waterfall::join_pool(
                StillWater::fill(
                    s.lip.y,
                    Vec2::new(x - s.width * 0.5, start),
                    Vec2::new(x + s.width * 0.5, -1.),
                    0.5,
                    |_, _| Some(s.lip.y - 2.),
                )?,
                &[],
                &[s],
                |p| (Vec2::Y * 2., (1. + p.y / 8.).max(0.) * 0.5),
            )?);
        }
        shelf(&mut walls, s)?;
        cliff(&mut walls, s)?;
        dress.edge(s, end)?;
        falls.push(s.prepare()?);
    }
    walls.set_surface_material(SurfaceMaterial::STONE);
    natural_layer(NaturalLayer::CliffStrata).apply_scaled(&mut walls, 8.5)?;
    Ok(Gorge {
        walls: walls.prepare(),
        pools,
        falls,
        dressing: dress.meshes()?,
    })
}

// Connect the river bed to the rock face. The overhanging ledge hides
// the underside of the upper pool from cameras below the waterfall.
fn shelf(mesh: &mut Mesh, s: Waterfall) -> EngineResult<()> {
    let len = if s.lip.z == 0. { 85. } else { 12. };
    let stone = rgb(64, 77, 70);
    mesh.add_box(
        s.lip - Vec3::new(0., s.drop_m * 0.5 + 2.0, len * 0.5 + 1.),
        Vec3::new(s.width + 3., s.drop_m + 0.5, len),
        stone,
    )?;
    mesh.add_box(
        s.lip - Vec3::new(0., 1.4, 1.2),
        Vec3::new(s.width + 2., 2.42, 2.),
        stone,
    )?;
    if s.lip.z == 0. {
        for side in [-1., 1.] {
            for j in 0..15 {
                let z = -6. * j as f32 - 6.;
                let h = 3. + (z * 0.41).sin() + 0.14 * -z;
                let x = s.width * 0.5 + 4.;
                mesh.add_box(
                    s.lip + Vec3::new(side * x, h * 0.5 - 2., z),
                    Vec3::new(8., h, 8.),
                    stone,
                )?;
            }
        }
    }
    Ok(())
}

fn cliff(mesh: &mut Mesh, s: Waterfall) -> EngineResult<()> {
    let noise = Noise::new(s.seed);
    let mut prev = Vec::new();
    let half = 79.;
    let steps = (s.drop_m * 2.5) as usize + 12;
    for j in 0..=steps {
        let t = j as f32 / steps as f32;
        let mut row = Vec::new();
        for i in 0..=320 {
            let x = (i as f32 / 160. - 1.) * half;
            let y = -(s.drop_m + 5.) * t;
            let p = Vec3::new(x, y, 0.);
            let n = noise.fbm3(p * Vec3::new(0.18, 0.54, 0.2), 5, 2.1, 0.54);
            let bias = noise.fbm3(p * 0.057, 4, 2., 0.5);
            let bank = ((x.abs() - s.width * 0.44) * 0.16).clamp(0., 1.);
            let z = (-1.1 + (n * 1.6 + bias * 2.3) * t.min(0.25) * 4.).min(0.1)
                + bank * (3. + bias * 9. + n * 2.);
            let h = y + bank * (4.8 + bias * 7.) * (1. - t) + 0.13 * n - 0.18;
            let pt = mesh.add_point(s.lip + Vec3::new(x, h, z))?;
            let rock = rgb(52, 65, 68).lerp(
                rgb(196, 177, 142),
                (0.52 + n * 0.8 + bias * 0.4).clamp(0., 1.),
            );
            mesh.set_point_color(
                pt,
                rock.lerp(rgb(76, 106, 38), ((n + 0.12) * 2.).clamp(0., 1.) * bank),
            )?;
            if i > 0 && j > 0 {
                mesh.add_quad(prev[i - 1], row[i - 1], pt, prev[i])?;
            }
            row.push(pt);
        }
        prev = row;
    }
    Ok(())
}

struct Dressing {
    rocks: [Vec<Place>; 3],
    trees: [Vec<Place>; 2],
}
impl Dressing {
    fn new() -> Self {
        Self {
            rocks: Default::default(),
            trees: Default::default(),
        }
    }
    fn edge(&mut self, s: Waterfall, end: f32) -> EngineResult<()> {
        let mut rng = SplitMix64(s.seed.into());
        let basin = s.lip.y - s.drop_m;
        let half = s.width * 0.5;
        let side_len = end - s.lip.z;
        for sign in [-1., 1.] {
            for i in 0..64 {
                let t = rng.unit();
                let x = half + rng.range(3., 37.);
                let y = s.lip.y - s.drop_m * t;
                let z = rng.range(-2., 3.);
                let scale = rng.range(1.2, 5.4).min(1.5 + x - half);
                self.rocks[i % 3].push(
                    Place::new(s.lip.x + x * sign, y - 2., s.lip.z + z)
                        .stretch(Vec3::new(1.33, 1.48, 1.12) * scale)?
                        .yaw_deg(rng.range(-28., 28.))?
                        .tint(rgb(149, 173, 165))?,
                );
            }
            for i in 0..54 {
                let z = rng.range(0., side_len);
                let x = half + z * 0.32 + rng.range(1., 23.);
                let p = Place::new(s.lip.x + sign * x, basin - 1.6, s.lip.z + z);
                let scale = rng.range(1., 5.2);
                self.rocks[i % 3].push(
                    p.scale(scale)?
                        .yaw_deg(rng.range(0., 360.))?
                        .tint(rgb(164, 184, 179))?,
                );
                if x > half + 14. && i % 4 == 0 {
                    self.trees[i % 2].push(
                        p.scale(rng.range(0.64, 1.13))?
                            .yaw_deg(rng.range(0., 360.))?,
                    );
                }
            }
            if s.lip.z == 0. {
                for i in 0..29 {
                    let z = rng.range(-82., -9.);
                    let x = half + rng.range(1.4, 6.);
                    let p = Place::new(s.lip.x + sign * x, s.lip.y - 1.5, z);
                    self.rocks[i % 3].push(
                        p.stretch(Vec3::new(4.6, 3.2 - z * 0.098, 6.))?
                            .tint(rgb(119, 144, 139))?,
                    );
                    if i % 4 == 0 {
                        self.trees[(i / 4) % 2].push(Place::new(
                            s.lip.x + sign * x,
                            s.lip.y - z * 0.14,
                            z,
                        ));
                    }
                }
            }
            for i in 0..39 {
                let x = half + rng.range(3.2, 39.);
                let z = rng.range(-22., 1.);
                let p = Place::new(s.lip.x + x * sign, s.lip.y - 1.2, s.lip.z + z);
                self.rocks[i % 3].push(
                    p.scale(rng.range(1.6, 6.))?
                        .yaw_deg(rng.range(0., 360.))?
                        .tint(rgb(170, 186, 149))?,
                );
                if i % 6 == 0 {
                    self.trees[(i / 6) % 2].push(
                        p.scale(rng.range(0.65, 1.36))?
                            .yaw_deg(rng.range(0., 360.))?,
                    );
                }
            }
        }
        Ok(())
    }
    fn meshes(self) -> EngineResult<Vec<(PreparedMesh, Vec<Place>)>> {
        let mut sets = vec![];
        for (i, (shape, places)) in [RockShape::Block, RockShape::Block, RockShape::Boulder]
            .into_iter()
            .zip(self.rocks)
            .enumerate()
        {
            sets.push((rock_model(shape, 39 + i as u32)?.mid.prepare(), places));
        }
        for (kind, places) in [TreeSpecies::Pine, TreeSpecies::Linden]
            .into_iter()
            .zip(self.trees)
        {
            sets.push((tree_model(kind, 71)?.mid.prepare(), places));
        }
        Ok(sets)
    }
}
