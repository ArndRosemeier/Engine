//! The land the city stands on, and what grows in it.
use engine::city::{CityGround, CityPlan, PlantKind};
use engine::glam::Vec2;
use engine::ground_paint::MAX_GROUND_LAYERS;
use engine::prelude::*;
use engine::rng::smoothstep;
use engine::stream::{Tile, WorldGenerator};
use std::sync::Arc;

/// How far the city's trees are drawn, metres.
pub const FAR_M: f32 = 2400.0;

pub struct Land {
    plan: Arc<CityPlan>,
    noise: Noise,
    street: Vec<LodId>,
    park: Vec<LodId>,
    shrubs: Vec<LodId>,
    beds: Vec<LodId>,
    wild: Vec<LodId>,
    far: engine::stream::FarFoliage,
}

impl Land {
    pub fn new(world: &mut World, plan: Arc<CityPlan>) -> EngineResult<Self> {
        let street = [
            (TreeSpecies::Linden, 1),
            (TreeSpecies::Maple, 2),
            (TreeSpecies::Birch, 3),
        ];
        let park = [
            (TreeSpecies::Oak, 4),
            (TreeSpecies::Linden, 5),
            (TreeSpecies::Birch, 6),
            (TreeSpecies::Maple, 7),
        ];
        let street = build_all(&street, |(s, v)| tree_model(*s, *v))?;
        let park = build_all(&park, |(s, v)| tree_model(*s, *v))?;
        let shrubs = build_all(&[0u32, 1, 2, 3], |v| shrub_model(*v))?;
        let beds = [
            WildPlant::Lavender,
            WildPlant::FeatherGrass,
            WildPlant::Rockrose,
            WildPlant::Broom,
            WildPlant::FeatherGrass,
        ];
        let beds = build_all(&beds, |k| wild_plant_model(*k, 1))?;
        let far = park[0]
            .far_foliage()
            .ok_or(EngineError::InvalidValue("a tree without leaves".into()))?;
        // In a city one sees the trees from high up: they stay to the end.
        let mut all = |models: &[TreeModel], far_m: f32| {
            let levels = |m: &TreeModel| m.lod_levels_at(40.0, 110.0, far_m);
            models
                .iter()
                .map(|m| world.spawn_lod(levels(m)))
                .collect::<EngineResult<Vec<_>>>()
        };
        Ok(Self {
            noise: Noise::new(plan.spec().seed ^ 0xA1),
            plan,
            street: all(&street, FAR_M)?,
            wild: all(&park, 900.0)?,
            park: all(&park, FAR_M)?,
            shrubs: all(&shrubs, 420.0)?,
            beds: all(&beds, 160.0)?,
            far,
        })
    }

    /// The land as it would be without a city.
    fn wild_height(&self, x: f32, z: f32) -> f32 {
        let plan = &self.plan;
        let far = (Vec2::new(x, z).length() - plan.spec().radius_m).max(0.0);
        let hills = smoothstep(200.0, 5000.0, far) * 260.0;
        let n = self.noise.fbm2(x / 2600.0, z / 2600.0, 5, 2.0, 0.5);
        let own = plan.height(Vec2::new(x, z));
        if own < 0.0 {
            return own;
        }
        // Down to the shore, wherever the water runs.
        own + (n + 0.35).max(0.0) * hills * smoothstep(3.0, 12.0, own)
    }

    /// Which field a place lies in, as a number.
    fn field(&self, x: f32, z: f32) -> u32 {
        let (u, v) = (x * 0.94 + z * 0.34, z * 0.94 - x * 0.34);
        let row = (v / 210.0 + self.noise.fbm2(u / 900.0, 3.0, 2, 2.0, 0.5)).floor();
        let col = (u / 330.0 + row * 0.37).floor();
        engine::rng::hash2i(77, col as i32, row as i32) >> 4
    }

    fn wood(&self, x: f32, z: f32) -> f32 {
        let p = Vec2::new(x, z);
        smoothstep(
            -0.05,
            0.12,
            self.noise.fbm2(x / 640.0 + 9.0, z / 640.0, 3, 2.0, 0.5),
        ) * (1.0 - self.plan.share(p))
    }
}

impl WorldGenerator for Land {
    fn height(&self, x: f32, z: f32) -> f32 {
        let p = Vec2::new(x, z);
        let s = self.plan.share(p);
        let own = self.plan.land_height(p);
        if s >= 1.0 {
            return own;
        }
        own * s + self.wild_height(x, z) * (1.0 - s)
    }

    fn sea(&self) -> Option<engine::water::Sea> {
        Some(engine::water::Sea::calm(0.0))
    }

    fn paint(&self, x: f32, z: f32) -> [f32; MAX_GROUND_LAYERS] {
        let mut w = [0.0; MAX_GROUND_LAYERS];
        let i = match self.plan.ground(Vec2::new(x, z)) {
            CityGround::Street => 2,
            CityGround::Lane => 1,
            CityGround::Paved => 2,
            CityGround::Path => 3,
            CityGround::Bed => 4,
            CityGround::Green => 0,
            CityGround::Land => {
                let wood = self.wood(x, z);
                w[5] = wood;
                // Fields of many crops between the woods.
                w[[0, 6, 0, 4, 6][self.field(x, z) as usize % 5]] += 1.0 - wood;
                return w;
            }
        };
        w[i] = 1.0;
        w
    }

    fn far_foliage(
        &self,
        x: f32,
        z: f32,
        h: f32,
        _green: f32,
    ) -> Option<engine::stream::FarFoliage> {
        let wood = self.wood(x, z);
        (wood > 0.3 && h > 3.0).then_some(engine::stream::FarFoliage {
            coverage: wood,
            ..self.far
        })
    }

    fn ground_cover(&self, x: f32, z: f32) -> Option<GroundCover> {
        let green = match self.plan.ground(Vec2::new(x, z)) {
            CityGround::Green => 0.75,
            CityGround::Land
                if self.wood(x, z) < 0.4 && matches!(self.field(x, z) % 5, 1 | 3 | 4) =>
            {
                0.12
            }
            CityGround::Land => 0.8,
            _ => 0.0,
        };
        Some(GroundCover {
            green,
            snow_line: 1.0e4,
            soil: 0.3,
        })
    }

    fn populate(&self, tile: &mut Tile) -> EngineResult<()> {
        for p in self.plan.plants_in(tile.min(), tile.max()) {
            let pick = |of: &[LodId]| of[(p.yaw_deg * 7.0) as usize % of.len()];
            let (model, trunk) = match p.kind {
                PlantKind::StreetTree => (pick(&self.street), 0.25),
                PlantKind::ParkTree => (pick(&self.park), 0.35),
                PlantKind::Shrub => (pick(&self.shrubs), 0.0),
                PlantKind::Bed => (pick(&self.beds), 0.0),
            };
            let place = Place::new(p.at.x, p.at.y, p.at.z)
                .with_yaw_deg(p.yaw_deg)
                .with_scale(p.scale);
            tile.place(model, place);
            if trunk > 0.0 {
                tile.add_solid(Solid::trunk(&place, trunk, 4.0));
            }
        }
        let (min, max) = (tile.min(), tile.max());
        let wild = Scatter::new(tile.seed())
            .rect(min.x, min.y, max.x, max.y)
            .spacing(11.0)
            .scale_range(0.7, 1.2)
            .on_ground(|x, z| self.height(x, z) - 0.2)
            .only_where(|x, z| self.wood(x, z) > 0.4 && self.height(x, z) > 3.0)
            .places()?;
        for (i, place) in wild.into_iter().enumerate() {
            tile.place(self.wild[i % self.wild.len()], place);
        }
        Ok(())
    }
}

pub fn dress() -> EngineResult<impl Fn(VoxelTerrain) -> VoxelTerrain + Send + Sync + 'static> {
    // The lanes are of the pavement's stone, only darker.
    let tinted = |layer: Layer, by: [f32; 3]| {
        let mut l = (*texture_layer(layer)).clone();
        let mut texels = l.albedo.clone().into_vec();
        for t in texels.chunks_exact_mut(4) {
            for (c, k) in t.iter_mut().zip(by) {
                *c = (f32::from(*c) * k).min(255.0) as u8;
            }
        }
        l.albedo = texels.into();
        l
    };
    let lane = tinted(GroundLayer::Promenade.into(), [0.6, 0.6, 0.62]);
    let stubble = tinted(NaturalLayer::WildGrass.into(), [1.9, 1.35, 0.95]);
    let layers = GroundLayers::new(vec![
        (*texture_layer(NaturalLayer::WildGrass)).clone(),
        lane,
        (*texture_layer(GroundLayer::Promenade)).clone(),
        (*texture_layer(GroundLayer::GravelPath)).clone(),
        (*texture_layer(GroundLayer::Dirt)).clone(),
        (*texture_layer(NaturalLayer::ForestFloor)).clone(),
        stubble,
    ])?;
    Ok(move |t: VoxelTerrain| {
        t.with_ground_layers(Some(layers.clone()))
            .with_grass(Some(Grass {
                height: 0.12,
                density: 3.0,
                distance: 50.0,
            }))
    })
}
