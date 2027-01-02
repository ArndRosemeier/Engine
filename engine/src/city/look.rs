//! What a city's surfaces are drawn with.
use super::style;
use crate::custom_material::{CustomMaterial, CustomMaterialId};
use crate::error::EngineResult;
use crate::texgen::{layer, FacadeLayer, GroundLayer, RoofLayer, TextureLayer};
use crate::world::World;
use std::sync::Arc;

/// The materials and textures of a city, made once a world.
#[derive(Clone)]
pub struct CityLook {
    pub(super) glass: CustomMaterialId,
    pub(super) wall: CustomMaterialId,
    pub(super) street: CustomMaterialId,
    pub(super) ceramic: Arc<TextureLayer>,
    pub(super) stone: Arc<TextureLayer>,
    pub(super) green: Arc<TextureLayer>,
    pub(super) gravel: Arc<TextureLayer>,
    pub(super) tiles: Arc<TextureLayer>,
    pub(super) paving: Arc<TextureLayer>,
}

/// A skin near white, so that a body's tint is its colour: the grain of `of`
/// with `keep` of its own hue.
fn pale(of: FacadeLayer, keep: f32) -> Arc<TextureLayer> {
    let mut l = (*layer(of)).clone();
    let mut texels = l.albedo.clone().into_vec();
    let grey = |t: &[u8]| (f32::from(t[0]) + f32::from(t[1]) + f32::from(t[2])) / 3.0;
    let mean = texels.chunks_exact(4).map(grey).sum::<f32>() / (texels.len() / 4).max(1) as f32;
    let up = 238.0 / mean.max(1.0);
    for t in texels.chunks_exact_mut(4) {
        let g = grey(t);
        for c in &mut t[..3] {
            *c = ((g + (f32::from(*c) - g) * keep) * up).clamp(0.0, 255.0) as u8;
        }
    }
    l.albedo = texels.into();
    Arc::new(l)
}

/// Light on, share of rooms lit, brightness of a room's lamp, a room by day.
const BY_DAY: [f32; 4] = [0.0, 0.42, 1.1, 0.8];

/// Light on, and how bright the lamps make the paving.
const STREET_BY_DAY: [f32; 4] = [0.0, 1.2, 0.0, 0.0];

impl CityLook {
    pub fn add(world: &mut World) -> EngineResult<Self> {
        let all = format!("{}{}", style::wgsl(), include_str!("facade.wgsl"));
        let street = CustomMaterial::new("city street", include_str!("street.wgsl"));
        let street = world.add_material(street.param(0, STREET_BY_DAY))?;
        let mut material = |name: &str, code: &str| {
            world.add_material(CustomMaterial::new(name, format!("{all}{code}")).param(0, BY_DAY))
        };
        Ok(Self {
            street,
            glass: material("city glass", include_str!("glass.wgsl"))?,
            wall: material("city wall", include_str!("wall.wgsl"))?,
            ceramic: pale(FacadeLayer::Plaster, 0.25),
            stone: pale(FacadeLayer::Limestone, 0.45),
            green: layer(RoofLayer::GreenRoof),
            gravel: layer(RoofLayer::GravelRoof),
            tiles: layer(RoofLayer::ClayTile),
            paving: layer(GroundLayer::Promenade),
        })
    }

    /// 0 by day, 1 when every lamp is on.
    pub fn set_night(&self, world: &mut World, night: f32) -> EngineResult<()> {
        let mut p = BY_DAY;
        p[0] = night.clamp(0.0, 1.0);
        world.set_material_param(self.glass, 0, p)?;
        world.set_material_param(self.wall, 0, p)?;
        let mut p = STREET_BY_DAY;
        p[0] = night.clamp(0.0, 1.0);
        world.set_material_param(self.street, 0, p)
    }
}
