//! Layers that come from pictures shipped with the engine
//! (`assets/surfaces`, made by `tools/surface_set.py`): lifelike plaster,
//! stone, timber and roofing where a computed pattern reads as flat.

use super::TextureLayer;
use image::imageops::{resize, FilterType};
use image::RgbImage;

/// One shipped set, as its three JPEG files.
pub(super) struct Set {
    pub name: &'static str,
    /// sRGB colour.
    pub albedo: &'static [u8],
    /// Tangent-space normal, +y up the image.
    pub normal: &'static [u8],
    /// Occlusion (r), roughness (g), relief height (b, 0 deepest).
    pub detail: &'static [u8],
}

impl Set {
    /// The set at `size` × `size` pixels (at least 16).
    pub fn layer(&self, tile_metres: f32, size: u32) -> TextureLayer {
        let size = size.max(16);
        let read = |bytes: &[u8]| -> RgbImage {
            let map = image::load_from_memory_with_format(bytes, image::ImageFormat::Jpeg)
                .unwrap_or_else(|e| panic!("built-in surface {} does not decode: {e}", self.name))
                .into_rgb8();
            if map.dimensions() == (size, size) {
                map
            } else {
                resize(&map, size, size, FilterType::Triangle)
            }
        };
        let (albedo, normal, detail) = (read(self.albedo), read(self.normal), read(self.detail));
        let with = |rgb: &RgbImage, a: &dyn Fn(usize) -> u8| -> Vec<u8> {
            (rgb.as_raw().chunks_exact(3).enumerate())
                .flat_map(|(i, p)| [p[0], p[1], p[2], a(i)])
                .collect()
        };
        let depth = detail.as_raw();
        let orm: Vec<u8> = (depth.chunks_exact(3))
            .flat_map(|p| [p[0], p[1], 0, 255])
            .collect();
        TextureLayer {
            size,
            tile_metres,
            albedo: with(&albedo, &|_| 255).into(),
            normal: with(&normal, &|i| depth[i * 3 + 2]).into(),
            orm: orm.into(),
            normal_scale: 1.0,
        }
    }
}
