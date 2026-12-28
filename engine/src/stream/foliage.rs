//! Distant cover shares the ground mesh and its lifetime. Only the GPU
//! raises a crown. Collision, water, shadows and the height queries stay
//! on the original land.
use crate::Color;

/// A distant stand at a terrain sample. Supply the average **linear**
/// leaf colour before lighting, coverage in 0..1, and crown height in
/// metres (0 for meadow, up to 60 for a wood of giants; kept to a metre or
/// two, finer for low woods). A deciduous stand
/// follows the world's autumn setting.
#[derive(Clone, Copy, Debug, engine_shelf::Keep)]
pub struct FarFoliage {
    pub color: Color,
    pub coverage: f32,
    pub height: f32,
    pub deciduous: bool,
}

impl FarFoliage {
    /// The height the card raises it to, which has less than all its digits.
    pub(crate) fn drawn_height(&self) -> f32 {
        let k = f32::from(height_code(self.height));
        k * k / 16.
    }

    /// Far height-field normals always point up. With a negative exposure
    /// (natural ground), the negative Y half-word is therefore available as
    /// a tag. X and Z keep all their precision. Reconstruct Y before
    /// interpolation in vs_voxel. No extra vertex stride or texture bind.
    pub(crate) fn pack(self, green: f32) -> Option<(f32, f32)> {
        let c = self.color;
        if ![self.height, self.coverage, c.r, c.g, c.b]
            .iter()
            .all(|v| v.is_finite())
        {
            return None;
        }
        let unit = |v: f32, top: f32| (v.clamp(0., 1.) * top).round() as u16;
        let cover = unit(self.coverage, 15.);
        if cover == 0 {
            return None;
        }
        let channel = |v: f32| unit(v.max(0.).sqrt(), 31.);
        let rgb = channel(c.r) | channel(c.g) << 5 | channel(c.b) << 10;
        let fields = unit(green, 31.)
            | cover << 5
            | height_code(self.height) << 9
            | u16::from(self.deciduous) << 14;
        Some((-(rgb.max(1) as f32) / 32767., -(fields as f32) / 32767.))
    }
}

/// The crown's height in the five bits there are for it: steps of a quarter
/// metre at the ground, of 3.8 m at 60 m. `vs_voxel` reads it as `k * k / 16`.
/// What has any height stays a wood (0 is a meadow).
fn height_code(height: f32) -> u16 {
    if height <= 0. {
        return 0;
    }
    ((height * 16.).sqrt().round() as u16).clamp(1, 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "full"]
    fn foliage_survives_snorm_and_preserves_the_two_tags() {
        let mut stand = FarFoliage {
            color: Color::BLACK,
            coverage: 1.,
            height: 60.,
            deciduous: true,
        };
        let (y, uv) = stand.pack(1.).unwrap();
        assert!(y < 0.);
        assert_eq!(uv, -1.);
        stand.color = Color::WHITE;
        stand.height = 12.;
        stand.coverage = 0.6;
        stand.deciduous = false;
        let (y, uv) = stand.pack(0.5).unwrap();
        assert_eq!(y, -1.);
        assert_eq!((-uv * 32767.).round() as u16, 16 | 9 << 5 | 14 << 9);
        // As the shader reads them: every wood within a step of its height.
        for (height, step) in [(4., 0.6), (12., 1.), (23., 1.4), (45., 2.), (60., 2.)] {
            stand.height = height;
            assert!((stand.drawn_height() - height).abs() < step, "{height}");
        }
        assert_eq!((height_code(0.), height_code(0.01)), (0, 1));
        stand.height = f32::NAN;
        assert!(stand.pack(1.).is_none());
    }

    #[test]
    #[ignore = "full"]
    fn foliage_keeps_ground_water_and_skirts_consistent() {
        use super::super::{build_far, FarTileKey, StreamSettings, WorldGenerator};
        struct Shore;
        impl WorldGenerator for Shore {
            fn height(&self, _: f32, _: f32) -> f32 {
                4.
            }
            fn water_level(&self, x: f32, _: f32) -> Option<f32> {
                (x <= 0.).then_some(6.)
            }
            fn far_foliage(&self, x: f32, _: f32, h: f32, green: f32) -> Option<FarFoliage> {
                assert!(x > 0.);
                assert_eq!((h, green), (4., 1.));
                Some(FarFoliage {
                    color: Color::WHITE,
                    coverage: 1.,
                    height: 23.,
                    deciduous: false,
                })
            }
        }
        let settings = StreamSettings {
            far_cells: 8,
            ..Default::default()
        };
        let build = |x| build_far(&Shore, &settings, FarTileKey { x, z: 0, level: 0 });
        let tile = build(0);
        let adjacent = build(1);
        let row = settings.far_cells + 1;
        let v = |i: usize| &tile.vertices[i * 5..i * 5 + 5];
        assert_eq!(tile.vertices.len(), (row * row + row * 4) * 5);
        assert!(tile.water.is_some());
        assert_eq!(v(0)[1], v(1)[1]);
        assert!(tile.max.y >= f32::from_bits(v(1)[1]) + 23.);
        assert_eq!(v(0)[3] >> 16, 32767);
        assert_eq!(v(1)[3] >> 16, 32769);
        assert_eq!(&v(1)[3..], &v(row * row + 1)[3..]);
        assert_eq!(&v(row - 1)[3..], &adjacent.vertices[3..5]);
        assert!(f32::from_bits(v(row * row + 1)[1]) + 23. < f32::from_bits(v(1)[1]));
    }
}
