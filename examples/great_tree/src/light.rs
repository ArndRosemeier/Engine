//! Low afternoon light across the bridges. Keep the far canopy in sunlit
//! air and the river in cool shade, with headroom for foam and crystal.
use engine::prelude::*;

pub fn install(world: &mut World) -> EngineResult<()> {
    let hour = engine::env::number::<f32>("GREAT_TREE_HOUR")
        .filter(|t| (0.0..24.0).contains(t))
        .unwrap_or(15.6);
    let sky = PhysicalSky::at_hour(hour).with_weather(SkyWeather {
        cover: 0.44,
        density: 0.5,
        ..SkyWeather::CLEAR
    });
    world.set_physical_sky(Some(sky));
    world.set_atmosphere(Some(
        Atmosphere::earth()
            .haze(9.)
            .distance_scale(8.)
            .haze_height(380.)
            .ground_albedo(rgb(83, 106, 62)),
    ))?;
    world.set_volumetric_clouds(Some(
        VolumetricClouds::cumulus()
            .bottom(1400.)
            .thickness(1500.)
            .size(1100.)
            .detail(0.45)
            .steps(40)
            .wind(36., 11.),
    ))?;
    world.set_ambient_occlusion(Some(AmbientOcclusion::new(1.5, 1.6)?));
    world.set_eye_adaptation(Some(EyeAdaptation::default()));
    world.set_color_grade(ColorGrade {
        exposure: 0.61,
        contrast: 1.36,
        saturation: 1.,
        temperature: 0.25,
        tint: 0.,
        shadows: Vec3::new(0.92, 0.97, 1.),
        highlights: Vec3::new(1.05, 1.015, 0.93),
        vignette: 0.15,
        colors: ColorMix {
            saturation: [0.95, 1.16, 0.95, 1.08, 0.91, 0.79],
            hue_deg: [0., -5., -4., 0., 0., 0.],
        },
    })
}
