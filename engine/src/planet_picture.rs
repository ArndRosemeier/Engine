//! What the ground of a planet with a rule of its own ([`crate::globe`])
//! looks like from so far off that it is a planet of the sky
//! ([`crate::space_sky`]): the same coasts, colours, clouds and lights.

use crate::globe::sky_map::way;
use crate::globe::{Globe, GroundAt};
use glam::Vec3;
use rayon::prelude::*;

/// Texels along a side of a face, whose halvings go down to `SIDE >> (LEVELS - 1)`.
pub(crate) const SIDE: usize = 256;
pub(crate) const LEVELS: usize = 5;
/// A face reaches this many texels past its edges, so that no seam shows
/// where the card mixes neighbours.
pub(crate) const PAST: usize = 4;

/// The ground, the clouds and the lights of a planet, all round. Make it once
/// on the loading thread and give it to [`crate::Planet::picture`].
#[derive(Clone, PartialEq)]
pub struct PlanetPicture {
    /// For each face the ground (colour; how much of it is sea) and what is
    /// over it (cloud; its own light by night), level after level, as roots.
    pub(crate) layers: Vec<u8>,
}

impl std::fmt::Debug for PlanetPicture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PlanetPicture").finish_non_exhaustive()
    }
}

/// The sea from straight above, as the globe's shader has it.
fn sea(floor: Vec3, water: Vec3, deep: f32) -> Vec3 {
    let seen = (Vec3::new(0.34, 0.075, 0.055) * -2.0 * deep).exp();
    water + (floor * Vec3::new(0.55, 0.80, 0.75) - water) * seen
}

/// Side by side in fours: the mean of each four.
fn halved(from: &[[f32; 4]], side: usize) -> Vec<[f32; 4]> {
    let at = |x: usize, y: usize| glam::Vec4::from(from[y * side + x]);
    let half = side / 2;
    (0..half * half)
        .map(|i| {
            let (x, y) = (i % half * 2, i / half * 2);
            ((at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1)) * 0.25).to_array()
        })
        .collect()
}

impl PlanetPicture {
    /// Ask the planet's rule what it looks like: some hundred thousand places,
    /// on all cores.
    pub fn of(globe: &Globe) -> Self {
        let (land, water) = (globe.land(), globe.water);
        let finest_m = (land.radius_m() * 1.57 / SIDE as f64) as f32;
        let place = |i: usize| (i as f64 + 0.5 - PAST as f64) / (SIDE - 2 * PAST) as f64;
        let texel = |face: usize, i: usize| {
            let direction = way(face, place(i % SIDE), place(i / SIDE));
            let height = land.height(direction, finest_m) as f32;
            let at = GroundAt {
                direction,
                height,
                slope: 0.0,
                finest_m,
            };
            let wet = land.has_sea() && height < 0.0;
            let own = land.cover(&at).color;
            let color = if wet { sea(own, water, -height) } else { own };
            let cloud = land.clouds(direction, finest_m);
            let lights = land.lights(&at).min(Vec3::ONE);
            let ground = color.extend(f32::from(u8::from(wet)));
            [ground.to_array(), [cloud, lights.x, lights.y, lights.z]]
        };
        let layers = crate::parallel::shared_out(|| {
            (0..6usize)
                .into_par_iter()
                .flat_map_iter(|face| {
                    let both: Vec<[[f32; 4]; 2]> = (0..SIDE * SIDE)
                        .into_par_iter()
                        .map(|i| texel(face, i))
                        .collect();
                    [0, 1].map(|k| both.iter().map(|t| t[k]).collect::<Vec<_>>())
                })
                .flat_map_iter(|mut level| {
                    let mut bytes = Vec::new();
                    for l in 0..LEVELS {
                        if l > 0 {
                            level = halved(&level, SIDE >> (l - 1));
                        }
                        let root = |v: f32| (v.clamp(0.0, 1.0).sqrt() * 255.0 + 0.5) as u8;
                        bytes.extend(level.iter().flatten().map(|&v| root(v)));
                    }
                    bytes
                })
                .collect()
        });
        Self { layers }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_hides_its_floor_the_deeper_it_is() {
        let (floor, water) = (Vec3::splat(0.5), Vec3::new(0.01, 0.03, 0.05));
        assert!((sea(floor, water, 4000.0) - water).length() < 1e-6);
        assert!(sea(floor, water, 1.0).y > 0.3);
    }

    #[test]
    fn a_level_is_the_mean_of_the_one_before() {
        let fine: Vec<[f32; 4]> = (0..16).map(|i| [i as f32; 4]).collect();
        let half = halved(&fine, 4);
        assert_eq!(half.len(), 4);
        assert_eq!(half[0], [2.5; 4]);
        assert_eq!(half[3], [12.5; 4]);
    }
}
