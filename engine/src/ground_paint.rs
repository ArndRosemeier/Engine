//! Painted ground: texture sets (photographs made into albedo, normal and
//! roughness maps) laid on streamed voxel ground where a generator says,
//! with soft, height-blended edges between them.
//!
//! A game gives [`crate::voxel_terrain::VoxelTerrain::with_ground_layers`]
//! up to [`MAX_GROUND_LAYERS`] [`TextureLayer`]s (turf, a dirt verge, road
//! flags, the soil of a field, a chalk bank) and answers
//! [`crate::stream::WorldGenerator::paint`]: how much of each covers a
//! point. [`crate::stream::WorldStream`] samples that answer on two square
//! grids that follow the camera, a fine one close by and a coarse one to the
//! horizon ([`PaintMap`]); the renderer blends the sets by those weights
//! and by each set's relief, so stones of a road poke through the grass at
//! its edge rather than meeting it along a line. Steep ground takes the
//! same sets projected from the side. Where the generator paints nothing
//! the ground keeps its procedural look.

use std::sync::Arc;

use glam::Vec2;

use crate::error::{EngineError, EngineResult};
use crate::texgen::TextureLayer;

/// Paint maps with cells this big (m) or bigger average several points per
/// cell ([`PaintMap::build`]).
const COARSE_CELL: f32 = 3.0;

/// How many texture sets one ground can blend.
pub const MAX_GROUND_LAYERS: usize = 16;

/// The texture sets a streamed ground is painted with, in the order of
/// [`crate::stream::WorldGenerator::paint`]'s weights.
#[derive(Clone, Debug)]
pub struct GroundLayers {
    layers: Vec<Arc<TextureLayer>>,
    crops: [Option<Crop>; MAX_GROUND_LAYERS],
    joints: [f32; MAX_GROUND_LAYERS],
}

/// What stands on a layer and hides it from afar: grain on a field's soil,
/// long grass on a meadow. Past `distance * 0.6` the layer's colour turns
/// towards `color`, fully at `distance` (where the grass blades end).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crop {
    pub color: crate::color::Color,
    pub distance: f32,
}

impl GroundLayers {
    /// Up to [`MAX_GROUND_LAYERS`] sets, all the same size in pixels.
    pub fn new(layers: Vec<TextureLayer>) -> EngineResult<Self> {
        if layers.is_empty() || layers.len() > MAX_GROUND_LAYERS {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: give 1 to {MAX_GROUND_LAYERS} texture sets, got {}",
                layers.len()
            )));
        }
        let size = layers[0].size;
        if let Some(bad) = layers.iter().position(|l| l.size != size) {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: set {bad} is {} pixels, set 0 is {size}; all must be the same size",
                layers[bad].size
            )));
        }
        Ok(Self {
            layers: layers.into_iter().map(Arc::new).collect(),
            crops: [None; MAX_GROUND_LAYERS],
            joints: [0.0; MAX_GROUND_LAYERS],
        })
    }

    /// Far off, layer `layer` reads as the crop standing on it (sRGB
    /// `color`, as the grass or grain blades look there) instead of its bare
    /// texture: from `distance * 0.6` to `distance` metres from the eye,
    /// which should be the grass distance, so the colour takes over where
    /// the blades end.
    pub fn with_crop(
        mut self,
        layer: usize,
        color: crate::color::Color,
        distance: f32,
    ) -> EngineResult<Self> {
        if layer >= self.layers.len() || !(distance.is_finite() && distance > 1.0) {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: crop on layer {layer} of {} at {distance} m",
                self.layers.len()
            )));
        }
        self.crops[layer] = Some(Crop { color, distance });
        Ok(self)
    }

    /// Grass and weeds grow in the joints of layer `layer`: between the
    /// flags of a road, the cobbles of a yard, the setts of a market. The
    /// joints are where the set's relief is low; `amount` (0..1) is how
    /// thickly they fill there (0.3 a kept street, 0.7 an old road nobody
    /// mends). The blades are short, mostly grass and clover, and need the
    /// terrain's grass ([`crate::voxel_terrain::VoxelTerrain::with_grass`]).
    pub fn with_joints(mut self, layer: usize, amount: f32) -> EngineResult<Self> {
        if layer >= self.layers.len() || !(0.0..=1.0).contains(&amount) {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: joints {amount} on layer {layer} of {} (give 0..1)",
                self.layers.len()
            )));
        }
        self.joints[layer] = amount;
        Ok(self)
    }

    pub fn joints(&self) -> &[f32; MAX_GROUND_LAYERS] {
        &self.joints
    }

    pub fn crops(&self) -> &[Option<Crop>; MAX_GROUND_LAYERS] {
        &self.crops
    }

    pub fn layers(&self) -> &[Arc<TextureLayer>] {
        &self.layers
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

/// The paint weights around the camera: `n` x `n` samples `cell` metres
/// apart, the first at `origin` (x, z), rows along z. Each sample holds the
/// weight of every layer, 0..255.
#[derive(Clone, Debug, PartialEq)]
pub struct PaintMap {
    pub origin: Vec2,
    pub cell: f32,
    pub n: u32,
    pub weights: Vec<[u8; MAX_GROUND_LAYERS]>,
}

impl PaintMap {
    /// Sample `paint` around `center`, `half` metres each way, on a grid
    /// that stays put in the world as the centre moves.
    pub fn build(
        center: Vec2,
        half: f32,
        cell: f32,
        paint: &(dyn Fn(f32, f32) -> [f32; MAX_GROUND_LAYERS] + Sync),
    ) -> Self {
        use rayon::prelude::*;
        let cell = cell.max(0.05);
        let origin = ((center - Vec2::splat(half)) / cell).floor() * cell;
        let span = (center + Vec2::splat(half) - origin).max_element();
        let n = ((span / cell).ceil() as u32 + 1).clamp(2, 2048);
        let weights = (0..n * n)
            .into_par_iter()
            .map(|i| {
                let x = origin.x + (i % n) as f32 * cell;
                let z = origin.y + (i / n) as f32 * cell;
                if cell < COARSE_CELL {
                    return Self::quantize(paint(x, z));
                }
                // A coarse map (far off) averages 3 × 3 points over each
                // cell, so a strip thinner than a cell (a grass balk between
                // two fields, a path) blurs into it instead of turning
                // whole cells over here and there as a row of dots.
                let mut sum = [0.0f32; MAX_GROUND_LAYERS];
                for a in [-1.0f32, 0.0, 1.0] {
                    for b in [-1.0f32, 0.0, 1.0] {
                        let w = paint(x + a * cell / 3.0, z + b * cell / 3.0);
                        for (s, v) in sum.iter_mut().zip(w) {
                            *s += if v.is_finite() {
                                v.clamp(0.0, 1.0)
                            } else {
                                0.0
                            } / 9.0;
                        }
                    }
                }
                Self::quantize(sum)
            })
            .collect();
        Self {
            origin,
            cell,
            n,
            weights,
        }
    }

    /// Weights as stored: each clamped to 0..1, scaled down together when
    /// they add up to more than 1.
    pub fn quantize(w: [f32; MAX_GROUND_LAYERS]) -> [u8; MAX_GROUND_LAYERS] {
        let w = w.map(|v| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            }
        });
        let sum: f32 = w.iter().sum();
        let k = if sum > 1.0 { 1.0 / sum } else { 1.0 };
        w.map(|v| (v * k * 255.0).round() as u8)
    }

    /// The far corner (x, z).
    pub fn end(&self) -> Vec2 {
        self.origin + Vec2::splat(self.cell * (self.n - 1) as f32)
    }

    /// Weights at a point, bilinear, 0..1; `None` outside the map.
    pub fn sample(&self, x: f32, z: f32) -> Option<[f32; MAX_GROUND_LAYERS]> {
        let f = (Vec2::new(x, z) - self.origin) / self.cell;
        let max = (self.n - 1) as f32;
        if !(f.x >= 0.0 && f.y >= 0.0 && f.x <= max && f.y <= max) {
            return None;
        }
        let (ix, iz) = ((f.x as u32).min(self.n - 2), (f.y as u32).min(self.n - 2));
        let (tx, tz) = (f.x - ix as f32, f.y - iz as f32);
        let at = |i: u32, j: u32| self.weights[(j * self.n + i) as usize];
        let (a, b, c, d) = (
            at(ix, iz),
            at(ix + 1, iz),
            at(ix, iz + 1),
            at(ix + 1, iz + 1),
        );
        Some(std::array::from_fn(|k| {
            let lo = a[k] as f32 + (b[k] as f32 - a[k] as f32) * tx;
            let hi = c[k] as f32 + (d[k] as f32 - c[k] as f32) * tx;
            (lo + (hi - lo) * tz) / 255.0
        }))
    }
}
