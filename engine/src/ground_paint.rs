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

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use glam::Vec2;

use crate::error::{EngineError, EngineResult};
use crate::texgen::TextureLayer;

static NEXT_LAYERS_REV: AtomicU64 = AtomicU64::new(1);

fn next_layers_rev() -> u64 {
    NEXT_LAYERS_REV.fetch_add(1, Ordering::Relaxed)
}

/// Paint maps with cells this big (m) or bigger average several points per
/// cell ([`PaintMap::build`]).
const COARSE_CELL: f32 = 3.0;

/// How many texture sets one ground can hold. Any point shows at most
/// [`CELL_LAYERS`] of them at once (the heaviest), so a big palette costs
/// texture memory for its sets but nothing more per pixel.
pub const MAX_GROUND_LAYERS: usize = 64;

/// How many sets a paint map keeps per cell: the heaviest there.
pub const CELL_LAYERS: usize = 4;

/// The texture sets a streamed ground is painted with, in the order of
/// [`crate::stream::WorldGenerator::paint`]'s weights.
#[derive(Clone, Debug)]
pub struct GroundLayers {
    rev: u64,
    layers: Vec<Arc<TextureLayer>>,
    crops: [Option<Crop>; MAX_GROUND_LAYERS],
    joints: [f32; MAX_GROUND_LAYERS],
    strata: [Option<Strata>; MAX_GROUND_LAYERS],
    /// The mean linear luma of each strata layer's albedo.
    strata_luma: [f32; MAX_GROUND_LAYERS],
    stones: [Option<Stones>; MAX_GROUND_LAYERS],
}

/// Loose stones lying on a layer near the camera: pebbles, grit and fist
/// to head sized stones on a desert floor, a scree, a forest track
/// ([`GroundLayers::with_stones`]). Made on the GPU round the camera like
/// the grass blades, so they cost no memory, and drawn with the grass (the
/// terrain needs its grass on).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stones {
    /// How many: about stones per 0.1 m² close by where the layer covers the
    /// ground, 0..1 (0.15 a scatter, 0.5 a stony floor, 1 a scree).
    pub amount: f32,
    /// The largest stones' size across, metres (most are much smaller).
    pub size: f32,
    /// Their colour (sRGB, varied stone by stone).
    pub color: crate::color::Color,
}

impl Stones {
    /// `amount` stones up to `size` metres across, in `color`.
    pub fn new(amount: f32, size: f32, color: crate::color::Color) -> Self {
        Self {
            amount,
            size,
            color,
        }
    }
}

/// Level beds of rock on a layer's steep faces: the red, ochre and cream
/// bands of a mesa cliff or a canyon wall, each bed one colour along the
/// whole face ([`GroundLayers::with_strata`]). The texture keeps its light
/// and shade (cracks, grain, joints); the bed gives the colour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strata {
    /// Up to four bed colours, picked bed by bed with a seeded hash; repeat
    /// a colour to make it commoner.
    pub beds: [crate::color::Color; 4],
    /// Mean thickness of a bed, metres (beds vary from about half to twice).
    pub bed_m: f32,
    /// How fully the beds colour the face, 0..1 (1: only the texture's
    /// brightness shows through).
    pub strength: f32,
    /// How much the beds also show on gentle ground (talus, benches), 0..1;
    /// cliffs always show them.
    pub on_slopes: f32,
}

impl Strata {
    /// Beds of the given colours, `bed_m` thick, at full strength, a little
    /// on gentle slopes.
    pub fn new(beds: [crate::color::Color; 4], bed_m: f32) -> Self {
        Self {
            beds,
            bed_m,
            strength: 0.85,
            on_slopes: 0.35,
        }
    }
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
            rev: next_layers_rev(),
            layers: layers.into_iter().map(Arc::new).collect(),
            crops: [None; MAX_GROUND_LAYERS],
            joints: [0.0; MAX_GROUND_LAYERS],
            strata: [None; MAX_GROUND_LAYERS],
            strata_luma: [0.0; MAX_GROUND_LAYERS],
            stones: [None; MAX_GROUND_LAYERS],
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
        self.rev = next_layers_rev();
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
        self.rev = next_layers_rev();
        Ok(self)
    }

    /// Layer `layer`'s steep faces show level beds of rock ([`Strata`]):
    /// a mesa's cliffs, a canyon's walls. Paint the cliffs with that layer
    /// (`WorldGenerator::paint`); where a face is steep the set is already
    /// projected from the side, and the beds run level across it.
    pub fn with_strata(mut self, layer: usize, strata: Strata) -> EngineResult<Self> {
        let ok = strata.bed_m.is_finite()
            && strata.bed_m > 0.05
            && (0.0..=1.0).contains(&strata.strength)
            && (0.0..=1.0).contains(&strata.on_slopes);
        if layer >= self.layers.len() || !ok {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: strata on layer {layer} of {} (bed_m {} must be > 0.05, strength and on_slopes 0..1)",
                self.layers.len(),
                strata.bed_m
            )));
        }
        self.strata[layer] = Some(strata);
        self.strata_luma[layer] = mean_luma(&self.layers[layer]);
        self.rev = next_layers_rev();
        Ok(self)
    }

    /// Loose stones lie on layer `layer` near the camera ([`Stones`]).
    pub fn with_stones(mut self, layer: usize, stones: Stones) -> EngineResult<Self> {
        let ok = (0.0..=1.0).contains(&stones.amount)
            && stones.size.is_finite()
            && (0.01..=2.0).contains(&stones.size);
        if layer >= self.layers.len() || !ok {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: stones on layer {layer} of {} (amount {} must be 0..1, size {} 0.01..2 m)",
                self.layers.len(),
                stones.amount,
                stones.size
            )));
        }
        self.stones[layer] = Some(stones);
        self.rev = next_layers_rev();
        Ok(self)
    }

    pub(crate) fn rev(&self) -> u64 {
        self.rev
    }

    pub fn stones(&self) -> &[Option<Stones>; MAX_GROUND_LAYERS] {
        &self.stones
    }

    /// Whether any layer has loose stones.
    pub fn has_stones(&self) -> bool {
        self.stones
            .iter()
            .any(|s| s.is_some_and(|s| s.amount > 0.0))
    }

    pub fn strata(&self) -> &[Option<Strata>; MAX_GROUND_LAYERS] {
        &self.strata
    }

    /// The mean linear luma of each strata layer's albedo (0 without).
    pub fn strata_luma(&self) -> &[f32; MAX_GROUND_LAYERS] {
        &self.strata_luma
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

/// The mean linear luma of a texture set's albedo (sampled), which the
/// strata keep as the bed colour's brightness.
fn mean_luma(t: &TextureLayer) -> f32 {
    let px = t.albedo.len() / 4;
    if px == 0 {
        return 0.2;
    }
    let lin = |c: u8| {
        let v = c as f32 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let step = (px / 4096).max(1);
    let (mut sum, mut n) = (0.0, 0);
    for i in (0..px).step_by(step) {
        let a = &t.albedo[i * 4..i * 4 + 3];
        sum += 0.2126 * lin(a[0]) + 0.7152 * lin(a[1]) + 0.0722 * lin(a[2]);
        n += 1;
    }
    sum / n as f32
}

/// One paint map cell: the [`CELL_LAYERS`] heaviest sets there (`ids`,
/// heaviest first) and their weights, 0..255. Unused slots weigh 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PaintCell {
    pub ids: [u8; CELL_LAYERS],
    pub weights: [u8; CELL_LAYERS],
}

impl PaintCell {
    /// The weight of set `layer` in this cell, 0..1.
    pub fn weight(&self, layer: usize) -> f32 {
        self.ids
            .iter()
            .zip(self.weights)
            .filter(|(&id, w)| id as usize == layer && *w > 0)
            .map(|(_, w)| w as f32 / 255.0)
            .sum()
    }
}

/// The paint weights around the camera: `n` x `n` samples `cell` metres
/// apart, the first at `origin` (x, z), rows along z. Each sample keeps its
/// heaviest sets ([`PaintCell`]).
#[derive(Clone, Debug, PartialEq)]
pub struct PaintMap {
    pub origin: Vec2,
    pub cell: f32,
    pub n: u32,
    pub cells: Vec<PaintCell>,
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
        let cells = (0..n * n)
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
            cells,
        }
    }

    /// Weights as stored: each clamped to 0..1, scaled down together when
    /// they add up to more than 1; then the [`CELL_LAYERS`] heaviest keep
    /// the whole cover between them.
    pub fn quantize(w: [f32; MAX_GROUND_LAYERS]) -> PaintCell {
        let w = w.map(|v| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            }
        });
        let total = w.iter().sum::<f32>().min(1.0);
        let mut order: Vec<usize> = (0..MAX_GROUND_LAYERS).filter(|&i| w[i] > 0.0).collect();
        order.sort_by(|&a, &b| w[b].total_cmp(&w[a]).then(a.cmp(&b)));
        order.truncate(CELL_LAYERS);
        let kept: f32 = order.iter().map(|&i| w[i]).sum();
        let mut out = PaintCell::default();
        if kept <= 0.0 {
            return out;
        }
        let k = total / kept;
        for (slot, &i) in order.iter().enumerate() {
            out.ids[slot] = i as u8;
            out.weights[slot] = (w[i] * k * 255.0).round() as u8;
        }
        out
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
        let mut out = [0.0f32; MAX_GROUND_LAYERS];
        for (i, j, b) in [
            (ix, iz, (1.0 - tx) * (1.0 - tz)),
            (ix + 1, iz, tx * (1.0 - tz)),
            (ix, iz + 1, (1.0 - tx) * tz),
            (ix + 1, iz + 1, tx * tz),
        ] {
            let c = self.cells[(j * self.n + i) as usize];
            for (id, w) in c.ids.iter().zip(c.weights) {
                out[*id as usize] += w as f32 / 255.0 * b;
            }
        }
        Some(out)
    }
}
