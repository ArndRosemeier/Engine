//! Painted ground: texture sets (photographs made into albedo, normal and
//! roughness maps) laid on streamed voxel ground where a generator says,
//! with soft, height-blended edges between them.
//!
//! A game gives [`crate::voxel_terrain::VoxelTerrain::with_ground_layers`]
//! up to [`MAX_GROUND_SETS`] [`TextureLayer`]s (turf, a dirt verge, road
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
use std::sync::{Arc, Mutex};

pub use engine_procgen::GroundLayerMask;
use glam::{Vec2, Vec3};

use crate::error::{EngineError, EngineResult};
use crate::texgen::TextureLayer;

static NEXT_LAYERS_REV: AtomicU64 = AtomicU64::new(1);

fn next_layers_rev() -> LayersRev {
    LayersRev(NEXT_LAYERS_REV.fetch_add(1, Ordering::Relaxed))
}

/// Tells one [`GroundLayers`] of this run from another.
#[derive(Clone, Copy, Debug)]
struct LayersRev(u64);

/// Read back, the layers are new ones to the renderer.
impl engine_shelf::Keep for LayersRev {
    fn put(&self, _: &mut engine_shelf::Out) {}
    fn take(_: &mut engine_shelf::In<'_>) -> Result<Self, engine_shelf::Damaged> {
        Ok(next_layers_rev())
    }
}

/// [`GroundLayers`]' mip chains until the renderer takes them.
#[derive(Clone, Debug)]
struct MadeMips(Arc<Mutex<Option<crate::render::clipmap::LayerMips>>>);

impl engine_shelf::Keep for MadeMips {
    fn put(&self, out: &mut engine_shelf::Out) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).put(out);
    }
    fn take(from: &mut engine_shelf::In<'_>) -> Result<Self, engine_shelf::Damaged> {
        let mips = engine_shelf::Keep::take(from)?;
        Ok(Self(Arc::new(Mutex::new(mips))))
    }
}

/// Paint maps with cells this big (m) or bigger average several points per
/// cell ([`PaintMap::build`]).
const COARSE_CELL: f32 = 3.0;

/// How many texture sets one ground can hold. Any point shows at most
/// [`CELL_LAYERS`] of them at once (the heaviest), so a big palette costs
/// texture memory for its sets but nothing more per pixel.
pub use engine_procgen::{MAX_GROUND_LAYERS, MAX_GROUND_SETS};

/// How many sets a paint map keeps per cell: the heaviest there.
pub const CELL_LAYERS: usize = 4;

/// The most parts of the world that can have an exposed rock of their own
/// ([`GroundLayers::with_exposed_rock_within`]).
pub const MAX_ROCK_AREAS: usize = 8;

/// Number of boxes that can give caves their own walls and floors
/// ([`GroundLayers::with_under_land_within`]).
pub const MAX_UNDER_AREAS: usize = 512;

/// A part of the world whose exposed rock is `layer`: `min..max` in x and z.
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct RockArea {
    pub layer: usize,
    pub min: Vec2,
    pub max: Vec2,
}

/// How many different glows ([`Glow`]) one [`GroundLayers`] can hold.
pub const MAX_GLOWS: usize = 4;

/// How many GPU biome scatter rules one [`GroundLayers`] can hold at once.
pub const MAX_SCATTER_RULES: usize = 16;

/// The texture sets a streamed ground is painted with, in the order of
/// [`crate::stream::WorldGenerator::paint`]'s weights.
#[derive(Clone, Debug, engine_shelf::Keep)]
pub struct GroundLayers {
    rev: LayersRev,
    /// The sets' maps with their mip chains, made in [`GroundLayers::new`]
    /// on the thread that builds the layers (a loading thread), and taken
    /// by the renderer when it uploads them: seconds of work that would
    /// otherwise hold up a frame.
    mips: MadeMips,
    layers: Vec<Arc<TextureLayer>>,
    // The tables of a value for each set are boxed: the `with_...` calls hand
    // the layers on by value, and an unoptimised build copies them each time.
    crops: Box<[Option<Crop>; MAX_GROUND_SETS]>,
    joints: Box<[f32; MAX_GROUND_SETS]>,
    strata: Box<[Option<Strata>; MAX_GROUND_SETS]>,
    /// The mean linear luma of each strata layer's albedo.
    strata_luma: Box<[f32; MAX_GROUND_SETS]>,
    stones: Box<[Option<Stones>; MAX_GROUND_SETS]>,
    /// Per layer: molten rock glowing in its cracks ([`GroundLayers::with_glow`]).
    glows: Box<[Option<Glow>; MAX_GROUND_SETS]>,
    tiling: Box<[Tiling; MAX_GROUND_SETS]>,
    /// Each set's mean normal map texel (rgba, relief in a) and mean
    /// occlusion and roughness: what the far ground shows in their place.
    means: Box<[[f32; 6]; MAX_GROUND_SETS]>,
    /// Each set's mean colour (linear), for what lies on it.
    colours: Box<[[f32; 3]; MAX_GROUND_SETS]>,
    scatter: Vec<ScatterRule>,
    under_land: Option<UnderLand>,
    under_areas: Vec<UnderArea>,
    /// Mutate only via GroundLayers::with_exposed_rock.
    exposed_rock: Option<usize>,
    /// Parts of the world with an exposed rock of their own
    /// ([`GroundLayers::with_exposed_rock_within`]).
    rock_areas: Vec<RockArea>,
    /// Layers that are rock in themselves ([`GroundLayers::with_rock_of_the_land`]).
    rock_of_the_land: Box<[bool; MAX_GROUND_SETS]>,
    /// Layers the snow lies on however gentle the ground ([`GroundLayers::with_snowed_over`]).
    snowed_over: Box<[bool; MAX_GROUND_SETS]>,
    /// Layers no steep face wears ([`GroundLayers::with_level_only`]).
    level_only: Box<[bool; MAX_GROUND_SETS]>,
    /// What a steep face wears when only such layers are near.
    wall_rock: Option<usize>,
    /// Per layer: what grows on it as exposed rock ([`GroundLayers::with_rock_cap`]).
    rock_caps: Box<[Option<usize>; MAX_GROUND_SETS]>,
    /// How damp the rock under the land is, 0..1 ([`GroundLayers::with_damp_under_land`]).
    under_land_damp: f32,
}

/// How a painted set is laid on the ground ([`GroundLayers::with_tiling`]).
///
/// A set is one picture that repeats every `tile_metres`; laid plainly, the
/// eye finds the same leaf or stone again and again in a grid. Hex tiling
/// lays it in small hex cells instead (about a third of a tile across),
/// each at its own place, turn and size, blended at their edges by the
/// relief, so no grid is left (after Mikkelsen, "Practical Real-Time
/// Hex-Tiling", 2022).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, engine_shelf::Keep)]
pub enum Tiling {
    /// Hex cells, each moved, turned and a little resized: for everything
    /// without a direction (earth, litter, sand, moss, gravel, scree).
    #[default]
    Hex,
    /// Hex cells moved and resized but never turned, so the set keeps its
    /// direction: ruts, tracks, rows of a field. On a steep face the cells
    /// keep their height as well, so the beds of a cliff run level.
    Upright,
    /// Like [`Upright`](Self::Upright), for dark rock crossed by pale beds
    /// (basalt with marble in it): on a steep face most of the pale beds
    /// are left out, so a cliff shows a few of them and no stripes.
    Bedded,
    /// One plain repeat, for paving whose joints must line up across the
    /// whole set (setts, flags laid in courses).
    Plain,
}

/// The rock of caves and dug-out passages under the land
/// ([`GroundLayers::with_under_land`]): the voxel ground's walls and
/// floors there wear these two layers, whatever the paint map says for the
/// land above (its grass, its fields, its road). The walls take `walls`
/// (laid round the face, so a bedded set keeps its beds level), the floors
/// `floors`; between the two they blend by how steep the surface is.
/// Rock laid open under the open sky (a ravine cut deep into the ground, a
/// hole dug, rock a density raises) wears them as well where no exposed
/// rock is set there ([`GroundLayers::with_exposed_rock`],
/// [`GroundLayers::with_exposed_rock_within`]); otherwise it would show
/// only a plain colour. On the natural ground in the open, and on a cliff,
/// the paint map rules as before.
#[derive(Clone, Copy, Debug, PartialEq, Eq, engine_shelf::Keep)]
pub struct UnderLand {
    /// The layer on the walls and roofs.
    pub walls: usize,
    /// The layer on the floors.
    pub floors: usize,
}

/// What the colours of a pair of cave layers are multiplied by in one box
/// (linear light, 1 leaves them as they are, 0 to 4), so one texture set
/// serves as several stones: grey ashlar here, a warm one there
/// ([`GroundLayers::with_tinted_under_land_within`]). `damp` is this box's
/// share of the caves' damp ([`GroundLayers::with_damp_under_land`], 0 to 1):
/// 0 keeps a desert burrow or an ash crypt dry.
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct UnderTint {
    pub walls: Vec3,
    pub floors: Vec3,
    pub damp: f32,
}

impl UnderTint {
    pub const NONE: Self = Self {
        walls: Vec3::ONE,
        floors: Vec3::ONE,
        damp: 1.0,
    };
}

#[derive(Clone, Copy, Debug, engine_shelf::Keep)]
pub(crate) struct UnderArea {
    pub min: Vec3,
    pub max: Vec3,
    pub layers: UnderLand,
    pub tint: UnderTint,
}

/// Loose stones lying on a layer near the camera: pebbles, grit and fist
/// to head sized stones on a desert floor, a scree, a forest track
/// ([`GroundLayers::with_stones`]). Made on the GPU round the camera like
/// the grass blades, so they cost no memory, and drawn with the grass (the
/// terrain needs its grass on).
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct Stones {
    /// How many: about stones per 0.1 m² close by where the layer covers the
    /// ground, 0..1 (0.15 a scatter, 0.5 a stony floor, 1 a scree).
    pub amount: f32,
    /// The largest stones' size across, metres (most are much smaller).
    pub size: f32,
    /// Their colour (sRGB, varied stone by stone).
    pub color: crate::color::Color,
    /// How far they take on the mean colour of the layer they lie on, 0
    /// (their own colour) to 1, as [`ScatterRule::like_ground`].
    pub like_ground: f32,
}

impl Stones {
    /// `amount` stones up to `size` metres across, in `color`.
    pub fn new(amount: f32, size: f32, color: crate::color::Color) -> Self {
        Self {
            amount,
            size,
            color,
            like_ground: 0.0,
        }
    }

    /// Take on the colour of the ground they lie on, 0 to 1: stone broken
    /// from the same rock.
    pub fn like_ground(mut self, share: f32) -> Self {
        self.like_ground = share;
        self
    }
}

/// Molten rock glowing in the cracks of a layer: lava rock on a volcano's
/// flanks, a cooling flow, embers in a burnt floor ([`GroundLayers::with_glow`]).
/// A network of cracks in world space (it holds on any face, cliffs and
/// overhangs too) carries the glow in veins over part of the layer, and
/// the heat crawls slowly downhill through them and breathes, so the rock
/// looks alive. The glow is emission: it shows by day and lights up the
/// night, bloom included. From afar the cracks give way to their mean glow,
/// so they never shimmer.
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct Glow {
    /// The colour of the hottest rock (sRGB).
    pub color: crate::color::Color,
    /// How bright it is at its brightest, in emission (linear; bloom starts
    /// to show round 1, a clear glow is 3 to 5).
    pub strength: f32,
    /// How far apart the cracks are, metres (cells of the crack network).
    pub spacing_m: f32,
    /// How much of the layer has glowing veins, 0..1 (the rest is cold crust).
    pub cover: f32,
    /// How fast the heat crawls downhill through the cracks, metres a second.
    pub crawl: f32,
    /// How many times a second the glow breathes (0: steady).
    pub pulse_hz: f32,
}

impl Glow {
    /// Orange lava light in some of the cracks of rock split about 2 m
    /// apart, over a third of the layer, crawling slowly and breathing once
    /// every few seconds: rock that is still warm, not a lake of fire.
    pub fn lava() -> Self {
        Self {
            color: crate::color::Color::rgb(255, 92, 22),
            strength: 2.2,
            spacing_m: 2.2,
            cover: 0.35,
            crawl: 0.12,
            pulse_hz: 0.18,
        }
    }

    fn valid(&self) -> bool {
        self.strength.is_finite()
            && (0.0..=50.0).contains(&self.strength)
            && self.spacing_m.is_finite()
            && (0.1..=50.0).contains(&self.spacing_m)
            && (0.0..=1.0).contains(&self.cover)
            && self.crawl.is_finite()
            && (0.0..=10.0).contains(&self.crawl)
            && self.pulse_hz.is_finite()
            && (0.0..=5.0).contains(&self.pulse_hz)
    }
}

/// Level beds of rock on a layer's steep faces: the red, ochre and cream
/// bands of a mesa cliff or a canyon wall, each bed one colour along the
/// whole face ([`GroundLayers::with_strata`]). The texture keeps its light
/// and shade (cracks, grain, joints); the bed gives the colour.
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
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

/// The beds of one layer of the ground, for a mesh that stands in its walls
/// ([`GroundLayers::rock_beds`], [`crate::Mesh::set_rock_beds`]).
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct RockBeds {
    strata: Strata,
    /// The layer's number seeds the order of its beds.
    layer: u32,
    /// Mean brightness of the layer's texture (linear).
    luma: f32,
}

impl RockBeds {
    /// As `level_beds` in the shader takes them: thickness, strength, share on
    /// slopes and brightness, then the four colours, the first with the layer.
    pub(crate) fn uniform(&self) -> ([f32; 4], [[f32; 4]; 4]) {
        let st = self.strata;
        let mut colors = st.beds.map(|c| [c.r, c.g, c.b, 0.0]);
        colors[0][3] = self.layer as f32;
        (
            [st.bed_m, st.strength, st.on_slopes, self.luma.max(0.01)],
            colors,
        )
    }
}

/// Procedural biome ground-clutter archetypes placed and culled entirely on
/// the GPU ([`ScatterRule`], [`GroundLayers::with_scatter`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, engine_shelf::Keep)]
pub enum ScatterKind {
    /// Faceted rounded stone or pebble resting in the ground: worn by water.
    Pebble,
    /// Slender crooked fallen branch or twig aligned to the terrain slope.
    Twig,
    /// Gently curled fallen leaf lying on the forest or meadow floor.
    Leaf,
    /// Capped woodland mushroom cluster on stems, growing upright.
    Mushroom,
    /// Multi-frond arched fern rosette with subtle wind sway.
    Fern,
    /// Upright waterside rush or reed tuft with wind sway.
    Reed,
    /// A fen tussock: a low cushion of moss under a tuft of arching sedge,
    /// its outer blades flopped over and straw-dead at the tips.
    Tussock,
    /// Broken stone: a flat-faced shard or two with sharp edges, as frost and
    /// sun split it off (deserts, screes, flint; not a river bank).
    Shard,
}

impl ScatterKind {
    /// All eight archetypes in GPU slice order.
    pub const ALL: [ScatterKind; 8] = [
        ScatterKind::Pebble,
        ScatterKind::Twig,
        ScatterKind::Leaf,
        ScatterKind::Mushroom,
        ScatterKind::Fern,
        ScatterKind::Reed,
        ScatterKind::Tussock,
        ScatterKind::Shard,
    ];

    /// Number of procedural scatter archetypes.
    pub const COUNT: usize = Self::ALL.len();

    pub(crate) const fn index(self) -> usize {
        match self {
            ScatterKind::Pebble => 0,
            ScatterKind::Twig => 1,
            ScatterKind::Leaf => 2,
            ScatterKind::Mushroom => 3,
            ScatterKind::Fern => 4,
            ScatterKind::Reed => 5,
            ScatterKind::Tussock => 6,
            ScatterKind::Shard => 7,
        }
    }

    /// True for thin two-sided foliage (`Leaf`, `Fern`, `Reed`, `Tussock`); false for
    /// closed, back-face-culled solid shapes (`Pebble`, `Twig`, `Mushroom`, `Shard`).
    pub(crate) const fn is_foliage(self) -> bool {
        matches!(
            self,
            ScatterKind::Leaf | ScatterKind::Fern | ScatterKind::Reed | ScatterKind::Tussock
        )
    }

    /// How closely the archetype's up axis tilts toward the terrain normal
    /// (0 = strictly vertical, 1 = lies flat along the slope).
    pub(crate) const fn align_to_ground(self) -> f32 {
        match self {
            ScatterKind::Pebble => 0.72,
            ScatterKind::Twig => 0.95,
            ScatterKind::Leaf => 0.95,
            ScatterKind::Mushroom => 0.12,
            ScatterKind::Fern => 0.22,
            ScatterKind::Reed => 0.08,
            ScatterKind::Tussock => 0.3,
            ScatterKind::Shard => 0.85,
        }
    }
}

/// One data-driven rule for the GPU biome scatter layer
/// ([`GroundLayers::with_scatter`]).
///
/// Each rule places instances of a [`ScatterKind`] on integer world-space grid
/// cells around the camera where the painted ground layers, slope, altitude
/// band, and organic patch clumping match, fading scale smoothly to zero at
/// `reach` with zero CPU instances.
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct ScatterRule {
    pub kind: ScatterKind,
    /// Bitmask of painted ground layers this rule may appear on (`1 << layer`;
    /// `GroundLayerMask::MAX` matches any painted layer).
    pub layer_mask: GroundLayerMask,
    /// Minimum combined paint weight across matched layers (0..1).
    pub min_layer_weight: f32,
    /// Placement probability per grid cell (0..1).
    pub density: f32,
    /// World-space grid cell size in metres (at most one instance per cell).
    pub spacing: f32,
    /// Uniform scale multiplier range `(min, max)` on the archetype's size.
    pub scale: (f32, f32),
    /// Draw distance in metres (instances scale down smoothly before `reach`).
    pub reach: f32,
    /// Maximum terrain slope in rise per run (0.5 ≈ 27°, 1.0 = 45°).
    pub max_slope: f32,
    /// Allowed ground elevation band `(min_y, max_y)` in metres.
    pub altitude: (f32, f32),
    /// The rectangle `(least x and z, most x and z)` in metres it may grow
    /// in: one region of a world whose other regions share the layer.
    pub within: (glam::Vec2, glam::Vec2),
    /// Organic clumping noise feature size in metres.
    pub clump_scale: f32,
    /// Organic clumping strength (0 = uniform, 1 = clustered patches).
    pub clump_strength: f32,
    /// Primary colour (sRGB, varied per instance and along the mesh).
    pub color_a: crate::color::Color,
    /// Secondary colour (sRGB, blended with `color_a`).
    pub color_b: crate::color::Color,
    /// Surface roughness (0.04..1.0).
    pub roughness: f32,
    /// Wind sway multiplier (0 for rigid items, >0 for swaying foliage).
    pub wind: f32,
    /// Deterministic placement seed.
    pub seed: u32,
    /// How far it takes the colour of the ground it lies on, 0 (its own
    /// colours) to 1.
    pub like_ground: f32,
    invalid_layer: bool,
}

impl ScatterRule {
    /// A rule for `kind` with natural defaults for spacing, density, scale,
    /// reach, slope, colours, roughness and wind sway.
    pub fn new(kind: ScatterKind) -> Self {
        use crate::color::rgb;
        let (spacing, density, scale, reach, max_slope, clump, colors, roughness, wind, seed) =
            match kind {
                ScatterKind::Pebble => (
                    0.45,
                    0.45,
                    (0.65, 1.45),
                    20.0,
                    0.85,
                    (3.5, 0.45),
                    (rgb(138, 130, 118), rgb(96, 90, 82)),
                    0.88,
                    0.0,
                    0x5C10_0001,
                ),
                ScatterKind::Twig => (
                    0.75,
                    0.35,
                    (0.70, 1.40),
                    24.0,
                    0.75,
                    (5.0, 0.50),
                    (rgb(104, 78, 54), rgb(74, 54, 38)),
                    0.90,
                    0.0,
                    0x5C10_0002,
                ),
                ScatterKind::Leaf => (
                    0.42,
                    0.55,
                    (0.70, 1.35),
                    18.0,
                    0.70,
                    (4.0, 0.60),
                    (rgb(168, 112, 46), rgb(118, 66, 30)),
                    0.78,
                    0.05,
                    0x5C10_0003,
                ),
                ScatterKind::Mushroom => (
                    0.85,
                    0.28,
                    (0.65, 1.45),
                    22.0,
                    0.50,
                    (4.5, 0.72),
                    (rgb(184, 146, 98), rgb(138, 86, 52)),
                    0.65,
                    0.0,
                    0x5C10_0004,
                ),
                ScatterKind::Fern => (
                    0.95,
                    0.38,
                    (0.70, 1.35),
                    38.0,
                    0.60,
                    (7.0, 0.62),
                    // The green of the big fern beside it (`vegetation::atlas::FERN`),
                    // lighter toward the tips: they stood there blue-black.
                    (rgb(68, 102, 40), rgb(94, 124, 54)),
                    0.72,
                    0.70,
                    0x5C10_0005,
                ),
                ScatterKind::Reed => (
                    0.70,
                    0.48,
                    (0.75, 1.35),
                    44.0,
                    0.42,
                    (6.0, 0.68),
                    (rgb(92, 118, 52), rgb(136, 126, 68)),
                    0.74,
                    1.00,
                    0x5C10_0006,
                ),
                ScatterKind::Tussock => (
                    1.1,
                    0.5,
                    (0.75, 1.45),
                    42.0,
                    0.55,
                    (6.5, 0.62),
                    (rgb(70, 84, 44), rgb(132, 118, 70)),
                    0.86,
                    0.55,
                    0x5C10_0007,
                ),
                ScatterKind::Shard => (
                    0.45,
                    0.45,
                    (0.55, 1.5),
                    20.0,
                    0.95,
                    (3.5, 0.5),
                    (rgb(142, 132, 118), rgb(92, 86, 78)),
                    0.92,
                    0.0,
                    0x5C10_0008,
                ),
            };
        Self {
            kind,
            layer_mask: GroundLayerMask::MAX,
            min_layer_weight: 0.35,
            density,
            spacing,
            scale,
            reach,
            max_slope,
            altitude: (-1.0e6, 1.0e6),
            within: (glam::Vec2::splat(-1.0e9), glam::Vec2::splat(1.0e9)),
            clump_scale: clump.0,
            clump_strength: clump.1,
            color_a: colors.0,
            color_b: colors.1,
            roughness,
            wind,
            seed,
            like_ground: 0.0,
            invalid_layer: false,
        }
    }

    /// Place only on painted ground layer `layer`.
    pub fn on_layer(mut self, layer: usize) -> Self {
        if layer < MAX_GROUND_LAYERS {
            self.layer_mask = 1 << layer;
            self.invalid_layer = false;
        } else {
            self.layer_mask = 0;
            self.invalid_layer = true;
        }
        self
    }

    /// Place on any of the given painted ground layers.
    pub fn on_layers(mut self, layers: &[usize]) -> Self {
        let mut mask: GroundLayerMask = 0;
        let mut invalid = false;
        for &l in layers {
            if l < MAX_GROUND_LAYERS {
                mask |= 1 << l;
            } else {
                invalid = true;
            }
        }
        self.layer_mask = mask;
        self.invalid_layer = invalid;
        self
    }

    /// Place on painted layers selected by a bitmask (`1 << layer`).
    pub fn layer_mask(mut self, mask: GroundLayerMask) -> Self {
        self.layer_mask = mask;
        self.invalid_layer = false;
        self
    }

    /// Minimum combined paint weight across matched layers (0..1).
    pub fn min_layer_weight(mut self, weight: f32) -> Self {
        self.min_layer_weight = weight;
        self
    }

    /// Placement probability per cell (0..1).
    pub fn density(mut self, density: f32) -> Self {
        self.density = density;
        self
    }

    /// Grid cell size in metres (`0.15..=20.0`).
    pub fn spacing(mut self, spacing: f32) -> Self {
        self.spacing = spacing;
        self
    }

    /// Random uniform scale range `(min, max)`.
    pub fn scale(mut self, min: f32, max: f32) -> Self {
        self.scale = (min, max);
        self
    }

    /// Draw distance in metres (`0.0..=160.0`; smooth scale-down fade near edge).
    pub fn reach(mut self, metres: f32) -> Self {
        self.reach = metres;
        self
    }

    /// Maximum terrain slope in rise per run (0.5 ≈ 27°, 1.0 = 45°).
    pub fn max_slope(mut self, slope: f32) -> Self {
        self.max_slope = slope;
        self
    }

    /// Restrict placement to ground elevations between `min_y` and `max_y` (m).
    pub fn altitude(mut self, min_y: f32, max_y: f32) -> Self {
        self.altitude = (min_y, max_y);
        self
    }

    /// Restrict placement to a rectangle of the world: the least and the
    /// most x and z (m). For a plant of one region where several regions
    /// paint their ground with the same layer.
    pub fn within(mut self, min: impl Into<glam::Vec2>, max: impl Into<glam::Vec2>) -> Self {
        self.within = (min.into(), max.into());
        self
    }

    /// Take on the colour of the ground it lies on, 0 (its own colours, the
    /// default) to 1. For loose stone, which broke off the rock around it:
    /// one rule then serves grey, red and black land.
    pub fn like_ground(mut self, share: f32) -> Self {
        self.like_ground = share;
        self
    }

    /// Organic patch clustering: patch size `scale` (m) and `strength` (0..1).
    pub fn clump(mut self, scale: f32, strength: f32) -> Self {
        self.clump_scale = scale;
        self.clump_strength = strength;
        self
    }

    /// Primary and secondary sRGB colours varied across and within instances.
    pub fn color(mut self, a: crate::color::Color, b: crate::color::Color) -> Self {
        self.color_a = a;
        self.color_b = b;
        self
    }

    /// Surface roughness (`0.04..=1.0`).
    pub fn roughness(mut self, roughness: f32) -> Self {
        self.roughness = roughness;
        self
    }

    /// Wind sway multiplier (`0.0..=5.0`).
    pub fn wind(mut self, wind: f32) -> Self {
        self.wind = wind;
        self
    }

    /// Deterministic placement seed.
    pub fn seed(mut self, seed: u32) -> Self {
        self.seed = seed;
        self
    }

    /// Whether this rule matches painted ground layer `layer`.
    pub fn matches_layer(&self, layer: usize) -> bool {
        !self.invalid_layer && layer < MAX_GROUND_LAYERS && (self.layer_mask & (1 << layer)) != 0
    }

    /// Whether this rule will emit any cells on the GPU.
    pub fn is_active(&self) -> bool {
        !self.invalid_layer && self.layer_mask != 0 && self.density > 0.0 && self.reach >= 1.0
    }
}

/// What stands on a layer and hides it from afar: grain on a field's soil,
/// long grass on a meadow. Past `distance * 0.6` the layer's colour turns
/// towards `color`, fully at `distance` (where the grass blades end).
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct Crop {
    pub color: crate::color::Color,
    pub distance: f32,
}

impl GroundLayers {
    /// Up to [`MAX_GROUND_SETS`] sets, all the same size in pixels. The paint
    /// and the scatter reach the first [`MAX_GROUND_LAYERS`]; those after them
    /// are for the rock under the land ([`Self::with_under_land_within`]) and
    /// other rules that name a layer.
    pub fn new(layers: Vec<TextureLayer>) -> EngineResult<Self> {
        if layers.is_empty() || layers.len() > MAX_GROUND_SETS {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: give 1 to {MAX_GROUND_SETS} texture sets, got {}",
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
        let layers: Vec<Arc<TextureLayer>> = layers.into_iter().map(Arc::new).collect();
        let mips = crate::render::clipmap::layer_mips(&layers);
        let mut means = Box::new([[0.5, 0.5, 1.0, 1.0, 1.0, 0.8]; MAX_GROUND_SETS]);
        for (m, l) in means.iter_mut().zip(&layers) {
            *m = mean_maps(l);
        }
        let mut colours = Box::new([[0.2; 3]; MAX_GROUND_SETS]);
        for (c, l) in colours.iter_mut().zip(&layers) {
            *c = mean_colour(l);
        }
        Ok(Self {
            rev: next_layers_rev(),
            mips: MadeMips(Arc::new(Mutex::new(Some(mips)))),
            layers,
            crops: Box::new([None; MAX_GROUND_SETS]),
            joints: Box::new([0.0; MAX_GROUND_SETS]),
            strata: Box::new([None; MAX_GROUND_SETS]),
            strata_luma: Box::new([0.0; MAX_GROUND_SETS]),
            stones: Box::new([None; MAX_GROUND_SETS]),
            glows: Box::new([None; MAX_GROUND_SETS]),
            tiling: Box::new([Tiling::Hex; MAX_GROUND_SETS]),
            means,
            colours,
            under_land: None,
            under_areas: Vec::new(),
            exposed_rock: None,
            rock_areas: Vec::new(),
            rock_of_the_land: Box::new([false; MAX_GROUND_SETS]),
            snowed_over: Box::new([false; MAX_GROUND_SETS]),
            level_only: Box::new([false; MAX_GROUND_SETS]),
            wall_rock: None,
            rock_caps: Box::new([None; MAX_GROUND_SETS]),
            under_land_damp: 0.0,
            scatter: Vec::new(),
        })
    }

    /// The made mip chains, once (the renderer takes them to upload).
    pub(crate) fn take_mips(&self) -> Option<crate::render::clipmap::LayerMips> {
        self.mips.0.lock().unwrap_or_else(|e| e.into_inner()).take()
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

    /// How layer `layer` is laid on the ground ([`Tiling`]); every layer
    /// starts as [`Tiling::Hex`]. Give tracks and ruts [`Tiling::Upright`]
    /// and paving in courses [`Tiling::Plain`]. The rock under the land
    /// ([`GroundLayers::with_under_land`]) keeps its own laying.
    pub fn with_tiling(mut self, layer: usize, tiling: Tiling) -> EngineResult<Self> {
        if layer >= self.layers.len() {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: tiling on layer {layer} of {}",
                self.layers.len()
            )));
        }
        self.tiling[layer] = tiling;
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

    /// The beds layer `layer` shows on its cliffs, for the blocks and slabs
    /// that stand in them ([`crate::Mesh::set_rock_beds`]); None without strata.
    pub fn rock_beds(&self, layer: usize) -> Option<RockBeds> {
        let strata = (*self.strata.get(layer)?)?;
        let luma = self.strata_luma[layer];
        Some(RockBeds {
            strata,
            layer: layer as u32,
            luma,
        })
    }

    /// Loose stones lie on layer `layer` near the camera ([`Stones`]).
    pub fn with_stones(mut self, layer: usize, stones: Stones) -> EngineResult<Self> {
        let ok = (0.0..=1.0).contains(&stones.amount)
            && stones.size.is_finite()
            && (0.01..=2.0).contains(&stones.size)
            && (0.0..=1.0).contains(&stones.like_ground);
        if layer >= self.layers.len() || !ok {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: stones on layer {layer} of {} (amount {} and like_ground {} must be 0..1, size {} 0.01..2 m)",
                self.layers.len(),
                stones.amount,
                stones.like_ground,
                stones.size
            )));
        }
        self.stones[layer] = Some(stones);
        self.rev = next_layers_rev();
        Ok(self)
    }

    /// Molten rock glows in the cracks of layer `layer` ([`Glow`]). Up to
    /// [`MAX_GLOWS`] different glows in one set of layers; layers may share one.
    pub fn with_glow(mut self, layer: usize, glow: Glow) -> EngineResult<Self> {
        let mut kinds: Vec<Glow> = vec![];
        for g in self
            .glows
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != layer)
            .filter_map(|(_, g)| *g)
        {
            if !kinds.contains(&g) {
                kinds.push(g);
            }
        }
        if !kinds.contains(&glow) {
            kinds.push(glow);
        }
        if layer >= self.layers.len() || !glow.valid() || kinds.len() > MAX_GLOWS {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: glow on layer {layer} of {} (strength 0..50, spacing_m 0.1..50, \
                 cover 0..1, crawl 0..10, pulse_hz 0..5; at most {MAX_GLOWS} different glows): {glow:?}",
                self.layers.len()
            )));
        }
        self.glows[layer] = Some(glow);
        self.rev = next_layers_rev();
        Ok(self)
    }

    /// Per layer: the glow in its cracks ([`Self::with_glow`]).
    pub fn glows(&self) -> &[Option<Glow>; MAX_GROUND_SETS] {
        &self.glows
    }

    /// Give exposed voxel surfaces (including rock above the base and
    /// excavations) a texture set and faceted shading. Walls and floors below ground still
    /// take precedence. Without a layer, exposed rock uses terrain colour.
    pub fn with_exposed_rock(mut self, layer: usize) -> EngineResult<Self> {
        if layer >= self.layers.len() {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: exposed rock layer {layer} of {}",
                self.layers.len()
            )));
        }
        self.exposed_rock = Some(layer);
        self.rev = next_layers_rev();
        Ok(self)
    }

    pub fn exposed_rock(&self) -> Option<usize> {
        self.exposed_rock
    }

    /// Give the exposed voxel surfaces of one part of the world a rock of
    /// its own: inside the rectangle `min..max` (x and z, metres) they
    /// take `layer`, not the world's one exposed rock
    /// ([`Self::with_exposed_rock`]). A land of white chalk cliffs in the
    /// west and red sandstone fins in the east needs both, and a face or
    /// an overhang can only show one of them. Up to [`MAX_ROCK_AREAS`];
    /// where two overlap, the first given wins.
    pub fn with_exposed_rock_within(
        mut self,
        layer: usize,
        min: Vec2,
        max: Vec2,
    ) -> EngineResult<Self> {
        let sound = min.is_finite() && max.is_finite() && min.cmplt(max).all();
        if layer >= self.layers.len() || !sound || self.rock_areas.len() >= MAX_ROCK_AREAS {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: exposed rock layer {layer} of {} within {min}..{max} (area {} of {MAX_ROCK_AREAS})",
                self.layers.len(),
                self.rock_areas.len() + 1
            )));
        }
        self.rock_areas.push(RockArea { layer, min, max });
        self.rev = next_layers_rev();
        Ok(self)
    }

    /// The parts of the world with an exposed rock of their own.
    pub fn rock_areas(&self) -> &[RockArea] {
        &self.rock_areas
    }

    /// Say what grows on exposed rock of layer `rock` where it faces up
    /// under the open sky: layer `cap` (turf, heath, moss). Rock that a
    /// density raises is bare on every side by itself, so the roof of a
    /// tunnel shows as a strip of bare stone where it crosses a meadow,
    /// and every ledge is swept clean. With a cap the top of such rock is
    /// drawn in `cap`; its faces and undersides stay rock, and under the
    /// land the cap gives way to the cave like any other paint. (The cap
    /// is paint only: no blades of grass stand on rock over the land.)
    pub fn with_rock_cap(mut self, rock: usize, cap: usize) -> EngineResult<Self> {
        let n = self.layers.len();
        if rock >= n || cap >= n || rock == cap {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: rock cap {cap} on rock layer {rock}, of {n} layers"
            )));
        }
        self.rock_caps[rock] = Some(cap);
        self.rev = next_layers_rev();
        Ok(self)
    }

    /// Per layer: what grows on it as exposed rock ([`Self::with_rock_cap`]).
    pub fn rock_caps(&self) -> &[Option<usize>; MAX_GROUND_SETS] {
        &self.rock_caps
    }

    /// Say that a layer is the land's own rock (a chalk cliff, a basalt
    /// wall): a tunnel or a cave through ground painted with it shows that
    /// rock on its walls and roof, not the one rock the world has for
    /// under the land ([`Self::with_under_land`]). So a tunnel through a
    /// white cliff is white inside, and the same world's caves under
    /// grass and fields keep their cave rock: rock that a density raised
    /// or a cave laid bare ([`Self::with_exposed_rock`]) stays this rock
    /// under the land only by the share of the land's own paint there
    /// that is rock of the land. (A cave under a meadow is no part of the
    /// cliffs, although the exposed rock is the cliffs' layer.)
    /// A box with a lining of its own ([`Self::with_under_land_within`])
    /// keeps that lining under any cliff.
    pub fn with_rock_of_the_land(mut self, layer: usize) -> EngineResult<Self> {
        if layer >= self.layers.len() {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: rock of the land layer {layer} of {}",
                self.layers.len()
            )));
        }
        self.rock_of_the_land[layer] = true;
        self.rev = next_layers_rev();
        Ok(self)
    }

    /// Per layer: is it the land's own rock ([`Self::with_rock_of_the_land`])?
    pub fn rock_of_the_land(&self) -> &[bool; MAX_GROUND_SETS] {
        &self.rock_of_the_land
    }

    /// Say that the snow of [`crate::world::World::set_snow_cover`] lies on
    /// a layer however gentle the ground is: the rock of a snowy land's
    /// cliffs. Gentle ground is painted with its own snow and otherwise
    /// left alone, so a track or a scree stays bare; but where the cliffs'
    /// rock runs out onto it, a dark rim of bare rock would part the snow
    /// on the cliff from the snow painted beside it.
    pub fn with_snowed_over(mut self, layer: usize) -> EngineResult<Self> {
        if layer >= self.layers.len() {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: snowed over layer {layer} of {}",
                self.layers.len()
            )));
        }
        self.snowed_over[layer] = true;
        self.rev = next_layers_rev();
        Ok(self)
    }

    /// Per layer: does snow lie on it on gentle ground too ([`Self::with_snowed_over`])?
    pub fn snowed_over(&self) -> &[bool; MAX_GROUND_SETS] {
        &self.snowed_over
    }

    /// Say that a layer lies on ground one can stand on and on no wall: a
    /// meadow, straw, a street. The paint is looked up from above, and the
    /// rock of a wall stands out over the ground at its foot
    /// ([`crate::landform::CliffFace::depth`]), so without this the meadow
    /// runs up the rock. A steep face wears the other layers painted up to
    /// 2.4 m behind it instead (where there are none, [`Self::with_wall_rock`],
    /// or else this one again).
    pub fn with_level_only(mut self, layer: usize) -> EngineResult<Self> {
        if layer >= self.layers.len() {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: level only layer {layer} of {}",
                self.layers.len()
            )));
        }
        self.level_only[layer] = true;
        self.rev = next_layers_rev();
        Ok(self)
    }

    /// The rock a steep face wears where nothing but layers for level ground
    /// ([`Self::with_level_only`]) is painted on it and close behind it. Far
    /// land draws a cliff wider than it is, so its faces reach out over the
    /// meadows above and below.
    pub fn with_wall_rock(mut self, layer: usize) -> EngineResult<Self> {
        if layer >= self.layers.len() {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: wall rock layer {layer} of {}",
                self.layers.len()
            )));
        }
        self.wall_rock = Some(layer);
        self.rev = next_layers_rev();
        Ok(self)
    }

    /// The layer of [`Self::with_wall_rock`].
    pub fn wall_rock(&self) -> Option<usize> {
        self.wall_rock
    }

    /// Per layer: does it lie on level ground only ([`Self::with_level_only`])?
    pub fn level_only(&self) -> &[bool; MAX_GROUND_SETS] {
        &self.level_only
    }

    fn check_under_land(&self, under: UnderLand) -> EngineResult<()> {
        let n = self.layers.len();
        if under.walls >= n || under.floors >= n {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: under the land walls {} and floors {}, of {n} layers",
                under.walls, under.floors
            )));
        }
        Ok(())
    }

    /// The rock under the land: cave walls and floors wear these layers
    /// ([`UnderLand`]) instead of the paint map's.
    pub fn with_under_land(mut self, under: UnderLand) -> EngineResult<Self> {
        self.check_under_land(under)?;
        self.under_land = Some(under);
        self.rev = next_layers_rev();
        Ok(self)
    }

    /// The rock under the land, if set ([`Self::with_under_land`]).
    pub fn under_land(&self) -> Option<UnderLand> {
        self.under_land
    }

    /// Choose wall and floor layers for cave surfaces in a world-space box
    /// (metres, both ends included). The last matching box wins, then
    /// [`Self::under_land`] applies elsewhere. Up to [`MAX_UNDER_AREAS`] boxes.
    /// Use separate layers with [`Tiling::Plain`] for masonry in courses.
    pub fn with_under_land_within(
        self,
        under: UnderLand,
        min: Vec3,
        max: Vec3,
    ) -> EngineResult<Self> {
        self.with_tinted_under_land_within(under, UnderTint::NONE, min, max)
    }

    /// [`Self::with_under_land_within`], the layers' colours multiplied by `tint`.
    pub fn with_tinted_under_land_within(
        mut self,
        under: UnderLand,
        tint: UnderTint,
        min: Vec3,
        max: Vec3,
    ) -> EngineResult<Self> {
        self.check_under_land(under)?;
        for t in [tint.walls, tint.floors] {
            if !(t.is_finite() && t.min_element() >= 0.0 && t.max_element() <= 4.0) {
                return Err(EngineError::InvalidValue(format!(
                    "ground layers: cave tint {t} (0 to 4)"
                )));
            }
        }
        if !(0.0..=1.0).contains(&tint.damp) {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: a cave's share of the damp {} (0 to 1)",
                tint.damp
            )));
        }
        let sound = min.is_finite() && max.is_finite() && min.cmplt(max).all();
        if !sound || self.under_areas.len() >= MAX_UNDER_AREAS {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: cave box {min}..{max} (area {} of {MAX_UNDER_AREAS})",
                self.under_areas.len() + 1
            )));
        }
        self.under_areas.push(UnderArea {
            min,
            max,
            layers: under,
            tint,
        });
        self.rev = next_layers_rev();
        Ok(self)
    }

    /// Which layers a cave would use here. This does not test for a cave.
    pub fn under_land_at(&self, point: Vec3) -> Option<UnderLand> {
        self.under_areas()
            .find(|a| point.cmpge(a.min).all() && point.cmple(a.max).all())
            .map(|a| a.layers)
            .or(self.under_land)
    }

    /// Visit in priority order, just as the voxel shader does.
    pub(crate) fn under_areas(&self) -> impl Iterator<Item = &UnderArea> {
        self.under_areas.iter().rev()
    }

    /// Damp caves: the rock under the land ([`Self::with_under_land`]) is wet in
    /// patches, `amount` 0..1. Wet rock turns darker and glossy, so torches and lamps
    /// shine on it, and on the floors water stands in the hollows as small puddles
    /// (more of them as `amount` rises). Rain outdoors never reaches a cave; this is
    /// the cave's own seep. 0 (the default) leaves the rock dry. A box takes less of
    /// it, or none, by [`UnderTint::damp`].
    pub fn with_damp_under_land(mut self, amount: f32) -> EngineResult<Self> {
        if !(0.0..=1.0).contains(&amount) {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: damp under the land {amount} must be 0..1"
            )));
        }
        self.under_land_damp = amount;
        self.rev = next_layers_rev();
        Ok(self)
    }

    /// How damp the rock under the land is ([`Self::with_damp_under_land`]).
    pub fn under_land_damp(&self) -> f32 {
        self.under_land_damp
    }

    /// Add one GPU-driven biome scatter rule ([`ScatterRule`], up to
    /// [`MAX_SCATTER_RULES`] per [`GroundLayers`]).
    ///
    /// Instances are placed, frustum-culled and drawn entirely on the GPU from
    /// painted ground layer weights, terrain height/slope and noise clumping,
    /// with zero CPU instances and zero GPU cost when no rules are configured.
    pub fn with_scatter(mut self, mut rule: ScatterRule) -> EngineResult<Self> {
        if self.scatter.len() >= MAX_SCATTER_RULES {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: at most {MAX_SCATTER_RULES} scatter rules are supported"
            )));
        }
        let valid_bits = if self.layers.len() >= MAX_GROUND_LAYERS {
            GroundLayerMask::MAX
        } else {
            (1 << self.layers.len()) - 1
        };
        let mask_ok = if rule.invalid_layer || rule.layer_mask == 0 {
            false
        } else if rule.layer_mask == GroundLayerMask::MAX {
            rule.layer_mask = valid_bits;
            true
        } else {
            (rule.layer_mask & !valid_bits) == 0
        };
        let params_ok = (0.0..=1.0).contains(&rule.min_layer_weight)
            && (0.0..=1.0).contains(&rule.density)
            && rule.spacing.is_finite()
            && (0.15..=20.0).contains(&rule.spacing)
            && rule.scale.0.is_finite()
            && rule.scale.1.is_finite()
            && rule.scale.0 > 0.0
            && rule.scale.1 >= rule.scale.0
            && rule.scale.1 <= 20.0
            && rule.reach.is_finite()
            && (0.0..=160.0).contains(&rule.reach)
            && rule.max_slope.is_finite()
            && rule.max_slope >= 0.0
            && rule.altitude.0.is_finite()
            && rule.altitude.1.is_finite()
            && rule.altitude.0 <= rule.altitude.1
            && rule.within.0.is_finite()
            && rule.within.1.is_finite()
            && rule.within.0.cmple(rule.within.1).all()
            && rule.clump_scale.is_finite()
            && rule.clump_scale > 0.0
            && (0.0..=1.0).contains(&rule.clump_strength)
            && (0.0..=1.0).contains(&rule.like_ground)
            && (0.04..=1.0).contains(&rule.roughness)
            && (0.0..=5.0).contains(&rule.wind);
        if !mask_ok || !params_ok {
            return Err(EngineError::InvalidValue(format!(
                "ground layers: invalid scatter rule {:?} for {} layers \
                 (mask={:#x}, density={}, spacing={} m, scale={:?}, reach={} m)",
                rule.kind,
                self.layers.len(),
                rule.layer_mask,
                rule.density,
                rule.spacing,
                rule.scale,
                rule.reach
            )));
        }
        self.scatter.push(rule);
        self.rev = next_layers_rev();
        Ok(self)
    }

    /// Add several GPU-driven biome scatter rules at once
    /// ([`Self::with_scatter`]).
    pub fn with_scatter_rules(
        mut self,
        rules: impl IntoIterator<Item = ScatterRule>,
    ) -> EngineResult<Self> {
        for rule in rules {
            self = self.with_scatter(rule)?;
        }
        Ok(self)
    }

    pub(crate) fn rev(&self) -> u64 {
        self.rev.0
    }

    pub fn scatter(&self) -> &[ScatterRule] {
        &self.scatter
    }

    /// Whether any configured scatter rule is active (`density > 0`, `reach >= 1 m`).
    pub fn has_scatter(&self) -> bool {
        self.scatter.iter().any(ScatterRule::is_active)
    }

    /// Largest draw distance among active scatter rules (0 when none).
    pub fn max_scatter_reach(&self) -> f32 {
        self.scatter
            .iter()
            .filter(|r| r.is_active())
            .map(|r| r.reach)
            .fold(0.0f32, f32::max)
    }

    pub fn stones(&self) -> &[Option<Stones>; MAX_GROUND_SETS] {
        &self.stones
    }

    /// Whether any layer has loose stones.
    pub fn has_stones(&self) -> bool {
        self.stones
            .iter()
            .any(|s| s.is_some_and(|s| s.amount > 0.0))
    }

    pub fn strata(&self) -> &[Option<Strata>; MAX_GROUND_SETS] {
        &self.strata
    }

    /// The mean linear luma of each strata layer's albedo (0 without).
    pub fn strata_luma(&self) -> &[f32; MAX_GROUND_SETS] {
        &self.strata_luma
    }

    pub fn joints(&self) -> &[f32; MAX_GROUND_SETS] {
        &self.joints
    }

    pub fn tiling(&self) -> &[Tiling; MAX_GROUND_SETS] {
        &self.tiling
    }

    /// Each set's mean normal map texel (rgba) and mean occlusion and
    /// roughness, 0..1.
    pub(crate) fn means(&self) -> &[[f32; 6]; MAX_GROUND_SETS] {
        &self.means
    }

    /// A layer's mean **linear** colour: what it looks like from so far away
    /// that nothing of its picture shows. `None` past the last layer.
    pub fn mean_color(&self, layer: usize) -> Option<Vec3> {
        (layer < self.layers.len()).then(|| Vec3::from_slice(&self.colours()[layer][..3]))
    }

    /// Each set's mean colour (linear).
    pub(crate) fn colours(&self) -> &[[f32; 3]; MAX_GROUND_SETS] {
        &self.colours
    }

    /// The hex cells' size for the whole ground (m): a third of the median
    /// tile, as [`Tiling::Hex`] promises. One lattice serves every layer,
    /// so its cells are worked out once per pixel.
    pub fn hex_cell_metres(&self) -> f32 {
        let mut tiles: Vec<f32> = self.layers.iter().map(|l| l.tile_metres).collect();
        tiles.sort_by(f32::total_cmp);
        tiles[tiles.len() / 2] * HEX_CELLS_PER_TILE.recip()
    }

    pub fn crops(&self) -> &[Option<Crop>; MAX_GROUND_SETS] {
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

/// Hex cells across one tile ([`Tiling`]): `2 * sqrt(3)` lattice steps.
const HEX_CELLS_PER_TILE: f32 = 3.464_101_6;

/// A set's mean normal map texel (rgba, 0..1; the normal of unit length, as
/// every size level of the map holds it, so a slope is lit the same where
/// the far ground takes the mean) and mean occlusion and roughness
/// (sampled).
fn mean_maps(t: &TextureLayer) -> [f32; 6] {
    let (normal, orm) = (t.normal.texels(), t.orm.texels());
    let px = (normal.len() / 4).min(orm.len() / 4);
    if px == 0 {
        return [0.5, 0.5, 1.0, 1.0, 1.0, 0.8];
    }
    let step = (px / 4096).max(1);
    let mut sum = [0.0f64; 6];
    let mut n = 0.0f64;
    for i in (0..px).step_by(step) {
        for (c, v) in sum.iter_mut().take(4).enumerate() {
            *v += normal[i * 4 + c] as f64;
        }
        sum[4] += orm[i * 4] as f64;
        sum[5] += orm[i * 4 + 1] as f64;
        n += 255.0;
    }
    let mut mean = sum.map(|v| (v / n) as f32);
    let normal = Vec3::new(mean[0], mean[1], mean[2]) * 2.0 - Vec3::ONE;
    let normal = normal.try_normalize().unwrap_or(Vec3::Z) * 0.5 + 0.5;
    mean[..3].copy_from_slice(&normal.to_array());
    mean
}

/// The mean linear luma of a texture set's albedo, which the strata keep as
/// the bed colour's brightness.
fn mean_luma(t: &TextureLayer) -> f32 {
    let [r, g, b] = mean_colour(t);
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// The mean linear colour of a texture set's albedo (sampled).
fn mean_colour(t: &TextureLayer) -> [f32; 3] {
    let albedo = t.albedo.texels();
    let px = albedo.len() / 4;
    if px == 0 {
        return [0.2; 3];
    }
    let lin = crate::color::srgb_to_linear;
    let step = (px / 4096).max(1);
    let (mut sum, mut n) = ([0.0; 3], 0);
    for i in (0..px).step_by(step) {
        for (s, a) in sum.iter_mut().zip(&albedo[i * 4..i * 4 + 3]) {
            *s += lin(*a);
        }
        n += 1;
    }
    sum.map(|s| s / n as f32)
}

/// One paint map cell: the [`CELL_LAYERS`] heaviest sets there (`ids`,
/// heaviest first) and their weights, 0..255. Unused slots weigh 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, engine_shelf::Keep)]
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
#[derive(Clone, Debug, PartialEq, engine_shelf::Keep)]
pub struct PaintMap {
    pub origin: Vec2,
    pub cell: f32,
    pub n: u32,
    pub cells: Vec<PaintCell>,
    /// A coarser map of the land round this one, to the horizon, and no more
    /// samples a side than this one has. It is read past this map's end.
    pub outer: Option<std::sync::Arc<PaintMap>>,
}

/// Weights as they may be summed: each finite and 0..1.
fn sane(w: [f32; MAX_GROUND_LAYERS]) -> [f32; MAX_GROUND_LAYERS] {
    w.map(|v| {
        if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        }
    })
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
        Self::build_from(None, center, half, cell, paint)
    }

    /// [`Self::build`], taking what `old`, a map of the same land, holds
    /// already from it ([`crate::ground_map::KeptSamples`]).
    pub(crate) fn build_from(
        old: Option<&Self>,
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
        let kept = old.and_then(|m| {
            crate::ground_map::KeptSamples::new((m.origin, m.cell, m.n), (origin, cell))
                .map(|k| (k, m))
        });
        let keep = |x: u32, z: u32| {
            let (k, m) = kept.as_ref()?;
            k.at(x, z).map(|k| m.cells[k])
        };
        let at = |x: f32, z: f32| [origin.x + x * cell, origin.y + z * cell];
        let asked = |[x, z]: [f32; 2]| sane(paint(x, z));
        // The corners of a coarse map's cells, each shared by the four round
        // it, and none that only cells taken over would ask for.
        let side = n + 1;
        let corners: Vec<[f32; MAX_GROUND_LAYERS]> = if cell < COARSE_CELL {
            Vec::new()
        } else {
            crate::parallel::shared_out(|| {
                (0..side * side)
                    .into_par_iter()
                    .with_min_len(side as usize)
                    .map(|i| {
                        let (x, z) = (i % side, i / side);
                        let wanted = (z.saturating_sub(1)..=z.min(n - 1)).any(|j| {
                            (x.saturating_sub(1)..=x.min(n - 1)).any(|i| keep(i, j).is_none())
                        });
                        if wanted {
                            asked(at(x as f32 - 0.5, z as f32 - 0.5))
                        } else {
                            [0.0; MAX_GROUND_LAYERS]
                        }
                    })
                    .collect()
            })
        };
        // (Whole rows to a thread: neighbours share what the land has worked
        // out for them.)
        let cells = crate::parallel::shared_out(|| {
            (0..n * n)
                .into_par_iter()
                .with_min_len(n as usize)
                .map(|i| {
                    let (x, z) = (i % n, i / n);
                    if let Some(cell) = keep(x, z) {
                        return cell;
                    }
                    let (fx, fz) = (x as f32, z as f32);
                    let middle = asked(at(fx, fz));
                    if cell < COARSE_CELL {
                        return Self::quantize(middle);
                    }
                    // A coarse map (far off) takes the corners of a cell in, so a
                    // strip thinner than a cell (a grass balk between two fields,
                    // a path) blurs into the cells it runs along instead of
                    // turning whole cells over here and there as a row of dots.
                    let mut mean = middle.map(|v| v * 0.5);
                    for (i, j) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let corner = &corners[((z + j) * side + x + i) as usize];
                        mean.iter_mut()
                            .zip(corner)
                            .for_each(|(m, v)| *m += v * 0.125);
                    }
                    Self::quantize(mean)
                })
                .collect()
        });
        Self {
            origin,
            cell,
            n,
            cells,
            outer: None,
        }
    }

    /// Weights as stored: each clamped to 0..1, scaled down together when
    /// they add up to more than 1; then the [`CELL_LAYERS`] heaviest keep
    /// the whole cover between them.
    pub fn quantize(w: [f32; MAX_GROUND_LAYERS]) -> PaintCell {
        let w = sane(w);
        let total = w.iter().sum::<f32>().min(1.0);
        // The heaviest first, of equals the lower layer. (No list on the
        // heap: this runs for hundreds of thousands of cells at once.)
        let mut order = [(0.0f32, 0usize); CELL_LAYERS];
        for (i, &v) in w.iter().enumerate() {
            let at = order.iter().position(|(held, _)| v > *held);
            if let Some(at) = at {
                order[at..].rotate_right(1);
                order[at] = (v, i);
            }
        }
        let kept: f32 = order.iter().map(|(v, _)| v).sum();
        let mut out = PaintCell::default();
        if kept <= 0.0 {
            return out;
        }
        let k = total / kept;
        for (slot, &(v, i)) in order.iter().enumerate().filter(|(_, (v, _))| *v > 0.0) {
            out.ids[slot] = i as u8;
            out.weights[slot] = (v * k * 255.0).round() as u8;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::rgb;

    fn dummy_set() -> TextureLayer {
        TextureLayer {
            size: 2,
            tile_metres: 2.0,
            albedo: vec![200; 16].into(),
            normal: vec![128; 16].into(),
            orm: vec![220; 16].into(),
            normal_scale: 1.0,
        }
    }

    /// A block in a banded wall wears the wall's beds: the numbers the ground
    /// gives the shader for the layer, and the layer that seeds their order.
    #[test]
    fn a_block_wears_the_beds_of_its_wall() {
        let beds = [
            rgb(138, 56, 34),
            rgb(158, 72, 41),
            rgb(181, 101, 58),
            rgb(208, 162, 116),
        ];
        let layers = GroundLayers::new(vec![dummy_set(), dummy_set()]).unwrap();
        let layers = layers.with_strata(1, Strata::new(beds, 3.2)).unwrap();
        assert_eq!(layers.rock_beds(0), None);
        assert_eq!(layers.rock_beds(2), None);
        let mut block =
            crate::Mesh::box_at(glam::Vec3::ZERO, glam::Vec3::ONE, rgb(255, 255, 255)).unwrap();
        block.set_rock_beds(layers.rock_beds(1));
        let (st, colors) = block.material_maps().unwrap().rock_beds.unwrap().uniform();
        assert_eq!(st, [3.2, 0.85, 0.35, layers.strata_luma()[1]]);
        assert_eq!(colors[0], [beds[0].r, beds[0].g, beds[0].b, 1.0]);
        assert_eq!(colors[3], [beds[3].r, beds[3].g, beds[3].b, 0.0]);
        block.set_rock_beds(None);
        assert!(block.material_maps().is_none());
    }

    /// Bumps that lean every way must not leave the far ground with a short
    /// normal: its slopes would be lit as if they were steeper.
    #[test]
    fn the_mean_normal_of_a_bumpy_set_is_of_unit_length() {
        let set = TextureLayer {
            normal: [
                [218, 128, 218, 0],
                [38, 128, 218, 90],
                [128, 218, 218, 180],
                [128, 38, 218, 90],
            ]
            .concat()
            .into(),
            ..dummy_set()
        };
        let m = mean_maps(&set);
        let n = Vec3::new(m[0], m[1], m[2]) * 2.0 - Vec3::ONE;
        assert!((n.length() - 1.0).abs() < 1e-4 && n.z > 0.99, "{n}");
        assert!((m[3] - 90.0 / 255.0).abs() < 1e-3, "{}", m[3]);
    }

    /// Solvane lays over a hundred boxes on its layers, each by value: with
    /// the tables inside, an unoptimised build ran out of a thread's stack.
    #[test]
    fn layers_are_small_enough_to_hand_on_by_value() {
        assert!(std::mem::size_of::<GroundLayers>() <= 512);
    }

    #[test]
    fn paint_and_scatter_reach_the_last_of_128_sets_and_caves_the_last_of_all() {
        let layers = GroundLayers::new(vec![dummy_set(); MAX_GROUND_SETS])
            .unwrap()
            .with_under_land(UnderLand {
                walls: 64,
                floors: MAX_GROUND_SETS - 1,
            })
            .unwrap()
            .with_scatter(ScatterRule::new(ScatterKind::Twig).on_layers(&[64, 127]))
            .unwrap()
            .with_scatter(ScatterRule::new(ScatterKind::Fern))
            .unwrap();
        let rule = &layers.scatter()[0];
        for i in 0..128 {
            assert_eq!(rule.matches_layer(i), matches!(i, 64 | 127));
            assert!(layers.scatter()[1].matches_layer(i));
        }
        assert!(!layers.scatter()[1].matches_layer(128));
        assert!(layers
            .with_scatter(ScatterRule::new(ScatterKind::Twig).on_layer(128))
            .is_err());
        let mut weights = [0.0; MAX_GROUND_LAYERS];
        for id in [0, 63, 64, 127] {
            weights[id] = 0.25;
        }
        let cell = PaintMap::quantize(weights);
        for id in [0, 63, 64, 127] {
            assert!((cell.weight(id) - 0.25).abs() < 0.01);
        }
    }

    #[test]
    fn scatter_rule_builders_and_layer_matching() {
        let r = ScatterRule::new(ScatterKind::Fern)
            .on_layers(&[1, 3])
            .min_layer_weight(0.4)
            .density(0.5)
            .spacing(0.8)
            .scale(0.6, 1.5)
            .reach(32.0)
            .max_slope(0.65)
            .altitude(2.0, 80.0)
            .clump(6.5, 0.7)
            .color(rgb(60, 110, 40), rgb(90, 140, 50))
            .roughness(0.7)
            .wind(0.8)
            .seed(42);
        assert!(r.is_active());
        assert!(!r.matches_layer(0));
        assert!(r.matches_layer(1));
        assert!(!r.matches_layer(2));
        assert!(r.matches_layer(3));
        assert!(!r.matches_layer(64));

        let single = ScatterRule::new(ScatterKind::Pebble).on_layer(0);
        assert!(single.matches_layer(0));
        assert!(!single.matches_layer(1));

        let zero_density = ScatterRule::new(ScatterKind::Leaf).density(0.0);
        assert!(!zero_density.is_active());
    }

    #[test]
    fn exposed_rock_uses_a_checked_layer_and_keeps_cave_layers() {
        let base = GroundLayers::new(vec![dummy_set(), dummy_set()])
            .unwrap()
            .with_under_land(UnderLand {
                walls: 0,
                floors: 1,
            })
            .unwrap();
        assert_eq!(base.exposed_rock(), None);
        assert!(base.clone().with_exposed_rock(2).is_err());
        let rock = base.clone().with_exposed_rock(0).unwrap();
        assert_ne!(rock.rev(), base.rev());
        assert_eq!(rock.exposed_rock(), Some(0));
        assert_eq!(rock.under_land(), base.under_land());
    }

    #[test]
    fn exposed_rock_takes_a_cap_of_another_layer() {
        let base = GroundLayers::new(vec![dummy_set(), dummy_set()]).unwrap();
        assert!(base.rock_caps().iter().all(Option::is_none));
        let capped = base.clone().with_rock_cap(0, 1).unwrap();
        assert_eq!(capped.rock_caps()[0], Some(1));
        assert_eq!(capped.rock_caps()[1], None);
        assert_ne!(capped.rev(), base.rev());
        assert!(base.clone().with_rock_cap(0, 0).is_err());
        assert!(base.clone().with_rock_cap(2, 1).is_err());
        assert!(base.with_rock_cap(0, 2).is_err());
    }

    #[test]
    fn a_part_of_the_world_takes_an_exposed_rock_of_its_own() {
        let base = GroundLayers::new(vec![dummy_set(), dummy_set()])
            .unwrap()
            .with_exposed_rock(0)
            .unwrap();
        let (min, max) = (Vec2::new(10.0, -5.0), Vec2::new(40.0, 20.0));
        // An unknown layer, a rectangle turned inside out and one that is no number are refused.
        assert!(base.clone().with_exposed_rock_within(2, min, max).is_err());
        assert!(base.clone().with_exposed_rock_within(1, max, min).is_err());
        assert!(base
            .clone()
            .with_exposed_rock_within(1, min, Vec2::NAN)
            .is_err());
        let both = base.clone().with_exposed_rock_within(1, min, max).unwrap();
        assert_ne!(both.rev(), base.rev());
        assert_eq!(both.exposed_rock(), Some(0));
        assert_eq!(both.rock_areas(), [RockArea { layer: 1, min, max }]);
        // No more than the shader has room for.
        let full = (1..MAX_ROCK_AREAS)
            .try_fold(both, |l, _| l.with_exposed_rock_within(1, min, max))
            .unwrap();
        assert!(full.with_exposed_rock_within(1, min, max).is_err());
    }

    #[test]
    #[ignore = "full"]
    fn a_layer_can_be_the_lands_own_rock_and_keeps_the_cave_layers() {
        let base = GroundLayers::new(vec![dummy_set(), dummy_set()])
            .unwrap()
            .with_under_land(UnderLand {
                walls: 0,
                floors: 1,
            })
            .unwrap();
        assert!(base.rock_of_the_land().iter().all(|own| !own));
        assert!(base.clone().with_rock_of_the_land(2).is_err());
        let chalk = base.clone().with_rock_of_the_land(1).unwrap();
        assert_ne!(chalk.rev(), base.rev());
        assert!(chalk.rock_of_the_land()[1] && !chalk.rock_of_the_land()[0]);
        let snowed = base.clone().with_snowed_over(1).unwrap();
        assert!(snowed.snowed_over()[1] && !snowed.rock_of_the_land()[1]);
        assert!(base.clone().with_snowed_over(2).is_err());
        let level = base.clone().with_level_only(1).unwrap();
        assert!(level.level_only()[1] && !level.level_only()[0] && !level.snowed_over()[1]);
        assert_ne!(level.rev(), base.rev());
        assert!(base.clone().with_level_only(2).is_err());
        assert_eq!(base.clone().with_wall_rock(1).unwrap().wall_rock(), Some(1));
        assert!(base.clone().with_wall_rock(2).is_err());
        assert_eq!(chalk.under_land(), base.under_land());
    }

    #[test]
    #[ignore = "full"]
    fn under_land_boxes_select_by_height_and_last_match() {
        let cave = UnderLand {
            walls: 0,
            floors: 1,
        };
        let hall = UnderLand {
            walls: 2,
            floors: 3,
        };
        let well = UnderLand {
            walls: 2,
            floors: 1,
        };
        let min = Vec3::new(-8., -16., -8.);
        let max = Vec3::new(8., -2., 8.);
        let base = GroundLayers::new((0..4).map(|_| dummy_set()).collect()).unwrap();
        let local = base.clone().with_under_land_within(hall, min, max).unwrap();
        assert_ne!(base.rev(), local.rev());
        assert_eq!(local.under_land_at(Vec3::ZERO), None);
        assert_eq!(local.under_land_at(min), Some(hall));
        assert_eq!(local.under_land_at(max), Some(hall));
        let both = local
            .with_under_land(cave)
            .unwrap()
            .with_under_land_within(well, -Vec3::splat(4.), Vec3::splat(4.))
            .unwrap();
        assert_eq!(both.under_land_at(-Vec3::Y * 3.), Some(well));
        assert_eq!(both.under_land_at(-Vec3::Y * 5.), Some(hall));
        assert_eq!(both.under_land_at(-Vec3::Y * 17.), Some(cave));
        assert_eq!(both.under_land_at(min - Vec3::Z), Some(cave));

        for bad in [-Vec3::ONE, Vec3::splat(5.), Vec3::NAN] {
            let tint = UnderTint {
                floors: bad,
                ..UnderTint::NONE
            };
            assert!(base
                .clone()
                .with_tinted_under_land_within(hall, tint, min, max)
                .is_err());
        }
        for damp in [-0.1, 1.1, f32::NAN] {
            let tint = UnderTint {
                damp,
                ..UnderTint::NONE
            };
            assert!(base
                .clone()
                .with_tinted_under_land_within(hall, tint, min, max)
                .is_err());
        }
        for bad in [min, max + Vec3::X, Vec3::NAN, Vec3::NEG_INFINITY] {
            assert!(base.clone().with_under_land_within(hall, bad, min).is_err());
        }
        assert!(base
            .clone()
            .with_under_land_within(hall, min, Vec3::INFINITY)
            .is_err());
        assert!(base
            .clone()
            .with_under_land_within(UnderLand { walls: 4, ..hall }, min, max)
            .is_err());
        assert!(base
            .clone()
            .with_under_land_within(UnderLand { floors: 4, ..hall }, min, max)
            .is_err());
        let full = (0..MAX_UNDER_AREAS)
            .try_fold(base, |l, _| l.with_under_land_within(hall, min, max))
            .unwrap();
        assert!(full.with_under_land_within(hall, min, max).is_err());
    }

    #[test]
    fn under_land_layers_are_checked_and_bump_the_rev() {
        let base = GroundLayers::new(vec![dummy_set(), dummy_set(), dummy_set()]).unwrap();
        assert_eq!(base.under_land(), None);
        let rev0 = base.rev();
        let caves = base
            .clone()
            .with_under_land(UnderLand {
                walls: 2,
                floors: 1,
            })
            .unwrap();
        assert_eq!(
            caves.under_land(),
            Some(UnderLand {
                walls: 2,
                floors: 1
            })
        );
        assert_ne!(caves.rev(), rev0);
        assert!(base
            .clone()
            .with_under_land(UnderLand {
                walls: 3,
                floors: 0
            })
            .is_err());
        assert!(base
            .clone()
            .with_under_land(UnderLand {
                walls: 0,
                floors: 9
            })
            .is_err());
        let damp = caves.clone().with_damp_under_land(0.6).unwrap();
        assert_eq!(
            (caves.under_land_damp(), damp.under_land_damp()),
            (0.0, 0.6)
        );
        assert_ne!(damp.rev(), caves.rev());
        for bad in [-0.1, 1.5, f32::NAN] {
            assert!(caves.clone().with_damp_under_land(bad).is_err());
        }
    }

    #[test]
    fn ground_layers_scatter_validation_and_rev_bump() {
        let base = GroundLayers::new(vec![dummy_set(), dummy_set(), dummy_set()]).unwrap();
        assert!(!base.has_scatter());
        assert_eq!(base.max_scatter_reach(), 0.0);
        let rev0 = base.rev();

        let with_one = base
            .clone()
            .with_scatter(
                ScatterRule::new(ScatterKind::Pebble)
                    .on_layer(0)
                    .reach(25.0),
            )
            .unwrap();
        assert!(with_one.has_scatter());
        assert_eq!(with_one.scatter().len(), 1);
        assert_eq!(with_one.max_scatter_reach(), 25.0);
        assert_ne!(with_one.rev(), rev0);

        // Wildcard GroundLayerMask::MAX layer_mask clamps to valid layers (0..3 -> 0b111).
        let wildcard = base
            .clone()
            .with_scatter(ScatterRule::new(ScatterKind::Twig))
            .unwrap();
        assert_eq!(wildcard.scatter()[0].layer_mask, 0b111);

        // Multiple rules via with_scatter_rules up to MAX_SCATTER_RULES.
        let mut full = base.clone();
        full = full
            .with_scatter_rules(
                (0..MAX_SCATTER_RULES).map(|i| {
                    ScatterRule::new(ScatterKind::ALL[i % ScatterKind::COUNT]).on_layer(0)
                }),
            )
            .unwrap();
        assert_eq!(full.scatter().len(), MAX_SCATTER_RULES);
        assert!(full
            .with_scatter(ScatterRule::new(ScatterKind::Pebble).on_layer(0))
            .is_err());

        // Reject out-of-range layer, empty mask, bad spacing, bad scale, bad reach, bad altitude, NaN.
        assert!(base
            .clone()
            .with_scatter(ScatterRule::new(ScatterKind::Pebble).on_layer(3))
            .is_err());
        assert!(base
            .clone()
            .with_scatter(ScatterRule::new(ScatterKind::Pebble).on_layers(&[0, MAX_GROUND_LAYERS]))
            .is_err());
        assert!(base
            .clone()
            .with_scatter(ScatterRule::new(ScatterKind::Pebble).layer_mask(0))
            .is_err());
        assert!(base
            .clone()
            .with_scatter(ScatterRule::new(ScatterKind::Pebble).spacing(0.05))
            .is_err());
        assert!(base
            .clone()
            .with_scatter(ScatterRule::new(ScatterKind::Pebble).scale(1.5, 1.0))
            .is_err());
        assert!(base
            .clone()
            .with_scatter(ScatterRule::new(ScatterKind::Pebble).reach(200.0))
            .is_err());
        assert!(base
            .clone()
            .with_scatter(ScatterRule::new(ScatterKind::Pebble).altitude(10.0, 5.0))
            .is_err());
        assert!(base
            .clone()
            .with_scatter(ScatterRule::new(ScatterKind::Pebble).within((5.0, 0.0), (0.0, 5.0)))
            .is_err());
        assert!(base
            .clone()
            .with_scatter(ScatterRule::new(ScatterKind::Pebble).density(f32::NAN))
            .is_err());
        assert!(base
            .clone()
            .with_scatter(ScatterRule::new(ScatterKind::Pebble).roughness(0.01))
            .is_err());
        assert!(base
            .with_scatter(ScatterRule::new(ScatterKind::Pebble).clump(0.0, 0.5))
            .is_err());
    }
}
