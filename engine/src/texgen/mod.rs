//! PBR textures for walls, roofs, floors and ground.
//!
//! What a town is built of (plaster, stone, oak, thatch, tiles, hides, iron:
//! see `assets/surfaces`) comes from lifelike pictures that ship with the
//! engine; the rest is computed, ported from AssetGenerator's texgen package.
//!
//! Five families of seamless, deterministic layers:
//! [`NaturalLayer`] (open country: grass, rock, snow, mud...),
//! [`GroundLayer`] (towns: asphalt, paving, cobbles, lawn...),
//! [`FacadeLayer`] (walls: brick, stone, plaster, concrete, glass, timber...),
//! [`RoofLayer`] (tar, tiles, slate, zinc, shingles...) and
//! [`MedievalLayer`] (rubble, oak, thatch, leaded glass, flagstones...).
//!
//! A [`TextureLayer`] holds albedo, a tangent-space normal map and
//! occlusion-roughness, ready for a [`Mesh`]:
//! [`TextureLayer::apply_triplanar`] for procedural meshes without UVs
//! (rocks, cliffs, shattered pieces), [`TextureLayer::apply_uv`] for meshes
//! whose UVs count tiles.
//!
//! ```no_run
//! use engine::texgen::{layer, FacadeLayer, NaturalLayer};
//! # fn demo(rock: &mut engine::Mesh, wall: &mut engine::Mesh) -> engine::EngineResult<()> {
//! layer(NaturalLayer::RockFace).apply_triplanar(rock)?;
//! layer(FacadeLayer::BrickRed).apply_triplanar(wall)?;
//! # Ok(()) }
//! ```
//!
//! A set made elsewhere (photographs, an image model, a paint program) loads
//! with [`TextureLayer::load`]: a folder holding `albedo.png`, `normal.png`
//! (height in alpha) and `orm.png`, the same layout the generators make.
//!
//! [`layer`] generates a layer once per process (at [`TEX_SIZE`]) and shares
//! it; `generate(size)` on any layer makes one at another size. Walls and
//! roofs use +v as up (up the slope on a roof): triplanar projection keeps
//! that the right way round on a mesh's vertical faces.

mod core;
mod facade;
mod ground;
mod layout;
mod masonry;
mod medieval;
mod natural;
mod paint;
mod pictured;
mod roof;

use crate::fast_map::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::error::{EngineError, EngineResult};
use crate::mesh::{AlbedoMap, MapBytes, MaterialMaps, Mesh};
use core::{finish, Finish, Tex};

/// Default layer size in pixels.
pub const TEX_SIZE: u32 = 512;

/// One generated texture set.
#[derive(Clone, Debug, engine_shelf::Keep)]
pub struct TextureLayer {
    pub size: u32,
    /// Metres one tile covers.
    pub tile_metres: f32,
    /// sRGB albedo, opaque, rows top-down (image convention). The three
    /// maps' bytes are shared with every mesh the layer textures
    /// ([`MapBytes`]: a town's thousand pieces hold one copy, not a
    /// thousand); make them from a `Vec<u8>` with `.into()`.
    pub albedo: MapBytes,
    /// Tangent-space normal (rgb, +y up the image, glTF convention) and
    /// relief height (a, 0 deepest).
    pub normal: MapBytes,
    /// Occlusion (r) and roughness (g), linear; metallic (b) is 0.
    pub orm: MapBytes,
    /// How strongly the normal map is applied by default.
    pub normal_scale: f32,
}

impl TextureLayer {
    /// Load a texture set from a folder: `albedo.png` (sRGB), `normal.png`
    /// (tangent-space normal, +y up the image, relief height in alpha with
    /// 0 deepest; opaque alpha means flat) and `orm.png` (occlusion r,
    /// roughness g). All three must be square and the same size, and seamless
    /// if they are to tile. `tile_metres` is how many metres one tile covers.
    pub fn load(dir: impl AsRef<std::path::Path>, tile_metres: f32) -> EngineResult<Self> {
        let dir = dir.as_ref();
        let read = |name: &str| crate::texture::load_rgba8_png(dir.join(name));
        let (w, h, albedo) = read("albedo.png")?;
        let (nw, nh, normal) = read("normal.png")?;
        let (ow, oh, orm) = read("orm.png")?;
        if w != h || (nw, nh) != (w, h) || (ow, oh) != (w, h) {
            return Err(EngineError::InvalidValue(format!(
                "texture set {}: albedo {w}x{h}, normal {nw}x{nh} and orm {ow}x{oh} must be square and the same size",
                dir.display()
            )));
        }
        if !(tile_metres.is_finite() && tile_metres > 0.0) {
            return Err(EngineError::InvalidValue(format!(
                "texture set {}: tile_metres must be above 0, got {tile_metres}",
                dir.display()
            )));
        }
        Ok(Self {
            size: w,
            tile_metres,
            albedo: albedo.into(),
            normal: normal.into(),
            orm: orm.into(),
            normal_scale: 1.0,
        })
    }

    /// Reduce the pixel density of the whole set on a loading worker.
    /// The same area in metres still repeats. All three maps stay aligned,
    /// and are packed in RAM ([`crate::mesh::MapBytes::pack`]) at any size.
    pub fn limit_texture_size(&mut self, max_side: u32) {
        use crate::render::material::{limit_map, MapKind};
        let size = self.size;
        for (bytes, kind) in [
            (&mut self.albedo, MapKind::Color),
            (&mut self.normal, MapKind::Normal),
            (&mut self.orm, MapKind::Data),
        ] {
            let mut map = AlbedoMap {
                width: size,
                height: size,
                rgba: bytes.clone(),
            };
            limit_map(&mut map, kind, max_side);
            *bytes = map.rgba;
            bytes.pack();
            self.size = map.width;
        }
    }

    /// One of the layer's maps, sharing its bytes.
    fn map(&self, rgba: &MapBytes) -> AlbedoMap {
        AlbedoMap {
            width: self.size,
            height: self.size,
            rgba: rgba.clone(),
        }
    }

    /// The normal and occlusion-roughness maps, projected triplanar with
    /// one tile per [`Self::tile_metres`].
    pub fn material_maps(&self) -> MaterialMaps {
        MaterialMaps {
            normal: Some(self.map(&self.normal)),
            orm: Some(self.map(&self.orm)),
            normal_scale: self.normal_scale,
            roughness: 1.0,
            triplanar: self.tile_metres,
            relief: TEXGEN_RELIEF_METRES,
            ..MaterialMaps::default()
        }
    }

    /// Texture `mesh` by projecting the layer along its axes (no UVs
    /// needed). Vertex colours still tint it (tintable layers such as
    /// plaster are near white for that); roughness comes from the map
    /// times the mesh's [`crate::mesh::SurfaceMaterial`] roughness.
    pub fn apply_triplanar(&self, mesh: &mut Mesh) -> EngineResult<()> {
        self.apply_scaled(mesh, self.tile_metres)
    }

    /// Like [`Self::apply_triplanar`] with a different tile size (metres).
    pub fn apply_scaled(&self, mesh: &mut Mesh, tile_metres: f32) -> EngineResult<()> {
        mesh.set_albedo_map(self.map(&self.albedo))?;
        mesh.set_material_maps(MaterialMaps {
            triplanar: tile_metres.max(1e-3),
            ..self.material_maps()
        })
    }

    /// Texture `mesh` through its own UVs (one UV unit = one tile).
    pub fn apply_uv(&self, mesh: &mut Mesh) -> EngineResult<()> {
        mesh.set_albedo_map(self.map(&self.albedo))?;
        mesh.set_material_maps(MaterialMaps {
            triplanar: 0.0,
            ..self.material_maps()
        })
    }
}

type Gen = fn(&mut Tex);

/// Where a layer comes from.
enum Source {
    /// Computed.
    Made(Gen, Finish),
    /// A lifelike set that ships with the engine (`assets/surfaces`).
    Picture(pictured::Set),
}

fn made(gen: Gen, normal: f32, ao_k: f32, ao_r: [f32; 2]) -> Source {
    Source::Made(gen, Finish { normal, ao_k, ao_r })
}

macro_rules! picture {
    ($name:literal) => {
        Source::Picture(pictured::Set {
            name: $name,
            albedo: include_bytes!(concat!("../../assets/surfaces/", $name, "/albedo.jpg")),
            normal: include_bytes!(concat!("../../assets/surfaces/", $name, "/normal.jpg")),
            detail: include_bytes!(concat!("../../assets/surfaces/", $name, "/detail.jpg")),
        })
    };
}

macro_rules! layers {
    ($(#[$edoc:meta])* $enum:ident {
        $($(#[$doc:meta])* $name:ident = ($label:literal, $w:expr, $source:expr)),* $(,)?
    }) => {
        $(#[$edoc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum $enum {
            $($(#[$doc])* $name,)*
        }

        impl $enum {
            pub const ALL: &'static [$enum] = &[$($enum::$name,)*];

            pub fn name(self) -> &'static str {
                match self { $($enum::$name => $label,)* }
            }

            /// Metres one tile covers.
            pub fn tile_metres(self) -> f32 {
                match self { $($enum::$name => $w,)* }
            }

            /// The layer at `size` × `size` pixels (at least 16).
            pub fn generate(self, size: u32) -> TextureLayer {
                let source = match self {
                    $($enum::$name => $source,)*
                };
                match source {
                    Source::Made(gen, fin) => build(gen, fin, self.tile_metres(), size),
                    Source::Picture(set) => set.layer(self.tile_metres(), size),
                }
            }
        }

        impl From<$enum> for Layer {
            fn from(l: $enum) -> Self {
                Layer::$enum(l)
            }
        }
    };
}

layers! {
    /// Ground of open country.
    NaturalLayer {
        /// Long meadow grass with tufts, dry patches and flowers.
        WildGrass = ("wild grass", 3.0, made(natural::wild_grass, 0.4, 25.0, [0.01, 0.05])),
        /// Soil, fallen leaves, twigs and moss.
        ForestFloor = ("forest floor", 3.0, made(natural::forest_floor, 0.8, 40.0, [0.01, 0.05])),
        /// Weathered grey rock in facets, fissures and lichen.
        RockFace = ("rock face", 4.0, picture!("rock_face")),
        /// Warm sandstone in thin banded beds.
        CliffStrata = ("cliff strata", 6.0, made(natural::cliff_strata, 1.0, 20.0, [0.02, 0.12])),
        /// Angular stones over grit.
        Scree = ("scree", 2.0, made(natural::scree, 1.0, 50.0, [0.01, 0.04])),
        /// Wind-rippled snow.
        Snow = ("snow", 4.0, made(natural::snow, 0.6, 10.0, [0.03, 0.12])),
        /// Rippled sand, damp in patches.
        Sand = ("sand", 3.0, made(natural::sand, 0.7, 20.0, [0.01, 0.05])),
        /// Wet earth with puddles.
        Mud = ("mud", 3.0, made(natural::mud, 0.8, 30.0, [0.01, 0.05])),
        /// Moor heather over peat.
        Heather = ("heather", 3.0, made(natural::heather, 0.8, 40.0, [0.01, 0.05])),
        /// Badland clay, cracked and crazed.
        Clay = ("clay", 3.0, made(natural::clay, 0.8, 20.0, [0.01, 0.05])),
        /// Limestone pavement with mossy joints.
        Limestone = ("limestone", 4.0, made(natural::limestone, 1.0, 30.0, [0.02, 0.08])),
        /// Short downland turf with chalk showing through.
        ChalkTurf = ("chalk turf", 2.0, made(natural::chalk_turf, 0.5, 25.0, [0.01, 0.04])),
        /// River gravel with grass in drifts.
        Gravel = ("gravel", 2.0, made(natural::gravel, 1.0, 50.0, [0.01, 0.04])),
        /// Dust without weather: small craters, clods and grit.
        MoonDust = ("moon dust", 3.0, made(natural::moon_dust, 1.0, 30.0, [0.015, 0.08])),
        /// Black lava clinker, rust and ash.
        Basalt = ("basalt", 3.0, made(natural::basalt, 1.0, 40.0, [0.01, 0.06])),
    }
}

layers! {
    /// Town ground: roads, pavements, squares, paths and quays.
    GroundLayer {
        /// Road asphalt with cracks and sealed tar snakes.
        RoadAsphalt = ("road asphalt", 4.0, made(ground::road_asphalt, 1.0, 60.0, [0.01, 0.04])),
        /// Concrete pavement slabs.
        Paving = ("paving", 3.0, made(ground::paving, 1.0, 50.0, [0.008, 0.03])),
        /// Granite curb stones.
        Curb = ("curb", 3.0, made(ground::curb, 1.0, 50.0, [0.008, 0.03])),
        /// Mown lawn with clover.
        Lawn = ("lawn", 3.0, made(ground::grass, 0.35, 25.0, [0.01, 0.04])),
        /// Pale stone slabs of a square.
        PlazaStone = ("plaza stone", 4.0, made(ground::plaza_stone, 1.0, 50.0, [0.008, 0.03])),
        /// Granite setts laid in arcs.
        Cobble = ("cobble", 2.0, made(ground::cobble, 1.0, 40.0, [0.006, 0.025])),
        /// Fine gravel path.
        GravelPath = ("gravel path", 2.0, made(ground::gravel_path, 0.8, 70.0, [0.005, 0.02])),
        /// Seaside promenade slabs.
        Promenade = ("promenade", 4.0, made(ground::promenade, 1.0, 50.0, [0.008, 0.03])),
        /// Worn, oily car-park asphalt.
        LightAsphalt = ("light asphalt", 4.0, made(ground::light_asphalt, 1.0, 60.0, [0.01, 0.04])),
        /// White road marking, worn.
        RoadPaintWhite = ("road paint white", 2.0, made(ground::road_paint_white, 1.0, 60.0, [0.008, 0.03])),
        /// Yellow road marking, worn.
        RoadPaintYellow = ("road paint yellow", 2.0, made(ground::road_paint_yellow, 1.0, 60.0, [0.008, 0.03])),
        /// Packed dirt, damp in patches.
        Dirt = ("dirt", 3.0, made(ground::dirt, 0.8, 50.0, [0.01, 0.04])),
        /// Quay wall blocks, wet and green at the waterline (the bottom).
        QuayWall = ("quay wall", 4.0, made(ground::quay_wall, 1.0, 25.0, [0.015, 0.06])),
    }
}

layers! {
    /// Building walls. +v is up the wall.
    FacadeLayer {
        /// Red brick, running bond.
        BrickRed = ("brick red", 2.25, made(facade::brick_red, 1.0, 60.0, [0.008, 0.03])),
        /// Purple-brown brick, Flemish bond.
        BrickBrown = ("brick brown", 2.7, made(facade::brick_brown, 1.0, 60.0, [0.008, 0.03])),
        /// Yellow London stock brick.
        BrickYellow = ("brick yellow", 2.25, made(facade::brick_yellow, 1.0, 60.0, [0.008, 0.03])),
        /// Brownstone ashlar.
        Brownstone = ("brownstone", 2.4, made(facade::brownstone, 1.0, 50.0, [0.01, 0.04])),
        /// Pale limestone ashlar.
        Limestone = ("limestone", 3.0, picture!("ashlar")),
        /// Eroded sandstone ashlar.
        Sandstone = ("sandstone", 2.4, made(facade::sandstone, 1.0, 50.0, [0.01, 0.04])),
        /// Trowelled plaster (near white: tint it with vertex colour).
        Plaster = ("plaster", 3.0, picture!("plaster")),
        /// Knock-down stucco (near white: tint it).
        Stucco = ("stucco", 2.0, made(facade::stucco, 1.0, 120.0, [0.006, 0.02])),
        /// Board-formed concrete with tie holes.
        Concrete = ("concrete", 2.4, made(facade::concrete, 1.0, 50.0, [0.008, 0.03])),
        /// Precast exposed-aggregate panels.
        ConcretePanel = ("concrete panel", 3.0, made(facade::concrete_panel, 1.0, 40.0, [0.01, 0.04])),
        /// Glass curtain wall with mullions.
        GlassCurtain = ("glass curtain", 3.9, made(facade::glass_curtain, 0.6, 20.0, [0.02, 0.06])),
        /// Box-rib metal cladding.
        MetalPanel = ("metal panel", 2.0, made(facade::metal_panel, 1.0, 25.0, [0.01, 0.04])),
        /// Half-timbering with white infill.
        Timber = ("timber", 2.4, made(facade::timber, 1.0, 50.0, [0.01, 0.04])),
        /// Polished granite slabs.
        Granite = ("granite", 3.0, picture!("basalt")),
        /// Polished cream marble slabs with golden-grey veins (floors).
        Marble = ("marble", 2.4, made(facade::marble, 1.0, 50.0, [0.003, 0.012])),
        /// Painted clapboard siding (near white: tint it).
        WoodSiding = ("wood siding", 2.4, made(facade::wood_siding, 1.0, 60.0, [0.01, 0.03])),
        /// White paint flaking off brick.
        BrickWhite = ("brick white", 2.25, made(facade::brick_white, 1.0, 60.0, [0.008, 0.03])),
    }
}

layers! {
    /// Roofs. +v is up the slope: with triplanar mapping, model a roof
    /// plane so its own +z runs up the slope (or use [`TextureLayer::apply_uv`]).
    RoofLayer {
        /// Flat bitumen membrane.
        Tar = ("tar", 4.0, made(roof::tar, 1.0, 40.0, [0.01, 0.05])),
        /// Terracotta pantiles.
        ClayTile = ("clay tile", 3.6, picture!("clay_tile")),
        /// Natural slate.
        Slate = ("slate", 2.4, picture!("slate")),
        /// Standing-seam zinc.
        Zinc = ("zinc", 3.0, made(roof::zinc, 1.0, 30.0, [0.01, 0.04])),
        /// Three-tab asphalt shingles.
        AsphaltShingle = ("asphalt shingle", 2.0, made(roof::asphalt_shingle, 1.0, 80.0, [0.006, 0.02])),
        /// Corrugated galvanised steel with rust.
        Corrugated = ("corrugated", 2.0, made(roof::corrugated, 1.0, 20.0, [0.01, 0.04])),
        /// Pebble ballast on a flat roof.
        GravelRoof = ("gravel roof", 2.0, made(roof::gravel_roof, 1.0, 60.0, [0.006, 0.02])),
        /// Sedum green roof.
        GreenRoof = ("green roof", 2.0, made(roof::green_roof, 0.7, 50.0, [0.008, 0.03])),
    }
}

layers! {
    /// Medieval towns and cellars.
    MedievalLayer {
        /// Rubble walling in rough courses.
        Rubble = ("rubble", 2.4, picture!("rubble")),
        /// Old adzed oak (grain along u).
        Oak = ("oak", 1.6, picture!("oak")),
        /// Straw thatch.
        Thatch = ("thatch", 2.4, picture!("thatch")),
        /// Split wooden shingles.
        Shingle = ("shingle", 2.0, picture!("shingle")),
        /// Leaded diamond-pane glass.
        Leaded = ("leaded", 0.88, made(medieval::leaded, 0.6, 10.0, [0.003, 0.01])),
        /// Rounded field-stone cobbles.
        Cobbles = ("cobbles", 2.1, made(medieval::cobbles, 1.0, 50.0, [0.006, 0.025])),
        /// Worn flagstones.
        Flagstone = ("flagstone", 2.4, picture!("flagstone")),
        /// Old hand-made brick with salt bloom.
        Brick = ("brick", 1.8, picture!("brick")),
        /// Floorboards.
        Boards = ("boards", 1.4, picture!("boards")),
        /// Limewashed rubble, flaking and damp.
        Limewash = ("limewash", 2.4, picture!("limewash")),
        /// Stitched hides, tanned and raw (tents, banners, shields).
        Hide = ("hide", 2.4, picture!("hide")),
        /// Dark wrought iron, rusting (cages, chains, bands).
        Iron = ("iron", 1.2, picture!("iron")),
        Blockwork = ("blockwork", 4.8, picture!("blockwork")),
        /// Heavy woven canvas (near white: tint it with vertex colour).
        Canvas = ("canvas", 0.6, picture!("canvas")),
        /// Willow wickerwork, its rods along u.
        Wicker = ("wicker", 0.5, picture!("wicker")),
    }
}

/// Any texgen layer; every family converts into it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Layer {
    NaturalLayer(NaturalLayer),
    GroundLayer(GroundLayer),
    FacadeLayer(FacadeLayer),
    RoofLayer(RoofLayer),
    MedievalLayer(MedievalLayer),
}

impl Layer {
    pub fn generate(self, size: u32) -> TextureLayer {
        match self {
            Layer::NaturalLayer(l) => l.generate(size),
            Layer::GroundLayer(l) => l.generate(size),
            Layer::FacadeLayer(l) => l.generate(size),
            Layer::RoofLayer(l) => l.generate(size),
            Layer::MedievalLayer(l) => l.generate(size),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Layer::NaturalLayer(l) => l.name(),
            Layer::GroundLayer(l) => l.name(),
            Layer::FacadeLayer(l) => l.name(),
            Layer::RoofLayer(l) => l.name(),
            Layer::MedievalLayer(l) => l.name(),
        }
    }

    /// Every layer of every family.
    pub fn all() -> Vec<Layer> {
        let mut v: Vec<Layer> = Vec::new();
        v.extend(NaturalLayer::ALL.iter().map(|l| Layer::from(*l)));
        v.extend(GroundLayer::ALL.iter().map(|l| Layer::from(*l)));
        v.extend(FacadeLayer::ALL.iter().map(|l| Layer::from(*l)));
        v.extend(RoofLayer::ALL.iter().map(|l| Layer::from(*l)));
        v.extend(MedievalLayer::ALL.iter().map(|l| Layer::from(*l)));
        v
    }
}

/// How deep a layer's relief cuts in ([`MaterialMaps::relief`]): enough for
/// mortar joints and the gaps between flagstones to sink in.
pub const TEXGEN_RELIEF_METRES: f32 = 0.025;

/// The layer at [`TEX_SIZE`], generated on first use and shared after.
/// Threads asking for a layer that is still being made wait for it instead
/// of making it again.
pub fn layer(layer: impl Into<Layer>) -> Arc<TextureLayer> {
    type Slot = Arc<OnceLock<Arc<TextureLayer>>>;
    static CACHE: OnceLock<Mutex<HashMap<Layer, Slot>>> = OnceLock::new();
    let key = layer.into();
    let slot = CACHE
        .get_or_init(|| Mutex::new(HashMap::default()))
        .lock()
        .expect("texgen cache")
        .entry(key)
        .or_default()
        .clone();
    slot.get_or_init(|| {
        let mut made = key.generate(TEX_SIZE);
        // It stays for the whole program: no more of it than it takes.
        for map in [&mut made.albedo, &mut made.normal, &mut made.orm] {
            map.pack();
        }
        Arc::new(made)
    })
    .clone()
}

/// Start generating `layers` on the background threads and return at once;
/// later [`layer`] calls pick up the results (or wait for the ones still
/// running).
pub fn prepare_in_background(layers: &[Layer]) {
    let todo = layers.to_vec();
    let _ = crate::parallel::spawn_background("texgen-prepare", move || {
        use rayon::prelude::*;
        crate::parallel::on_background_threads(|| {
            todo.par_iter().for_each(|l| {
                layer(*l);
            });
        })
    });
}

/// Generate `layers` on all cores now, so later [`layer`] calls return at
/// once (handy behind a loading screen).
pub fn prepare(layers: &[Layer]) {
    let todo: Vec<Layer> = layers.to_vec();
    let threads = crate::platform::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(todo.len().max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    crate::platform::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(l) = todo.get(i) else { break };
                layer(*l);
            });
        }
    });
}

/// The natural layer at [`TEX_SIZE`], shared (same as [`layer`]).
pub fn natural_layer(l: NaturalLayer) -> Arc<TextureLayer> {
    layer(l)
}

fn build(gen: Gen, fin: Finish, tile_metres: f32, size: u32) -> TextureLayer {
    let size = size.max(16);
    let s = size as usize;
    let mut t = Tex::new(s, tile_metres);
    gen(&mut t);
    let packed = finish(&t, fin);
    // Flip rows to the image convention (row 0 at the top).
    let mut albedo = vec![0u8; s * s * 4];
    let mut normal = vec![0u8; s * s * 4];
    let mut orm = vec![0u8; s * s * 4];
    for j in 0..s {
        let src = (s - 1 - j) * s;
        for i in 0..s {
            let (a, b) = ((src + i) * 4, (j * s + i) * 4);
            albedo[b..b + 3].copy_from_slice(&packed.albedo[a..a + 3]);
            albedo[b + 3] = 255;
            // Tilt at most 60 degrees: the steep sides of tiny bumps (a
            // flower over grass) otherwise catch the sun as fireflies.
            let mut nx = packed.normal[a] as f32 / 127.5 - 1.0;
            let mut ny = packed.normal[a + 1] as f32 / 127.5 - 1.0;
            let xy = (nx * nx + ny * ny).sqrt();
            const MAX_XY: f32 = 0.866;
            if xy > MAX_XY {
                nx *= MAX_XY / xy;
                ny *= MAX_XY / xy;
            }
            let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
            let q = |c: f32| ((c * 0.5 + 0.5) * 255.0).round() as u8;
            normal[b] = q(nx);
            normal[b + 1] = q(ny);
            normal[b + 2] = q(nz);
            normal[b + 3] = packed.normal[a + 2];
            orm[b] = packed.normal[a + 3];
            orm[b + 1] = packed.albedo[a + 3];
            orm[b + 2] = 0;
            orm[b + 3] = 255;
        }
    }
    TextureLayer {
        size,
        tile_metres,
        albedo: albedo.into(),
        normal: normal.into(),
        orm: orm.into(),
        normal_scale: 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Albedo difference across the wrap seam and between interior neighbours.
    fn seam(a: &[u8], n: usize) -> (u32, u32) {
        let (mut wrap, mut inner) = (0u32, 0u32);
        let d = |x: u8, y: u8| (x as i32 - y as i32).unsigned_abs();
        for i in 0..n {
            for c in 0..3 {
                wrap += d(a[(i * n + n - 1) * 4 + c], a[(i * n) * 4 + c]);
                wrap += d(a[((n - 1) * n + i) * 4 + c], a[i * 4 + c]);
                inner += d(a[(i * n + n / 2) * 4 + c], a[(i * n + n / 2 - 1) * 4 + c]);
                inner += d(
                    a[((n / 2) * n + i) * 4 + c],
                    a[((n / 2 - 1) * n + i) * 4 + c],
                );
            }
        }
        (wrap, inner)
    }

    /// Marble has zero bedding; the stone generator once turned that into
    /// a zero noise wavelength and overflowed (issue 476).
    #[test]
    fn unbedded_marble_generates_the_same_twice() {
        const N: usize = 32;
        let a = FacadeLayer::Marble.generate(N as u32);
        let b = FacadeLayer::Marble.generate(N as u32);
        assert_eq!(a.albedo.len(), N * N * 4);
        assert_eq!(a.albedo, b.albedo);
        assert_eq!(a.normal, b.normal);
    }

    #[test]
    #[ignore = "full"]
    fn every_layer_tiles_varies_and_repeats() {
        const N: usize = 64;
        let mut seams = Vec::new();
        for layer in Layer::all() {
            let a = layer.generate(N as u32);
            let b = layer.generate(N as u32);
            assert_eq!(a.albedo.len(), N * N * 4);
            assert_eq!(a.albedo, b.albedo, "{layer:?} deterministic");
            assert_eq!(a.normal, b.normal);
            let (wrap, inner) = seam(&a.albedo, N);
            // Mullions, panel joints and tile courses lie on the tile edge by design.
            let edge_lines = matches!(
                layer,
                Layer::FacadeLayer(FacadeLayer::GlassCurtain | FacadeLayer::ConcretePanel)
                    | Layer::RoofLayer(RoofLayer::ClayTile)
            );
            if !edge_lines && wrap >= inner * 5 / 2 + N as u32 {
                seams.push(format!("{layer:?} seam {wrap} vs {inner}"));
            }
            let g = a.albedo.chunks(4).map(|p| p[1]);
            let (lo, hi) = g.fold((255, 0), |(lo, hi), v| (lo.min(v), hi.max(v)));
            assert!(hi - lo > 10, "{layer:?} has visible variation");
            assert!(a.albedo.chunks(4).all(|p| p[3] == 255), "opaque");
        }
        assert!(seams.is_empty(), "{seams:#?}");
    }

    #[test]
    fn layers_become_triplanar_material_maps() {
        let layer = NaturalLayer::Snow.generate(32);
        let mut mesh = Mesh::new();
        layer.apply_triplanar(&mut mesh).expect("applies");
        let maps = mesh.material_maps().expect("maps");
        assert_eq!(maps.triplanar, 4.0);
        assert!(maps.normal.is_some() && maps.orm.is_some());
        assert!(mesh.albedo().is_some());
    }

    /// Every mesh a layer textures shares the layer's bytes. Copied per
    /// mesh, a town's thousand pieces held 3 GB of the same few textures.
    #[test]
    fn meshes_share_their_layers_maps() {
        let layer = TextureLayer {
            size: 4,
            tile_metres: 2.0,
            albedo: vec![255; 64].into(),
            normal: vec![128; 64].into(),
            orm: vec![200; 64].into(),
            normal_scale: 1.0,
        };
        let (mut a, mut b) = (Mesh::new(), Mesh::new());
        layer.apply_uv(&mut a).expect("applies");
        layer.apply_triplanar(&mut b).expect("applies");
        let rgba = |m: &Mesh| m.albedo().expect("albedo").rgba.clone();
        assert!(rgba(&a).shares_with(&rgba(&b)) && rgba(&a).shares_with(&layer.albedo));
        let maps = |m: &Mesh| m.material_maps().expect("maps").clone();
        let normal = |m: &Mesh| maps(m).normal.expect("normal").rgba;
        let orm = |m: &Mesh| maps(m).orm.expect("orm").rgba;
        assert!(normal(&a).shares_with(&normal(&b)) && orm(&a).shares_with(&layer.orm));
        b.limit_texture_size(2);
        assert_eq!(rgba(&a).len(), 64);
        assert_eq!(rgba(&b).len(), 16);
        assert_eq!(maps(&b).triplanar, 2.0);
        let mut smaller = layer.clone();
        smaller.limit_texture_size(2);
        assert_eq!(smaller.size, 2);
        assert_eq!(smaller.tile_metres, layer.tile_metres);
        assert_eq!(smaller.albedo, rgba(&b));
        assert_eq!(smaller.normal, normal(&b));
        assert_eq!(smaller.orm, orm(&b));
    }

    #[test]
    #[ignore = "full"]
    fn a_texture_set_loads_from_a_folder_and_refuses_mismatched_sizes() {
        let dir = std::env::temp_dir().join(format!("engine-texset-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let save = |name: &str, n: u32, px: [u8; 4]| {
            image::RgbaImage::from_pixel(n, n, image::Rgba(px))
                .save(dir.join(name))
                .unwrap();
        };
        save("albedo.png", 8, [120, 110, 100, 255]);
        save("normal.png", 8, [128, 128, 255, 255]);
        save("orm.png", 8, [255, 200, 0, 255]);
        let set = TextureLayer::load(&dir, 2.5).unwrap();
        assert_eq!((set.size, set.tile_metres), (8, 2.5));
        assert_eq!(&set.orm[..4], &[255, 200, 0, 255]);
        let mut mesh = Mesh::box_at(
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            crate::color::rgb(200, 200, 200),
        )
        .unwrap();
        set.apply_triplanar(&mut mesh).unwrap();
        assert!(TextureLayer::load(&dir, 0.0).is_err());
        save("orm.png", 4, [255, 200, 0, 255]);
        assert!(TextureLayer::load(&dir, 2.5).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
