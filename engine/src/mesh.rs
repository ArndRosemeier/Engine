use crate::color::Color;
use crate::error::{EngineError, EngineResult};
use crate::place::ensure_finite3;
use crate::shared::Shared;
use engine_shelf::{Damaged, In, Keep, Out};
use glam::{Vec3, Vec4};

/// Opaque index into [`Mesh`] points.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, engine_shelf::Keep)]
pub struct PointId(u32);

impl PointId {
    pub fn index(self) -> u32 {
        self.0
    }

    /// Test-only constructor for out-of-range ids.
    #[cfg(test)]
    pub(crate) fn peek(id: u32) -> Self {
        Self(id)
    }
}

/// Baked RGBA8 albedo sampled in the fragment shader.
#[derive(Clone, Debug, engine_shelf::Keep)]
pub struct AlbedoMap {
    pub width: u32,
    pub height: u32,
    pub rgba: MapBytes,
}

/// The texels of a map, shared by its copies: cloning a map (a garment's
/// texture on every character that wears it) shares the bytes instead of
/// copying megabytes, and writing to a shared copy copies it first (so a
/// change never shows through another map). Reads like a `[u8]`; make one
/// from a `Vec<u8>` with `.into()`.
///
/// Once uploaded, the texels are hardly read again. [`Self::pack`] keeps
/// them compressed (without loss) and shares them with every other map of
/// the same texels; reading a packed map like a slice unpacks it for good,
/// [`Self::texels`] only for the reader.
#[derive(Clone, Default)]
pub struct MapBytes(std::sync::Arc<MapData>);

/// Mutate only via MapBytes::deref_mut to invalidate the caches.
/// A map's bytes with their hash, worked out once and kept: megabytes are
/// read through only the first time a renderer asks (a town's people share
/// their maps, and each new one asked again).
#[derive(Default)]
pub(crate) struct MapData {
    len: usize,
    /// The texels; unset while they are only in `packed`.
    bytes: std::sync::OnceLock<Vec<u8>>,
    packed: Option<crate::spill::Spilled>,
    /// What [`MapBytes::pack`] made of these texels (`None`: not worth it),
    /// so the clones of one map (a stone on every wall) pack it only once.
    twin: std::sync::OnceLock<Option<std::sync::Arc<MapData>>>,
    hash: std::sync::OnceLock<u64>,
    alpha: std::sync::OnceLock<TexelAlpha>,
    /// Unpacked ahead of an upload (see [`WarmMaps`]).
    warm: std::sync::Mutex<Option<Vec<u8>>>,
}

impl MapData {
    fn raw(bytes: Vec<u8>) -> Self {
        Self {
            len: bytes.len(),
            bytes: bytes.into(),
            ..Self::default()
        }
    }

    pub(crate) fn packed(of: &MapBytes, packed: crate::spill::Spilled) -> Self {
        Self {
            len: of.len(),
            packed: Some(packed),
            hash: of.content_hash().into(),
            alpha: of.texel_alpha().into(),
            ..Self::default()
        }
    }

    /// Whether these are its packed bytes.
    pub(crate) fn packed_as(&self, packed: &[u8]) -> bool {
        (self.packed.as_ref()).is_some_and(|p| p.len() == packed.len() && *p.read() == *packed)
    }

    pub(crate) fn texels(&self) -> std::borrow::Cow<'_, [u8]> {
        match (self.bytes.get(), &self.packed) {
            (Some(bytes), _) => bytes.as_slice().into(),
            (None, Some(packed)) => crate::texel_pack::unpack(&packed.read(), self.len).into(),
            (None, None) => (&[][..]).into(),
        }
    }
}

/// Shared again by all who shared it, and still packed: as it is packed in
/// memory, with what was found out about its texels.
impl Keep for MapBytes {
    fn put(&self, out: &mut Out) {
        out.shared(std::sync::Arc::as_ptr(&self.0), |out| {
            self.len().put(out);
            self.content_hash().put(out);
            self.texel_alpha().put(out);
            let packed = self.0.packed.as_ref();
            packed.is_some().put(out);
            let bytes = packed.map_or_else(|| self.texels(), |p| p.read());
            u8::put_list(&bytes, out);
        });
    }

    fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
        let data = from.shared(|from| {
            let len = usize::take(from)?;
            let (hash, alpha) = (u64::take(from)?, TexelAlpha::take(from)?);
            let packed = bool::take(from)?;
            let bytes = u8::take_list(from)?;
            if !packed {
                return Ok(std::sync::Arc::new(MapData {
                    hash: hash.into(),
                    alpha: alpha.into(),
                    ..MapData::raw(bytes)
                }));
            }
            Ok(crate::texel_pack::adopt(
                bytes,
                |packed| MapData {
                    len,
                    packed: Some(packed),
                    hash: hash.into(),
                    alpha: alpha.into(),
                    ..MapData::default()
                },
                (hash, len),
            ))
        })?;
        Ok(Self(data))
    }
}

#[cfg(test)]
impl MapData {
    pub(crate) fn twin_ready(&self) -> bool {
        self.twin.get().is_some()
    }
}

impl Clone for MapData {
    /// A copy to write to: its hash is worked out afresh.
    fn clone(&self) -> Self {
        Self::raw(self.texels().into_owned())
    }
}

impl PartialEq for MapBytes {
    fn eq(&self, other: &Self) -> bool {
        self.shares(other) || (self.len() == other.len() && self.texels() == other.texels())
    }
}

impl Eq for MapBytes {}

/// One classification for the shadow cutout and the solid depth prepass.
#[derive(Clone, Copy, Debug, Default, engine_shelf::Keep)]
pub(crate) struct TexelAlpha {
    pub cutout: bool,
    pub non_opaque: bool,
}

impl TexelAlpha {
    pub(crate) fn of(bytes: &[u8]) -> Self {
        let mut flags = Self::default();
        for p in bytes.chunks_exact(4) {
            // Shadow clips below half. Solid depth also rejects partial alpha.
            if p[3] < 255 {
                flags.non_opaque = true;
                if p[3] < 128 {
                    flags.cutout = true;
                    break;
                }
            }
        }
        flags
    }
}

impl MapBytes {
    pub(crate) fn texel_alpha(&self) -> TexelAlpha {
        *self.0.alpha.get_or_init(|| TexelAlpha::of(&self.texels()))
    }

    #[cfg(test)]
    pub(crate) fn alpha_ready(&self) -> bool {
        self.0.alpha.get().is_some()
    }

    /// True when both hold the very same bytes in memory (one is a clone of
    /// the other and neither was written since).
    pub fn shares_with(&self, other: &MapBytes) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }

    /// The bytes as a `Vec`, copied only if another map shares them.
    pub fn into_vec(self) -> Vec<u8> {
        match std::sync::Arc::try_unwrap(self.0) {
            Ok(MapData {
                bytes, packed, len, ..
            }) => bytes.into_inner().unwrap_or_else(|| {
                packed.map_or_else(Vec::new, |p| crate::texel_pack::unpack(&p.read(), len))
            }),
            Err(shared) => shared.texels().into_owned(),
        }
    }

    /// A fast 64-bit hash of the bytes (several GB/s), to find maps with
    /// the same texels; not for security. Worked out the first time it is
    /// asked for and kept with the bytes (its copies have it too), so call
    /// it where a model is loaded or built, off the main thread, and the
    /// renderer finds it ready.
    pub fn content_hash(&self) -> u64 {
        *self
            .0
            .hash
            .get_or_init(|| crate::world::content_hash(&self.texels()))
    }

    /// How many bytes the texels are (unpacked).
    pub fn len(&self) -> usize {
        self.0.len
    }

    pub fn is_empty(&self) -> bool {
        self.0.len == 0
    }

    /// The texels for one reader: a packed map stays packed.
    pub fn texels(&self) -> std::borrow::Cow<'_, [u8]> {
        self.0.texels()
    }

    /// Unpacks a packed map ahead for the one [`Self::take_texels`] that
    /// follows (call it on another thread than that). Mutate `warm` only
    /// here and there; [`WarmMaps`] clears what nobody took.
    fn warm(&self) {
        if self.0.packed.is_some() && self.0.bytes.get().is_none() {
            let texels = self.0.texels().into_owned();
            *self.0.warm.lock().unwrap_or_else(|e| e.into_inner()) = Some(texels);
        }
    }

    fn cool(&self) -> Option<Vec<u8>> {
        (self.0.warm.lock().unwrap_or_else(|e| e.into_inner())).take()
    }

    /// [`Self::texels`] for the upload: those unpacked ahead if there are.
    pub(crate) fn take_texels(&self) -> std::borrow::Cow<'_, [u8]> {
        self.cool().map_or_else(|| self.texels(), Into::into)
    }

    #[cfg(test)]
    pub(crate) fn data(&self) -> &std::sync::Arc<MapData> {
        &self.0
    }

    /// Bytes held in RAM for the texels.
    pub fn ram_bytes(&self) -> usize {
        self.0.bytes.get().map_or(0, Vec::capacity)
            + self.0.packed.as_ref().map_or(0, |p| p.ram_bytes())
    }

    /// Keeps the texels compressed from now on, in one copy for all maps
    /// with the same ones. Call it where a map is finished, off the main
    /// thread (a few milliseconds a megabyte); [`Mesh::prepare`],
    /// [`AnimatedModel::pack`] and every `limit_texture_size` do.
    ///
    /// [`AnimatedModel::pack`]: crate::anim::AnimatedModel::pack
    pub fn pack(&mut self) {
        if self.0.packed.is_some() || self.len() < crate::texel_pack::WORTH_IT {
            return;
        }
        let twin = self.0.twin.get_or_init(|| crate::texel_pack::pack(self));
        if let Some(twin) = twin.clone() {
            self.0 = twin;
        }
    }

    /// Does another map hold these bytes too (a clone of this one, or the
    /// one this was cloned from)?
    pub fn is_shared(&self) -> bool {
        std::sync::Arc::strong_count(&self.0) > 1
    }

    /// Are these the very same bytes as `other`'s (one is a clone of the
    /// other), not only equal ones?
    pub fn shares(&self, other: &MapBytes) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Maps unpacked ahead on the frame's threads, for the uploads that follow.
pub(crate) struct WarmMaps(Vec<MapBytes>);

impl WarmMaps {
    pub(crate) fn of(maps: Vec<MapBytes>) -> Self {
        crate::parallel::frame_map(&maps, MapBytes::warm);
        Self(maps)
    }
}

impl Drop for WarmMaps {
    fn drop(&mut self) {
        for map in &self.0 {
            map.cool();
        }
    }
}

impl From<Vec<u8>> for MapBytes {
    fn from(bytes: Vec<u8>) -> Self {
        Self(std::sync::Arc::new(MapData::raw(bytes)))
    }
}

impl FromIterator<u8> for MapBytes {
    fn from_iter<I: IntoIterator<Item = u8>>(iter: I) -> Self {
        Vec::from_iter(iter).into()
    }
}

impl std::ops::Deref for MapBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.0.bytes.get_or_init(|| self.texels().into_owned())
    }
}

impl std::ops::DerefMut for MapBytes {
    /// Copies the bytes first if another map shares them.
    fn deref_mut(&mut self) -> &mut [u8] {
        if self.0.packed.is_some() {
            // (The packed copy is other maps' too.)
            self.0 = std::sync::Arc::new((*self.0).clone());
        }
        let data = std::sync::Arc::make_mut(&mut self.0);
        // (The bytes may change now: the hash is worked out again.)
        data.hash = std::sync::OnceLock::new();
        data.alpha = std::sync::OnceLock::new();
        data.twin = std::sync::OnceLock::new();
        data.bytes.get_mut().map_or(&mut [], |b| b)
    }
}

impl std::fmt::Debug for MapBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MapBytes({} bytes)", self.len())
    }
}

/// Packs the maps of one surface (see [`MapBytes::pack`]).
pub(crate) fn pack_maps(albedo: &mut Option<AlbedoMap>, maps: Option<&mut MaterialMaps>) {
    let others = maps.map(|m| [&mut m.normal, &mut m.orm, &mut m.emissive]);
    for map in others.into_iter().flatten().chain([albedo]).flatten() {
        map.rgba.pack();
    }
}

/// Texture maps that go with an albedo, in glTF's metallic-roughness model.
///
/// Every map is optional and sampled with the same UVs as the albedo. Missing
/// maps fall back to neutral texels (flat normal, full occlusion, the
/// per-vertex roughness and metallic, no emission).
#[derive(Clone, Debug, engine_shelf::Keep)]
pub struct MaterialMaps {
    /// Tangent-space normal map, linear RGB, +Y up (glTF convention).
    pub normal: Option<AlbedoMap>,
    /// Packed occlusion (R), roughness (G) and metallic (B), linear. Roughness
    /// and metallic multiply the per-vertex [`SurfaceMaterial`] values.
    pub orm: Option<AlbedoMap>,
    /// Emitted colour, sRGB, multiplied by `emissive_factor`.
    pub emissive: Option<AlbedoMap>,
    pub normal_scale: f32,
    /// UV scale (xy) and offset (zw) for the normal map, from glTF's
    /// `KHR_texture_transform`: tiled detail normals (fabric weave, skin pores).
    pub normal_uv: [f32; 4],
    pub occlusion_strength: f32,
    /// Linear emitted colour; values above 1 glow brighter (emissive strength).
    pub emissive_factor: [f32; 3],
    /// Roughness and metallic for meshes that carry no per-vertex material
    /// (skinned characters). Static meshes use their [`SurfaceMaterial`].
    pub roughness: f32,
    pub metallic: f32,
    /// Metres per texture tile for triplanar mapping, 0 to use the mesh UVs.
    /// Triplanar maps project the textures along the mesh's own axes (scaled
    /// to world size), so procedural meshes without UVs (rocks, cliffs,
    /// shattered pieces) texture seamlessly and the texture moves with them.
    pub triplanar: f32,
    /// Offset in unscaled object metres for parts cut from a larger mesh.
    pub triplanar_offset: [f32; 3],
    /// Triplanar maps only: how strongly the normal map comes back at a finer
    /// scale where the texture is seen from close by (its pixels larger than
    /// the screen's), so stone keeps its grain at arm's length instead of
    /// turning soft. 0 turns it off; 1 is the default.
    pub close_detail: f32,
    /// Triplanar maps only: large patches of lighter and darker tone, a few
    /// tiles across, that hide the grid a repeated texture shows from afar.
    /// 0 turns it off; 1 is the default.
    pub breakup: f32,
    /// Triplanar maps only: how deep, in metres, the normal map's height
    /// (its alpha, 0 deepest) cuts into the surface. Seen at an angle, the
    /// joints between stones then sink in and the stones in front hide them
    /// (parallax occlusion), with no extra triangles. 0 (the default) keeps
    /// the surface flat; texgen layers use a few centimetres.
    pub relief: f32,
    /// How light behaves in the surface beyond plain PBR (skin, hair, cloth);
    /// skinned characters only. From glTF's `KHR_materials_diffuse_transmission`
    /// (skin), `KHR_materials_anisotropy` (hair) and `KHR_materials_sheen`
    /// (cloth), or set with [`crate::AnimatedModel::set_look`].
    pub look: SurfaceLook,
    /// Age on the surface: moss, lichen and rain stains (see [`Growth`]).
    pub growth: Growth,
    /// No snow settles here ([`crate::snow_cover::SnowCover`]): for what is
    /// carried, moved or warm. See [`Mesh::set_sheds_snow`].
    pub sheds_snow: bool,
    /// The level beds of the wall this stands in. See [`Mesh::set_rock_beds`].
    pub rock_beds: Option<crate::ground_paint::RockBeds>,
}

/// Age on stone, brick and old wood, as data on the material: moss in
/// cushions on the tops and ledges and in the joints, round crusts of lichen
/// on the faces, dark stains where rain runs down. It follows the world
/// (moss on what faces up, stains on what stands), so one look ages every
/// piece of a ruin, however it is turned. Off (all 0) by default;
/// [`Mesh::set_growth`].
#[derive(Clone, Copy, Debug, Default, PartialEq, engine_shelf::Keep)]
pub struct Growth {
    /// 0 none to 1 thick: how far moss spreads from the tops, ledges and
    /// joints, more on the side away from the sun.
    pub moss: f32,
    /// 0 none to 1 crusted: how many lichen rosettes (pale grey-green, ochre
    /// and orange, mostly a few centimetres across, a few a hand across) stand on the faces.
    pub lichen: f32,
    /// 0 none to 1 dark: streaks of grime where rain runs down standing faces.
    pub stains: f32,
}

impl Growth {
    /// Centuries-old stone in a damp, mild climate: ruins, old walls.
    pub fn old_stone() -> Self {
        Self {
            moss: 0.6,
            lichen: 0.6,
            stains: 0.5,
        }
    }

    /// Stone a few decades old: a little lichen, a hint of moss.
    pub fn weathered() -> Self {
        Self {
            moss: 0.2,
            lichen: 0.35,
            stains: 0.25,
        }
    }

    pub fn is_none(&self) -> bool {
        self.moss <= 0.0 && self.lichen <= 0.0 && self.stains <= 0.0
    }

    fn validate(&self) -> EngineResult<()> {
        for (name, v) in [
            ("moss", self.moss),
            ("lichen", self.lichen),
            ("stains", self.stains),
        ] {
            if !(0.0..=1.0).contains(&v) {
                return Err(EngineError::InvalidValue(format!(
                    "growth {name} must be between 0 and 1, got {v}"
                )));
            }
        }
        Ok(())
    }
}

/// How light behaves in a character's surface beyond plain PBR. The default
/// is plain; [`SurfaceLook::skin`], [`SurfaceLook::hair`] and
/// [`SurfaceLook::cloth`] give the three looks people are made of.
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct SurfaceLook {
    /// Skin: how far each colour channel's light wraps past the shadow line
    /// where the skin curves tightly (a 1 cm radius: nose, ears, lips; less on
    /// flatter skin), 0 to 1. Red furthest: light scattered under the skin
    /// comes out red.
    pub scatter: [f32; 3],
    /// Skin: light through thin parts lit from behind (ears, nostrils), 0 to 1.
    pub through: f32,
    /// Cloth: sheen colour (linear), the soft glow of fabric at grazing
    /// angles. Black: none.
    pub sheen: [f32; 3],
    /// Cloth: how wide the sheen spreads, 0 to 1.
    pub sheen_roughness: f32,
    /// Hair: strength of the strand highlights (0: none).
    pub strands: f32,
    /// Hair: the strands' direction in the texture, in radians from +U
    /// (glTF anisotropy rotation); MetaHuman cards run along +V (pi/2).
    pub strand_rotation: f32,
    /// Eyes: a wet cornea over an iris that lies deeper (see [`EyeLook`]).
    pub eye: Option<EyeLook>,
}

/// An eye's surface: the mesh is the cornea and the white, and the iris
/// painted in the texture is drawn as if it lay `depth_m` under the cornea
/// (it shifts with the view, bent the way the cornea bends light), with a
/// dark limbal ring around it, a wet mirror coat, and the shade the lids
/// cast on the white. For [`SurfaceLook::eye`].
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct EyeLook {
    /// Where the iris sits in the texture (UV). A texture with both eyes
    /// side by side (MakeHuman) gives both; one eye: the same point twice.
    pub iris_centers: [[f32; 2]; 2],
    /// The iris's radius in the texture, in UV.
    pub iris_radius: f32,
    /// The iris's radius on the mesh, in UV: the texture's iris is drawn
    /// this big (the white around it follows). 0: as painted. MetaHuman's
    /// eye textures paint the iris about 1.4 times larger than it shows (in
    /// Unreal the eye material shrinks it), which reads as huge dark eyes.
    pub iris_size: f32,
    /// How far the iris lies under the cornea at its middle, in metres
    /// (about 2.5 mm in people).
    pub depth_m: f32,
    /// How dark the limbal ring around the iris is, 0 to 1.
    pub limbus: f32,
    /// How much the lids and lashes shade the white, 0 to 1.
    pub lid_shade: f32,
    /// How bright the cornea's reflections and its catchlight (the sky
    /// above the viewer, seen in the wet surface) are; 1 is a plain
    /// dielectric. Eyes read as wet by their catchlights, so the default
    /// lifts them, as film lighting does.
    pub wet: f32,
}

impl Default for EyeLook {
    /// A MetaHuman eye: the iris in the middle of the texture.
    fn default() -> Self {
        Self {
            iris_centers: [[0.5, 0.5]; 2],
            iris_radius: 0.21,
            iris_size: 0.15,
            depth_m: 0.0025,
            limbus: 0.35,
            lid_shade: 0.6,
            wet: 2.0,
        }
    }
}

impl EyeLook {
    /// The iris at `center` (UV) with `radius` (UV), drawn as painted.
    pub fn iris(center: [f32; 2], radius: f32) -> Self {
        Self {
            iris_centers: [center; 2],
            iris_radius: radius,
            iris_size: 0.0,
            ..Self::default()
        }
    }
    /// Two irises in one texture (both eyes on one map), drawn as painted.
    pub fn irises(a: [f32; 2], b: [f32; 2], radius: f32) -> Self {
        Self {
            iris_centers: [a, b],
            iris_radius: radius,
            iris_size: 0.0,
            ..Self::default()
        }
    }
    /// Draw the iris `size` (UV radius on the mesh) instead of as painted:
    /// smaller for a wider white, larger for a doe-eyed look.
    pub fn iris_size(mut self, size: f32) -> Self {
        self.iris_size = size;
        self
    }
    /// MakeHuman's eye texture (both eyes on one map).
    pub fn makehuman() -> Self {
        Self::irises([0.29, 0.29], [0.705, 0.70], 0.113)
    }
    pub fn depth(mut self, metres: f32) -> Self {
        self.depth_m = metres;
        self
    }
    pub fn limbus(mut self, darkness: f32) -> Self {
        self.limbus = darkness;
        self
    }
    pub fn lid_shade(mut self, shade: f32) -> Self {
        self.lid_shade = shade;
        self
    }
    pub fn wet(mut self, gain: f32) -> Self {
        self.wet = gain;
        self
    }
}

impl Default for SurfaceLook {
    fn default() -> Self {
        Self {
            scatter: [0.0; 3],
            through: 0.0,
            sheen: [0.0; 3],
            sheen_roughness: 0.0,
            strands: 0.0,
            strand_rotation: 0.0,
            eye: None,
        }
    }
}

impl SurfaceLook {
    /// Skin: soft, warm shadow lines and red light through ears.
    pub fn skin() -> Self {
        Self {
            scatter: [0.35, 0.2, 0.14],
            through: 0.25,
            ..Self::default()
        }
    }

    /// Hair cards whose strands run along the texture's V (MetaHuman, most
    /// card hair): two highlights along the strands.
    pub fn hair() -> Self {
        Self {
            strands: 1.0,
            strand_rotation: std::f32::consts::FRAC_PI_2,
            ..Self::default()
        }
    }

    /// Cloth with a sheen of `color` (linear; around 0.1 to 0.4 for cotton
    /// and wool, brighter for velvet).
    pub fn cloth(color: [f32; 3]) -> Self {
        Self {
            sheen: color,
            sheen_roughness: 0.5,
            ..Self::default()
        }
    }

    /// Eyes: a wet cornea over an iris with depth (see [`EyeLook`]; the
    /// default is a MetaHuman eye, [`EyeLook::makehuman`] MakeHuman's).
    pub fn eye(look: EyeLook) -> Self {
        Self {
            eye: Some(look),
            ..Self::default()
        }
    }

    /// True when this is the plain look.
    pub fn is_plain(&self) -> bool {
        *self == Self::default()
    }
}

impl Default for MaterialMaps {
    fn default() -> Self {
        Self {
            normal: None,
            orm: None,
            emissive: None,
            normal_scale: 1.0,
            normal_uv: [1.0, 1.0, 0.0, 0.0],
            occlusion_strength: 1.0,
            emissive_factor: [0.0; 3],
            roughness: 0.65,
            metallic: 0.0,
            triplanar: 0.0,
            triplanar_offset: [0.; 3],
            close_detail: 1.0,
            breakup: 1.0,
            relief: 0.0,
            look: SurfaceLook::default(),
            growth: Growth::default(),
            sheds_snow: false,
            rock_beds: None,
        }
    }
}

impl MaterialMaps {
    /// True when nothing here would change how the surface looks.
    pub fn is_neutral(&self) -> bool {
        self.normal.is_none()
            && self.orm.is_none()
            && self.emissive.is_none()
            && self.emissive_factor == [0.0; 3]
            && self.triplanar == 0.0
            && self.growth.is_none()
            && !self.sheds_snow
            && self.rock_beds.is_none()
    }

    pub fn validate(&self) -> EngineResult<()> {
        for (name, map) in [
            ("normal", &self.normal),
            ("orm", &self.orm),
            ("emissive", &self.emissive),
        ] {
            if let Some(m) = map {
                if m.width == 0
                    || m.height == 0
                    || m.rgba.len() != m.width as usize * m.height as usize * 4
                {
                    return Err(EngineError::InvalidMesh(format!(
                        "{name} map is {}x{} with {} bytes",
                        m.width,
                        m.height,
                        m.rgba.len()
                    )));
                }
            }
        }
        let finite = [
            self.normal_scale,
            self.occlusion_strength,
            self.normal_uv[0],
            self.normal_uv[1],
            self.normal_uv[2],
            self.normal_uv[3],
            self.roughness,
            self.metallic,
            self.triplanar,
            self.close_detail,
            self.breakup,
            self.relief,
        ]
        .into_iter()
        .chain(self.triplanar_offset)
        .chain(self.emissive_factor)
        .all(f32::is_finite);
        if !finite {
            return Err(EngineError::InvalidMesh(
                "material map factors must be finite".into(),
            ));
        }
        self.growth.validate()
    }
}

/// The surface of a plant that swings in the current
/// ([`Mesh::sway_in_current`]); it is shaded as the generic surface.
pub(crate) const PROFILE_IN_CURRENT: f32 = 11.0;

/// Compact material controls carried by generated mesh vertices.
///
/// The shared renderer uses these values for every surface type: authored
/// props, terrain-like meshes, and procedural cave geometry all get the same
/// roughness/metallic/emission/detail vocabulary without a cave-only shader.
#[derive(Clone, Copy, Debug, PartialEq, engine_shelf::Keep)]
pub struct SurfaceMaterial {
    pub roughness: f32,
    pub metallic: f32,
    pub emission: f32,
    pub detail_scale: f32,
    pub strata_strength: f32,
    pub seed: f32,
    pub warp_strength: f32,
    pub noise_gain: f32,
    /// Local material orientation. Directional materials use this as their
    /// primary axis; isotropic materials may ignore it.
    pub orientation: [f32; 3],
    /// Profile discriminator for shader layers; zero means the generic stone path.
    pub profile: f32,
    /// Direction for a deposited overlay such as snow, moss, or dust.
    pub coverage_direction: [f32; 3],
    pub coverage_level: f32,
    pub coverage_softness: f32,
    pub coverage_strength: f32,
    pub overlay_roughness: f32,
    pub overlay_metallic: f32,
    /// Glow channel of the emission (0 = always on, 1 to 15 = switchable):
    /// [`crate::world::World::set_glow_channel`] dims or brightens every
    /// surface on a channel at once, and can give it its own glow colour.
    /// Lit windows that come on at dusk, neon that flickers, a lamp bulb
    /// that goes dark with its lamp.
    pub glow_channel: u8,
    /// Keeps its own colour when the thing it belongs to is dyed
    /// ([`crate::Place::with_tint`]): the pole of a coloured banner. See
    /// [`SurfaceMaterial::in_own_color`].
    pub own_color: bool,
}

/// The surface of each point of a mesh, kept small: each distinct
/// [`SurfaceMaterial`] once, and a 4-byte number per point that names it.
///
/// A plain `Vec<SurfaceMaterial>` cost 84 bytes a point, about two thirds
/// of a mesh kept in RAM: a town at Valenport held gigabytes of the same
/// few materials repeated (Solvane, 2026-12-18, a player PC ran out of
/// memory while loading). Points whose surfaces are all different (the
/// vegetation's per-point wind and tint) cost 4 bytes more than before.
///
/// Empty means every point uses the mesh's own `surface`.
#[derive(Clone, Debug, Default, engine_shelf::Keep)]
pub struct PointSurfaces {
    palette: Vec<SurfaceMaterial>,
    ids: Vec<u32>,
}

/// How many of the latest palette entries a new point's surface is looked
/// for in before it gets an entry of its own (a bound on the work per
/// point; a material seen long ago may then come twice).
const SURFACE_LOOKBACK: usize = 16;

impl PointSurfaces {
    pub fn new() -> Self {
        Self::default()
    }

    /// `n` points of surface `s`.
    pub fn uniform(s: SurfaceMaterial, n: usize) -> Self {
        Self {
            palette: if n > 0 { vec![s] } else { Vec::new() },
            ids: vec![0; n],
        }
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Point `i`'s surface.
    pub fn get(&self, i: usize) -> Option<SurfaceMaterial> {
        self.ids.get(i).map(|&k| self.palette[k as usize])
    }

    /// Point `i`'s surface, or `fallback` past the end (an empty list:
    /// the mesh's own surface).
    pub fn at_or(&self, i: usize, fallback: SurfaceMaterial) -> SurfaceMaterial {
        self.get(i).unwrap_or(fallback)
    }

    fn id_of(&mut self, s: SurfaceMaterial) -> u32 {
        if let Some(&last) = self.ids.last() {
            if self.palette[last as usize] == s {
                return last;
            }
        }
        self.id_of_entry(s)
    }

    pub fn push(&mut self, s: SurfaceMaterial) {
        let k = self.id_of(s);
        self.ids.push(k);
    }

    /// Sets point `i`'s surface (`i` < [`Self::len`]).
    pub fn set(&mut self, i: usize, s: SurfaceMaterial) {
        let k = self.id_of(s);
        self.ids[i] = k;
    }

    /// Every point to `s`.
    pub fn fill(&mut self, s: SurfaceMaterial) {
        *self = Self::uniform(s, self.len());
    }

    /// Appends `other`'s points.
    pub fn extend_from(&mut self, other: &PointSurfaces) {
        let map: Vec<u32> = other.palette.iter().map(|s| self.id_of_entry(*s)).collect();
        self.ids.extend(other.ids.iter().map(|&k| map[k as usize]));
    }

    /// Keeps the first `n` points.
    pub fn truncate(&mut self, n: usize) {
        self.ids.truncate(n);
    }

    /// `s`'s palette entry, looked for among the latest ones only.
    fn id_of_entry(&mut self, s: SurfaceMaterial) -> u32 {
        let n = self.palette.len();
        for k in (n.saturating_sub(SURFACE_LOOKBACK)..n).rev() {
            if self.palette[k] == s {
                return k as u32;
            }
        }
        self.palette.push(s);
        n as u32
    }

    /// The surfaces point by point.
    pub fn iter(&self) -> impl Iterator<Item = SurfaceMaterial> + '_ {
        self.ids.iter().map(|&k| self.palette[k as usize])
    }

    pub fn contains(&self, s: &SurfaceMaterial) -> bool {
        self.palette.contains(s)
    }

    /// Bytes held (for the memory counts).
    pub fn bytes(&self) -> usize {
        self.palette.capacity() * std::mem::size_of::<SurfaceMaterial>() + self.ids.capacity() * 4
    }

    pub fn reserve(&mut self, n: usize) {
        self.ids.reserve(n);
    }

    /// Gives back room the lists grew into but do not use.
    pub fn shrink_to_fit(&mut self) {
        self.palette.shrink_to_fit();
        self.ids.shrink_to_fit();
    }
}

impl PartialEq for PointSurfaces {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other.iter())
    }
}

impl std::ops::Index<usize> for PointSurfaces {
    type Output = SurfaceMaterial;
    fn index(&self, i: usize) -> &SurfaceMaterial {
        &self.palette[self.ids[i] as usize]
    }
}

impl From<Vec<SurfaceMaterial>> for PointSurfaces {
    fn from(v: Vec<SurfaceMaterial>) -> Self {
        v.into_iter().collect()
    }
}

impl FromIterator<SurfaceMaterial> for PointSurfaces {
    fn from_iter<I: IntoIterator<Item = SurfaceMaterial>>(it: I) -> Self {
        let it = it.into_iter();
        let mut out = Self::new();
        out.reserve(it.size_hint().0);
        for s in it {
            out.push(s);
        }
        out
    }
}

impl Extend<SurfaceMaterial> for PointSurfaces {
    fn extend<I: IntoIterator<Item = SurfaceMaterial>>(&mut self, it: I) {
        for s in it {
            self.push(s);
        }
    }
}

impl Default for SurfaceMaterial {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl SurfaceMaterial {
    /// Configure a generic directional deposit such as snow, moss, or dust.
    pub const fn with_coverage(
        self,
        direction: [f32; 3],
        level: f32,
        softness: f32,
        strength: f32,
    ) -> Self {
        Self {
            coverage_direction: direction,
            coverage_level: level,
            coverage_softness: softness,
            coverage_strength: strength,
            ..self
        }
    }

    pub const fn with_overlay_response(self, roughness: f32, metallic: f32) -> Self {
        Self {
            overlay_roughness: roughness,
            overlay_metallic: metallic,
            ..self
        }
    }

    /// The same material glowing on a switchable channel (1 to 15; 0 is
    /// always on). See [`crate::world::World::set_glow_channel`].
    pub const fn on_glow_channel(self, channel: u8) -> Self {
        Self {
            glow_channel: channel,
            ..self
        }
    }

    /// The same surface, left as it is when its thing is dyed with
    /// [`crate::Place::with_tint`]. Give it to the wood and iron of a banner
    /// or a tent, so that a red clan gets red cloth and no red poles.
    pub const fn in_own_color(self) -> Self {
        Self {
            own_color: true,
            ..self
        }
    }

    /// Return the same material with a local directional basis axis.
    ///
    /// The vector is normalized by the shader. Use a zero vector only when the
    /// material is intentionally isotropic; the renderer supplies a safe Y-axis
    /// fallback for that case.
    pub const fn with_orientation(self, orientation: [f32; 3]) -> Self {
        Self {
            orientation,
            ..self
        }
    }

    /// Return the same material with a deterministic per-object noise phase.
    pub const fn with_seed(self, seed: f32) -> Self {
        Self { seed, ..self }
    }

    /// Return a deterministic variation without changing the material family.
    pub const fn with_variation(self, seed: f32, detail_scale: f32) -> Self {
        Self {
            seed,
            detail_scale,
            ..self
        }
    }

    pub const DEFAULT: Self = Self {
        roughness: 0.82,
        metallic: 0.0,
        emission: 0.0,
        detail_scale: 3.5,
        strata_strength: 0.0,
        seed: 0.0,
        warp_strength: 0.18,
        noise_gain: 0.5,
        orientation: [0.0, 1.0, 0.0],
        profile: 0.0,
        coverage_direction: [0.0, 1.0, 0.0],
        coverage_level: 0.35,
        coverage_softness: 0.15,
        coverage_strength: 0.0,
        overlay_roughness: 0.9,
        overlay_metallic: 0.0,
        glow_channel: 0,
        own_color: false,
    };

    pub const STONE: Self = Self {
        roughness: 0.88,
        metallic: 0.0,
        emission: 0.0,
        detail_scale: 4.0,
        strata_strength: 0.35,
        seed: 17.0,
        warp_strength: 0.28,
        noise_gain: 0.52,
        orientation: [1.0, 0.0, 0.0],
        profile: 0.0,
        coverage_direction: [0.0, 1.0, 0.0],
        coverage_level: 0.35,
        coverage_softness: 0.15,
        coverage_strength: 0.0,
        overlay_roughness: 0.9,
        overlay_metallic: 0.0,
        glow_channel: 0,
        own_color: false,
    };

    pub const WET_STONE: Self = Self {
        roughness: 0.28,
        metallic: 0.0,
        emission: 0.0,
        detail_scale: 5.5,
        strata_strength: 0.28,
        seed: 31.0,
        warp_strength: 0.32,
        noise_gain: 0.48,
        orientation: [0.0, 1.0, 0.0],
        profile: 0.0,
        coverage_direction: [0.0, 1.0, 0.0],
        coverage_level: 0.35,
        coverage_softness: 0.15,
        coverage_strength: 0.0,
        overlay_roughness: 0.9,
        overlay_metallic: 0.0,
        glow_channel: 0,
        own_color: false,
    };

    pub const CALCITE: Self = Self {
        roughness: 0.42,
        metallic: 0.0,
        emission: 0.08,
        detail_scale: 7.0,
        strata_strength: 0.18,
        seed: 47.0,
        warp_strength: 0.22,
        noise_gain: 0.5,
        orientation: [0.0, 1.0, 0.0],
        profile: 0.0,
        coverage_direction: [0.0, 1.0, 0.0],
        coverage_level: 0.35,
        coverage_softness: 0.15,
        coverage_strength: 0.0,
        overlay_roughness: 0.9,
        overlay_metallic: 0.0,
        glow_channel: 0,
        own_color: false,
    };

    pub const METAL: Self = Self {
        roughness: 0.2,
        metallic: 0.88,
        emission: 0.0,
        detail_scale: 9.0,
        strata_strength: 0.0,
        seed: 61.0,
        warp_strength: 0.12,
        noise_gain: 0.44,
        orientation: [1.0, 0.0, 0.0],
        profile: 0.0,
        coverage_direction: [0.0, 1.0, 0.0],
        coverage_level: 0.35,
        coverage_softness: 0.15,
        coverage_strength: 0.0,
        overlay_roughness: 0.9,
        overlay_metallic: 0.0,
        glow_channel: 0,
        own_color: false,
    };

    /// Mottled soil profile with clumps, organic pockets, and fine grit.
    pub const DIRT: Self = Self {
        roughness: 0.96,
        metallic: 0.0,
        emission: 0.0,
        detail_scale: 1.3,
        strata_strength: 0.72,
        seed: 131.0,
        warp_strength: 0.31,
        noise_gain: 0.54,
        orientation: [0.0, 1.0, 0.0],
        profile: 3.0,
        coverage_direction: [0.0, 1.0, 0.0],
        coverage_level: 0.35,
        coverage_softness: 0.15,
        coverage_strength: 0.0,
        overlay_roughness: 0.9,
        overlay_metallic: 0.0,
        glow_channel: 0,
        own_color: false,
    };

    /// Cluster-aware leaf-card profile. The shader breaks crossed cards into
    /// irregular lobes, veins, and small gaps; it is intended for foliage
    /// prototypes rather than terrain or solid tree trunks.
    pub const FOLIAGE: Self = Self {
        roughness: 0.92,
        metallic: 0.0,
        emission: 0.0,
        detail_scale: 4.0,
        strata_strength: 0.34,
        seed: 181.0,
        warp_strength: 0.26,
        noise_gain: 0.5,
        orientation: [0.0, 1.0, 0.0],
        profile: 6.0,
        coverage_direction: [0.0, 1.0, 0.0],
        coverage_level: 0.35,
        coverage_softness: 0.15,
        coverage_strength: 0.0,
        overlay_roughness: 0.94,
        overlay_metallic: 0.0,
        glow_channel: 0,
        own_color: false,
    };

    /// Needled foliage profile. Needle silhouettes are authored by the mesh;
    /// the shader applies only stable shading and low-frequency variation.
    pub const NEEDLED_FOLIAGE: Self = Self {
        roughness: 0.94,
        metallic: 0.0,
        emission: 0.0,
        detail_scale: 5.0,
        strata_strength: 0.18,
        seed: 271.0,
        warp_strength: 0.14,
        noise_gain: 0.42,
        orientation: [0.0, 1.0, 0.0],
        profile: 7.0,
        coverage_direction: [0.0, 1.0, 0.0],
        coverage_level: 0.3,
        coverage_softness: 0.12,
        coverage_strength: 0.0,
        overlay_roughness: 0.96,
        overlay_metallic: 0.0,
        glow_channel: 0,
        own_color: false,
    };

    /// Grass-surface profile. This shades a surface; foliage geometry remains
    /// a separate system so coverage does not become a fragment-only hack.
    pub const GRASS: Self = Self {
        roughness: 0.88,
        metallic: 0.0,
        emission: 0.0,
        detail_scale: 2.0,
        strata_strength: 0.66,
        seed: 173.0,
        warp_strength: 0.28,
        noise_gain: 0.52,
        orientation: [0.0, 1.0, 0.0],
        profile: 4.0,
        coverage_direction: [0.0, 1.0, 0.0],
        coverage_level: 0.35,
        coverage_softness: 0.15,
        coverage_strength: 0.0,
        overlay_roughness: 0.9,
        overlay_metallic: 0.0,
        glow_channel: 0,
        own_color: false,
    };

    /// Snow surface with directional accumulation and cool granular breakup.
    pub const SNOW: Self = Self {
        roughness: 0.88,
        metallic: 0.0,
        emission: 0.0,
        detail_scale: 4.8,
        strata_strength: 0.42,
        seed: 211.0,
        warp_strength: 0.27,
        noise_gain: 0.52,
        orientation: [0.0, 1.0, 0.0],
        profile: 5.0,
        coverage_direction: [0.0, 1.0, 0.0],
        coverage_level: 0.28,
        coverage_softness: 0.22,
        coverage_strength: 1.0,
        overlay_roughness: 0.92,
        overlay_metallic: 0.0,
        glow_channel: 0,
        own_color: false,
    };

    /// Layered dune-ripple profile. `orientation` is the surface normal.
    pub const SAND: Self = Self {
        roughness: 0.9,
        metallic: 0.0,
        emission: 0.0,
        detail_scale: 1.0,
        strata_strength: 0.58,
        seed: 89.0,
        warp_strength: 0.24,
        noise_gain: 0.5,
        orientation: [0.0, 1.0, 0.0],
        profile: 2.0,
        coverage_direction: [0.0, 1.0, 0.0],
        coverage_level: 0.35,
        coverage_softness: 0.15,
        coverage_strength: 0.0,
        overlay_roughness: 0.9,
        overlay_metallic: 0.0,
        glow_channel: 0,
        own_color: false,
    };

    /// Directional wood grain profile. `orientation` is the grain axis.
    pub const WOOD: Self = Self {
        roughness: 0.62,
        metallic: 0.0,
        emission: 0.0,
        detail_scale: 2.2,
        strata_strength: 0.72,
        seed: 113.0,
        warp_strength: 0.34,
        noise_gain: 0.56,
        orientation: [1.0, 0.0, 0.0],
        profile: 1.0,
        coverage_direction: [0.0, 1.0, 0.0],
        coverage_level: 0.35,
        coverage_softness: 0.15,
        coverage_strength: 0.0,
        overlay_roughness: 0.9,
        overlay_metallic: 0.0,
        glow_channel: 0,
        own_color: false,
    };

    pub const GLOWING: Self = Self {
        roughness: 0.45,
        metallic: 0.0,
        emission: 0.7,
        detail_scale: 6.0,
        strata_strength: 0.0,
        seed: 79.0,
        warp_strength: 0.25,
        noise_gain: 0.5,
        orientation: [0.0, 1.0, 0.0],
        profile: 0.0,
        coverage_direction: [0.0, 1.0, 0.0],
        coverage_level: 0.35,
        coverage_softness: 0.15,
        coverage_strength: 0.0,
        overlay_roughness: 0.9,
        overlay_metallic: 0.0,
        glow_channel: 0,
        own_color: false,
    };
}

/// A CPU-side triangle mesh built from human-friendly points and faces.
///
/// Faces may be triangles or quads. Call [`Mesh::build`] (or let the world do it
/// on spawn) to triangulate and compute normals.
///
/// Face winding should be counter-clockwise when looking at the outside.
#[derive(Clone, Debug, Default, engine_shelf::Keep)]
pub struct Mesh {
    points: Vec<Vec3>,
    colors: Vec<Vec4>,
    uvs: Vec<[f32; 2]>,
    faces: Vec<Vec<PointId>>,
    /// Authored per-point normals (zero = not set). Empty when none were set:
    /// such meshes keep flat facets.
    normals: Vec<Vec3>,
    albedo: Option<AlbedoMap>,
    maps: Option<MaterialMaps>,
    surface: SurfaceMaterial,
    surface_overrides: PointSurfaces,
    /// See [`Mesh::set_far_shadow`].
    far_shadow: Option<Vec<[Vec3; 3]>>,
}

/// A mesh made ready to spawn ([`Mesh::prepare`]): triangulated, with
/// normals, and its maps' sharing key worked out. Making one is the slow
/// part of a spawn (tens of milliseconds for a big textured mesh), and it
/// runs on any thread; [`crate::World::spawn_prepared`] then takes it in at
/// once.
#[derive(Clone, Debug, engine_shelf::Keep)]
pub struct PreparedMesh {
    pub(crate) built: BuiltMesh,
    pub(crate) albedo: Option<AlbedoMap>,
    pub(crate) maps: Option<MaterialMaps>,
    pub(crate) key: Option<u64>,
}

impl PreparedMesh {
    /// Triangles, as built.
    pub fn triangle_count(&self) -> usize {
        self.built.indices.len() / 3
    }

    /// The triangles themselves, for a check that looks at finished pieces
    /// ([`crate::zfight::ZFightCheck::add_built`]).
    pub fn built(&self) -> &BuiltMesh {
        &self.built
    }

    /// Vertices, as built: what a spawn uploads.
    pub fn vertex_count(&self) -> usize {
        self.built.positions.len()
    }
}

/// A [`PreparedMesh`] that waits for its turn out of the way: its lists are
/// put away ([`Shared::put_away`]). Both ways belong off the main thread.
#[derive(Debug)]
pub(crate) struct WaitingMesh {
    /// The mesh, its long lists empty.
    rest: PreparedMesh,
    positions: Shared<Vec3>,
    normals: Shared<Vec3>,
    colors: Shared<Vec4>,
    uvs: Shared<[f32; 2]>,
    ids: Shared<u32>,
    indices: Shared<u32>,
}

/// Out of the way again as soon as it is read.
impl Keep for WaitingMesh {
    fn put(&self, out: &mut Out) {
        self.rest.put(out);
        self.positions.put(out);
        self.normals.put(out);
        self.colors.put(out);
        self.uvs.put(out);
        self.ids.put(out);
        self.indices.put(out);
    }
    fn take(from: &mut In<'_>) -> Result<Self, Damaged> {
        fn away<T: bytemuck::Pod + Keep + Send + Sync>(
            from: &mut In<'_>,
        ) -> Result<Shared<T>, Damaged> {
            let mut list = Shared::take(from)?;
            list.put_away();
            Ok(list)
        }
        Ok(Self {
            rest: Keep::take(from)?,
            positions: away(from)?,
            normals: away(from)?,
            colors: away(from)?,
            uvs: away(from)?,
            ids: away(from)?,
            indices: away(from)?,
        })
    }
}

impl From<PreparedMesh> for WaitingMesh {
    fn from(mut rest: PreparedMesh) -> Self {
        fn away<T: bytemuck::Pod>(list: &mut Vec<T>) -> Shared<T> {
            let mut list: Shared<T> = std::mem::take(list).into();
            list.put_away();
            list
        }
        let m = &mut rest.built;
        Self {
            positions: away(&mut m.positions),
            normals: away(&mut m.normals),
            colors: away(&mut m.colors),
            uvs: away(&mut m.uvs),
            ids: away(&mut m.surface_overrides.ids),
            indices: away(&mut m.indices),
            rest,
        }
    }
}

impl From<WaitingMesh> for PreparedMesh {
    fn from(w: WaitingMesh) -> Self {
        let mut mesh = w.rest;
        mesh.built.positions = w.positions.into_vec();
        mesh.built.normals = w.normals.into_vec();
        mesh.built.colors = w.colors.into_vec();
        mesh.built.uvs = w.uvs.into_vec();
        mesh.built.surface_overrides.ids = w.ids.into_vec();
        mesh.built.indices = w.indices.into_vec();
        mesh
    }
}

/// Friendly alias — same type as [`Mesh`].
pub type Shape = Mesh;

impl Mesh {
    pub fn new() -> Self {
        Self::default()
    }

    /// Axis-aligned box as a complete mesh.
    pub fn box_at(
        center: impl Into<Vec3>,
        size: impl Into<Vec3>,
        color: Color,
    ) -> EngineResult<Self> {
        let mut mesh = Self::new();
        mesh.add_box(center, size, color)?;
        Ok(mesh)
    }

    /// A smooth sphere (24 × 16 segments) as a complete mesh.
    pub fn ball(center: impl Into<Vec3>, radius: f32, color: Color) -> EngineResult<Self> {
        let center = center.into();
        ensure_finite3(center, "ball center")?;
        if !radius.is_finite() || radius <= 0.0 {
            return Err(EngineError::InvalidMesh("ball radius must be > 0".into()));
        }
        let (around, down) = (24u32, 16u32);
        let mut mesh = Self::new();
        let mut ids = Vec::with_capacity(((around + 1) * (down + 1)) as usize);
        for j in 0..=down {
            let v = j as f32 / down as f32 * std::f32::consts::PI;
            for i in 0..=around {
                let u = i as f32 / around as f32 * std::f32::consts::TAU;
                let n = Vec3::new(v.sin() * u.cos(), v.cos(), v.sin() * u.sin());
                let id = mesh.add_point(center + n * radius)?;
                mesh.set_point_color(id, color)?;
                mesh.set_point_normal(id, n)?;
                ids.push(id);
            }
        }
        let at = |i: u32, j: u32| ids[(j * (around + 1) + i) as usize];
        for j in 0..down {
            for i in 0..around {
                let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
                if j == 0 {
                    mesh.add_face(&[a, c, d])?;
                } else if j == down - 1 {
                    mesh.add_face(&[a, b, c])?;
                } else {
                    mesh.add_face(&[a, b, c, d])?;
                }
            }
        }
        Ok(mesh)
    }

    /// A closed cylinder (wheels, posts, logs, barrels) around `axis` through
    /// `center`, `length` long, with `sides` facets (3 to 128).
    pub fn cylinder(
        center: impl Into<Vec3>,
        axis: impl Into<Vec3>,
        radius: f32,
        length: f32,
        sides: u32,
        color: Color,
    ) -> EngineResult<Self> {
        let (center, axis) = (center.into(), axis.into());
        ensure_finite3(center, "cylinder center")?;
        ensure_finite3(axis, "cylinder axis")?;
        if axis.length_squared() < 1e-12 {
            return Err(EngineError::InvalidMesh(
                "cylinder axis must not be zero".into(),
            ));
        }
        if !(radius.is_finite() && radius > 0.0 && length.is_finite() && length > 0.0) {
            return Err(EngineError::InvalidMesh(
                "cylinder radius and length must be > 0".into(),
            ));
        }
        if !(3..=128).contains(&sides) {
            return Err(EngineError::InvalidMesh(
                "cylinder sides must be 3..=128".into(),
            ));
        }
        let a = axis.normalize();
        let p = a.any_orthonormal_vector();
        let q = a.cross(p);
        let half = a * (length * 0.5);
        let ring = |i: u32| {
            let t = i as f32 / sides as f32 * std::f32::consts::TAU;
            p * t.cos() + q * t.sin()
        };
        let mut mesh = Self::new();
        let point = |mesh: &mut Self, at: Vec3, n: Vec3| -> EngineResult<PointId> {
            let id = mesh.add_point(at)?;
            mesh.set_point_color(id, color)?;
            mesh.set_point_normal(id, n)?;
            Ok(id)
        };
        // Sides: smooth normals.
        let mut bottom = Vec::new();
        let mut top = Vec::new();
        for i in 0..=sides {
            let r = ring(i);
            bottom.push(point(&mut mesh, center - half + r * radius, r)?);
            top.push(point(&mut mesh, center + half + r * radius, r)?);
        }
        for i in 0..sides as usize {
            mesh.add_face(&[bottom[i], bottom[i + 1], top[i + 1], top[i]])?;
        }
        // Caps: flat.
        let mut cap_top = Vec::new();
        let mut cap_bottom = Vec::new();
        for i in 0..sides {
            let r = ring(i) * radius;
            cap_top.push(point(&mut mesh, center + half + r, a)?);
            cap_bottom.push(point(&mut mesh, center - half + r, -a)?);
        }
        cap_bottom.reverse();
        for cap in [cap_top, cap_bottom] {
            for i in 1..cap.len() - 1 {
                mesh.add_face(&[cap[0], cap[i], cap[i + 1]])?;
            }
        }
        Ok(mesh)
    }

    /// A doorway, dungeon mouth, or teleport surface: a quad on the XY plane
    /// facing `+Z`. Pair two of these with [`crate::world::World::link`].
    pub fn opening(width: f32, height: f32) -> EngineResult<Self> {
        if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
            return Err(EngineError::InvalidMesh(
                "opening width and height must be finite and > 0".into(),
            ));
        }
        let mut mesh = Self::new();
        let hx = width * 0.5;
        let hy = height * 0.5;
        let a = mesh.add_point((-hx, -hy, 0.0))?;
        let b = mesh.add_point((hx, -hy, 0.0))?;
        let c = mesh.add_point((hx, hy, 0.0))?;
        let d = mesh.add_point((-hx, hy, 0.0))?;
        for id in [a, b, c, d] {
            mesh.set_point_color(id, Color::rgb(0, 0, 0))?;
        }
        mesh.add_quad(a, b, c, d)?;
        Ok(mesh)
    }

    /// How much of the far side a portal opening shows, 0..1 (default 1).
    /// Below 1 the view through it is see-through: the opening marks a
    /// share of its pixels in a pattern that moves every frame, and TAA
    /// blends them with what stands behind it (a rift one still sees the
    /// target through). Without TAA the pattern shows as a fine dither.
    pub fn opening_opacity(mut self, opacity: f32) -> EngineResult<Self> {
        if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
            return Err(EngineError::InvalidMesh(
                "opening opacity must be between 0 and 1".into(),
            ));
        }
        for c in &mut self.colors {
            c.w = opacity;
        }
        Ok(self)
    }

    /// Like [`Self::opening_opacity`], but clearer in the middle: points at
    /// the opening's centre (its origin, as in [`Self::rift_opening`]) show
    /// `centre` of the far side, every other point `edge`, blended across
    /// the faces. A rift that shows its plane strongly at the tear and lets
    /// the target through in the middle.
    pub fn opening_opacity_centre(mut self, centre: f32, edge: f32) -> EngineResult<Self> {
        for v in [centre, edge] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(EngineError::InvalidMesh(
                    "opening opacity must be between 0 and 1".into(),
                ));
            }
        }
        for (p, c) in self.points.iter().zip(&mut self.colors) {
            c.w = if p.length_squared() < 1e-8 {
                centre
            } else {
                edge
            };
        }
        Ok(self)
    }

    /// The colour a portal opening shows where its far side is not drawn:
    /// beyond the portal view distance
    /// ([`crate::world::World::set_portal_view_distance`]), past the portal
    /// recursion depth, or on a GPU without a stencil. Points at the
    /// opening's centre (its origin, as in [`Self::rift_opening`]) get
    /// `centre`, every other point `edge`, blended across the faces; both
    /// times `brightness` (1 as picked; emission blooms from about 1, so 3
    /// to 5 glows). Unlit, in the air like the rest of the scene, and
    /// see-through like the view where [`Self::opening_opacity`] is below 1.
    /// [`Self::opening`] starts black: a dark doorway, right for a cave
    /// mouth or a door into a house.
    pub fn opening_colour(
        mut self,
        centre: Color,
        edge: Color,
        brightness: f32,
    ) -> EngineResult<Self> {
        if !brightness.is_finite() || brightness < 0.0 {
            return Err(EngineError::InvalidMesh(
                "opening brightness must be finite and not negative".into(),
            ));
        }
        for (p, c) in self.points.iter().zip(&mut self.colors) {
            let pick = if p.length_squared() < 1e-8 {
                centre
            } else {
                edge
            };
            let rgb = pick.to_vec3() * brightness;
            *c = Vec4::new(rgb.x, rgb.y, rgb.z, c.w);
        }
        Ok(self)
    }

    /// The edge of a torn opening (see [`Self::rift_opening`]): points in
    /// the x/y plane, clockwise seen from `+Z`. Grow it for a rim round the
    /// opening.
    pub fn rift_outline(width: f32, height: f32, jag: f32, seed: u32) -> EngineResult<Vec<Vec3>> {
        if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
            return Err(EngineError::InvalidMesh(
                "rift width and height must be finite and > 0".into(),
            ));
        }
        if !jag.is_finite() || !(0.0..=0.5).contains(&jag) {
            return Err(EngineError::InvalidMesh(
                "rift jag must be between 0 and 0.5".into(),
            ));
        }
        fn hash(mut x: u32) -> f32 {
            x ^= x >> 16;
            x = x.wrapping_mul(0x7feb_352d);
            x ^= x >> 15;
            x = x.wrapping_mul(0x846c_a68b);
            x ^= x >> 16;
            x as f32 / u32::MAX as f32
        }
        const SIDES: u32 = 48;
        Ok((0..SIDES)
            .map(|i| {
                let a = i as f32 / SIDES as f32 * std::f32::consts::TAU;
                // A lens: wide in the middle, pinched to points at top and bottom.
                let (sx, cy) = (a.sin(), a.cos());
                let lens = (1.0 - cy.abs()).powf(0.35) * 0.95 + 0.05;
                let tear =
                    1.0 - jag * hash(seed.wrapping_mul(0x9e37_79b9) ^ i.wrapping_mul(0x85eb_ca6b));
                Vec3::new(
                    sx * lens * tear * width * 0.5,
                    cy * tear.sqrt() * height * 0.5,
                    0.0,
                )
            })
            .collect())
    }

    /// A torn opening for a portal: a tall lens with a ragged edge, facing
    /// `+Z` like [`Self::opening`]. `jag` is how ragged the edge is (0 smooth,
    /// 0.3 strongly torn), `seed` picks the tear. Give both ends of a portal
    /// the same mesh and scale them together to open and close it.
    pub fn rift_opening(width: f32, height: f32, jag: f32, seed: u32) -> EngineResult<Self> {
        let outline = Self::rift_outline(width, height, jag, seed)?;
        let mut mesh = Self::new();
        let centre = mesh.add_point((0.0, 0.0, 0.0))?;
        let mut rim = Vec::with_capacity(outline.len());
        for p in outline {
            rim.push(mesh.add_point(p)?);
        }
        for &p in rim.iter().chain([centre].iter()) {
            mesh.set_point_color(p, Color::rgb(0, 0, 0))?;
        }
        for i in 0..rim.len() {
            // Counter-clockwise seen from +Z: the outline runs clockwise.
            mesh.add_triangle(centre, rim[(i + 1) % rim.len()], rim[i])?;
        }
        Ok(mesh)
    }

    /// Moves every point from the `first`-th on. For shapes built straight and bent as a whole.
    pub(crate) fn move_points(&mut self, first: usize, to: impl Fn(Vec3) -> Vec3) {
        for p in &mut self.points[first..] {
            *p = to(*p);
        }
    }

    pub fn point_count(&self) -> usize {
        self.points.len()
    }

    pub fn face_count(&self) -> usize {
        self.faces.len()
    }

    /// Add a point in local space.
    pub fn add_point(&mut self, position: impl Into<Vec3>) -> EngineResult<PointId> {
        let position = position.into();
        ensure_finite3(position, "point position")?;
        let id = PointId(self.points.len() as u32);
        self.points.push(position);
        self.colors.push(Color::rgb(191, 191, 191).to_vec4());
        self.uvs.push([0.0, 0.0]);
        self.surface_overrides.push(self.surface);
        if !self.normals.is_empty() {
            self.normals.push(Vec3::ZERO);
        }
        Ok(id)
    }

    /// Set the shading normal of an existing point (`NORMAL` from glTF).
    ///
    /// A mesh with authored normals is drawn smooth and indexed, one GPU
    /// vertex per point, like an imported model; points left without one get
    /// the average of their faces.
    pub fn set_point_normal(&mut self, id: PointId, normal: impl Into<Vec3>) -> EngineResult<()> {
        let normal = normal.into();
        ensure_finite3(normal, "point normal")?;
        let idx = id.0 as usize;
        if idx >= self.points.len() {
            return Err(EngineError::InvalidMesh(format!(
                "point {} out of range (have {})",
                id.0,
                self.points.len()
            )));
        }
        if self.normals.is_empty() {
            self.normals = vec![Vec3::ZERO; self.points.len()];
        }
        self.normals[idx] = normal.normalize_or_zero();
        Ok(())
    }

    /// Where a point is.
    pub(crate) fn point(&self, id: PointId) -> Vec3 {
        self.points[id.0 as usize]
    }

    /// The points whose place on the picture `fits`.
    #[cfg(test)]
    pub(crate) fn points_where(&self, fits: impl Fn([f32; 2]) -> bool) -> Vec<Vec3> {
        let all = self.points.iter().zip(&self.uvs);
        all.filter(|(_, uv)| fits(**uv)).map(|(p, _)| *p).collect()
    }

    /// Its normal, zero while it has none.
    pub(crate) fn point_normal(&self, id: PointId) -> Vec3 {
        self.normals.get(id.0 as usize).copied().unwrap_or_default()
    }

    /// Smallest box around every point, or `None` for an empty mesh.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let first = *self.points.first()?;
        Some(
            self.points
                .iter()
                .fold((first, first), |(lo, hi), &p| (lo.min(p), hi.max(p))),
        )
    }

    /// Whether this mesh carries authored normals (see [`Self::set_point_normal`]).
    /// The corners of every face: the point and its place on the picture (UV).
    pub(crate) fn face_uvs(&self) -> impl Iterator<Item = Vec<(usize, [f32; 2])>> + '_ {
        let corner = |p: &PointId| (p.0 as usize, self.uvs[p.0 as usize]);
        (self.faces.iter()).map(move |f| f.iter().map(corner).collect())
    }

    /// Every face as triangles (quads split), in the mesh's own frame.
    pub(crate) fn triangles(&self) -> impl Iterator<Item = [Vec3; 3]> + '_ {
        self.faces.iter().flat_map(move |f| {
            let p = |i: usize| self.points[f[i].0 as usize];
            let first = [p(0), p(1), p(2)];
            let second = (f.len() == 4).then(|| [p(0), p(2), p(3)]);
            std::iter::once(first).chain(second)
        })
    }

    pub fn has_normals(&self) -> bool {
        !self.normals.is_empty()
    }

    /// Set the display color of an existing point (alpha < 1 draws in the transparent pass).
    pub fn set_point_color(&mut self, id: PointId, color: Color) -> EngineResult<()> {
        let idx = id.0 as usize;
        if idx >= self.colors.len() {
            return Err(EngineError::InvalidMesh(format!(
                "point id {} is out of range",
                id.0
            )));
        }
        self.colors[idx] = color.to_vec4();
        Ok(())
    }

    /// Set the albedo UV of an existing point (`TEXCOORD_0` from glTF).
    pub fn set_point_uv(&mut self, id: PointId, uv: [f32; 2]) -> EngineResult<()> {
        let idx = id.0 as usize;
        if idx >= self.uvs.len() {
            return Err(EngineError::InvalidMesh(format!(
                "point id {} is out of range",
                id.0
            )));
        }
        self.uvs[idx] = uv;
        Ok(())
    }

    /// Attach a baked albedo. The renderer samples it with the point UVs.
    pub fn set_albedo_rgba(&mut self, width: u32, height: u32, rgba: Vec<u8>) -> EngineResult<()> {
        self.set_albedo_map(AlbedoMap {
            width,
            height,
            rgba: rgba.into(),
        })
    }

    /// [`Self::set_albedo_rgba`] from a map, sharing its bytes: one texture
    /// on many meshes costs its memory once.
    pub fn set_albedo_map(&mut self, map: AlbedoMap) -> EngineResult<()> {
        let AlbedoMap {
            width,
            height,
            rgba,
        } = map;
        if width == 0 || height == 0 {
            return Err(EngineError::InvalidMesh(
                "albedo size must be non-zero".into(),
            ));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| EngineError::InvalidMesh("albedo dimensions overflow".into()))?;
        if rgba.len() != expected {
            return Err(EngineError::InvalidMesh(format!(
                "albedo rgba len {} != {width}x{height}x4",
                rgba.len()
            )));
        }
        self.albedo = Some(AlbedoMap {
            width,
            height,
            rgba,
        });
        Ok(())
    }

    /// Baked albedo, if this mesh carries one. Sampled with the point UVs.
    pub fn albedo(&self) -> Option<&AlbedoMap> {
        self.albedo.as_ref()
    }

    /// Fit this material to a texture budget before preparing or sharing
    /// the mesh. Keeps UVs and the scale of a triplanar material unchanged.
    pub fn limit_texture_size(&mut self, max_side: u32) {
        use crate::render::material::{limit_map, limit_maps, MapKind};
        if let Some(maps) = &mut self.maps {
            limit_maps(&mut self.albedo, maps, max_side);
        } else if let Some(map) = &mut self.albedo {
            limit_map(map, MapKind::Color, max_side);
        }
        pack_maps(&mut self.albedo, self.maps.as_mut());
    }

    /// Attach normal, occlusion-roughness-metallic and emissive maps.
    /// Neutral maps are dropped, so plain meshes keep the cheap path.
    pub fn set_material_maps(&mut self, maps: MaterialMaps) -> EngineResult<()> {
        maps.validate()?;
        self.maps = (!maps.is_neutral()).then_some(maps);
        Ok(())
    }

    /// Age the surface: moss, lichen and rain stains ([`Growth`]), on top of
    /// its texture maps if it has any.
    pub fn set_growth(&mut self, growth: Growth) -> EngineResult<()> {
        growth.validate()?;
        let maps = MaterialMaps {
            growth,
            ..self.maps.clone().unwrap_or_default()
        };
        self.maps = (!maps.is_neutral()).then_some(maps);
        Ok(())
    }

    /// Whether snow ([`crate::snow_cover::SnowCover`]) leaves this mesh bare:
    /// a weapon in a hand, a cart that drives, a stove. Skinned characters,
    /// custom materials and glowing surfaces never wear it.
    pub fn set_sheds_snow(&mut self, sheds: bool) {
        let maps = MaterialMaps {
            sheds_snow: sheds,
            ..self.maps.clone().unwrap_or_default()
        };
        self.maps = (!maps.is_neutral()).then_some(maps);
    }

    /// Rock that stands in a wall of the land shows the wall's beds, each at
    /// its height in the world: blocks broken out of a banded cliff, slabs on
    /// its lips. Take them from [`crate::ground_paint::GroundLayers::rock_beds`]
    /// and give them after the texture set (which replaces the maps).
    pub fn set_rock_beds(&mut self, beds: Option<crate::ground_paint::RockBeds>) {
        let maps = MaterialMaps {
            rock_beds: beds,
            ..self.maps.clone().unwrap_or_default()
        };
        self.maps = (!maps.is_neutral()).then_some(maps);
    }

    /// Texture maps that go with the albedo, if any.
    pub fn material_maps(&self) -> Option<&MaterialMaps> {
        self.maps.as_ref()
    }

    /// Change every point's texture place: turn or scale the metres that
    /// [`crate::architecture::sweep`] measures to the tile of a layer.
    pub fn map_uvs(&mut self, to: impl Fn([f32; 2]) -> [f32; 2]) {
        for uv in &mut self.uvs {
            *uv = to(*uv);
        }
    }

    /// Apply deterministic UV projection for the eight-cell cave material atlas.
    /// The selected atlas cell follows authored vertex tint for formations and
    /// uses broad spatial patches for the generated shell.
    pub fn project_cave_uvs(&mut self, metres_per_tile: f32) {
        let scale = metres_per_tile.max(0.25);
        for (i, p) in self.points.iter().enumerate() {
            let c = self.colors[i];
            let warm = c.x > c.z * 1.35 && c.x > c.y * 1.25;
            let green = c.y > c.x * 1.35 && c.y > c.z * 1.25;
            let pale = c.x > 0.72 && c.y > 0.68 && c.z > 0.58;
            let dark = c.x < 0.40 && c.y < 0.40 && c.z < 0.40;
            let cell: u32 = if green {
                5
            } else if dark {
                7
            } else if pale {
                4
            } else if warm {
                6
            } else {
                let patch_x = (p.x / scale).floor() as i32;
                let patch_z = (p.z / scale).floor() as i32;
                ((patch_x.wrapping_mul(73) ^ patch_z.wrapping_mul(151)) as u32) % 4
            };
            let u = (p.x / scale).rem_euclid(1.0) * 0.92 + 0.04;
            let v = (p.z / scale).rem_euclid(1.0) * 0.92 + 0.04;
            self.uvs[i] = [
                (cell % 4) as f32 * 0.25 + u * 0.25,
                (cell / 4) as f32 * 0.5 + v * 0.5,
            ];
        }
    }

    /// Apply one reusable material descriptor to this mesh.
    pub fn set_surface_material(&mut self, material: SurfaceMaterial) {
        self.surface = material;
        self.surface_overrides.fill(material);
    }

    /// Shade the mesh round: each point's normal is the mean of the faces
    /// that meet at its place, by their area, leaving out those that turn
    /// away from its own by more than `max_degrees`. So a stem built of
    /// separate strips looks whole while its two sides, or a sharp lip,
    /// stay apart. Normals set before are replaced.
    pub fn smooth_normals(&mut self, max_degrees: f32) {
        let spot = |p: Vec3| (p * 1.0e4).round().to_array().map(|v| v as i64);
        let mut own = vec![Vec3::ZERO; self.points.len()];
        let mut meets: crate::fast_map::HashMap<[i64; 3], Vec<Vec3>> = Default::default();
        for face in &self.faces {
            let at = |k: usize| self.points[face[k].0 as usize];
            let area = (2..face.len())
                .map(|k| (at(k - 1) - at(0)).cross(at(k) - at(0)))
                .sum::<Vec3>();
            for id in face {
                own[id.0 as usize] += area;
                meets
                    .entry(spot(self.points[id.0 as usize]))
                    .or_default()
                    .push(area);
            }
        }
        let least = max_degrees.to_radians().cos();
        self.normals = own
            .iter()
            .zip(&self.points)
            .map(|(own, p)| {
                let own = own.normalize_or_zero();
                let near = meets.get(&spot(*p)).into_iter().flatten();
                near.filter(|n| n.normalize_or_zero().dot(own) >= least)
                    .sum::<Vec3>()
                    .try_normalize()
                    .unwrap_or(own)
            })
            .collect();
    }

    /// Let what grows under water swing with the waves above it: `reach`
    /// says for each point how far, in metres (0 at the holdfast, a few
    /// decimetres at the tip of a long blade). Copies move out of step.
    /// Blades are thin: seen against the sun, light comes through them.
    /// Call it last: it is kept on the points' surfaces.
    pub fn sway_in_current(&mut self, reach: impl Fn(Vec3) -> f32) {
        for (i, p) in self.points.iter().enumerate() {
            let mut surface = self.surface_overrides.at_or(i, self.surface);
            surface.profile = PROFILE_IN_CURRENT;
            surface.strata_strength = reach(*p).max(0.0);
            surface.seed = 0.0;
            self.surface_overrides.set(i, surface);
        }
    }

    pub fn surface_material(&self) -> SurfaceMaterial {
        self.surface
    }

    pub(crate) fn surface_overrides(&self) -> &PointSurfaces {
        &self.surface_overrides
    }

    /// Where the points are, in the order of [`Self::point_colors`].
    pub(crate) fn point_places(&self) -> &[Vec3] {
        &self.points
    }

    pub(crate) fn point_colors(&self) -> &[Vec4] {
        &self.colors
    }

    pub(crate) fn set_surface_overrides(&mut self, overrides: PointSurfaces) {
        assert_eq!(
            overrides.len(),
            self.points.len(),
            "surface override count must match mesh points"
        );
        self.surface_overrides = overrides;
    }

    /// Paint every point one colour.
    ///
    /// Vertex colour still tints a sampled albedo (`color * texture`). Untextured
    /// meshes keep a white 1×1 albedo, so this is the whole look.
    pub fn paint_all(&mut self, color: Color) {
        let c = color.to_vec4();
        self.colors.fill(c);
    }

    /// Connect 3 or 4 existing points into a face. List them
    /// counter-clockwise as seen from the side the face shows (its front);
    /// the back is not drawn.
    pub fn add_face(&mut self, points: &[PointId]) -> EngineResult<()> {
        if points.len() != 3 && points.len() != 4 {
            return Err(EngineError::InvalidMesh(format!(
                "faces must have 3 or 4 points, got {}",
                points.len()
            )));
        }
        for &p in points {
            if (p.0 as usize) >= self.points.len() {
                return Err(EngineError::InvalidMesh(format!(
                    "face references missing point {}",
                    p.0
                )));
            }
        }
        self.faces.push(points.to_vec());
        Ok(())
    }

    /// A triangle, counter-clockwise seen from its front (see [`Self::add_face`]).
    pub fn add_triangle(&mut self, a: PointId, b: PointId, c: PointId) -> EngineResult<()> {
        self.add_face(&[a, b, c])
    }

    /// A quad, counter-clockwise seen from its front (see [`Self::add_face`]).
    pub fn add_quad(&mut self, a: PointId, b: PointId, c: PointId, d: PointId) -> EngineResult<()> {
        self.add_face(&[a, b, c, d])
    }

    /// Axis-aligned box centered at `center` with full `size` extents.
    pub fn add_box(
        &mut self,
        center: impl Into<Vec3>,
        size: impl Into<Vec3>,
        color: Color,
    ) -> EngineResult<()> {
        let center = center.into();
        let size = size.into();
        ensure_finite3(center, "box center")?;
        ensure_finite3(size, "box size")?;
        if size.x <= 0.0 || size.y <= 0.0 || size.z <= 0.0 {
            return Err(EngineError::InvalidMesh(
                "box size components must be > 0".into(),
            ));
        }
        let half = size * 0.5;
        let corners = [
            center + Vec3::new(-half.x, -half.y, -half.z),
            center + Vec3::new(half.x, -half.y, -half.z),
            center + Vec3::new(half.x, half.y, -half.z),
            center + Vec3::new(-half.x, half.y, -half.z),
            center + Vec3::new(-half.x, -half.y, half.z),
            center + Vec3::new(half.x, -half.y, half.z),
            center + Vec3::new(half.x, half.y, half.z),
            center + Vec3::new(-half.x, half.y, half.z),
        ];
        let base = self.points.len() as u32;
        for c in corners {
            let id = self.add_point(c)?;
            self.set_point_color(id, color)?;
        }
        // Outward-facing quads (CCW from outside): -Z +Z -Y +Y -X +X
        let faces = [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [3, 7, 6, 2],
            [0, 4, 7, 3],
            [1, 2, 6, 5],
        ];
        for face in faces {
            let ids = face.map(|i| PointId(base + i));
            self.add_face(&ids)?;
        }
        Ok(())
    }

    /// Merge every point and face of `other` into `self`, translating by
    /// `translation`. Colors, UVs, normals, per-point surfaces, faces and
    /// albedo carry over; point ids in `other` do not remain valid for the
    /// merged result.
    pub fn append_translated(&mut self, other: &Mesh, translation: Vec3) -> EngineResult<()> {
        let mut ids = Vec::with_capacity(other.points.len());
        for p in &other.points {
            ids.push(self.add_point(*p + translation)?);
        }
        let n = self.points.len() - ids.len();
        self.colors[n..].copy_from_slice(&other.colors);
        self.uvs[n..].copy_from_slice(&other.uvs);
        self.surface_overrides.truncate(n);
        self.surface_overrides.extend_from(&other.surface_overrides);
        if other.has_normals() {
            if self.normals.is_empty() {
                self.normals = vec![Vec3::ZERO; self.points.len()];
            }
            self.normals[n..].copy_from_slice(&other.normals);
        }
        for face in &other.faces {
            let mapped: Vec<PointId> = face.iter().map(|p| ids[p.0 as usize]).collect();
            self.add_face(&mapped)?;
        }
        if let Some(albedo) = &other.albedo {
            if self.albedo.is_none() {
                self.albedo = Some(albedo.clone());
            }
        }
        Ok(())
    }

    /// What casts its shadow far from the eye, where a texel of the shadow
    /// map is most of a metre wide, in this mesh's place: a plain version of
    /// it, or nothing for what lies flat on the ground. Without this it is a
    /// coarser cut of the mesh that the engine makes.
    pub fn set_far_shadow(&mut self, plain: Vec<[Vec3; 3]>) {
        self.far_shadow = Some(plain);
    }

    /// The triangles of the faces from number `first` on.
    pub(crate) fn triangles_from(&self, first: usize) -> impl Iterator<Item = [Vec3; 3]> + '_ {
        let at = |p: PointId| self.points[p.0 as usize];
        (self.faces[first..].iter())
            .flat_map(move |f| (2..f.len()).map(move |k| [at(f[0]), at(f[k - 1]), at(f[k])]))
    }

    /// Build GPU-ready geometry: triangulate faces with flat per-face normals.
    ///
    /// Opaque faces are packed first; [`BuiltMesh::opaque_index_count`] marks the split
    /// so the renderer can draw transparent triangles in a second pass.
    ///
    /// Meshes with authored normals (imported models) are built smooth and
    /// indexed instead, keeping those normals. Points of such a mesh that
    /// have none stay sharp where their faces turn by more than
    /// [`SHARP_DEGREES`], so a box in one mesh with a dome keeps its edges.
    /// A copy with about `fraction` of the triangles (0 to 1), for a far
    /// LOD level: meshoptimizer's edge collapse keeps the silhouette, and
    /// colours, UVs, normals, materials and texture maps carry over. Small
    /// meshes keep at least a few dozen triangles.
    ///
    /// ```no_run
    /// # use engine::prelude::*;
    /// # fn f(part: Mesh) -> EngineResult<Vec<LodLevel>> {
    /// Ok(vec![
    ///     LodLevel::new(part.clone(), 30.0),
    ///     LodLevel::new(part.simplified(0.2), 120.0),
    ///     LodLevel::new(part.simplified(0.04), 600.0),
    /// ])
    /// # }
    /// ```
    pub fn simplified(&self, fraction: f32) -> Mesh {
        let built = self.build();
        let tris = built.indices.len() / 3;
        let fraction = if fraction.is_finite() {
            fraction.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let target = ((tris as f32 * fraction) as usize).max(32);
        if target >= tris || built.positions.is_empty() {
            return self.clone();
        }
        let bytes: &[u8] = bytemuck::cast_slice(&built.positions);
        let Ok(adapter) = meshopt::VertexDataAdapter::new(bytes, 12, 0) else {
            return self.clone();
        };
        // Opaque and see-through triangles are simplified apart, so they
        // stay in their own ranges.
        let split = built.opaque_index_count.min(built.indices.len());
        let mut indices = Vec::with_capacity(target * 3);
        for range in [&built.indices[..split], &built.indices[split..]] {
            if range.is_empty() {
                continue;
            }
            let want = (range.len() as f32 * target as f32 / tris as f32) as usize / 3 * 3;
            let want = want.max(3);
            let mut part = lod_indices(
                range,
                &adapter,
                want,
                0.02,
                self.albedo.as_ref(),
                self.maps.as_ref(),
            );
            if part.is_empty() {
                part = range.to_vec();
            }
            indices.extend(part);
        }
        let mut remap = vec![u32::MAX; built.positions.len()];
        let mut out = Mesh {
            albedo: self.albedo.clone(),
            maps: self.maps.clone(),
            surface: self.surface,
            ..Mesh::default()
        };
        let overrides = built.surface_overrides.len() == built.positions.len();
        let mut face = Vec::with_capacity(3);
        for &i in &indices {
            let i = i as usize;
            if remap[i] == u32::MAX {
                remap[i] = out.points.len() as u32;
                out.points.push(built.positions[i]);
                out.colors.push(built.colors[i]);
                out.uvs.push(built.uvs.get(i).copied().unwrap_or([0.0; 2]));
                out.normals.push(built.normals[i]);
                out.surface_overrides.push(if overrides {
                    built.surface_overrides[i]
                } else {
                    built.surface
                });
            }
            face.push(PointId(remap[i]));
            if face.len() == 3 {
                out.faces.push(std::mem::take(&mut face));
            }
        }
        out
    }

    /// Partition a large static mesh by face centre on an XZ grid.
    /// Each part returns its local offset and a recentred mesh. Triplanar
    /// parts record the source origin so projection, grain and relief stay
    /// continuous under arbitrary placement scales. Faces
    /// stay whole, with their original winding, normals, UVs and maps.
    /// A positive detail size separates faces smaller than that on ALL
    /// axes into their own groups (the third return value is true).
    /// Run on the preparation worker, before creating LODs.
    pub fn spatial_parts(&self, cell: f32, detail: f32) -> Vec<(Vec3, Mesh, bool)> {
        assert!(cell.is_finite() && cell > 0. && detail.is_finite() && detail >= 0.);
        let mut groups = std::collections::BTreeMap::new();
        for face in &self.faces {
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = Vec3::splat(f32::NEG_INFINITY);
            for &id in face {
                let p = self.points[id.0 as usize];
                min = min.min(p);
                max = max.max(p);
            }
            let at = ((min + max) * (0.5 / cell)).floor();
            let tiny = (max - min).max_element() < detail;
            groups
                .entry((at.x as i32, at.z as i32, tiny))
                .or_insert_with(Vec::new)
                .push(face);
        }
        let mut remap = vec![None; self.points.len()];
        groups
            .into_iter()
            .enumerate()
            .map(|(index, ((_, _, tiny), faces))| {
                let mut part = Mesh {
                    albedo: self.albedo.clone(),
                    maps: self.maps.clone(),
                    surface: self.surface,
                    ..Default::default()
                };
                for face in faces {
                    let ids = face
                        .iter()
                        .map(|id| {
                            let i = id.0 as usize;
                            if let Some((group, out)) = remap[i] {
                                if group == index {
                                    return out;
                                }
                            }
                            let out = PointId(part.points.len() as u32);
                            part.points.push(self.points[i]);
                            part.colors.push(self.colors[i]);
                            part.uvs.push(self.uvs[i]);
                            if !self.normals.is_empty() {
                                part.normals.push(self.normals[i]);
                            }
                            if !self.surface_overrides.is_empty() {
                                part.surface_overrides.push(self.surface_overrides[i]);
                            }
                            remap[i] = Some((index, out));
                            out
                        })
                        .collect();
                    part.faces.push(ids);
                }
                let (lo, hi) = part.bounds().expect("group has faces");
                let offset = (lo + hi) * 0.5;
                if let Some(maps) = part.maps.as_mut().filter(|m| m.triplanar > 0.) {
                    maps.triplanar_offset = (Vec3::from(maps.triplanar_offset) + offset).to_array();
                }
                for p in &mut part.points {
                    *p -= offset;
                }
                (offset, part, tiny)
            })
            .collect()
    }

    /// Does the slow part of a spawn now, on this thread (build it on a
    /// worker, spawn it with [`crate::World::spawn_prepared`]).
    pub fn prepare(mut self) -> PreparedMesh {
        let built = self.build();
        let (mut albedo, mut maps) = (self.albedo.take(), self.maps.take());
        pack_maps(&mut albedo, maps.as_mut());
        // On the preparation worker, before the renderer needs either alpha test.
        if let Some(map) = &albedo {
            map.rgba.texel_alpha();
        }
        let key = crate::world::texture_key(albedo.as_ref(), maps.as_ref(), false);
        PreparedMesh {
            built,
            albedo,
            maps,
            key,
        }
    }

    pub fn build(&self) -> BuiltMesh {
        let mut built = if self.has_normals() {
            self.build_indexed(&self.sharp_corners())
        } else {
            self.build_flat()
        };
        // Alpha-tested casters keep their own triangles: a coarser cut
        // through leaf cards would no longer match the texture.
        if !(self.albedo.as_ref()).is_some_and(|a| a.rgba.texel_alpha().non_opaque) {
            match &self.far_shadow {
                Some(plain) => built.add_far_shadow(plain),
                None => built.shadow_lod = shadow_lod(&built),
            }
        }
        built.shrink_to_fit();
        built
    }
    /// Like [`Self::build`], but averages face normals at shared authoring points
    /// so heightfields / ribbons shade as continuous surfaces instead of facets.
    ///
    /// GPU vertices are shared per authoring point (opaque and translucent
    /// ranges stay split), so a heightfield of N×N samples stays N² vertices
    /// rather than six per quad.
    pub fn build_smooth(&self) -> BuiltMesh {
        let mut built = self.build_indexed(&CornerNormals::none());
        built.shrink_to_fit();
        built
    }

    fn build_flat(&self) -> BuiltMesh {
        let mut opaque_faces = Vec::new();
        let mut xlucent_faces = Vec::new();
        for face in &self.faces {
            let transparent = face.iter().any(|p| self.colors[p.0 as usize].w < 0.999);
            if transparent {
                xlucent_faces.push(face.as_slice());
            } else {
                opaque_faces.push(face.as_slice());
            }
        }

        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut colors = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        let mut surfaces = PointSurfaces::new();

        let mut emit = |faces: &[&[PointId]],
                        positions: &mut Vec<Vec3>,
                        normals: &mut Vec<Vec3>,
                        colors: &mut Vec<Vec4>,
                        uvs: &mut Vec<[f32; 2]>,
                        indices: &mut Vec<u32>| {
            for face in faces {
                let tris: [[PointId; 3]; 2] = match face.len() {
                    3 => [[face[0], face[1], face[2]], [face[0], face[0], face[0]]],
                    4 => [[face[0], face[1], face[2]], [face[0], face[2], face[3]]],
                    _ => unreachable!("add_face only allows 3 or 4 points"),
                };
                let tri_count = if face.len() == 3 { 1 } else { 2 };
                for tri in tris.iter().take(tri_count) {
                    let a = self.points[tri[0].0 as usize];
                    let b = self.points[tri[1].0 as usize];
                    let c = self.points[tri[2].0 as usize];
                    let face_n = {
                        let raw = (b - a).cross(c - a);
                        if raw.length_squared() > 0.0 {
                            raw.normalize()
                        } else {
                            Vec3::Y
                        }
                    };
                    let base = positions.len() as u32;
                    positions.push(a);
                    positions.push(b);
                    positions.push(c);
                    normals.extend([face_n, face_n, face_n]);
                    colors.push(self.colors[tri[0].0 as usize]);
                    colors.push(self.colors[tri[1].0 as usize]);
                    colors.push(self.colors[tri[2].0 as usize]);
                    uvs.push(self.uvs[tri[0].0 as usize]);
                    uvs.push(self.uvs[tri[1].0 as usize]);
                    uvs.push(self.uvs[tri[2].0 as usize]);
                    surfaces.extend([
                        self.surface_overrides[tri[0].0 as usize],
                        self.surface_overrides[tri[1].0 as usize],
                        self.surface_overrides[tri[2].0 as usize],
                    ]);
                    indices.extend([base, base + 1, base + 2]);
                }
            }
        };

        emit(
            &opaque_faces,
            &mut positions,
            &mut normals,
            &mut colors,
            &mut uvs,
            &mut indices,
        );
        let opaque_index_count = indices.len();
        emit(
            &xlucent_faces,
            &mut positions,
            &mut normals,
            &mut colors,
            &mut uvs,
            &mut indices,
        );

        BuiltMesh {
            elements: Vec::new(),
            positions,
            normals,
            colors,
            uvs,
            indices,
            opaque_index_count,
            surface: self.surface,
            surface_overrides: surfaces,
            shadow_lod: Vec::new(),
        }
    }

    /// The normal of every corner whose point has no authored one, for a
    /// mesh where other points do: the mean of the faces round the point,
    /// leaving out those that turn away by more than [`SHARP_DEGREES`].
    fn sharp_corners(&self) -> CornerNormals {
        let unset = |p: PointId| self.normals[p.0 as usize] == Vec3::ZERO;
        if !self.normals.contains(&Vec3::ZERO) {
            return CornerNormals::none();
        }
        let area = |face: &[PointId]| {
            let at = |k: usize| self.points[face[k].0 as usize];
            (2..face.len())
                .map(|k| (at(k - 1) - at(0)).cross(at(k) - at(0)))
                .sum::<Vec3>()
        };
        let areas: Vec<Vec3> = self.faces.iter().map(|f| area(f)).collect();
        // The faces round each point, one list after the other.
        let mut ends = vec![0u32; self.points.len() + 1];
        for p in self.faces.iter().flatten().filter(|p| unset(**p)) {
            ends[p.0 as usize + 1] += 1;
        }
        for i in 1..ends.len() {
            ends[i] += ends[i - 1];
        }
        let mut next = ends.clone();
        let mut round = vec![0u32; ends[self.points.len()] as usize];
        for (f, face) in self.faces.iter().enumerate() {
            for p in face.iter().filter(|p| unset(**p)) {
                let slot = &mut next[p.0 as usize];
                round[*slot as usize] = f as u32;
                *slot += 1;
            }
        }
        let least = SHARP_DEGREES.to_radians().cos();
        let faces = self.faces.iter().zip(&areas).map(|(face, own)| {
            let own = own.try_normalize().unwrap_or(Vec3::Y);
            let mut corners = [Vec3::ZERO; 4];
            for (corner, p) in corners.iter_mut().zip(face) {
                if unset(*p) {
                    let i = p.0 as usize;
                    *corner = round[ends[i] as usize..ends[i + 1] as usize]
                        .iter()
                        .map(|&f| areas[f as usize])
                        .filter(|n| n.normalize_or_zero().dot(own) >= least)
                        .sum::<Vec3>()
                        .try_normalize()
                        .unwrap_or(own);
                }
            }
            corners
        });
        CornerNormals {
            faces: faces.collect(),
        }
    }

    /// Indexed bake: one GPU vertex per authoring point per opacity pass, and
    /// one more for each other normal that `sharp` gives a point's corners.
    fn build_indexed(&self, sharp: &CornerNormals) -> BuiltMesh {
        let mut opaque_faces = Vec::new();
        let mut xlucent_faces = Vec::new();
        for (f, face) in self.faces.iter().enumerate() {
            let transparent = face.iter().any(|p| self.colors[p.0 as usize].w < 0.999);
            if transparent {
                xlucent_faces.push((f, face.as_slice()));
            } else {
                opaque_faces.push((f, face.as_slice()));
            }
        }

        let smooth_normals = self.averaged_vertex_normals();
        // Authoring point -> GPU vertex; reset between opacity passes so each
        // pass gets its own vertices (they may differ in alpha blending).
        let mut remap = vec![u32::MAX; self.points.len()];
        // The same for the corners that have a normal of their own.
        let mut cornered: crate::fast_map::HashMap<(u32, [u32; 3]), u32> = Default::default();
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut colors = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::with_capacity(self.faces.iter().map(|f| (f.len() - 2) * 3).sum());
        let mut surfaces = PointSurfaces::new();

        let mut emit = |faces: &[(usize, &[PointId])],
                        remap: &mut [u32],
                        positions: &mut Vec<Vec3>,
                        normals: &mut Vec<Vec3>,
                        colors: &mut Vec<Vec4>,
                        uvs: &mut Vec<[f32; 2]>,
                        indices: &mut Vec<u32>| {
            remap.fill(u32::MAX);
            cornered.clear();
            for &(f, face) in faces {
                let tris: [[PointId; 3]; 2] = match face.len() {
                    3 => [[face[0], face[1], face[2]], [face[0], face[0], face[0]]],
                    4 => [[face[0], face[1], face[2]], [face[0], face[2], face[3]]],
                    _ => unreachable!("add_face only allows 3 or 4 points"),
                };
                let tri_count = if face.len() == 3 { 1 } else { 2 };
                for tri in tris.iter().take(tri_count) {
                    let a = self.points[tri[0].0 as usize];
                    let b = self.points[tri[1].0 as usize];
                    let c = self.points[tri[2].0 as usize];
                    let face_n = {
                        let raw = (b - a).cross(c - a);
                        if raw.length_squared() > 0.0 {
                            raw.normalize()
                        } else {
                            Vec3::Y
                        }
                    };
                    let mut gpu = [0u32; 3];
                    for k in 0..3 {
                        let pi = tri[k].0 as usize;
                        let own = sharp.of(f, face, tri[k]);
                        let slot = match own {
                            Some(n) => cornered
                                .entry((tri[k].0, n.to_array().map(f32::to_bits)))
                                .or_insert(u32::MAX),
                            None => &mut remap[pi],
                        };
                        if *slot == u32::MAX {
                            *slot = positions.len() as u32;
                            positions.push(self.points[pi]);
                            let mut n = match (own, self.normals.get(pi)) {
                                (Some(n), _) => n,
                                (None, Some(&a)) if a != Vec3::ZERO => a,
                                _ => smooth_normals[pi],
                            };
                            if n.length_squared() < 1e-10 {
                                n = face_n;
                            }
                            normals.push(n);
                            colors.push(self.colors[pi]);
                            uvs.push(self.uvs[pi]);
                            surfaces.push(self.surface_overrides[pi]);
                        }
                        gpu[k] = *slot;
                    }
                    indices.extend(gpu);
                }
            }
        };

        emit(
            &opaque_faces,
            &mut remap,
            &mut positions,
            &mut normals,
            &mut colors,
            &mut uvs,
            &mut indices,
        );
        let opaque_index_count = indices.len();
        emit(
            &xlucent_faces,
            &mut remap,
            &mut positions,
            &mut normals,
            &mut colors,
            &mut uvs,
            &mut indices,
        );

        BuiltMesh {
            elements: Vec::new(),
            positions,
            normals,
            colors,
            uvs,
            indices,
            opaque_index_count,
            surface: self.surface,
            surface_overrides: surfaces,
            shadow_lod: Vec::new(),
        }
    }

    fn averaged_vertex_normals(&self) -> Vec<Vec3> {
        let mut accum = vec![Vec3::ZERO; self.points.len()];
        for face in &self.faces {
            let tris: [[PointId; 3]; 2] = match face.len() {
                3 => [[face[0], face[1], face[2]], [face[0], face[0], face[0]]],
                4 => [[face[0], face[1], face[2]], [face[0], face[2], face[3]]],
                _ => continue,
            };
            let tri_count = if face.len() == 3 { 1 } else { 2 };
            for tri in tris.iter().take(tri_count) {
                let a = self.points[tri[0].0 as usize];
                let b = self.points[tri[1].0 as usize];
                let c = self.points[tri[2].0 as usize];
                let raw = (b - a).cross(c - a);
                if raw.length_squared() <= 0.0 {
                    continue;
                }
                // Area-weighted (unnormalized cross).
                accum[tri[0].0 as usize] += raw;
                accum[tri[1].0 as usize] += raw;
                accum[tri[2].0 as usize] += raw;
            }
        }
        accum
            .into_iter()
            .map(|n| {
                if n.length_squared() > 0.0 {
                    n.normalize()
                } else {
                    Vec3::Y
                }
            })
            .collect()
    }
}

/// Reduce a visible mesh before packing it or sharing its maps with a far model.
/// Position-only clustering can join opposite sides of a UV seam. On an atlas
/// that stretches unrelated patches of the map across the new triangles.
pub(crate) fn lod_indices(
    indices: &[u32],
    vertices: &meshopt::VertexDataAdapter<'_>,
    target: usize,
    error: f32,
    albedo: Option<&AlbedoMap>,
    maps: Option<&MaterialMaps>,
) -> Vec<u32> {
    let cut = meshopt::simplify(
        indices,
        vertices,
        target,
        error,
        meshopt::SimplifyOptions::None,
        None,
    );
    let uses_uvs = maps.is_none_or(|m| m.triplanar <= 0.0)
        && (albedo.is_some()
            || maps.is_some_and(|m| m.normal.is_some() || m.orm.is_some() || m.emissive.is_some()));
    if cut.len() > target * 2 && !uses_uvs {
        meshopt::simplify_sloppy(&cut, vertices, target, error, None)
    } else {
        cut
    }
}

/// Triangulated mesh with normals, ready for GPU upload (advanced / internal).
#[derive(Clone, Debug, Default, engine_shelf::Keep)]
pub struct BuiltMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub colors: Vec<Vec4>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    /// Indices `[0..opaque_index_count)` are opaque; the rest use alpha blending.
    pub opaque_index_count: usize,
    pub surface: SurfaceMaterial,
    /// Optional per-vertex materials for imported multi-material meshes.
    pub surface_overrides: PointSurfaces,
    /// Optional per-vertex breakable element ids (see [`crate::building`]):
    /// 0 is none, otherwise the vertex disappears when its element breaks.
    pub elements: Vec<u32>,
    /// A coarser cut of the same vertices for the far sun cascade, whose
    /// texels are a metre and more across (empty: the mesh draws its own
    /// triangles there). See [`shadow_lod`].
    pub shadow_lod: Vec<u32>,
}

/// How far two faces may turn from each other and still be shaded as one
/// round surface, where a mesh gives normals to some of its points only: a
/// post with eight sides or more is round, a box and a hexagon have edges.
pub const SHARP_DEGREES: f32 = 50.0;

/// A normal for each corner of each face, zero where the point has one.
struct CornerNormals {
    /// By face; empty: every corner takes its point's.
    faces: Vec<[Vec3; 4]>,
}

impl CornerNormals {
    fn none() -> Self {
        Self { faces: Vec::new() }
    }

    fn of(&self, f: usize, face: &[PointId], p: PointId) -> Option<Vec3> {
        let k = face.iter().position(|q| *q == p)?;
        self.faces.get(f).map(|c| c[k]).filter(|n| *n != Vec3::ZERO)
    }
}

/// Fewest triangles a mesh may have to get a [`BuiltMesh::shadow_lod`], and
/// the most that are cut edge by edge.
const SHADOW_LOD_TRIS: std::ops::RangeInclusive<usize> = 128..=4096;
/// How far a cut may lie from its mesh, in metres (a bigger one's points this
/// near each other become one): under a texel of the far cascade.
const SHADOW_LOD_OFF_M: f32 = 0.6;

/// About a sixth of `built`'s triangles over the same vertices, for the
/// far sun cascade: the coarse levels of rocks and props, drawn
/// there by the hundred thousand, were three quarters of that cascade's
/// cost (Oakhaven market, RTX 5070). Edge collapse with an error under 4 %
/// of the mesh's size and under [`SHADOW_LOD_OFF_M`] keeps the outline well
/// inside a far texel. A bigger
/// mesh (a piece of a city, every window frame of it) has its points drawn
/// together within [`SHADOW_LOD_OFF_M`] instead, which is quick and takes
/// loose parts too. Empty for meshes of few triangles, with see-through
/// parts, or that would not lose at least 40 % of their triangles.
pub(crate) fn shadow_lod(built: &BuiltMesh) -> Vec<u32> {
    let tris = built.indices.len() / 3;
    if tris < *SHADOW_LOD_TRIS.start() || built.opaque_index_count != built.indices.len() {
        return Vec::new();
    }
    // Flat-shaded meshes repeat each corner per face: weld by position, so
    // edges can collapse, and map the result back to original vertices.
    let points: Vec<[f32; 3]> = built.positions.iter().map(|p| p.to_array()).collect();
    let (count, remap) = meshopt::generate_vertex_remap(&points, Some(&built.indices));
    let welded = meshopt::remap_index_buffer(Some(&built.indices), count, &remap);
    let welded_points = meshopt::remap_vertex_buffer(&points, count, &remap);
    let Ok(adapter) = meshopt::VertexDataAdapter::new(bytemuck::cast_slice(&welded_points), 12, 0)
    else {
        return Vec::new();
    };
    // A share of its size, but never more metres than a far texel hides:
    // 4 % of a street of roofs is more than a roof.
    let off = (SHADOW_LOD_OFF_M / meshopt::simplify_scale(&adapter).max(1e-6)).min(0.04);
    let cut = if tris > *SHADOW_LOD_TRIS.end() {
        meshopt::simplify_sloppy(&welded, &adapter, 96, off, None)
    } else {
        let target = (tris / 6).max(32) * 3;
        meshopt::simplify(
            &welded,
            &adapter,
            target,
            off,
            meshopt::SimplifyOptions::None,
            None,
        )
    };
    if cut.is_empty() || cut.len() * 10 > built.indices.len() * 6 {
        return Vec::new();
    }
    let mut original = vec![u32::MAX; count];
    for (i, &w) in remap.iter().enumerate() {
        if let Some(slot) = original.get_mut(w as usize) {
            if *slot == u32::MAX {
                *slot = i as u32;
            }
        }
    }
    cut.iter().map(|&w| original[w as usize]).collect()
}

impl BuiltMesh {
    /// Its shadow far away is that of `plain` ([`Mesh::set_far_shadow`]).
    fn add_far_shadow(&mut self, plain: &[[Vec3; 3]]) {
        if self.positions.is_empty() {
            return;
        }
        // Empty would mean "its own triangles": one without a face.
        self.shadow_lod = if plain.is_empty() {
            vec![0; 3]
        } else {
            Vec::new()
        };
        for triangle in plain {
            for &p in triangle {
                self.shadow_lod.push(self.positions.len() as u32);
                self.positions.push(p);
                self.normals.push(Vec3::Y);
                self.colors.push(self.colors[0]);
                self.uvs.push([0.0; 2]);
                if let Some(s) = self.surface_overrides.get(0) {
                    self.surface_overrides.push(s);
                }
            }
        }
    }

    /// The triangles as three indices each.
    pub(crate) fn triangle_indices(&self) -> Vec<[u32; 3]> {
        self.indices
            .chunks_exact(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect()
    }

    /// Gives back room the lists grew into but do not use. A mesh is built
    /// by pushing, so its lists end up to twice as long as they need to be;
    /// a mesh kept in the world's memory (a close-up level that leaves the
    /// card and comes back) holds that room for the whole game.
    pub fn shrink_to_fit(&mut self) {
        self.positions.shrink_to_fit();
        self.normals.shrink_to_fit();
        self.colors.shrink_to_fit();
        self.uvs.shrink_to_fit();
        self.indices.shrink_to_fit();
        self.surface_overrides.shrink_to_fit();
        self.elements.shrink_to_fit();
        self.shadow_lod.shrink_to_fit();
    }

    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }

    pub fn index_count(&self) -> usize {
        self.indices.len()
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    pub(crate) fn to_interleaved(&self) -> Vec<Vertex> {
        self.positions
            .iter()
            .zip(self.normals.iter())
            .enumerate()
            .map(|(i, (p, n))| Vertex {
                position: (*p).into(),
                normal: (*n).into(),
                color: self.colors[i].into(),
                uv: self.uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                surface: {
                    let m = self.surface_overrides.at_or(i, self.surface);
                    [m.roughness, m.metallic, m.emission, m.detail_scale]
                },
                surface2: {
                    let m = self.surface_overrides.at_or(i, self.surface);
                    [m.strata_strength, m.seed, m.warp_strength, m.noise_gain]
                },
                surface3: {
                    let m = self.surface_overrides.at_or(i, self.surface);
                    [
                        m.orientation[0],
                        m.orientation[1],
                        m.orientation[2],
                        m.profile,
                    ]
                },
                surface4: {
                    let m = self.surface_overrides.at_or(i, self.surface);
                    [
                        m.coverage_direction[0],
                        m.coverage_direction[1],
                        m.coverage_direction[2],
                        m.coverage_level,
                    ]
                },
                surface5: {
                    let m = self.surface_overrides.at_or(i, self.surface);
                    [
                        m.coverage_softness,
                        m.coverage_strength,
                        m.overlay_roughness,
                        m.overlay_metallic,
                    ]
                },
                element: {
                    let m = self.surface_overrides.at_or(i, self.surface);
                    let channel =
                        (m.glow_channel.min(GLOW_CHANNELS as u8 - 1) as u32) << ELEMENT_BITS;
                    (self.elements.get(i).copied().unwrap_or(0) & ELEMENT_MASK) | channel
                },
            })
            .collect()
    }

    pub fn append_translated(&mut self, other: &BuiltMesh, translation: Vec3) {
        if self.opaque_index_count == self.indices.len()
            && self.elements.is_empty()
            && other.elements.is_empty()
        {
            self.append_after_opaque(other, translation);
            return;
        }
        // Preserve opaque-then-transparent ordering across both meshes.
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut colors = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        let mut surfaces = PointSurfaces::new();

        let mut push_range = |src: &BuiltMesh,
                              index_start: usize,
                              index_end: usize,
                              translation: Vec3,
                              positions: &mut Vec<Vec3>,
                              normals: &mut Vec<Vec3>,
                              colors: &mut Vec<Vec4>,
                              uvs: &mut Vec<[f32; 2]>,
                              indices: &mut Vec<u32>| {
            let mut remap = vec![u32::MAX; src.positions.len()];
            for &old in &src.indices[index_start..index_end] {
                let i = old as usize;
                if remap[i] == u32::MAX {
                    remap[i] = positions.len() as u32;
                    positions.push(src.positions[i] + translation);
                    normals.push(src.normals[i]);
                    colors.push(src.colors[i]);
                    uvs.push(src.uvs.get(i).copied().unwrap_or([0.0, 0.0]));
                    surfaces.push(src.surface_overrides.at_or(i, src.surface));
                }
                indices.push(remap[i]);
            }
        };

        push_range(
            self,
            0,
            self.opaque_index_count,
            Vec3::ZERO,
            &mut positions,
            &mut normals,
            &mut colors,
            &mut uvs,
            &mut indices,
        );
        push_range(
            other,
            0,
            other.opaque_index_count,
            translation,
            &mut positions,
            &mut normals,
            &mut colors,
            &mut uvs,
            &mut indices,
        );
        let opaque_index_count = indices.len();
        push_range(
            self,
            self.opaque_index_count,
            self.indices.len(),
            Vec3::ZERO,
            &mut positions,
            &mut normals,
            &mut colors,
            &mut uvs,
            &mut indices,
        );
        push_range(
            other,
            other.opaque_index_count,
            other.indices.len(),
            translation,
            &mut positions,
            &mut normals,
            &mut colors,
            &mut uvs,
            &mut indices,
        );

        self.positions = positions;
        self.normals = normals;
        self.colors = colors;
        self.uvs = uvs;
        self.surface_overrides = surfaces;
        self.indices = indices;
        self.opaque_index_count = opaque_index_count;
    }

    /// [`Self::append_translated`] for a mesh with no see-through part:
    /// `other`'s triangles go on the end in place, opaque ones first. A
    /// model of many parts (a glTF file) is gathered this way; copying the
    /// whole of what was gathered for every part made that quadratic.
    fn append_after_opaque(&mut self, other: &BuiltMesh, translation: Vec3) {
        let n = self.positions.len();
        self.normals.resize(n, Vec3::Y);
        self.colors.resize(n, Vec4::ONE);
        self.uvs.resize(n, [0.0, 0.0]);
        while self.surface_overrides.len() < n {
            self.surface_overrides.push(self.surface);
        }
        self.surface_overrides.truncate(n);
        let more = other.positions.len();
        self.positions.reserve(more);
        self.normals.reserve(more);
        self.colors.reserve(more);
        self.uvs.reserve(more);
        self.surface_overrides.reserve(more);
        self.indices.reserve(other.indices.len());
        let mut remap = vec![u32::MAX; more];
        for &old in &other.indices {
            let i = old as usize;
            if remap[i] == u32::MAX {
                remap[i] = self.positions.len() as u32;
                self.positions.push(other.positions[i] + translation);
                self.normals.push(other.normals[i]);
                self.colors.push(other.colors[i]);
                self.uvs
                    .push(other.uvs.get(i).copied().unwrap_or([0.0, 0.0]));
                self.surface_overrides
                    .push(other.surface_overrides.at_or(i, other.surface));
            }
            self.indices.push(remap[i]);
        }
        self.opaque_index_count =
            self.indices.len() - (other.indices.len() - other.opaque_index_count);
    }
}

/// Number of glow channels ([`SurfaceMaterial::glow_channel`]).
pub const GLOW_CHANNELS: usize = 16;
/// The vertex's `element` word: breakable element in the low bits, glow
/// channel in the top four.
pub(crate) const ELEMENT_BITS: u32 = 28;
pub(crate) const ELEMENT_MASK: u32 = (1 << ELEMENT_BITS) - 1;

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
    pub uv: [f32; 2],
    pub surface: [f32; 4],
    pub surface2: [f32; 4],
    pub surface3: [f32; 4],
    pub surface4: [f32; 4],
    pub surface5: [f32; 4],
    /// Breakable element (1-based, 0 = none) in the low 28 bits: hidden
    /// once its bit is set. The top four bits are the glow channel.
    pub element: u32,
}

/// A [`Vertex`] packed for the GPU: 48 bytes instead of 132. On the card
/// it is split: [`CardVertex`] (36 bytes) for every point, [`CardExtra`]
/// only for meshes that need it. Its surface is a row of the table all meshes share
/// ([`crate::render::surface_rows`]), named by `surface`; the vertex
/// shaders read it there. Kept at full precision: position, texture
/// coordinates and, in the row, the noise scale and seed (a tiny error
/// there would move a pattern). Packed: the normal as 16-bit signed
/// fractions (error under 0.00002), the colour and `vary` as half floats.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GpuVertex {
    pub position: [f32; 3],
    pub normal: [i16; 3],
    /// The number of its row in the surface table.
    pub surface: u16,
    pub color: [u16; 4],
    pub uv: [f32; 2],
    /// What differs from point to point in vegetation and stands in for the
    /// row's `surface2` there: wind, tuft, occlusion, kind. Else zero.
    pub vary: [u16; 4],
    pub element: u32,
}

const _: () = assert!(std::mem::size_of::<GpuVertex>() == 48);

pub(crate) fn half4(v: [f32; 4]) -> [u16; 4] {
    v.map(|x| half::f16::from_f32(x).to_bits())
}

/// A tuft's random number on the face of the die the shader throws with it
/// (`veg_tuft_normal`: 0 to 1023), so half precision never turns it over to
/// the next face and the tuft to another light.
fn on_tuft_die(tuft: f32) -> f32 {
    match (0.0..=1.0).contains(&tuft) {
        true => (tuft * 1023.0 + 0.5).floor() / 1023.0,
        false => tuft,
    }
}

fn snorm16(x: f32) -> i16 {
    // NaN becomes 0.
    (x.clamp(-1.0, 1.0) * 32767.0).round() as i16
}

impl Vertex {
    /// The packed form the GPU reads (see [`GpuVertex`]), with the number
    /// of its [`Self::surface_row`].
    pub fn to_gpu(self, surface: u16) -> GpuVertex {
        let vary = if self.varies() {
            let [wind, tuft, occlusion, kind] = self.surface2;
            half4([wind, on_tuft_die(tuft), occlusion, kind])
        } else {
            [0; 4]
        };
        GpuVertex {
            position: self.position,
            normal: self.normal.map(snorm16),
            surface,
            color: half4(self.color),
            uv: self.uv,
            vary,
            element: self.element,
        }
    }

    /// Whether its `surface2` goes into the vertex: the same test as the
    /// shaders' `mesh_surface2`.
    fn varies(&self) -> bool {
        crate::render::gpu_mesh::vertex_sways(half::f16::from_f32(self.surface3[3]).to_f32())
    }

    /// Its surface as a row of the shared table.
    pub fn surface_row(&self, own_color: bool) -> crate::render::surface_rows::SurfaceRow {
        let two = |v: [f32; 4]| -> [u32; 2] { bytemuck::cast(half4(v)) };
        let surface2 = if self.varies() {
            [0; 4]
        } else {
            self.surface2.map(f32::to_bits)
        };
        let [a, b, c, d] = self.surface.map(f32::to_bits);
        let [e, f, g, h] = surface2;
        let [i, j] = two(self.surface3);
        let [k, l] = two(self.surface4);
        let [m, n] = two(self.surface5);
        // The glow channel belongs to the surface: a point that only glows
        // needs no extras (see `GpuVertex::extra`).
        let glow = self.element >> ELEMENT_BITS;
        crate::render::surface_rows::SurfaceRow([
            a,
            b,
            c,
            d,
            e,
            f,
            g,
            h,
            i,
            j,
            k,
            l,
            m,
            n,
            glow,
            own_color.into(),
        ])
    }
}

/// What a point holds on the card for every mesh: 36 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct CardVertex {
    pub position: [f32; 3],
    pub normal: [i16; 3],
    pub surface: u16,
    pub color: [u16; 4],
    pub uv: [f32; 2],
}

const _: () = assert!(std::mem::size_of::<CardVertex>() == 36);

/// What only some points need, kept apart on the card (12 bytes): the
/// plants' `vary` and the breakable element. Meshes without either share
/// one buffer of zeros for it (`render::geometry`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct CardExtra {
    pub vary: [u16; 4],
    pub element: u32,
}

const _: () = assert!(std::mem::size_of::<CardExtra>() == 12);

impl GpuVertex {
    /// The card's part of every point.
    pub fn card(&self) -> CardVertex {
        CardVertex {
            position: self.position,
            normal: self.normal,
            surface: self.surface,
            color: self.color,
            uv: self.uv,
        }
    }

    /// The part only some points need. The glow channel is not in it: it is
    /// in the point's surface row.
    pub fn extra(&self) -> CardExtra {
        CardExtra {
            vary: self.vary,
            element: self.element & ELEMENT_MASK,
        }
    }

    /// Whether the point needs [`CardExtra`] at all.
    pub fn needs_extra(&self) -> bool {
        self.extra() != CardExtra::default()
    }

    /// Buffer slot 0: [`CardVertex`].
    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<CardVertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            vertex_attr(0, 0, wgpu::VertexFormat::Float32x3),
            // (The shaders take xyz; w is half of what follows.)
            vertex_attr(1, 12, wgpu::VertexFormat::Snorm16x4),
            vertex_attr(4, 18, wgpu::VertexFormat::Uint16),
            vertex_attr(2, 20, wgpu::VertexFormat::Float16x4),
            vertex_attr(3, 28, wgpu::VertexFormat::Float32x2),
        ],
    };

    /// Buffer slot 2: [`CardExtra`], read at the same point index.
    pub const EXTRA_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<CardExtra>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            vertex_attr(5, 0, wgpu::VertexFormat::Float16x4),
            vertex_attr(14, 8, wgpu::VertexFormat::Uint32),
        ],
    };
}

const fn vertex_attr(
    shader_location: u32,
    offset: u64,
    format: wgpu::VertexFormat,
) -> wgpu::VertexAttribute {
    wgpu::VertexAttribute {
        offset,
        shader_location,
        format,
    }
}

/// One placed copy of a mesh as the GPU reads it: 64 bytes. The model
/// matrix is affine, so only its top three rows are kept (`rows[i]` is row
/// `i`: x, y and z of the three axes and the place); the shaders build the
/// matrix again with `instance_model`. The tint is linear RGBA in half
/// floats.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct InstanceRaw {
    pub rows: [[f32; 4]; 3],
    /// Linear RGBA multiply (white = authored look), half floats.
    pub tint: [u16; 4],
    /// The mesh's slot in the renderer's material table (texture arrays),
    /// stamped when the instances are uploaded.
    pub material: u32,
    /// 1 when it stands outside the land's curve
    /// ([`crate::world::World::set_outside_curve`]).
    pub outside_curve: u32,
}

const _: () = assert!(std::mem::size_of::<InstanceRaw>() == 64);

/// WGSL that turns an instance's three rows back into its model matrix
/// (prepended to every shader that reads [`InstanceRaw`]).
pub(crate) const INSTANCE_MODEL_WGSL: &str = "
fn instance_model(r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>) -> mat4x4<f32> {
    return mat4x4<f32>(
        vec4<f32>(r0.x, r1.x, r2.x, 0.0),
        vec4<f32>(r0.y, r1.y, r2.y, 0.0),
        vec4<f32>(r0.z, r1.z, r2.z, 0.0),
        vec4<f32>(r0.w, r1.w, r2.w, 1.0),
    );
}
";

impl InstanceRaw {
    pub fn from_matrix(m: glam::Mat4) -> Self {
        Self::from_matrix_tint(m, crate::color::Color::WHITE)
    }

    pub fn from_matrix_tint(m: glam::Mat4, tint: crate::color::Color) -> Self {
        let t = m.transpose();
        Self {
            rows: [
                t.x_axis.to_array(),
                t.y_axis.to_array(),
                t.z_axis.to_array(),
            ],
            tint: half4([tint.r, tint.g, tint.b, tint.a]),
            material: 0,
            outside_curve: 0,
        }
    }

    /// The model matrix again (the bottom row is 0, 0, 0, 1).
    pub fn model(&self) -> glam::Mat4 {
        let [r0, r1, r2] = self.rows.map(glam::Vec4::from_array);
        glam::Mat4::from_cols(r0, r1, r2, glam::Vec4::W).transpose()
    }

    /// The tint's alpha.
    pub fn alpha(&self) -> f32 {
        half::f16::from_bits(self.tint[3]).to_f32()
    }

    pub const LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<InstanceRaw>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &[
            vertex_attr(6, 0, wgpu::VertexFormat::Float32x4),
            vertex_attr(7, 16, wgpu::VertexFormat::Float32x4),
            vertex_attr(8, 32, wgpu::VertexFormat::Float32x4),
            vertex_attr(10, 48, wgpu::VertexFormat::Float16x4),
            vertex_attr(15, 56, wgpu::VertexFormat::Uint32),
            vertex_attr(9, 60, wgpu::VertexFormat::Uint32),
        ],
    };
}

#[test]
fn an_instance_keeps_its_matrix_in_three_rows() {
    let m = glam::Mat4::from_scale_rotation_translation(
        glam::Vec3::new(1.5, 0.5, 2.0),
        glam::Quat::from_euler(glam::EulerRot::YXZ, 0.7, -0.2, 0.3),
        glam::Vec3::new(1200.5, -3.25, 88.0),
    );
    let raw =
        InstanceRaw::from_matrix_tint(m, crate::color::Color::rgb01_unchecked(1.0, 0.5, 0.25));
    assert_eq!(raw.model(), m);
    assert_eq!(raw.rows[0][3], 1200.5);
    assert_eq!(raw.alpha(), 1.0);
    assert_eq!(half::f16::from_bits(raw.tint[1]).to_f32(), 0.5);
}

#[test]
fn a_map_unpacked_ahead_is_taken_once_and_never_kept() {
    let raw: MapBytes = (0..64 * 1024u32).map(|i| (i / 900) as u8).collect();
    let mut map = raw.clone();
    map.pack();
    let held = |m: &MapBytes| m.0.warm.lock().unwrap().is_some();
    let warm = WarmMaps::of(vec![map.clone(), raw.clone()]);
    assert!(held(&map) && !held(&raw));
    assert!(map.take_texels() == raw.texels() && !held(&map));
    assert!(map.take_texels() == raw.texels(), "also without");
    map.warm();
    drop(warm);
    assert!(!held(&map), "nobody took it");
}

#[test]
fn a_mesh_that_waits_in_the_file_comes_back_the_same() {
    let mut m = Mesh::new();
    for k in 0..40 {
        m.add_box((k as f32, 1., 0.), (0.8, 2., 2.), crate::rgb(10, k, 30))
            .unwrap();
    }
    let was = m.prepare();
    let waits = WaitingMesh::from(was.clone());
    assert!(waits.rest.vertex_count() == 0 && waits.positions.len() == was.vertex_count());
    let back = PreparedMesh::from(waits);
    assert_eq!(format!("{:?}", back.built), format!("{:?}", was.built));
}

#[test]
fn spatial_parts_preserve_triplanar_phase() {
    let mut m = Mesh::new();
    for x in [46., 50.] {
        m.add_box((x, 1., 0.), (4., 2., 2.), crate::rgb(10, 20, 30))
            .unwrap();
    }
    m.set_material_maps(MaterialMaps {
        triplanar: 3.7,
        ..Default::default()
    })
    .unwrap();
    let parts = m.spatial_parts(48., 0.);
    assert!(parts.len() >= 2);
    for (offset, part, _) in parts {
        assert!(offset.x > 40.);
        let shift = Vec3::from(part.maps.unwrap().triplanar_offset);
        assert_eq!(offset, shift);
        assert!(part.points.iter().all(|p| m.points.contains(&(*p + shift))));
    }
}

#[test]
fn spatial_parts_keep_faces_and_offsets() {
    let mut m = Mesh::box_at(Vec3::splat(1.), Vec3::ONE, Color::WHITE).unwrap();
    m.add_box(Vec3::new(80., 1., 1.), Vec3::splat(0.06), Color::WHITE)
        .unwrap();
    let parts = m.spatial_parts(32., 0.1);
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].0, Vec3::ONE);
    assert!(!parts[0].2 && parts[1].2);
    assert_eq!(
        parts
            .iter()
            .map(|(_, m, _)| m.build().indices.len() / 3)
            .sum::<usize>(),
        24
    );
}

#[cfg(test)]
mod rift_tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn a_rift_is_a_closed_lens_facing_z_and_opacity_reaches_every_point() {
        let m = Mesh::rift_opening(1.6, 2.6, 0.22, 7).unwrap();
        let built = m.build();
        // Every triangle faces +Z (counter-clockwise seen from the front).
        for t in built.indices.chunks(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| built.positions[i as usize]);
            assert!((b - a).cross(c - a).z > 0.0, "a rift triangle faces away");
        }
        let (w, h) = crate::portal::opening_extents(&built);
        assert!(
            w > 0.5 && w <= 0.8 && h > 1.0 && h <= 1.3,
            "extents {w} x {h}"
        );
        let see = m.clone().opening_opacity(0.6).unwrap();
        assert!(see.colors.iter().all(|c| (c.w - 0.6).abs() < 1e-6));
        let clear = m.clone().opening_opacity_centre(0.4, 0.9).unwrap();
        assert!((clear.colors[0].w - 0.4).abs() < 1e-6, "the centre");
        assert!(clear.colors[1..].iter().all(|c| (c.w - 0.9).abs() < 1e-6));
        assert!(Mesh::rift_opening(1.0, 1.0, 0.7, 1).is_err());
    }
}

#[cfg(test)]
mod map_bytes_tests {
    use super::*;

    #[test]
    fn copies_of_a_map_share_bytes_until_one_is_written() {
        let a = AlbedoMap {
            width: 1,
            height: 2,
            rgba: vec![1, 2, 3, 4, 5, 6, 7, 8].into(),
        };
        assert!(!a.rgba.is_shared());
        let mut b = a.clone();
        assert!(b.rgba.shares(&a.rgba), "a clone shares the texels");
        assert!(a.rgba.is_shared() && b.rgba.is_shared());
        b.rgba[0] = 9;
        assert!(!b.rgba.shares(&a.rgba), "writing copies them first");
        assert_eq!(a.rgba[0], 1, "the original is unchanged");
        assert_ne!(a.rgba.content_hash(), b.rgba.content_hash());
        b.rgba[0] = 1;
        assert_eq!(a.rgba.content_hash(), b.rgba.content_hash());
        // The hash is kept with the bytes: it must follow every write.
        let mut c = b.clone();
        c.rgba[7] = 0;
        for map in [&a, &b, &c] {
            let fresh = crate::world::content_hash(&map.rgba);
            assert_eq!(map.rgba.content_hash(), fresh);
        }
        assert_ne!(c.rgba.content_hash(), b.rgba.content_hash());
        assert_eq!(c.rgba.clone().into_vec(), [1, 2, 3, 4, 5, 6, 7, 0]);
        assert_eq!(&b.rgba[..], &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(b.rgba.clone().into_vec().len(), 8);
        assert_eq!(format!("{:?}", a.rgba), "MapBytes(8 bytes)");
    }
}

#[cfg(test)]
mod sharp_corner_tests {
    use super::*;

    /// A post round Y with `sides` sides, its points shared and without normals.
    fn post(m: &mut Mesh, sides: u32) {
        let at = |i: u32, y: f32| {
            let a = i as f32 / sides as f32 * std::f32::consts::TAU;
            Vec3::new(a.sin(), y, a.cos())
        };
        let ids: Vec<[PointId; 2]> = (0..sides)
            .map(|i| [0.0, 1.0].map(|y| m.add_point(at(i, y)).unwrap()))
            .collect();
        for i in 0..sides as usize {
            let ([a, b], [c, d]) = (ids[i], ids[(i + 1) % sides as usize]);
            m.add_face(&[a, c, d, b]).unwrap();
        }
    }

    /// A lawn with a normal of its own, as many builders lay them.
    fn lawn(m: &mut Mesh) {
        let ids = [(-9.0, -9.0), (-9.0, 9.0), (9.0, 9.0), (9.0, -9.0)].map(|(x, z)| {
            let id = m.add_point(Vec3::new(x, 0.0, z)).unwrap();
            m.set_point_normal(id, Vec3::Y).unwrap();
            id
        });
        m.add_face(&ids).unwrap();
    }

    /// Every normal of the built mesh is one of the box's six.
    fn square(b: &BuiltMesh) -> bool {
        b.normals.iter().all(|n| n.abs().max_element() > 0.999)
    }

    #[test]
    fn a_box_keeps_its_edges_beside_faces_with_normals() {
        let mut m = Mesh::new();
        m.add_box(Vec3::Y, Vec3::ONE, Color::WHITE).unwrap();
        assert!(square(&m.build()));
        lawn(&mut m);
        let built = m.build();
        assert!(square(&built), "{:?}", built.normals);
        assert_eq!(built.positions.len(), 24 + 4);
        // Asked for by name, it is round as before.
        assert!(!square(&m.build_smooth()));
    }

    #[test]
    fn a_post_of_many_sides_stays_round_there_and_a_hexagon_does_not() {
        for (sides, corners) in [(6, 6 * 4), (12, 12 * 2)] {
            let mut m = Mesh::new();
            post(&mut m, sides);
            lawn(&mut m);
            assert_eq!(m.build().positions.len(), corners + 4, "{sides} sides");
        }
    }
}

#[cfg(test)]
mod shadow_lod_tests {
    use super::*;
    use crate::color::rgb;

    #[test]
    #[ignore = "full"]
    fn far_shadows_get_a_coarser_cut_with_the_same_outline() {
        let ball = Mesh::ball((0.0, 0.0, 0.0), 2.0, rgb(90, 120, 70)).expect("ball");
        let built = ball.build();
        let tris = built.indices.len() / 3;
        assert!(SHADOW_LOD_TRIS.contains(&tris), "{tris} triangles");
        let cut = &built.shadow_lod;
        assert!(!cut.is_empty() && cut.len().is_multiple_of(3));
        assert!(
            cut.len() * 10 <= built.indices.len() * 6,
            "{} of {}",
            cut.len(),
            built.indices.len()
        );
        assert!(cut.iter().all(|&i| (i as usize) < built.positions.len()));
        let reach = cut
            .iter()
            .map(|&i| built.positions[i as usize].length())
            .fold(0.0f32, f32::max);
        assert!(
            (reach - 2.0).abs() < 0.16,
            "outline reaches {reach} m, not 2"
        );

        // Alpha-tested meshes keep their own triangles.
        let mut leafy = ball.clone();
        leafy.albedo = Some(AlbedoMap {
            width: 1,
            height: 1,
            rgba: vec![255u8, 255, 255, 0].into(),
        });
        assert!(leafy.build().shadow_lod.is_empty());
    }

    #[test]
    #[ignore = "full"]
    fn a_plain_stand_in_casts_the_far_shadow() {
        let mut house =
            Mesh::box_at(Vec3::ZERO, Vec3::splat(4.0), rgb(200, 200, 200)).expect("box");
        let own = house.build().indices.len();
        let roof = [Vec3::Y, Vec3::X, Vec3::Z];
        house.set_far_shadow(vec![roof]);
        let built = house.build();
        assert_eq!(built.indices.len(), own);
        let cast: Vec<Vec3> = (built.shadow_lod.iter())
            .map(|&i| built.positions[i as usize])
            .collect();
        assert_eq!(cast, roof);
        assert_eq!(built.positions.len(), built.normals.len());
        assert_eq!(built.positions.len(), built.colors.len());
        // Nothing is a triangle without a face, not "its own".
        house.set_far_shadow(Vec::new());
        assert_eq!(house.build().shadow_lod, [0, 0, 0]);
    }

    #[test]
    #[ignore = "full"]
    fn a_big_mesh_of_loose_parts_keeps_its_outline_in_far_shadows() {
        // A front of small frames, each a part of its own.
        let mut front = Mesh::new();
        for i in 0..40 {
            for j in 0..40 {
                let at = Vec3::new(i as f32 * 0.4, j as f32 * 0.4, 0.0);
                front
                    .add_box(at, Vec3::splat(0.3), rgb(200, 200, 200))
                    .expect("frame");
            }
        }
        let built = front.build();
        assert!(built.indices.len() / 3 > *SHADOW_LOD_TRIS.end());
        let cut = &built.shadow_lod;
        assert!(
            !cut.is_empty() && cut.len() * 3 < built.indices.len(),
            "{}",
            cut.len()
        );
        let around = |ids: &[u32]| {
            let at: Vec<Vec3> = ids.iter().map(|&i| built.positions[i as usize]).collect();
            at.iter()
                .fold((at[0], at[0]), |(a, b), p| (a.min(*p), b.max(*p)))
        };
        let (a, b) = (around(&built.indices), around(cut));
        let off = (a.0 - b.0).abs().max((a.1 - b.1).abs()).max_element();
        // A point may go to the far corner of its cell.
        assert!(off < 2.0 * SHADOW_LOD_OFF_M, "{off} m");
    }
}

#[cfg(test)]
mod gpu_vertex_tests {
    use super::*;

    #[test]
    fn only_plants_and_breakable_parts_carry_extras_and_glow_rides_in_the_row() {
        let stone = Vertex {
            position: [1.0, 2.0, 3.0],
            normal: [0.0, 1.0, 0.0],
            color: [1.0; 4],
            uv: [0.5, 0.5],
            surface: [0.7, 0.1, 4.5, 3.7],
            surface2: [0.3, 9.0, 0.5, 0.4],
            surface3: [0.0, 1.0, 0.0, 1.0],
            surface4: [0.1, 0.9, 0.2, 2.0],
            surface5: [0.25, 0.8, 0.6, 0.0],
            element: 3 << ELEMENT_BITS,
        };
        assert!(!stone.to_gpu(0).needs_extra());
        assert_eq!(stone.surface_row(false).0[14..], [3, 0]);
        assert_eq!(stone.surface_row(true).0[15], 1, "its own colour");
        let broken = Vertex {
            element: 5 | (3 << ELEMENT_BITS),
            ..stone
        };
        assert_eq!(broken.to_gpu(0).extra().element, 5);
        let plant = Vertex {
            surface3: [0.0, 1.0, 0.0, 9.0],
            ..stone
        };
        assert!(plant.to_gpu(0).needs_extra());
    }

    #[test]
    fn packed_vertices_keep_what_the_shaders_read() {
        let v = Vertex {
            position: [1234.5678, -0.001, 7.25],
            normal: [0.267_261, -0.534_522, 0.801_784],
            color: [0.0031, 0.5, 1.0, 0.25],
            uv: [513.37, -2.0001],
            surface: [0.7, 0.1, 4.5, 3.719],
            surface2: [0.3, 917.123_4, 0.55, 0.48],
            surface3: [0.0, 1.0, 0.0, 9.0],
            surface4: [0.1, 0.9, 0.2, 2.375],
            surface5: [0.25, 0.8, 0.6, 0.0],
            element: 0x3000_0005,
        };
        let g = v.to_gpu(7);
        let row = v.surface_row(false).0;
        let floats = |w: &[u32]| -> [f32; 4] { std::array::from_fn(|i| f32::from_bits(w[i])) };
        let halves = |w: &[u32]| -> [u16; 4] { bytemuck::cast([w[0], w[1]]) };
        // Untouched: position, uv, noise scale and seed, element.
        assert_eq!(g.position, v.position);
        assert_eq!(g.uv, v.uv);
        assert_eq!(floats(&row[..4]), v.surface);
        assert_eq!(floats(&row[4..8]), [0.0; 4], "bark sways: in the vertex");
        assert_eq!(g.surface, 7);
        assert_eq!(g.element, v.element);
        for i in 0..3 {
            assert!((f32::from(g.normal[i]) / 32767.0 - v.normal[i]).abs() < 2e-5);
        }
        let back = |h: [u16; 4]| h.map(|b| half::f16::from_bits(b).to_f32());
        let near = |a: [f32; 4], b: [f32; 4]| {
            a.iter()
                .zip(b)
                .all(|(x, y)| (x - y).abs() <= y.abs() * 1e-3 + 1e-6)
        };
        assert!(near(back(g.color), v.color));
        assert!(near(back(g.vary), v.surface2));
        assert!(near(back(halves(&row[8..])), v.surface3));
        assert!(near(back(halves(&row[10..])), v.surface4));
        assert!(near(back(halves(&row[12..])), v.surface5));
        // Profiles and whole numbers come back exactly.
        assert_eq!(back(halves(&row[8..]))[3], 9.0);
        assert_eq!(back(halves(&row[10..]))[3], 2.375);
        // Every face of the tufts' die comes back as itself.
        let face = |tuft: f32| (tuft * 1023.0 + 0.5).floor();
        for i in 0..=4096 {
            let surface2 = [0.3, i as f32 / 4096.0, 0.5, 0.0];
            let tuft = back(Vertex { surface2, ..v }.to_gpu(0).vary)[1];
            assert_eq!(face(tuft), face(surface2[1]));
        }
        // Stone keeps its noise scale and seed exactly, in the row.
        let stone = Vertex {
            surface3: [0.0, 1.0, 0.0, 3.0],
            ..v
        };
        assert_eq!(floats(&stone.surface_row(false).0[4..8]), v.surface2);
        assert_eq!(stone.to_gpu(0).vary, [0; 4]);
    }
}

#[cfg(test)]
mod point_surface_tests {
    use super::*;
    use crate::color::rgb;

    // Guards the GPU vertices of every mesh: a wrong surface turns metal
    // into stone or puts glow on a wall.
    #[test]
    fn a_mesh_keeps_each_points_surface_in_a_few_bytes() {
        let wood = SurfaceMaterial::WOOD;
        let lit = SurfaceMaterial {
            emission: 3.0,
            ..SurfaceMaterial::DEFAULT
        };
        let mut a = Mesh::box_at((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), rgb(200, 200, 200)).unwrap();
        a.set_surface_material(wood);
        let mut panes: Vec<SurfaceMaterial> = (0..a.point_count()).map(|_| wood).collect();
        panes[0] = lit;
        a.set_surface_overrides(panes.into());
        let mut b = Mesh::box_at((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), rgb(200, 200, 200)).unwrap();
        b.set_surface_material(SurfaceMaterial::DEFAULT);
        let n = a.point_count();
        a.append_translated(&b, Vec3::X * 2.0).unwrap();
        let s = a.surface_overrides();
        assert_eq!(s.len(), a.point_count());
        assert_eq!(s.get(0), Some(lit));
        assert_eq!(s[1], wood);
        assert!(s.iter().skip(n).all(|m| m == SurfaceMaterial::DEFAULT));
        // Three materials over 48 points: a table of three, not 48 copies.
        assert!(
            s.bytes() < 48 * std::mem::size_of::<SurfaceMaterial>() / 4,
            "{}",
            s.bytes()
        );
        // The built mesh hands the GPU the same surfaces.
        let built = a.build();
        let glowing = built
            .to_interleaved()
            .iter()
            .filter(|v| v.surface[2] == 3.0)
            .count();
        assert!(glowing >= 1 && glowing < built.vertex_count());
        assert_eq!(built.surface_overrides.len(), built.vertex_count());
    }

    // Guards models gathered from many parts (glTF): each part's
    // triangles, surfaces and see-through range must survive the gathering.
    #[test]
    fn built_parts_gather_in_place_and_keep_the_see_through_last() {
        let part = |x: f32, alpha: f32, s: SurfaceMaterial| {
            let mut m = Mesh::box_at((x, 0.0, 0.0), (1.0, 1.0, 1.0), rgb(200, 100, 50)).unwrap();
            m.set_surface_material(s);
            let mut b = m.build();
            b.shadow_lod.clear();
            if alpha < 1.0 {
                b.colors.iter_mut().for_each(|c| c.w = alpha);
                b.opaque_index_count = 0;
            }
            b
        };
        let a = part(0.0, 1.0, SurfaceMaterial::WOOD);
        let glass = part(2.0, 0.5, SurfaceMaterial::DEFAULT);
        let c = part(4.0, 1.0, SurfaceMaterial::DEFAULT);
        let mut all = a.clone();
        all.append_translated(&glass, Vec3::Y);
        all.append_translated(&c, Vec3::ZERO);
        let tris = a.triangle_count() + glass.triangle_count() + c.triangle_count();
        assert_eq!(all.triangle_count(), tris);
        assert_eq!(all.vertex_count(), all.surface_overrides.len());
        assert_eq!(all.opaque_index_count, a.indices.len() + c.indices.len());
        // The see-through part's corners are the last ones, lifted by one.
        let last = all.indices[all.opaque_index_count] as usize;
        assert!(all.colors[last].w < 1.0 && all.positions[last].y > 0.4);
        assert_eq!(all.surface_overrides[0], SurfaceMaterial::WOOD);
        assert!(all
            .indices
            .iter()
            .all(|&i| (i as usize) < all.vertex_count()));
        all.shrink_to_fit();
        assert_eq!(all.positions.capacity(), all.positions.len());
    }
}
