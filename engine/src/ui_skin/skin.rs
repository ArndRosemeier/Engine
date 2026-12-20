//! The skin as data: palette, fonts, materials (layers of gradients and
//! textures), text styles, motion and a few shape numbers, read from JSON.
//! A skin file names only what differs from the skin it builds on.

use super::paint::{Grad, Paint, Rgbaf};
use crate::error::{EngineError, EngineResult};
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The built-in skin: brass orrery rings holding cracked moon-glass, with
/// ink-on-vellum pages. Every skin file is merged onto it.
pub const MOON_GLASS_JSON: &str = include_str!("moon_glass.json");

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub(crate) struct SkinFile {
    pub name: String,
    #[serde(default)]
    pub fonts: BTreeMap<String, String>,
    pub palette: BTreeMap<String, String>,
    pub materials: BTreeMap<String, Vec<LayerSpec>>,
    pub text: BTreeMap<String, TextSpec>,
    pub motion: Motion,
    pub shape: ShapeKnobs,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub(crate) struct LayerSpec {
    pub colors: Vec<String>,
    #[serde(default)]
    pub stops: Option<Vec<f32>>,
    #[serde(default)]
    pub linear: Option<f32>,
    #[serde(default)]
    pub radial: Option<[f32; 3]>,
    #[serde(default)]
    pub texture: Option<String>,
    #[serde(default)]
    pub tile: Option<f32>,
    #[serde(default = "one")]
    pub opacity: f32,
    /// Seconds per slow pulse of the layer's opacity (0 = steady).
    #[serde(default)]
    pub pulse: f32,
    /// Lowest opacity factor of the pulse.
    #[serde(default = "half")]
    pub pulse_min: f32,
}

fn one() -> f32 {
    1.0
}
fn half() -> f32 {
    0.5
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub(crate) struct TextSpec {
    pub font: String,
    pub size: f32,
    pub color: String,
    #[serde(default)]
    pub outline: Option<String>,
    #[serde(default)]
    pub outline_width: f32,
    #[serde(default)]
    pub shadow: Option<String>,
}

/// How things move. Times in seconds, angles in degrees. With reduced
/// motion ([`UiSkin::set_reduced_motion`]) the idle loops stand still and
/// event animations finish at once.
#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Motion {
    /// One turn of the tick rings around portraits and sockets.
    pub ring_spin: f32,
    /// One turn of the rings that turn the other way.
    pub ring_spin_slow: f32,
    /// One orbit of the little moon around a big portrait.
    pub orbit: f32,
    /// One orbit around a small portrait.
    pub orbit_slow: f32,
    pub sway_deg: f32,
    pub sway: f32,
    pub pendulum_deg: f32,
    pub pendulum: f32,
    pub twinkle: f32,
    /// One breath of a buff's glow.
    pub breathe: f32,
    pub threat_pulse: f32,
    /// A new drifting light mote this often.
    pub mote_every: f32,
    pub mote_life: f32,
    pub mote_rise: f32,
    /// How far tick rings turn under the pointer, and how fast.
    pub hover_turn_deg: f32,
    pub hover: f32,
    /// The bright glint that runs round a socket when it is ready again.
    pub glint: f32,
    pub tooltip: f32,
    pub toast: f32,
    /// Rings swinging into place when a panel opens.
    pub panel_open: f32,
    pub target_swing: f32,
    /// Pause between words when ink writes itself, and each word's fade.
    pub ink_word: f32,
    pub ink_fade: f32,
    pub ink_stroke: f32,
    /// A round button wiggles once this often (0 = never).
    pub wiggle_every: f32,
    pub flame_flicker: f32,
}

/// Numbers that shape the widgets.
#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ShapeKnobs {
    /// Ticks on the ring around a big portrait (a small one gets 3/4).
    pub portrait_ticks: u32,
    /// Ticks on a socket's ring.
    pub socket_ticks: u32,
    /// Degrees of the crescent gauges around portraits.
    pub gauge_arc: f32,
    /// Below this health the portrait frosts over like an eclipse.
    pub low_health: f32,
    /// Most of the portrait the frost may cover.
    pub low_health_max: f32,
    /// Frost phase while the global cooldown runs (fraction of the socket).
    pub gcd_frost: f32,
    /// Shards between the sockets of a hotbar arc.
    pub hotbar_shards: bool,
    /// Engraved brass round portraits, buttons and the hotbar: rivets,
    /// scroll-work, an outer hairline and, on big portraits, armillary
    /// bands that turn slowly. 0 = plain rings, 1 = full.
    #[serde(default)]
    pub filigree: f32,
    /// Stars in the target astrolabe's star chart (with faint
    /// constellation lines and engraved tropics); 0 = an empty glass.
    #[serde(default)]
    pub star_chart: u32,
}

/// A resolved paint layer.
#[derive(Clone, Debug)]
pub(crate) struct Layer {
    pub paint: Paint,
    pub texture: Option<String>,
    pub tile: f32,
    pub pulse: f32,
    pub pulse_min: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct TextStyle {
    pub family: String,
    pub size: f32,
    pub color: Rgbaf,
    pub outline: Option<Rgbaf>,
    pub outline_width: f32,
    pub shadow: Option<Rgbaf>,
}

/// A skin: how every skinned widget looks and moves. Load one with
/// [`UiSkin::load`] (a JSON file merged onto the built-in moon-glass skin)
/// or use [`UiSkin::moon_glass`], then draw with `frame.ui.skin(&skin, ..)`.
#[derive(Clone)]
pub struct UiSkin {
    pub(crate) name: String,
    pub(crate) palette: BTreeMap<String, Rgbaf>,
    pub(crate) materials: BTreeMap<String, Vec<Layer>>,
    pub(crate) text: BTreeMap<String, TextStyle>,
    pub(crate) fonts: Vec<(String, Arc<Vec<u8>>)>,
    pub(crate) motion: Motion,
    pub(crate) shape: ShapeKnobs,
    pub(crate) reduced_motion: bool,
    /// Folder of the skin file: texture and font paths are relative to it.
    pub(crate) dir: PathBuf,
    pub(crate) cache: Arc<std::sync::Mutex<super::state::SkinState>>,
    /// Images already read and decoded, shared by every copy of the skin,
    /// [`detached`](Self::detached) ones too ([`UiSkin::share_images`]).
    pub(crate) decoded: Option<super::state::DecodedImages>,
}

impl std::fmt::Debug for UiSkin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UiSkin")
            .field("name", &self.name)
            .field("reduced_motion", &self.reduced_motion)
            .finish_non_exhaustive()
    }
}

impl Default for UiSkin {
    fn default() -> Self {
        Self::moon_glass()
    }
}

/// Merge `over` into `base`: objects key by key, everything else replaced.
fn merge(base: &mut Value, over: Value) {
    match (base, over) {
        (Value::Object(b), Value::Object(o)) => {
            for (k, v) in o {
                match b.get_mut(&k) {
                    Some(slot) => merge(slot, v),
                    None => {
                        b.insert(k, v);
                    }
                }
            }
        }
        (slot, v) => *slot = v,
    }
}

impl UiSkin {
    /// What the skin remembers between frames (its textures, widget
    /// animations). One frame at a time holds it.
    pub(crate) fn state(&self) -> std::sync::MutexGuard<'_, super::state::SkinState> {
        self.cache.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The same skin with its own memory: its textures and widget states
    /// start empty. A copy that draws into another egui context (the
    /// loading screen's, on its own thread) needs one, because textures
    /// belong to the context that made them. A plain `clone` shares the
    /// memory.
    pub fn detached(&self) -> UiSkin {
        UiSkin {
            cache: Default::default(),
            ..self.clone()
        }
    }

    /// The same skin, keeping the images it reads decoded in memory where
    /// every copy of it finds them, [`detached`](Self::detached) ones
    /// included. A copy that draws into another egui context (the loading
    /// screen's thread) then has an image on its first frame when another
    /// copy read it before, instead of reading the file again: a picture
    /// that shows before a loading screen starts shows on it at once, with
    /// no gap. The decoded pixels stay in memory until
    /// [`forget_decoded`](Self::forget_decoded) (the engine calls it when a
    /// loading screen has faded out).
    pub fn share_images(mut self) -> UiSkin {
        if self.decoded.is_none() {
            self.decoded = Some(Default::default());
        }
        self
    }

    /// Let go of the decoded images kept by [`share_images`](Self::share_images)
    /// (textures already made stay).
    pub fn forget_decoded(&self) {
        if let Some(d) = &self.decoded {
            d.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    /// The built-in moon-glass skin (egui's own fonts; a skin file can name
    /// font files).
    pub fn moon_glass() -> UiSkin {
        Self::from_json_str("{}", Path::new(".")).expect("built-in skin is valid")
    }

    /// A skin from a JSON file: only what differs from the moon-glass skin
    /// needs to be in it. Font and texture paths are relative to the file.
    pub fn load(path: impl AsRef<Path>) -> EngineResult<UiSkin> {
        let path = path.as_ref();
        let _watch = crate::cpu_trace::load_watch("UI skin", path);
        let text = std::fs::read_to_string(path)
            .map_err(|e| EngineError::InvalidValue(format!("UI skin {}: {e}", path.display())))?;
        let dir = path.parent().unwrap_or(Path::new(".")).to_path_buf();
        Self::from_json_str(&text, &dir)
            .map_err(|e| EngineError::InvalidValue(format!("UI skin {}: {e}", path.display())))
    }

    /// A skin from JSON text, merged onto the moon-glass skin. `dir` is
    /// where font and texture paths start.
    pub fn from_json_str(json: &str, dir: &Path) -> Result<UiSkin, String> {
        let mut base: Value = serde_json::from_str(MOON_GLASS_JSON).map_err(|e| e.to_string())?;
        let over: Value = serde_json::from_str(json).map_err(|e| format!("not JSON: {e}"))?;
        if !over.is_object() {
            return Err("a skin is a JSON object".into());
        }
        merge(&mut base, over);
        let file: SkinFile = serde_json::from_value(base).map_err(|e| e.to_string())?;
        Self::resolve(file, dir)
    }

    fn resolve(file: SkinFile, dir: &Path) -> Result<UiSkin, String> {
        let mut palette = BTreeMap::new();
        for (k, v) in &file.palette {
            palette.insert(
                k.clone(),
                parse_hex(v).ok_or_else(|| format!("palette {k}: bad colour {v:?}"))?,
            );
        }
        let color = |s: &str, what: &str| {
            parse_color(s, &palette).ok_or_else(|| format!("{what}: unknown colour {s:?}"))
        };
        let mut materials = BTreeMap::new();
        for (name, layers) in &file.materials {
            let mut out = vec![];
            for (i, l) in layers.iter().enumerate() {
                let what = format!("material {name} layer {i}");
                if l.colors.is_empty() {
                    return Err(format!("{what}: needs at least one colour"));
                }
                let cols = l
                    .colors
                    .iter()
                    .map(|c| color(c, &what))
                    .collect::<Result<Vec<_>, _>>()?;
                let stops = match &l.stops {
                    Some(s) if s.len() == cols.len() => s.clone(),
                    Some(_) => return Err(format!("{what}: stops and colours differ in number")),
                    None if cols.len() == 1 => vec![0.0],
                    None => (0..cols.len())
                        .map(|i| i as f32 / (cols.len() - 1) as f32)
                        .collect(),
                };
                let grad = match (l.linear, l.radial) {
                    (Some(_), Some(_)) => {
                        return Err(format!("{what}: linear or radial, not both"))
                    }
                    (Some(a), None) => Grad::Linear(a),
                    (None, Some(r)) => Grad::Radial(r),
                    (None, None) if cols.len() == 1 => Grad::Flat,
                    (None, None) => Grad::Linear(90.0),
                };
                out.push(Layer {
                    paint: Paint {
                        grad,
                        stops: stops.into_iter().zip(cols).collect(),
                        texture: None,
                        opacity: l.opacity.clamp(0.0, 1.0),
                    },
                    texture: l.texture.clone(),
                    tile: l.tile.unwrap_or(240.0).max(0.0),
                    pulse: l.pulse.max(0.0),
                    pulse_min: l.pulse_min.clamp(0.0, 1.0),
                });
            }
            materials.insert(name.clone(), out);
        }
        let mut text = BTreeMap::new();
        for (k, t) in &file.text {
            let what = format!("text {k}");
            text.insert(
                k.clone(),
                TextStyle {
                    family: t.font.clone(),
                    size: t.size.clamp(4.0, 200.0),
                    color: color(&t.color, &what)?,
                    outline: t.outline.as_deref().map(|c| color(c, &what)).transpose()?,
                    outline_width: t.outline_width.max(0.0),
                    shadow: t.shadow.as_deref().map(|c| color(c, &what)).transpose()?,
                },
            );
        }
        let mut fonts = vec![];
        for (family, rel) in &file.fonts {
            let p = dir.join(rel);
            let bytes =
                std::fs::read(&p).map_err(|e| format!("font {family} ({}): {e}", p.display()))?;
            fonts.push((family.clone(), Arc::new(bytes)));
        }
        Ok(UiSkin {
            name: file.name,
            palette,
            materials,
            text,
            fonts,
            motion: file.motion,
            shape: file.shape,
            reduced_motion: false,
            dir: dir.to_path_buf(),
            cache: Default::default(),
            decoded: None,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Stop the idle loops and make event animations instant (a player
    /// setting: some people feel ill from motion).
    pub fn set_reduced_motion(&mut self, on: bool) {
        self.reduced_motion = on;
    }

    pub fn reduced_motion(&self) -> bool {
        self.reduced_motion
    }

    pub fn motion(&self) -> &Motion {
        &self.motion
    }

    /// A palette colour as an sRGB `Color32`, for the game's own drawing.
    pub fn color(&self, name: &str) -> egui::Color32 {
        super::paint::to_color32(self.rgba(name), 1.0)
    }

    /// A colour by palette name or `#rrggbb`. A name the skin lacks is
    /// [reported](unknown_names) and drawn magenta.
    pub(crate) fn rgba(&self, name: &str) -> Rgbaf {
        parse_color(name, &self.palette).unwrap_or_else(|| {
            self.unknown("colour", name);
            MISSING
        })
    }

    /// A material's layers. A name the skin lacks is [reported](unknown_names)
    /// and draws nothing.
    pub(crate) fn material(&self, name: &str) -> &[Layer] {
        match self.materials.get(name) {
            Some(layers) => layers,
            None => {
                self.unknown("material", name);
                &[]
            }
        }
    }

    /// A text style. A name the skin lacks is [reported](unknown_names) and
    /// drawn in magenta body text, never in a colour that could pass for a
    /// real one (a white fallback vanished on parchment).
    pub(crate) fn text_style(&self, name: &str) -> TextStyle {
        self.text.get(name).cloned().unwrap_or_else(|| {
            self.unknown("text style", name);
            TextStyle {
                family: "body".into(),
                size: 14.0,
                color: MISSING,
                outline: None,
                outline_width: 0.0,
                shadow: None,
            }
        })
    }

    /// Whether the skin has a text style of this name (its own or the
    /// built-in skin's), for a game's test of the names it draws with.
    pub fn has_text_style(&self, name: &str) -> bool {
        self.text.contains_key(name)
    }

    /// Whether the skin has a material of this name.
    pub fn has_material(&self, name: &str) -> bool {
        self.materials.contains_key(name)
    }

    fn unknown(&self, kind: &str, name: &str) {
        let entry = format!("{kind} {name:?} (skin {:?})", self.name);
        let mut seen = UNKNOWN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert(entry.clone()) {
            eprintln!("ui skin: unknown {entry}");
        }
    }
}

/// What a name the skin lacks is drawn in: magenta, so it shows.
const MISSING: Rgbaf = [1.0, 0.0, 1.0, 1.0];

/// Names asked of a skin that it does not have, once each: printed on stderr
/// when first asked, and a problem of every verify run (`verify::Verify::finish`).
static UNKNOWN: std::sync::Mutex<std::collections::BTreeSet<String>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Every colour, material and text style asked of a skin that it lacks, so far
/// in this program ("text style \"ink\" (skin \"solvane\")").
pub fn unknown_names() -> Vec<String> {
    let seen = UNKNOWN.lock().unwrap_or_else(|e| e.into_inner());
    seen.iter().cloned().collect()
}

/// `#rrggbb` or `#rrggbbaa`.
pub(crate) fn parse_hex(s: &str) -> Option<Rgbaf> {
    let h = s.strip_prefix('#')?;
    let byte = |i: usize| {
        u8::from_str_radix(h.get(i..i + 2)?, 16)
            .ok()
            .map(|b| b as f32 / 255.0)
    };
    match h.len() {
        6 => Some([byte(0)?, byte(2)?, byte(4)?, 1.0]),
        8 => Some([byte(0)?, byte(2)?, byte(4)?, byte(6)?]),
        _ => None,
    }
}

/// A colour: `#hex`, a palette name, either with `@alpha` (0..1) after it.
pub(crate) fn parse_color(s: &str, palette: &BTreeMap<String, Rgbaf>) -> Option<Rgbaf> {
    let (body, alpha) = match s.split_once('@') {
        Some((b, a)) => (b.trim(), Some(a.trim().parse::<f32>().ok()?)),
        None => (s.trim(), None),
    };
    let mut c = if body.starts_with('#') {
        parse_hex(body)?
    } else {
        *palette.get(body)?
    };
    if let Some(a) = alpha {
        c[3] *= a.clamp(0.0, 1.0);
    }
    Some(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_in_skin_loads_and_files_override_it() {
        let base = UiSkin::moon_glass();
        assert!(base.materials.contains_key("brass"));
        assert!(base.materials.contains_key("glass"));
        let over = UiSkin::from_json_str(
            r##"{"name":"ember","palette":{"brass_hi":"#ff8800"},"motion":{"ring_spin":30}}"##,
            Path::new("."),
        )
        .unwrap();
        assert_eq!(over.name(), "ember");
        assert_eq!(over.motion.ring_spin, 30.0);
        assert_eq!(over.motion.orbit, base.motion.orbit);
        assert!((over.rgba("brass_hi")[1] - 0x88 as f32 / 255.0).abs() < 1e-4);
    }

    #[test]
    #[ignore = "full"]
    fn skin_mistakes_are_named() {
        let e =
            UiSkin::from_json_str(r#"{"motion":{"ring_spinn":3}}"#, Path::new(".")).unwrap_err();
        assert!(e.contains("ring_spinn"), "{e}");
        let e = UiSkin::from_json_str(
            r#"{"materials":{"x":[{"colors":["nope"]}]}}"#,
            Path::new("."),
        )
        .unwrap_err();
        assert!(e.contains("nope"), "{e}");
    }

    #[test]
    #[ignore = "full"]
    fn colours_take_palette_names_and_alpha() {
        let mut p = BTreeMap::new();
        p.insert("brass".to_string(), [1.0, 0.5, 0.0, 1.0]);
        assert_eq!(parse_color("brass@0.5", &p), Some([1.0, 0.5, 0.0, 0.5]));
        assert_eq!(
            parse_color("#ff000080", &p).map(|c| (c[3] * 255.0).round()),
            Some(128.0)
        );
        assert_eq!(parse_color("nothing", &p), None);
    }

    #[test]
    #[ignore = "full"]
    fn a_name_the_skin_lacks_shows_and_is_reported() {
        let skin = UiSkin::moon_glass();
        assert!(skin.has_text_style("ink_body") && !skin.has_text_style("ink_quiet"));
        assert_eq!(skin.text_style("ink_quiet").color, MISSING);
        assert!(skin.material("no_such_material").is_empty());
        assert_eq!(skin.rgba("no_such_colour"), MISSING);
        let names = unknown_names();
        for kind in [
            "text style \"ink_quiet\"",
            "material \"no_such_material\"",
            "colour \"no_such_colour\"",
        ] {
            assert!(
                names.iter().any(|n| n.starts_with(kind)),
                "{kind} in {names:?}"
            );
        }
    }
}
