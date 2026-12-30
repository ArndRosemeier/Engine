//! Effects as data: a spell's look and sound in one JSON file.
//!
//! An [`Fx`] is a list of layers (volumes, particles, a light, a sound, a
//! decal) on a timeline of four phases:
//!
//! - `cast`: while the caster gathers the spell (`FxPlay::cast_time`),
//! - `travel`: the projectile flies from the caster's hand to the target
//!   (distance over `speed`; zero for spells that strike at once),
//! - `impact`: when it lands,
//! - `status`: from the impact until the game stops the effect (a burning,
//!   rooted or blessed body; `World::stop_fx`).
//!
//! Each layer sits on an anchor (`caster`, `caster_hand`, `caster_feet`,
//! `target`, `target_feet`, `projectile`, `between`) that follows the
//! entities as they move, in a frame whose z points from caster to target.
//! `power` scales the whole effect: a stronger spell is bigger, brighter
//! and denser (`power_size` sets how much bigger; 0.5 by default, so 4×
//! the power is twice the size).
//!
//! ```no_run
//! # use engine::prelude::*;
//! # fn f(world: &mut World, caster: EntityId, target: EntityId) -> EngineResult<()> {
//! let bolt = Fx::load("fx/fire_bolt.json")?; // once, at setup
//! let h = world.play_fx(&bolt, FxPlay::between(caster, target).cast_time(1.2).power(1.5))?;
//! // Interrupted? world.stop_fx(h). A status look ends with stop_fx too.
//! # Ok(()) }
//! ```
use crate::audio::{PlaySound, Sound, SoundId};
use crate::body_fx::BodyFx;
use crate::decals::{Decal, DecalKind};
use crate::fx_volumes::{FxLook, FxVolume, FxVolumeId};
use crate::lamps::{Lamp, LampId};
use crate::particles::{
    EmitterId, ParticleBlend, ParticleEmitter, ParticleShape, ParticleSilhouette, SizeOverLife,
};
use crate::portal::SpaceId;
use crate::{Color, EngineError, EngineResult, EntityId, Place, World};
use glam::Vec3;
use serde::Deserialize;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

/// Most effects playing at once.
pub const MAX_PLAYING_FX: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FxPhase {
    Cast,
    Travel,
    Impact,
    Status,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FxAnchor {
    /// The caster's chest.
    Caster,
    /// The caster's casting hand (a hand joint if the model has one).
    CasterHand,
    /// The ground under the caster.
    CasterFeet,
    /// The target's chest.
    Target,
    /// The ground under the target.
    TargetFeet,
    /// Target feet plus [`FxPlay::height`] in world Y. An upright frame
    /// keeps overhead signs level even when the casting hand is lower.
    TargetTop,
    /// The flying projectile (hand to target over the travel phase).
    Projectile,
    /// Halfway between hand and target (beams: a volume stretched over
    /// the whole distance with `"length": "between"`).
    Between,
}

/// A colour as written in the file: `"#ff8a3c"` or `[255, 138, 60]` (sRGB).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxColor(pub Color);

impl<'de> Deserialize<'de> for FxColor {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Hex(String),
            Bytes([u8; 3]),
        }
        match Raw::deserialize(d)? {
            Raw::Bytes([r, g, b]) => Ok(FxColor(Color::rgb(r, g, b))),
            Raw::Hex(s) => s
                .parse::<crate::srgb::Srgb>()
                .map(|c| FxColor(c.into()))
                .map_err(serde::de::Error::custom),
        }
    }
}

fn white() -> FxColor {
    FxColor(Color::WHITE)
}
fn one() -> f32 {
    1.0
}
fn half() -> f32 {
    0.5
}

/// A volume's look in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FxVolumeLook {
    Fire,
    Smoke,
    Mist,
    Glow,
    Frost,
    Shimmer,
}

/// How long a capsule volume is.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum FxLength {
    Metres(f32),
    /// `"between"`: from the caster's hand to the target.
    Named(FxLengthName),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FxLengthName {
    Between,
}

/// Which way a capsule volume points.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FxAxis {
    /// Along the line from caster to target (bolt trails, beams).
    #[default]
    Travel,
    Up,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FxVolumeLayer {
    pub look: FxVolumeLook,
    /// Radius at the layer's start and end (metres, at power 1).
    pub radius: [f32; 2],
    #[serde(default)]
    pub length: Option<FxLength>,
    #[serde(default)]
    pub axis: FxAxis,
    /// Shift of the capsule along its axis, in its lengths (-0.5 puts the
    /// whole capsule behind the anchor: a trail).
    #[serde(default)]
    pub shift: f32,
    #[serde(default = "white")]
    pub color: FxColor,
    #[serde(default = "one")]
    pub density: f32,
    /// Glow at the start and end.
    #[serde(default)]
    pub heat: Option<[f32; 2]>,
    /// Flow in the layer frame (x right, y up, z toward the target), m/s.
    #[serde(default)]
    pub flow: Option<[f32; 3]>,
    /// Width of the moving eddies in metres at power 1.
    #[serde(default)]
    pub flow_scale_m: f32,
    #[serde(default)]
    pub detail: Option<f32>,
    #[serde(default)]
    pub turbulence: Option<f32>,
    #[serde(default)]
    pub erosion: Option<f32>,
    /// A capsule's radius at its back end (the tail), as a share of its
    /// radius: below 1 a flame tapering off, above 1 smoke spreading.
    #[serde(default = "one")]
    pub taper: f32,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FxParticleLayer {
    /// Particles per second while the layer runs (0 with `burst`).
    #[serde(default)]
    pub rate: f32,
    /// Particles at the layer's start, all at once.
    #[serde(default)]
    pub burst: u32,
    pub silhouette: FxSilhouette,
    /// Place continuous emissions along a moving anchor's path.
    #[serde(default)]
    pub trail: bool,
    #[serde(default)]
    pub additive: bool,
    pub color: FxColor,
    #[serde(default)]
    pub end_color: Option<FxColor>,
    /// Start alpha and end alpha (0..1).
    #[serde(default)]
    pub alpha: Option<[f32; 2]>,
    pub size: f32,
    #[serde(default = "half")]
    pub size_variation: f32,
    #[serde(default)]
    pub size_over_life: Option<FxSizeOverLife>,
    pub lifetime: f32,
    /// Velocity in the layer frame (x right, y up, z toward the target).
    #[serde(default)]
    pub velocity: [f32; 3],
    #[serde(default)]
    pub jitter: [f32; 3],
    /// Spawn spread (metres, in the layer frame; a ball by default).
    #[serde(default)]
    pub spread: [f32; 3],
    #[serde(default)]
    pub ring: bool,
    #[serde(default)]
    pub acceleration: [f32; 3],
    #[serde(default)]
    pub drag: f32,
    #[serde(default)]
    pub turbulence: f32,
    #[serde(default = "one")]
    pub glow: f32,
    #[serde(default)]
    pub stretch: f32,
    #[serde(default)]
    pub spin: f32,
    /// Lit by the scene (smoke, dust): 0 not at all, 1 fully.
    #[serde(default)]
    pub lit: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FxSilhouette {
    Orb,
    Flame,
    Spark,
    Smoke,
    Shard,
    Rune,
    Puff,
    Fire,
    Chunk,
    #[serde(untagged)]
    Animated(crate::particles::ParticleMask),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FxSizeOverLife {
    Constant,
    FadeInOut,
    Shrink,
    GrowThenFade,
    Expand,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FxLightLayer {
    pub color: FxColor,
    /// Brightness at the start and end.
    pub intensity: [f32; 2],
    pub range: f32,
    #[serde(default)]
    pub flicker: f32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FxSoundLayer {
    /// Sound file, relative to the effect's JSON file.
    pub file: String,
    #[serde(default = "one")]
    pub volume: f32,
    #[serde(default = "one")]
    pub pitch: f32,
    /// Loop it for the layer's whole life (a hum, a crackle).
    #[serde(default)]
    pub looped: bool,
    #[serde(skip)]
    pub sound: Option<Sound>,
}

impl PartialEq for FxSoundLayer {
    fn eq(&self, other: &Self) -> bool {
        self.file == other.file && self.volume == other.volume && self.pitch == other.pitch
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FxDecalKind {
    Scorch,
    Crack,
    Frost,
    Impact,
    Splat,
    Power,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FxDecalLayer {
    pub decal: FxDecalKind,
    pub size: f32,
    #[serde(default = "white")]
    pub tint: FxColor,
    #[serde(default)]
    pub glow: f32,
    /// Seconds the mark stays (fading out over its last second).
    #[serde(default = "decal_life")]
    pub lasts: f32,
}

fn decal_life() -> f32 {
    8.0
}

/// The figure of a sigil layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FxSigilShape {
    /// A regular polygon of `sides` corners (a halo: 6 to 8).
    Polygon,
    /// A circle.
    Ring,
    /// A star polygon: `sides` corners, every `step`-th joined (a seal).
    Star,
    /// An icosahedron's edges: a crystal cage.
    Lattice,
    /// A forked bolt from the caster's hand to the target, re-struck
    /// `strikes` times a second.
    Lightning,
    /// A painted magic circle (`art`): rich line work instead of a few
    /// strokes. `drape` lays it on the ground.
    Seal,
}

/// The plane a flat sigil lies in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FxSigilPlane {
    /// Level, like a halo or a rune circle on the ground.
    #[default]
    Level,
    /// Facing the target (a ward in front of the caster).
    Facing,
}

/// Crisp lines of light ([`crate::FxLine`]): halos, seals, lattices,
/// lightning.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FxSigilLayer {
    pub shape: FxSigilShape,
    /// Radius at the start and end, metres at power 1 (lightning: how far
    /// it kicks sideways, as a share of its length).
    pub radius: [f32; 2],
    #[serde(default = "six")]
    pub sides: u32,
    #[serde(default = "two")]
    pub step: u32,
    #[serde(default)]
    pub plane: FxSigilPlane,
    /// Turns per second about its axis (lattice: tumbles).
    #[serde(default)]
    pub spin: f32,
    /// Line width, metres.
    #[serde(default = "line_width")]
    pub width: f32,
    #[serde(default = "white")]
    pub color: FxColor,
    /// Glow at the start and end.
    #[serde(default = "line_glow")]
    pub glow: [f32; 2],
    /// Lightning: new paths per second.
    #[serde(default = "strikes")]
    pub strikes: f32,
    /// Seal: its drawing.
    #[serde(default)]
    pub art: Option<crate::fx_lines::SealArt>,
    /// Seal: metres above and below its plane within which it lies on what
    /// is there (the ground, whatever its slope); 0: a flat disc in the air.
    #[serde(default)]
    pub drape: f32,
}

fn six() -> u32 {
    6
}
fn two() -> u32 {
    2
}
fn line_width() -> f32 {
    0.01
}
fn line_glow() -> [f32; 2] {
    [3.0, 3.0]
}
fn strikes() -> f32 {
    12.0
}

/// What grows on the anchor's body ([`crate::BodyLook`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FxBodyLook {
    Frost,
    Char,
    Veins,
    Holy,
    Glow,
    /// Unseen: the body turns to glass that bends the scene behind it.
    Veil,
}

/// A look on the anchor's body (caster or target; animated bodies only):
/// frost creeping over it, char, veins, holy light.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FxBodyLayer {
    pub look: FxBodyLook,
    /// How far it has grown at the layer's start and end (0..1).
    #[serde(default = "full_amount")]
    pub amount: [f32; 2],
    /// Colour of its glowing parts (the look's own colour if left out).
    #[serde(default)]
    pub color: Option<FxColor>,
    /// Brightness of its glowing parts (the look's own if left out).
    #[serde(default)]
    pub glow: Option<f32>,
}

/// Roots that burst out of the ground round the anchor's body, wind round
/// it while the layer lasts and sink back when it ends (anchor at the
/// feet: `target_feet`).
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FxRootsLayer {
    /// How many roots.
    #[serde(default = "seven")]
    pub count: u32,
    /// How far from the body they come out of the ground, metres at power 1.
    #[serde(default = "root_reach")]
    pub reach: f32,
    /// How high they climb, as a share of the body's height.
    #[serde(default = "root_rise")]
    pub rise: f32,
    /// Thickness at the ground, metres at power 1.
    #[serde(default = "root_thickness")]
    pub thickness: f32,
    /// How far each winds round the body, turns.
    #[serde(default = "root_wrap")]
    pub wrap: f32,
    /// Seconds to burst out.
    #[serde(default = "root_grow")]
    pub grow: f32,
    #[serde(default = "bark")]
    pub color: FxColor,
}

fn seven() -> u32 {
    7
}
fn root_reach() -> f32 {
    0.6
}
fn root_rise() -> f32 {
    0.55
}
fn root_thickness() -> f32 {
    0.07
}
fn root_wrap() -> f32 {
    0.7
}
fn root_grow() -> f32 {
    0.45
}
fn bark() -> FxColor {
    FxColor(Color::rgb(118, 96, 70))
}

fn full_amount() -> [f32; 2] {
    [1.0, 1.0]
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FxWhat {
    Body(FxBodyLayer),
    Roots(FxRootsLayer),
    Sigil(FxSigilLayer),
    Volume(FxVolumeLayer),
    Particles(FxParticleLayer),
    Light(FxLightLayer),
    Sound(FxSoundLayer),
    Decal(FxDecalLayer),
}

/// A turn around an anchor, over one finite layer. Distances are metres
/// at power 1. Phase and turns are in revolutions, signed for handedness.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FxOrbit {
    #[serde(default)]
    pub axis: FxAxis,
    pub radius: [f32; 2],
    /// Extra reach halfway along the path. Zero endpoints with a positive
    /// bow let a pair of projectiles split and meet at their destination.
    #[serde(default)]
    pub bow: f32,
    #[serde(default)]
    pub phase: f32,
    pub turns: f32,
    /// Displacement along the axis over the layer's lifetime.
    #[serde(default)]
    pub advance: f32,
    /// A volume can stretch back along this fraction of the path.
    #[serde(default)]
    pub wake: f32,
}

impl FxOrbit {
    fn point(&self, frame: &Frame, t: f32) -> Vec3 {
        let r = self.radius[0]
            + (self.radius[1] - self.radius[0]) * t
            + self.bow * (4.0 * t * (1.0 - t));
        let (sin, cos) = (std::f32::consts::TAU * (self.phase + self.turns * t)).sin_cos();
        // Keep ground spirals level even on steep casts and self casts.
        match self.axis {
            FxAxis::Up => Vec3::new(r * cos, self.advance * t, r * sin),
            FxAxis::Travel => frame.apply([r * cos, r * sin, self.advance * t]),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct FxLayer {
    pub phase: FxPhase,
    pub at: FxAnchor,
    /// Seconds after the phase starts.
    #[serde(default)]
    pub delay: f32,
    /// Seconds it lasts; none: as long as its phase (impact: 1 s).
    #[serde(default)]
    pub duration: Option<f32>,
    /// Offset from the anchor in the layer frame (x right, y up, z toward
    /// the target), metres at power 1.
    #[serde(default)]
    pub offset: [f32; 3],
    #[serde(default)]
    pub orbit: Option<FxOrbit>,
    #[serde(default)]
    pub fade_in: f32,
    #[serde(default)]
    pub fade_out: f32,
    #[serde(flatten)]
    pub what: FxWhat,
}

/// An effect: layers on the cast, travel, impact and status timeline.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fx {
    #[serde(default)]
    pub name: String,
    /// Projectile speed, m/s (travel time = distance / speed). None or 0:
    /// the spell strikes at once.
    #[serde(default)]
    pub speed: Option<f32>,
    /// Size grows with power^power_size.
    #[serde(default = "half")]
    pub power_size: f32,
    pub layers: Vec<FxLayer>,
}

impl Fx {
    /// Read an effect from JSON text. Sound files are looked up in `dir`.
    pub fn from_json(text: &str, dir: &Path) -> EngineResult<Self> {
        let mut fx: Fx = serde_json::from_str(text)
            .map_err(|e| EngineError::InvalidValue(format!("effect JSON: {e}")))?;
        for layer in &mut fx.layers {
            if let FxWhat::Sound(s) = &mut layer.what {
                s.sound = Some(Sound::load(dir.join(&s.file))?);
            }
        }
        fx.validate()?;
        Ok(fx)
    }

    /// Load an effect file (sounds relative to it).
    pub fn load(path: impl AsRef<Path>) -> EngineResult<Self> {
        let path = path.as_ref();
        let _watch = crate::cpu_trace::load_watch("effect", path);
        let text = crate::platform::files::read_to_string(path)
            .map_err(|e| EngineError::InvalidValue(format!("effect {}: {e}", path.display())))?;
        let dir = path.parent().unwrap_or(Path::new("."));
        Self::from_json(&text, dir)
            .map_err(|e| EngineError::InvalidValue(format!("effect {}: {e}", path.display())))
    }

    pub fn validate(&self) -> EngineResult<()> {
        let bad = |what: String| {
            Err(EngineError::InvalidValue(format!(
                "effect {:?}: {what}",
                self.name
            )))
        };
        if let Some(s) = self.speed {
            if !s.is_finite() || s < 0.0 {
                return bad(format!("speed must be 0 or more, got {s}"));
            }
        }
        for (i, l) in self.layers.iter().enumerate() {
            if !(l.delay >= 0.0 && l.fade_in >= 0.0 && l.fade_out >= 0.0) {
                return bad(format!("layer {i}: delay and fades must be 0 or more"));
            }
            if l.duration.is_some_and(|d| d.is_nan() || d <= 0.0) {
                return bad(format!("layer {i}: duration must be above 0"));
            }
            if let Some(o) = l.orbit {
                if !o.radius.iter().all(|n| n.is_finite() && *n >= 0.)
                    || !o.bow.is_finite()
                    || o.bow < 0.
                    || !o.phase.is_finite()
                    || !o.turns.is_finite()
                    || !o.advance.is_finite()
                    || !(0.0..=1.0).contains(&o.wake)
                    || (l.phase == FxPhase::Status && l.duration.is_none())
                    || !matches!(
                        l.what,
                        FxWhat::Volume(_)
                            | FxWhat::Particles(_)
                            | FxWhat::Light(_)
                            | FxWhat::Sigil(_)
                    )
                    || (o.wake > 0. && !matches!(&l.what, FxWhat::Volume(v) if v.length.is_none()))
                {
                    return bad(format!("layer {i}: orbit needs a finite moving layer, nonnegative radius and bow, and wake in 0..=1 on a volume without length"));
                }
            }
            match &l.what {
                FxWhat::Volume(v) => {
                    if !v.flow_scale_m.is_finite() || v.flow_scale_m < 0.0 {
                        return bad(format!("layer {i}: invalid flow_scale_m"));
                    }
                    if !(v.radius[0] >= 0.0 && v.radius[1] >= 0.0)
                        || v.radius[0].max(v.radius[1]) <= 0.0
                    {
                        return bad(format!("layer {i}: volume radius must be above 0"));
                    }
                }
                FxWhat::Particles(p) => {
                    if !(0.0..=1.0).contains(&p.drag) {
                        return bad(format!("layer {i}: particle drag must be in 0..=1"));
                    }
                    if p.trail && p.rate <= 0.0 {
                        return bad(format!("layer {i}: trail needs a positive particle rate"));
                    }
                    if !(p.size > 0.0 && p.lifetime > 0.0 && p.rate >= 0.0) {
                        return bad(format!(
                            "layer {i}: particles need size and lifetime above 0"
                        ));
                    }
                }
                FxWhat::Light(li) => {
                    if !(li.range > 0.0 && li.intensity[0] >= 0.0 && li.intensity[1] >= 0.0) {
                        return bad(format!("layer {i}: light needs a range above 0"));
                    }
                }
                FxWhat::Body(b) => {
                    if !b.amount.iter().all(|a| (0.0..=1.0).contains(a))
                        || b.glow.is_some_and(|g| g.is_nan() || g < 0.0)
                    {
                        return bad(format!(
                            "layer {i}: body amount must be 0 to 1 and glow 0 or more"
                        ));
                    }
                }
                FxWhat::Sigil(g) => {
                    if !(g.radius.iter().all(|r| *r >= 0.0)
                        && g.width > 0.0
                        && g.glow.iter().all(|v| *v >= 0.0)
                        && g.strikes > 0.0)
                    {
                        return bad(format!(
                            "layer {i}: sigil radius and glow must be 0 or more, width and strikes above 0"
                        ));
                    }
                    if (g.shape == FxSigilShape::Seal) != g.art.is_some()
                        || !(0.0..=10.0).contains(&g.drape)
                    {
                        return bad(format!(
                            "layer {i}: a seal (and only a seal) needs an art; drape is 0 to 10 m"
                        ));
                    }
                }
                FxWhat::Roots(r) => {
                    if !(r.count >= 1
                        && r.count <= 32
                        && r.reach > 0.0
                        && r.rise > 0.0
                        && r.thickness > 0.0
                        && r.wrap.is_finite()
                        && r.grow > 0.0)
                    {
                        return bad(format!(
                            "layer {i}: roots need a count of 1 to 32, reach, rise, thickness and grow above 0"
                        ));
                    }
                }
                FxWhat::Sound(_) | FxWhat::Decal(_) => {}
            }
        }
        Ok(())
    }

    /// Seconds from launch to impact over `distance` metres.
    pub fn travel_time(&self, distance: f32) -> f32 {
        match self.speed {
            Some(s) if s > 0.0 => distance.max(0.0) / s,
            _ => 0.0,
        }
    }
}

/// Where an effect starts or ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FxEnd {
    Entity(EntityId),
    Point(Vec3),
}

impl FxEnd {
    fn entity(&self) -> Option<EntityId> {
        match self {
            FxEnd::Entity(e) => Some(*e),
            FxEnd::Point(_) => None,
        }
    }
}

/// How to play an effect: who casts it at whom, how long the cast takes,
/// how strong it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FxPlay {
    pub from: FxEnd,
    pub to: FxEnd,
    /// Seconds of the cast phase (0: launch at once).
    pub cast_time: f32,
    /// 1 is the effect as written; bigger is a stronger spell.
    pub power: f32,
    /// Height of the bodies (chest = 0.6 of it), metres.
    pub height: f32,
    pub seed: u32,
    /// The space it plays in (default: the outdoor space): its meshes,
    /// particles, volumes and lines live there and show only in views of
    /// it, such as a [`crate::world::ScreenView`] of a scene of its own.
    pub space: SpaceId,
}

impl FxPlay {
    pub fn between(caster: EntityId, target: EntityId) -> Self {
        Self {
            from: FxEnd::Entity(caster),
            to: FxEnd::Entity(target),
            cast_time: 0.0,
            power: 1.0,
            height: 1.8,
            seed: 1,
            space: SpaceId::DEFAULT,
        }
    }
    /// On one body only (a buff, a self heal): caster and target are the same.
    pub fn on(entity: EntityId) -> Self {
        Self::between(entity, entity)
    }
    pub fn points(from: impl Into<Vec3>, to: impl Into<Vec3>) -> Self {
        Self {
            from: FxEnd::Point(from.into()),
            to: FxEnd::Point(to.into()),
            cast_time: 0.0,
            power: 1.0,
            height: 1.8,
            seed: 1,
            space: SpaceId::DEFAULT,
        }
    }
    pub fn cast_time(mut self, s: f32) -> Self {
        self.cast_time = s.max(0.0);
        self
    }
    pub fn power(mut self, p: f32) -> Self {
        self.power = p;
        self
    }
    pub fn height(mut self, h: f32) -> Self {
        self.height = h;
        self
    }
    pub fn seed(mut self, s: u32) -> Self {
        self.seed = s;
        self
    }
    /// Play in `space` (see [`FxPlay::space`]).
    pub fn in_space(mut self, space: SpaceId) -> Self {
        self.space = space;
        self
    }
}

/// An effect started with `World::play_fx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FxHandle(u64);

#[derive(Default)]
enum Live {
    #[default]
    None,
    Volume(FxVolumeId),
    /// An emitter, and the strength it runs at.
    Emitter(EmitterId, f32),
    Lamp(LampId),
    Sound(SoundId),
    Body(crate::body_fx::BodyFxId),
    Lines(Vec<crate::fx_lines::FxLineId>),
    /// Root entities and where each leaves the ground (from the feet).
    Roots(Vec<(EntityId, Vec3)>),
    Done,
}

struct Playing {
    handle: FxHandle,
    fx: Arc<Fx>,
    play: FxPlay,
    time: f32,
    /// Launch and impact times, fixed when the cast ends.
    launch: f32,
    impact: Option<f32>,
    /// When the game stopped it (status layers end then).
    stopped: Option<f32>,
    /// How strongly its status look shows (`World::set_fx_strength`).
    strength: f32,
    live: Vec<Live>,
    /// Hand to target at launch (the projectile flies this line).
    flight: Option<(Vec3, Vec3)>,
    /// Where the caster and the target are, or were when they left the world.
    from_at: EndAt,
    to_at: EndAt,
}

/// The places on one end of an effect that layers hang on.
#[derive(Clone, Copy, Debug)]
struct EndAt {
    chest: Vec3,
    hand: Vec3,
    feet: Vec3,
}

/// The playing effects (inside `World`).
#[derive(Default)]
pub struct FxPlayer {
    playing: Vec<Playing>,
    next: u64,
    cache: Vec<(usize, Arc<Fx>)>,
    /// Why layers could not be shown, each reason once.
    lost: BTreeSet<String>,
}

impl std::fmt::Debug for FxPlayer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FxPlayer")
            .field("playing", &self.playing.len())
            .finish()
    }
}

impl FxPlayer {
    pub fn playing(&self) -> usize {
        self.playing.len()
    }
    pub fn is_playing(&self, h: FxHandle) -> bool {
        self.playing.iter().any(|p| p.handle == h)
    }
    /// Why layers of effects could not be shown (a full list of lamps or
    /// volumes, a value out of range), each reason once. A verify run fails
    /// when there is one.
    pub fn lost_layers(&self) -> impl Iterator<Item = &str> {
        self.lost.iter().map(String::as_str)
    }
    /// The result of making a part of a layer. A failure is told once.
    fn made<T>(&mut self, fx: &str, made: EngineResult<T>) -> Option<T> {
        match made {
            Ok(made) => Some(made),
            Err(e) => {
                let why = format!("effect {fx:?} lost a layer: {e}");
                if !self.lost.contains(&why) {
                    eprintln!("[engine] {why}");
                    self.lost.insert(why);
                }
                None
            }
        }
    }
    fn shared(&mut self, fx: &Fx) -> Arc<Fx> {
        // Effects are usually played many times: share one copy per file.
        let key = fx as *const Fx as usize;
        if let Some((_, a)) = self.cache.iter().find(|(k, a)| *k == key && **a == *fx) {
            return a.clone();
        }
        let a = Arc::new(fx.clone());
        self.cache.retain(|(_, a)| Arc::strong_count(a) > 1);
        self.cache.push((key, a.clone()));
        a
    }
}

/// The layer frame at an anchor: right, up, toward the target.
#[derive(Clone, Copy, Debug)]
struct Frame {
    x: Vec3,
    y: Vec3,
    z: Vec3,
}

impl Frame {
    fn toward(dir: Vec3) -> Self {
        let mut z = Vec3::new(dir.x, 0.0, dir.z).normalize_or(Vec3::Z);
        if dir.length_squared() > 1e-6 {
            z = dir.normalize();
        }
        let up = if z.y.abs() > 0.95 { Vec3::X } else { Vec3::Y };
        let x = up.cross(z).normalize_or(Vec3::X);
        let y = z.cross(x);
        Self { x, y, z }
    }
    fn apply(&self, v: [f32; 3]) -> Vec3 {
        self.x * v[0] + self.y * v[1] + self.z * v[2]
    }
}

fn ease_out(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    1.0 - (1.0 - t) * (1.0 - t)
}

const HAND_JOINTS: [&str; 8] = [
    "RightHand",
    "mixamorig:RightHand",
    "hand_r",
    "Hand_R",
    "hand.R",
    "Hand.R",
    "right_hand",
    "R_Hand",
];

impl World {
    /// Start an effect. Its layers spawn, move and end by themselves; the
    /// handle stops it early (an interrupted cast) or ends its status look.
    pub fn play_fx(&mut self, fx: &Fx, play: FxPlay) -> EngineResult<FxHandle> {
        // The space must exist (a name made with `World::space`).
        let outdoors = self.spawning_in();
        self.in_space(play.space)?;
        self.in_space(outdoors)?;
        if !(play.power.is_finite() && play.power > 0.0 && play.height > 0.0) {
            return Err(EngineError::InvalidValue(format!(
                "play_fx: power and height must be above 0, got {} and {}",
                play.power, play.height
            )));
        }
        let (from_at, to_at) = self.fx_ends(&play)?;
        if self.fx_player.playing.len() >= MAX_PLAYING_FX {
            return Err(EngineError::ResourceLimit(format!(
                "at most {MAX_PLAYING_FX} effects at once"
            )));
        }
        let shared = self.fx_player.shared(fx);
        self.fx_player.next += 1;
        let handle = FxHandle(self.fx_player.next);
        let n = shared.layers.len();
        self.fx_player.playing.push(Playing {
            handle,
            fx: shared,
            play,
            time: 0.0,
            launch: play.cast_time,
            impact: None,
            stopped: None,
            strength: 1.0,
            live: (0..n).map(|_| Live::None).collect(),
            flight: None,
            from_at,
            to_at,
        });
        Ok(handle)
    }

    /// Stop an effect: an unfinished cast fizzles (nothing flies), a
    /// status look ends (fading out). Unknown handles are ignored.
    pub fn stop_fx(&mut self, h: FxHandle) {
        if let Some(p) = self.fx_player.playing.iter_mut().find(|p| p.handle == h) {
            if p.stopped.is_none() {
                p.stopped = Some(p.time);
            }
        }
    }

    /// How strongly the status look of an effect shows from now on: 1 as it
    /// is written, 0.1 a hint, 0 nothing to see. For what stays on a body for
    /// a long time: show it whole when it begins, then ease it down. Cast,
    /// flight and impact keep their strength, and so do a layer's lamp (it is
    /// there to see by), its roots, its sound, and a veil that hides its body.
    /// Unknown handles are ignored.
    pub fn set_fx_strength(&mut self, h: FxHandle, strength: f32) -> EngineResult<()> {
        if !(0.0..=1.0).contains(&strength) {
            return Err(EngineError::InvalidValue(format!(
                "effect strength must be 0 to 1, got {strength}"
            )));
        }
        if let Some(p) = (self.fx_player.playing.iter_mut()).find(|p| p.handle == h) {
            p.strength = strength;
        }
        Ok(())
    }

    pub fn fx_player(&self) -> &FxPlayer {
        &self.fx_player
    }

    /// Where a joint of an animated entity is in the world now.
    pub fn joint_position(&self, id: EntityId, joint: &str) -> Option<Vec3> {
        let e = self.animated_entity(id).ok()?;
        let index = e.animator.model().skeleton.joint_index(joint)?;
        if let Some(globals) = e.animator.cached_globals() {
            return Some(
                e.transform
                    .transform_point3(globals.get(index)?.w_axis.truncate()),
            );
        }
        let globals = e.animator.joint_globals();
        Some(
            e.transform
                .transform_point3(globals.get(index)?.w_axis.truncate()),
        )
    }

    /// The middle and the top of an animated body, from where its joints
    /// are now (works for people and four-legged beasts alike).
    fn fx_body(&self, id: EntityId) -> Option<(Vec3, f32)> {
        let e = self.animated_entity(id).ok()?;
        let owned;
        let globals = match e.animator.cached_globals() {
            Some(g) => g,
            None => {
                owned = e.animator.joint_globals();
                &owned
            }
        };
        if globals.is_empty() {
            return None;
        }
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for g in globals {
            let p = e.transform.transform_point3(g.w_axis.truncate());
            lo = lo.min(p);
            hi = hi.max(p);
        }
        Some(((lo + hi) * 0.5, hi.y))
    }

    /// The feet and the chest of one end now. An error when it has left the
    /// world.
    fn fx_body_at(&self, end: FxEnd, height: f32) -> EngineResult<(Vec3, Vec3)> {
        let e = match end {
            FxEnd::Point(p) => return Ok((p - Vec3::Y * height * 0.6, p)),
            FxEnd::Entity(e) => e,
        };
        let feet = self.world_transform(e)?.w_axis.truncate();
        let chest = match self.fx_body(e) {
            // A little below the joints' middle: the chest of a person, the
            // barrel of a beast.
            Some((mid, _top)) => Vec3::new(mid.x, feet.y + (mid.y - feet.y).max(0.2) * 0.95, mid.z),
            None => feet + Vec3::Y * height * 0.6,
        };
        Ok((feet, chest))
    }

    fn fx_hand(&self, end: FxEnd, height: f32, feet: Vec3, toward: Vec3) -> Vec3 {
        match end {
            FxEnd::Point(p) => p,
            FxEnd::Entity(e) => HAND_JOINTS
                .iter()
                .find_map(|j| self.joint_position(e, j))
                .unwrap_or_else(|| {
                    let f = Vec3::new(toward.x, 0.0, toward.z).normalize_or(Vec3::Z);
                    feet + Vec3::Y * height * 0.62 + f * 0.45
                }),
        }
    }

    /// How far a sign over a body goes along with its head. While the body
    /// leans or breathes the sign keeps still; when it lunges, bows or falls
    /// the sign follows. None for a body without a head.
    fn fx_head_away(&self, end: FxEnd, height: f32) -> Option<Vec3> {
        /// The share of its height a head may move under a still sign.
        const LEAN: f32 = 0.12;
        let FxEnd::Entity(id) = end else { return None };
        let e = self.animated_entity(id).ok()?;
        let model = e.animator.model();
        let sk = &model.skeleton;
        let head = sk.head_joint()?;
        // Where the head rests, from the bind pose of the joints it hangs on.
        let mut rest = Vec3::ZERO;
        let mut joint = Some(head);
        while let Some(j) = joint {
            let (t, r, s) = *model.bind_local.get(j)?;
            rest = t + r * (s * rest);
            joint = sk.parents[j];
            if joint.is_none() {
                if let Some(root) = sk.root_transforms.get(j) {
                    rest = root.transform_point3(rest);
                }
            }
        }
        let now = match e.animator.cached_globals() {
            Some(g) => g.get(head)?.w_axis,
            None => e.animator.joint_globals().get(head)?.w_axis,
        };
        let moved = e.transform.transform_vector3(now.truncate() - rest);
        Some(moved.normalize_or_zero() * (moved.length() - LEAN * height).max(0.0))
    }

    /// Both ends of an effect as they stand before it starts.
    fn fx_ends(&self, play: &FxPlay) -> EngineResult<(EndAt, EndAt)> {
        let (feet, chest) = self.fx_body_at(play.from, play.height)?;
        let (to_feet, to_chest) = self.fx_body_at(play.to, play.height)?;
        let hand = self.fx_hand(play.from, play.height, feet, to_chest - chest);
        let to = EndAt {
            chest: to_chest,
            hand: to_chest,
            feet: to_feet,
        };
        Ok((EndAt { chest, hand, feet }, to))
    }

    /// Follows both ends. One that left the world (despawned, streamed out)
    /// stays where it was last: the bolt still lands there, and what hung on
    /// it ends, as if the game had stopped the effect.
    fn follow_ends(&self, p: &mut Playing) {
        let h = p.play.height;
        let to = self.fx_body_at(p.play.to, h).ok();
        let from = if p.play.from == p.play.to {
            to
        } else {
            self.fx_body_at(p.play.from, h).ok()
        };
        if let Some((feet, chest)) = to {
            (p.to_at.feet, p.to_at.chest) = (feet, chest);
        }
        if let Some((feet, chest)) = from {
            let hand = self.fx_hand(p.play.from, h, feet, p.to_at.chest - chest);
            p.from_at = EndAt { chest, hand, feet };
        }
        // Without its caster a cast fizzles; a bolt on its way flies on.
        let fizzles = from.is_none() && p.time < p.launch;
        let bare = to.is_none() && p.impact.is_some();
        if (fizzles || bare) && p.stopped.is_none() {
            p.stopped = Some(p.time);
        }
    }

    pub(crate) fn tick_fx(&mut self, dt: f32) {
        let mut playing = std::mem::take(&mut self.fx_player.playing);
        let outdoors = self.spawning_in();
        for p in &mut playing {
            p.time += dt;
            // Meshes a layer makes go into the effect's space (checked when
            // the effect was started).
            let _ = self.in_space(p.play.space);
            self.step_fx(p);
        }
        let _ = self.in_space(outdoors);
        playing.retain(|p| !p.live.iter().all(|l| matches!(l, Live::Done)));
        // Effects started during the step land behind the old ones.
        playing.append(&mut self.fx_player.playing);
        self.fx_player.playing = playing;
    }

    fn step_fx(&mut self, p: &mut Playing) {
        self.follow_ends(p);
        let h = p.play.height;
        let (target_chest, caster_chest) = (p.to_at.chest, p.from_at.chest);
        let hand = p.from_at.hand;
        // The cast ends: fix the flight and the impact time.
        if p.impact.is_none() && p.time >= p.launch && p.stopped.is_none() {
            let travel = p.fx.travel_time(hand.distance(target_chest));
            p.impact = Some(p.launch + travel);
            p.flight = Some((hand, target_chest));
        }
        let fizzled = p.impact.is_none() && p.stopped.is_some();
        let power = p.play.power;
        let grow = power.powf(p.fx.power_size);
        let bright = power.sqrt();
        let fx = p.fx.clone();
        for (i, layer) in fx.layers.iter().enumerate() {
            if matches!(p.live[i], Live::Done) {
                continue;
            }
            // The layer's window on the timeline.
            let (start, end) = match layer.phase {
                FxPhase::Cast => {
                    // The launch time is known while charging. An open-ended
                    // span would pin every interpolated cast at its first key.
                    (0.0, p.launch)
                }
                FxPhase::Travel => match p.impact {
                    Some(i) => (p.launch, i),
                    None => (f32::MAX, f32::MAX),
                },
                FxPhase::Impact => match p.impact {
                    Some(i) => (i, i + 1.0),
                    None => (f32::MAX, f32::MAX),
                },
                FxPhase::Status => match p.impact {
                    Some(i) => (i, p.stopped.map_or(f32::MAX, |s| s.max(i))),
                    None => (f32::MAX, f32::MAX),
                },
            };
            let start = start + layer.delay;
            let end = match layer.duration {
                Some(d) => start + d,
                None => end,
            };
            // A fizzled cast never reaches travel, impact or status.
            let never = start == f32::MAX || (fizzled && layer.phase != FxPhase::Cast);
            if never {
                if fizzled || p.stopped.is_some_and(|s| p.time > s + 0.1) {
                    self.end_layer(&mut p.live[i], layer);
                }
                continue;
            }
            // An interrupt shortens visibility, not the authored path.
            // Hold the last position through the fade and skip future bursts.
            let span = (end - start).max(1e-3);
            let mut sample = p.time;
            let mut end = end;
            if fizzled {
                let stop = p.stopped.unwrap();
                if start >= stop {
                    self.end_layer(&mut p.live[i], layer);
                    continue;
                }
                sample = stop;
                end = end.min(stop);
            }
            let fade_end = end + layer.fade_out;
            if p.time < start {
                continue;
            }
            if p.time >= fade_end {
                self.end_layer(&mut p.live[i], layer);
                continue;
            }
            let k = ((sample - start) / span).clamp(0.0, 1.0);
            let mut fade = 1.0;
            if layer.fade_in > 0.0 {
                fade *= ((p.time - start) / layer.fade_in).clamp(0.0, 1.0);
            }
            if p.time > end && layer.fade_out > 0.0 {
                fade *= 1.0 - ((p.time - end) / layer.fade_out).clamp(0.0, 1.0);
            }
            // The anchor and its frame.
            let flight = p.flight.unwrap_or((hand, target_chest));
            let mut forward = flight.1 - flight.0;
            if layer.at == FxAnchor::TargetTop {
                // A hand-to-chest flight can be steep, especially on self casts.
                forward.y = 0.0;
            }
            let frame = Frame::toward(forward);
            let base = match layer.at {
                FxAnchor::Caster => caster_chest,
                FxAnchor::CasterHand => hand,
                FxAnchor::CasterFeet => p.from_at.feet,
                FxAnchor::Target => target_chest,
                FxAnchor::TargetFeet => p.to_at.feet,
                FxAnchor::TargetTop => {
                    p.to_at.feet + Vec3::Y * h + self.fx_head_away(p.play.to, h).unwrap_or_default()
                }
                FxAnchor::Projectile => {
                    let (a, b) = flight;
                    let (l, i) = (p.launch, p.impact.unwrap_or(p.launch));
                    let t = if i > l {
                        ((p.time - l) / (i - l)).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    // A live target: the bolt homes in, and lands on it.
                    a.lerp(b.lerp(target_chest, t), t)
                }
                FxAnchor::Between => (flight.0 + flight.1) * 0.5,
            };
            let mut at = base + frame.apply(layer.offset) * grow;
            let mut wake = Vec3::ZERO;
            if let Some(orbit) = layer.orbit {
                let head = orbit.point(&frame, k);
                at += head * grow;
                if orbit.wake > 0. {
                    // Evaluate the chord analytically, independent of frame rate.
                    wake = (head - orbit.point(&frame, (k - orbit.wake).max(0.))) * grow;
                }
            }
            let travelled = if layer.at == FxAnchor::Projectile {
                base.distance(flight.0)
            } else {
                f32::MAX
            };
            let seed = p.play.seed.wrapping_mul(31).wrapping_add(i as u32 * 7919);
            self.drive_layer(
                &fx.name,
                &mut p.live[i],
                layer,
                LayerState {
                    at,
                    wake,
                    frame,
                    k,
                    fade,
                    strength: match layer.phase {
                        FxPhase::Status => p.strength,
                        _ => 1.0,
                    },
                    grow,
                    bright,
                    power,
                    seed,
                    span: flight.0.distance(flight.1),
                    from: flight.0,
                    to: flight.1,
                    age: p.time - start,
                    travelled,
                    ending: p.time > end,
                    space: p.play.space,
                    body: match layer.at {
                        FxAnchor::Caster | FxAnchor::CasterHand | FxAnchor::CasterFeet => {
                            p.play.from.entity()
                        }
                        FxAnchor::Target | FxAnchor::TargetFeet | FxAnchor::TargetTop => {
                            p.play.to.entity()
                        }
                        _ => None,
                    },
                },
            );
        }
    }

    fn end_layer(&mut self, live: &mut Live, layer: &FxLayer) {
        match std::mem::replace(live, Live::Done) {
            Live::Volume(id) => {
                self.fx_volumes_mut().remove(id);
            }
            Live::Emitter(id, _) => {
                let _ = self.particles_mut().stop(id);
            }
            Live::Lamp(id) => self.remove_lamp(id),
            Live::Body(id) => {
                self.body_fx_mut().remove(id);
            }
            Live::Lines(ids) => {
                for id in ids {
                    self.fx_lines_mut().remove(id);
                }
            }
            Live::Roots(roots) => {
                for (id, _) in roots {
                    self.despawn(id);
                }
            }
            Live::Sound(id) => {
                if let FxWhat::Sound(s) = &layer.what {
                    if s.looped {
                        self.stop_sound(id, 0.25);
                    }
                }
            }
            Live::None | Live::Done => {}
        }
    }

    fn drive_layer(&mut self, name: &str, live: &mut Live, layer: &FxLayer, s: LayerState) {
        match &layer.what {
            FxWhat::Volume(v) => {
                let vol = volume_of(v, &s);
                match *live {
                    Live::None => {
                        let made = self.fx_volumes_mut().spawn_in(s.space, vol);
                        *live = self
                            .fx_player
                            .made(name, made)
                            .map_or(Live::Done, Live::Volume);
                    }
                    Live::Volume(id) => {
                        if let Some(slot) = self.fx_volumes_mut().get_mut(id) {
                            *slot = vol;
                        }
                    }
                    _ => {}
                }
            }
            FxWhat::Particles(pl) => match *live {
                Live::None => {
                    let e = emitter_of(pl, &s).in_space(s.space);
                    if pl.burst > 0 {
                        let made = self.particles_mut().burst(e);
                        self.fx_player.made(name, made);
                        if pl.rate <= 0.0 {
                            *live = Live::Done;
                            return;
                        }
                    }
                    if pl.rate > 0.0 {
                        let e = e.with_mode(crate::particles::ParticleMode::Continuous);
                        let made = self.particles_mut().start(e);
                        *live = self
                            .fx_player
                            .made(name, made)
                            .map_or(Live::Done, |id| Live::Emitter(id, s.strength));
                    } else {
                        *live = Live::Done;
                    }
                }
                Live::Emitter(id, at_strength) => {
                    if s.ending {
                        let _ = self.particles_mut().stop(id);
                        *live = Live::Done;
                    } else if at_strength != s.strength {
                        let e = emitter_of(pl, &s)
                            .in_space(s.space)
                            .with_mode(crate::particles::ParticleMode::Continuous);
                        let changed = self.particles_mut().change(id, e);
                        self.fx_player.made(name, changed);
                        *live = Live::Emitter(id, s.strength);
                    } else {
                        let _ = self.particles_mut().set_emitter_position(id, s.at);
                    }
                }
                _ => {}
            },
            FxWhat::Light(l) => {
                let i =
                    (l.intensity[0] + (l.intensity[1] - l.intensity[0]) * s.k) * s.fade * s.bright;
                let lamp = Lamp::point(s.at, l.color.0, i.max(0.0), l.range * s.grow)
                    .flicker(l.flicker.clamp(0.0, 1.0));
                match *live {
                    Live::None => {
                        let made = self.add_lamp(lamp);
                        *live = self
                            .fx_player
                            .made(name, made)
                            .map_or(Live::Done, Live::Lamp);
                    }
                    Live::Lamp(id) => {
                        let set = self.set_lamp(id, lamp);
                        self.fx_player.made(name, set);
                    }
                    _ => {}
                }
            }
            FxWhat::Sound(snd) => match *live {
                Live::None => {
                    let Some(sound) = snd.sound.as_ref() else {
                        *live = Live::Done;
                        return;
                    };
                    let mut play = PlaySound::at(s.at)
                        .volume((snd.volume * s.power.powf(0.3)).min(2.0))
                        .pitch(snd.pitch / s.grow.sqrt());
                    if snd.looped {
                        play = play.looped().fade_in(0.15);
                    }
                    let id = self.play_sound(sound, play);
                    *live = if snd.looped {
                        Live::Sound(id)
                    } else {
                        Live::Done
                    };
                }
                Live::Sound(id) => {
                    self.audio_mut().set_position(id, s.at);
                }
                _ => {}
            },
            FxWhat::Sigil(g) => {
                let lines = sigil_lines(g, &s);
                let ids = match std::mem::replace(live, Live::Done) {
                    Live::Lines(ids) if ids.len() == lines.len() => ids,
                    Live::Lines(ids) => {
                        for id in ids {
                            self.fx_lines_mut().remove(id);
                        }
                        Vec::new()
                    }
                    _ => Vec::new(),
                };
                if ids.is_empty() {
                    let new: Vec<_> = lines
                        .into_iter()
                        .filter_map(|l| {
                            let made = self.fx_lines_mut().spawn_in(s.space, l);
                            self.fx_player.made(name, made)
                        })
                        .collect();
                    *live = Live::Lines(new);
                } else {
                    for (id, l) in ids.iter().zip(lines) {
                        if let Some(slot) = self.fx_lines_mut().get_mut(*id) {
                            *slot = l;
                        }
                    }
                    *live = Live::Lines(ids);
                }
            }
            FxWhat::Roots(r) => self.drive_roots(name, live, r, &s),
            FxWhat::Body(b) => {
                let Some(entity) = s.body else {
                    *live = Live::Done;
                    return;
                };
                let base = match b.look {
                    FxBodyLook::Frost => BodyFx::frost(entity),
                    FxBodyLook::Char => BodyFx::char(entity),
                    FxBodyLook::Veins => BodyFx::veins(entity, Color::rgb(150, 70, 255)),
                    FxBodyLook::Holy => BodyFx::holy(entity),
                    FxBodyLook::Glow => BodyFx::glow(entity, Color::WHITE),
                    FxBodyLook::Veil => BodyFx::veil(entity),
                };
                let amount = b.amount[0] + (b.amount[1] - b.amount[0]) * s.k;
                let [grown, lit] = body_strength(b, s.strength);
                let mut fx = base
                    .amount((amount * grown * s.fade).clamp(0.0, 1.0))
                    .seed(s.seed);
                if let Some(c) = &b.color {
                    fx.color = c.0;
                }
                fx.glow = b.glow.unwrap_or(fx.glow) * s.bright * lit;
                match *live {
                    Live::None => {
                        let made = self.body_fx_mut().spawn(fx);
                        *live = self
                            .fx_player
                            .made(name, made)
                            .map_or(Live::Done, Live::Body);
                    }
                    Live::Body(id) => {
                        if let Some(slot) = self.body_fx_mut().get_mut(id) {
                            *slot = fx;
                        }
                    }
                    _ => {}
                }
            }
            FxWhat::Decal(d) => {
                if matches!(*live, Live::None) {
                    let kind = match d.decal {
                        FxDecalKind::Scorch => DecalKind::Scorch,
                        FxDecalKind::Crack => DecalKind::Crack,
                        FxDecalKind::Frost => DecalKind::Frost,
                        FxDecalKind::Impact => DecalKind::Impact,
                        FxDecalKind::Splat => DecalKind::Splat,
                        FxDecalKind::Power => DecalKind::Power,
                    };
                    // On the ground under the anchor, not on who stands there.
                    let ground = self
                        .mark_below(s.at + Vec3::Y * 0.5, 4.0)
                        .map(|hit| (hit.point, hit.normal))
                        .unwrap_or((s.at, Vec3::Y));
                    let angle = (s.seed % 628) as f32 * 0.01;
                    let decal = Decal::new(kind, ground.0, ground.1, d.size * s.grow)
                        .tint(d.tint.0)
                        .emission(d.glow * s.bright)
                        .angle(angle)
                        .lifetime(d.lasts)
                        .fade(0.05, 1.0f32.min(d.lasts * 0.5));
                    let made = self.spawn_decal(decal);
                    self.fx_player.made(name, made);
                    *live = Live::Done;
                }
            }
        }
    }
}

impl World {
    fn drive_roots(&mut self, name: &str, live: &mut Live, r: &FxRootsLayer, s: &LayerState) {
        // The body's height and girth, from its joints when it has them.
        let (tall, girth) = match s.body.and_then(|e| self.fx_body(e)) {
            Some((_mid, top)) => {
                let tall = (top - s.at.y).max(0.3);
                (tall, (tall * 0.16).clamp(0.08, 0.5))
            }
            None => (1.6, 0.2),
        };
        if matches!(live, Live::None) {
            let n = r.count;
            let mut roots = Vec::with_capacity(n as usize);
            for i in 0..n {
                let j = |k: u32| crate::fx_roots::hash01(s.seed, i * 13 + k);
                let spec = crate::fx_roots::RootSpec {
                    angle: (i as f32 + 0.6 * j(1)) / n as f32 * std::f32::consts::TAU,
                    reach: (r.reach * (0.8 + 0.45 * j(2)) * s.grow).max(girth * 1.6),
                    hug: girth * (0.75 + 0.5 * j(3)),
                    rise: tall * r.rise * (0.55 + 0.6 * j(4)),
                    wrap: r.wrap
                        * std::f32::consts::TAU
                        * (0.6 + 0.8 * j(5))
                        * if j(6) < 0.5 { -1.0 } else { 1.0 },
                    thickness: r.thickness * (0.7 + 0.6 * j(7)) * s.grow.sqrt(),
                    color: r.color.0,
                    seed: s.seed.wrapping_add(i * 7919),
                };
                let made = crate::fx_roots::root_mesh(&spec);
                let Some(mesh) = self.fx_player.made(name, made) else {
                    continue;
                };
                let base = spec.base();
                let id = self.spawn(mesh);
                let _ = self.set_place(
                    id,
                    Place::new(s.at.x + base.x, s.at.y - 1.0, s.at.z + base.z).with_scale(0.01),
                );
                roots.push((id, base));
            }
            *live = Live::Roots(roots);
        }
        if let Live::Roots(roots) = live {
            for (i, (id, base)) in roots.iter().enumerate() {
                // Each bursts out a little after the one before, overshoots
                // and settles; when the layer ends it sinks back.
                let t = ((s.age - i as f32 * 0.035) / r.grow).clamp(0.0, 1.0);
                let burst = ease_out_back(t);
                let scale = (burst * (0.55 + 0.45 * s.fade)).max(0.01);
                let sink = (1.0 - s.fade) * tall * 0.35;
                let writhe = (s.age * 1.7 + i as f32 * 1.3).sin() * 2.0 * t;
                let at = s.at + *base - Vec3::Y * sink;
                let _ = self.set_place(
                    *id,
                    Place::new(at.x, at.y, at.z)
                        .with_scale(scale)
                        .with_roll_deg(writhe * 0.4),
                );
            }
        }
    }
}

fn ease_out_back(t: f32) -> f32 {
    let c = 1.6;
    let u = t - 1.0;
    1.0 + (c + 1.0) * u * u * u + c * u * u
}

struct LayerState {
    at: Vec3,
    wake: Vec3,
    frame: Frame,
    /// 0..1 through the layer's life.
    k: f32,
    fade: f32,
    /// How strongly a status look shows (1 for every other phase).
    strength: f32,
    grow: f32,
    bright: f32,
    power: f32,
    seed: u32,
    /// Hand to target, metres.
    span: f32,
    /// How far the projectile has come (trails never reach back past
    /// the hand); huge for other anchors.
    travelled: f32,
    ending: bool,
    /// The body the anchor is on (caster or target), if it is an entity.
    body: Option<EntityId>,
    /// The space the effect plays in.
    space: SpaceId,
    /// The flight: hand to target chest.
    from: Vec3,
    to: Vec3,
    /// Seconds since the layer started.
    age: f32,
}

/// What an effect's strength leaves of a body look: of how far it has grown,
/// and of its glow. A rim of light has only the light to give up. What crusts
/// or creeps over the skin also draws back, or dark patches would stay. A veil
/// that hides its body goes on hiding it.
fn body_strength(b: &FxBodyLayer, strength: f32) -> [f32; 2] {
    let hides = b.amount[0].max(b.amount[1]) >= crate::body_fx::VEIL_HIDES_AT;
    match b.look {
        FxBodyLook::Veil if hides => [1.0, 1.0],
        FxBodyLook::Glow | FxBodyLook::Holy => [1.0, strength],
        FxBodyLook::Veil | FxBodyLook::Frost | FxBodyLook::Char | FxBodyLook::Veins => {
            [strength.sqrt(), strength]
        }
    }
}

fn volume_of(v: &FxVolumeLayer, s: &LayerState) -> FxVolume {
    let r = (v.radius[0] + (v.radius[1] - v.radius[0]) * ease_out(s.k)) * s.grow;
    let r = r.max(0.002);
    let look = match v.look {
        FxVolumeLook::Fire => FxLook::Fire,
        FxVolumeLook::Smoke => FxLook::Smoke,
        FxVolumeLook::Mist => FxLook::Mist,
        FxVolumeLook::Glow => FxLook::Glow,
        FxVolumeLook::Frost => FxLook::Frost,
        FxVolumeLook::Shimmer => FxLook::Shimmer,
    };
    let mut out = match look {
        FxLook::Fire => FxVolume::fire(s.at, r),
        FxLook::Smoke => FxVolume::smoke(s.at, r, v.color.0),
        FxLook::Mist => FxVolume::mist(s.at, r, v.color.0),
        FxLook::Glow => FxVolume::glow(s.at, r, v.color.0),
        FxLook::Frost => FxVolume::frost(s.at, r),
        FxLook::Shimmer => FxVolume::shimmer(s.at, r, 1.0),
    };
    if look == FxLook::Fire || look == FxLook::Frost {
        out.color = v.color.0;
    }
    let axis = match v.axis {
        FxAxis::Travel => s.frame.z,
        FxAxis::Up => Vec3::Y,
    };
    let length = match v.length {
        Some(FxLength::Metres(m)) => m * s.grow,
        Some(FxLength::Named(FxLengthName::Between)) => s.span,
        None => 0.0,
    };
    // A trail behind a projectile is only as long as the way it has come.
    let length = if v.shift < 0.0 {
        length.min(s.travelled / (-v.shift * 2.0).max(0.5))
    } else {
        length
    };
    if s.wake.length_squared() > 0.0001 {
        out = out.capsule(s.wake.normalize(), s.wake.length());
        out.center -= s.wake * 0.5;
    } else if length > 0.01 {
        out = out.capsule(axis, length);
        out.center += axis * length * v.shift;
    }
    out.density *= v.density;
    if let Some([a, b]) = v.heat {
        out.heat = (a + (b - a) * s.k) * s.bright;
    } else {
        out.heat *= s.bright;
    }
    if let Some(f) = v.flow {
        out.flow = s.frame.apply(f) * s.grow;
    }
    if let Some(d) = v.detail {
        out.detail = d;
    }
    if let Some(t) = v.turbulence {
        out.turbulence = t;
    }
    if let Some(e) = v.erosion {
        out.erosion = e;
    }
    out.flow_scale_m = v.flow_scale_m * s.grow;
    out.taper = v.taper;
    out.opacity = (s.fade * s.strength).clamp(0.0, 1.0);
    out.seed = s.seed;
    out
}

fn emitter_of(p: &FxParticleLayer, s: &LayerState) -> ParticleEmitter {
    let silhouette = match p.silhouette {
        FxSilhouette::Orb => ParticleSilhouette::SoftOrb,
        FxSilhouette::Flame => ParticleSilhouette::Flame,
        FxSilhouette::Spark => ParticleSilhouette::SparkStreak,
        FxSilhouette::Smoke => ParticleSilhouette::SmokeCloud,
        FxSilhouette::Shard => ParticleSilhouette::Shard,
        FxSilhouette::Rune => ParticleSilhouette::RuneMote,
        FxSilhouette::Puff => ParticleSilhouette::Puff,
        FxSilhouette::Fire => ParticleSilhouette::Fire,
        FxSilhouette::Chunk => ParticleSilhouette::Chunk,
        FxSilhouette::Animated(mask) => ParticleSilhouette::Animated(mask),
    };
    let size_over_life = match p.size_over_life {
        Some(FxSizeOverLife::Constant) => SizeOverLife::Constant,
        Some(FxSizeOverLife::FadeInOut) | None => SizeOverLife::FadeInOut,
        Some(FxSizeOverLife::Shrink) => SizeOverLife::Shrink,
        Some(FxSizeOverLife::GrowThenFade) => SizeOverLife::GrowThenFade,
        Some(FxSizeOverLife::Expand) => SizeOverLife::Expand,
    };
    let [a0, a1] = p.alpha.unwrap_or([1.0, 1.0]);
    let c = p.color.0.with_alpha(a0);
    let c2 = p.end_color.unwrap_or(p.color).0.with_alpha(a1);
    let abs = |v: Vec3| v.abs();
    // Weaker is fewer and dimmer in equal parts.
    let weaker = s.strength.sqrt();
    let c = c.with_alpha(a0 * weaker);
    let c2 = c2.with_alpha(a1 * weaker);
    let mut e = ParticleEmitter::new(s.at)
        .with_rate(p.rate * s.power * weaker)
        // A live emitter requires a valid count even in Continuous mode.
        // Only a nonzero layer burst triggers particles.burst at launch.
        .with_burst_count((((p.burst as f32) * s.power).round() as u32).max(1))
        .with_silhouette(silhouette)
        .with_trail(p.trail)
        .with_blend(if p.additive {
            ParticleBlend::Additive
        } else {
            ParticleBlend::Alpha
        })
        .with_shape(if p.ring {
            ParticleShape::Ring
        } else {
            ParticleShape::Sphere
        })
        .with_spread(abs(s.frame.apply(p.spread)) * s.grow)
        .with_velocity(s.frame.apply(p.velocity) * s.grow)
        .with_velocity_jitter(abs(s.frame.apply(p.jitter)) * s.grow)
        .with_acceleration(s.frame.apply(p.acceleration))
        .with_lifetime(p.lifetime)
        .with_size(p.size * s.grow)
        .with_size_variation(p.size_variation.clamp(0.0, 1.0))
        .with_size_over_life(size_over_life)
        .with_color(c)
        .with_secondary_color(c2)
        .with_emissive_intensity(p.glow * s.bright)
        .with_turbulence(p.turbulence)
        .with_drag(p.drag)
        .with_velocity_stretch(p.stretch)
        .with_spin(p.spin)
        .with_seed(s.seed);
    if p.lit > 0.0 {
        e = e.with_lighting(p.lit.clamp(0.0, 1.0));
    }
    if p.burst > 0 && p.rate <= 0.0 {
        e = e.with_mode(crate::particles::ParticleMode::Burst);
    }
    e
}

/// The lines of a sigil layer this frame.
fn sigil_lines(g: &FxSigilLayer, s: &LayerState) -> Vec<crate::fx_lines::FxLine> {
    use crate::fx_lines::{shapes, FxLine};
    let r = (g.radius[0] + (g.radius[1] - g.radius[0]) * s.k) * s.grow;
    // Dimmer by its light: a seal's opacity is how much of it has been drawn.
    let glow = (g.glow[0] + (g.glow[1] - g.glow[0]) * s.k) * s.bright * s.strength;
    let color = g.color.0;
    let width = g.width * s.grow.sqrt();
    let turn = s.age * g.spin * std::f32::consts::TAU + (s.seed % 360) as f32 * 0.0175;
    let normal = match g.plane {
        FxSigilPlane::Level => Vec3::Y,
        FxSigilPlane::Facing => s.frame.z,
    };
    let style = |l: FxLine| l.width(width).glow(glow).opacity(s.fade.clamp(0.0, 1.0));
    match g.shape {
        FxSigilShape::Polygon => vec![style(FxLine::closed(
            shapes::polygon(s.at, normal, r, g.sides, turn),
            color,
        ))],
        FxSigilShape::Ring => vec![style(FxLine::closed(
            shapes::polygon(s.at, normal, r, 48, turn),
            color,
        ))],
        FxSigilShape::Star => vec![style(FxLine::closed(
            shapes::star(s.at, normal, r, g.sides, g.step, turn),
            color,
        ))],
        FxSigilShape::Seal => {
            let art = g.art.unwrap_or(crate::fx_lines::SealArt::Arcane);
            // Taller than the ground's bumps under a wide one.
            let drape = g.drape * s.grow.max(1.0);
            vec![style(FxLine::seal(
                art,
                (s.at, normal),
                r,
                turn,
                drape,
                color,
            ))]
        }
        FxSigilShape::Lattice => {
            let rot = glam::Quat::from_rotation_y(turn) * glam::Quat::from_rotation_x(turn * 0.37);
            shapes::lattice(s.at, r, rot)
                .into_iter()
                .map(|[a, b]| style(FxLine::open(vec![a, b], color)))
                .collect()
        }
        FxSigilShape::Lightning => {
            let strike = (s.age * g.strikes) as u32;
            let seed = s.seed.wrapping_add(strike.wrapping_mul(7919));
            let main = shapes::lightning(s.from, s.to, 10, g.radius[0].max(0.02), seed);
            // The air around the stroke glows: a wide faint copy under it.
            let mut out = vec![
                style(FxLine::open(main.clone(), color))
                    .width(width * 7.0)
                    .glow(glow * 0.08),
                style(FxLine::open(main.clone(), color)),
            ];
            for f in 0..2u32 {
                let at = main[(8 + f as usize * 9).min(main.len() - 1)];
                let len = s.from.distance(s.to) * 0.25;
                let dir = (s.to - s.from).normalize_or(Vec3::Z);
                let side = dir.cross(Vec3::Y).normalize_or(Vec3::X)
                    * if (seed >> f) & 1 == 0 { 1.0 } else { -1.0 };
                let end = at + (dir + side * 0.8 + Vec3::Y * 0.2).normalize() * len;
                let fork = shapes::lightning(at, end, 6, 0.35, seed ^ ((f + 1) * 977));
                out.push(style(FxLine::open(fork, color)).width(width * 0.6));
            }
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOLT: &str = r##"{
      "name": "test bolt",
      "speed": 20,
      "layers": [
        { "phase": "cast", "at": "caster_hand", "kind": "volume", "look": "fire", "radius": [0.05, 0.15] },
        { "phase": "travel", "at": "projectile", "kind": "volume", "look": "fire", "radius": [0.2, 0.2],
          "length": 0.6, "shift": -0.5, "flow": [0, 0.5, -3] },
        { "phase": "travel", "at": "projectile", "kind": "light", "color": "#ff8a3c", "intensity": [4, 4], "range": 5 },
        { "phase": "impact", "at": "target", "duration": 0.6, "fade_out": 0.3, "kind": "volume", "look": "smoke",
          "radius": [0.3, 1.0], "color": [40, 36, 34] },
        { "phase": "impact", "at": "target", "kind": "particles", "burst": 40, "silhouette": "spark", "additive": true,
          "color": "#ffd080", "size": 0.03, "lifetime": 0.8, "jitter": [3, 3, 3] }
      ]
    }"##;

    #[test]
    fn cast_progress_and_orbit_follow_the_same_clock_before_launch() {
        let json = r#"{"layers":[{"phase":"cast","at":"caster_hand","kind":"volume","fade_out":0.1,
            "look":"glow","radius":[0.1,0.5],"orbit":{"axis":"up","radius":[1,0],
            "advance":2,"turns":0.5,"wake":0.5}}]}"#;
        let fx = Fx::from_json(json, Path::new(".")).unwrap();
        let mut world = World::new();
        let h = world
            .play_fx(&fx, FxPlay::points(Vec3::ZERO, Vec3::Y).cast_time(2.))
            .unwrap();
        world.tick_fx(1.);
        let (_, v) = world.fx_volumes().visible(|_| true).next().unwrap();
        assert!((v.radius - 0.4).abs() < 1e-5);
        assert!((v.center + v.axis * v.half_length).distance(Vec3::new(0., 1., 0.5)) < 1e-5);
        assert!((v.center - v.axis * v.half_length).distance(Vec3::X) < 1e-5);
        let center = v.center;
        world.stop_fx(h);
        world.tick_fx(0.01);
        assert!(
            world
                .fx_volumes()
                .visible(|_| true)
                .next()
                .unwrap()
                .1
                .center
                .distance(center)
                < 1e-5
        );
        world.tick_fx(0.11);
        assert!(!world.fx_player().is_playing(h));
        assert_eq!(world.fx_volumes().len(), 0);
        for bad in [
            json.replace("cast", "status"),
            json.replace("[1,0]", "[-1,0]"),
            json.replace("0.5", "1.5"),
        ] {
            assert!(Fx::from_json(&bad, Path::new(".")).is_err());
        }
    }

    #[test]
    fn bowed_flight_meets_at_both_ends_even_on_a_vertical_cast() {
        let orbit: FxOrbit =
            serde_json::from_str(r#"{"radius":[0,0],"bow":0.4,"turns":-1}"#).unwrap();
        let frame = Frame::toward(Vec3::Y);
        for t in [0., 1.] {
            assert_eq!(orbit.point(&frame, t), Vec3::ZERO);
        }
        let mid = orbit.point(&frame, 0.5);
        assert!((mid.length() - 0.4).abs() < 1e-5 && mid.y.abs() < 1e-5);
    }

    #[test]
    fn a_weaker_status_look_dims_and_a_veil_still_hides_its_body() {
        let json = r##"{"layers":[
            {"phase":"status","at":"target","kind":"body","look":"glow","amount":[0.4,0.4],"glow":2},
            {"phase":"status","at":"target","kind":"body","look":"veins","amount":[0.4,0.4],"glow":2},
            {"phase":"status","at":"target","kind":"body","look":"veil","amount":[1,1],"glow":0.3},
            {"phase":"impact","at":"target","duration":9,"kind":"body","look":"holy","amount":[0.5,0.5],"glow":1},
            {"phase":"status","at":"target_feet","kind":"sigil","shape":"ring","radius":[1,1],"color":"#ffffff","glow":[1,1]}]}"##;
        let fx = Fx::from_json(json, Path::new(".")).unwrap();
        let mut world = World::new();
        let body = world.spawn(crate::Shape::ball(Vec3::Y, 0.5, Color::WHITE).unwrap());
        let h = world.play_fx(&fx, FxPlay::on(body)).unwrap();
        world.tick_fx(0.1);
        let looks = |w: &World| -> Vec<_> {
            (w.body_fx().drawn())
                .map(|(_, b, _)| (b.look, b.amount, b.glow))
                .collect()
        };
        let whole = looks(&world);
        world.set_fx_strength(h, 0.25).unwrap();
        world.tick_fx(0.1);
        let weak = looks(&world);
        use crate::body_fx::BodyLook;
        for ((look, amount, glow), (_, amount1, glow1)) in weak.iter().zip(&whole) {
            let (grown, lit) = match look {
                BodyLook::Glow => (1.0, 0.25),
                BodyLook::Veins => (0.5, 0.25),
                _ => (1.0, 1.0),
            };
            assert!((amount / amount1 - grown).abs() < 1e-5, "{look:?}");
            assert!((glow / glow1 - lit).abs() < 1e-5, "{look:?}");
        }
        assert_eq!(weak.len(), 4);
        assert!(world.body_fx().veils(body));
        assert!((world.fx_lines().visible(|_| true).next().unwrap().1.glow - 0.25).abs() < 1e-5);
        assert!(world.set_fx_strength(h, 1.5).is_err());
        assert!(world.set_fx_strength(h, f32::NAN).is_err());
    }

    #[test]
    fn volume_recipes_reject_an_invalid_flow_scale_before_playback() {
        let dir = Path::new(".");
        let json = r#"{"layers":[{"phase":"status","at":"target","kind":"volume",
            "look":"fire","radius":[0.18,0.68],"flow_scale_m":0.16}]}"#;
        assert!(Fx::from_json(&json.replace("0.16", "-1"), dir).is_err());
        let mut world = World::new();
        for desc in [json.to_owned(), json.replace(r#","flow_scale_m":0.16"#, "")] {
            let fx = Fx::from_json(&desc, dir).unwrap();
            world
                .play_fx(&fx, FxPlay::points(Vec3::ZERO, Vec3::Y))
                .unwrap();
        }
        world.tick_fx(0.016);
        let volumes = world.fx_volumes();
        assert_eq!(volumes.len(), 2);
        for expected in [0.0, 0.16] {
            assert!(volumes
                .visible(|_| true)
                .any(|(_, v)| v.flow_scale_m == expected));
        }
    }

    #[test]
    fn target_top_keeps_a_vertical_gap_at_different_body_heights() {
        let fx = Fx::from_json(
            r#"{"layers":[{"phase":"status","at":"target_top","offset":[0,0.15,0],
                 "kind":"volume","look":"glow","radius":[0.05,0.05]}]}"#,
            Path::new("."),
        )
        .unwrap();
        assert_eq!(fx.layers[0].at, FxAnchor::TargetTop);
        let mut world = World::new();
        let body = world.spawn(crate::Shape::box_at(Vec3::Y, Vec3::ONE, Color::WHITE).unwrap());
        world.set_place(body, Place::new(1.0, 3.0, 2.0)).unwrap();
        for height in [0.8, 2.6] {
            world.play_fx(&fx, FxPlay::on(body).height(height)).unwrap();
        }
        // A point represents the chest (60% of the supplied height).
        let chest = Vec3::new(2.0, 5.0, 3.0);
        world
            .play_fx(&fx, FxPlay::points(Vec3::ZERO, chest).height(2.0))
            .unwrap();
        world.tick_fx(0.016);
        let volumes = world.fx_volumes();
        assert_eq!(volumes.len(), 3);
        for at in [
            Vec3::new(1.0, 3.95, 2.0),
            Vec3::new(1.0, 5.75, 2.0),
            Vec3::new(2.0, 5.95, 3.0),
        ] {
            assert!(volumes
                .visible(|_| true)
                .any(|(_, v)| v.center.distance(at) < 1e-5));
        }
    }

    #[test]
    fn a_trail_requires_continuous_emission_and_a_known_shape() {
        let json = BOLT
            .replace("\"spark\"", "\"glint\"")
            .replace("\"burst\": 40", "\"trail\": true");
        assert!(Fx::from_json(&json, Path::new(".")).is_err());
        let json = json.replace("\"trail\": true", "\"trail\": true, \"rate\": 80");
        let fx = Fx::from_json(&json, Path::new(".")).unwrap();
        let FxWhat::Particles(p) = &fx.layers[4].what else {
            panic!("expected particles")
        };
        assert!(p.trail);
        assert_eq!(
            p.silhouette,
            FxSilhouette::Animated(crate::particles::ParticleMask::Glint)
        );
        assert!(Fx::from_json(&json.replace("glint", "unknown"), Path::new(".")).is_err());
    }

    #[test]
    fn continuous_particles_need_no_opening_burst() {
        let json = BOLT.replace("\"burst\": 40", "\"rate\": 12");
        let fx = Fx::from_json(&json, Path::new(".")).unwrap();
        let FxWhat::Particles(p) = &fx.layers[4].what else {
            panic!("expected the impact particles");
        };
        assert_eq!(p.burst, 0);
        let sample = LayerState {
            strength: 1.0,
            wake: Vec3::ZERO,
            at: Vec3::ZERO,
            frame: Frame::toward(Vec3::Z),
            k: 0.0,
            fade: 1.0,
            grow: 1.0,
            bright: 1.0,
            power: 1.0,
            seed: 1,
            span: 1.0,
            travelled: 0.0,
            ending: false,
            body: None,
            space: SpaceId::DEFAULT,
            from: Vec3::ZERO,
            to: Vec3::Z,
            age: 0.0,
        };
        let e = emitter_of(p, &sample).validate().unwrap();
        assert_eq!(e.mode(), crate::particles::ParticleMode::Continuous);
        assert_eq!(e.rate(), 12.0);
        let bad = json.replace("\"rate\": 12", "\"rate\": 12, \"drag\": 1.1");
        assert!(Fx::from_json(&bad, Path::new(".")).is_err());
    }

    #[test]
    fn an_effect_file_reads_and_rejects_typos() {
        let fx = Fx::from_json(BOLT, Path::new(".")).unwrap();
        assert_eq!(fx.layers.len(), 5);
        assert!((fx.travel_time(10.0) - 0.5).abs() < 1e-6);
        let typo = BOLT.replace("\"radius\": [0.05", "\"radius_\": [0.05");
        assert!(Fx::from_json(&typo, Path::new(".")).is_err());
        let bad_colour = BOLT.replace("#ff8a3c", "#ff8a3");
        assert!(Fx::from_json(&bad_colour, Path::new(".")).is_err());
    }

    /// A bolt at 10 m/s that a light marks, and a glow left on the target.
    const MARKED: &str = r##"{"name":"marked","speed":10,"layers":[
        {"phase":"travel","at":"projectile","kind":"light","color":"#ffffff","intensity":[4,4],"range":5},
        {"phase":"status","at":"target","kind":"volume","look":"glow","radius":[0.1,0.1]}]}"##;

    fn cast_at(world: &mut World, x: f32) -> (EntityId, FxHandle) {
        let fx = Fx::from_json(MARKED, Path::new(".")).unwrap();
        let mob = world.spawn(crate::Shape::box_at(Vec3::Y, Vec3::ONE, Color::WHITE).unwrap());
        world.set_place(mob, Place::new(x, 0., 10.)).unwrap();
        let play = FxPlay {
            to: FxEnd::Entity(mob),
            ..FxPlay::points(Vec3::ZERO, Vec3::Z)
        };
        let h = world.play_fx(&fx, play).unwrap();
        (mob, h)
    }

    #[test]
    fn a_bolt_lands_where_its_target_was_last_and_leaves_nothing() {
        let mut world = World::new();
        let (mob, h) = cast_at(&mut world, 30.);
        world.tick_fx(0.5);
        world.despawn(mob);
        let mut last = Vec3::ZERO;
        for _ in 0..60 {
            world.tick_fx(0.05);
            if let Some((_, lamp, _)) = world.lamps().next() {
                last = lamp.position;
            }
        }
        assert!(last.distance(Vec3::new(30., 1.08, 10.)) < 1., "{last}");
        for _ in 0..40 {
            world.tick_fx(0.05);
        }
        assert!(!world.fx_player().is_playing(h), "its glow ends too");
        assert_eq!(world.fx_volumes().len(), 0);
    }

    #[test]
    fn a_bolt_lands_on_a_target_that_ran() {
        let mut world = World::new();
        let (mob, _) = cast_at(&mut world, 0.);
        let mut last = Vec3::ZERO;
        for step in 0..40 {
            world
                .set_place(mob, Place::new(step.min(19) as f32 * 0.3, 0., 10.))
                .unwrap();
            world.tick_fx(0.05);
            if let Some((_, lamp, _)) = world.lamps().next() {
                last = lamp.position;
            }
        }
        assert!((last.x - 5.7).abs() < 0.6, "it flew to {last}");
    }

    #[test]
    fn a_layer_that_finds_no_room_says_so_once() {
        let mut world = World::new();
        while world
            .fx_volumes_mut()
            .spawn(FxVolume::fire(Vec3::ZERO, 0.1))
            .is_ok()
        {}
        for _ in 0..2 {
            cast_at(&mut world, 0.);
        }
        for _ in 0..40 {
            world.tick_fx(0.05);
        }
        let lost: Vec<_> = world.fx_player().lost_layers().collect();
        assert_eq!(lost.len(), 1);
        assert!(
            lost[0].contains("marked") && lost[0].contains(&crate::MAX_FX_VOLUMES.to_string()),
            "{lost:?}"
        );
    }

    #[test]
    #[ignore = "full"]
    fn a_bolt_casts_flies_lands_and_ends() {
        let mut world = World::new();
        let fx = Fx::from_json(BOLT, Path::new(".")).unwrap();
        let h = world
            .play_fx(
                &fx,
                FxPlay::points((0.0, 1.5, 0.0), (0.0, 1.5, 10.0)).cast_time(0.5),
            )
            .unwrap();
        let dt = 1.0 / 60.0;
        let mut saw_cast = false;
        let mut saw_flight_at = None;
        for step in 0..240 {
            world.tick_fx(dt);
            let n = world.fx_volumes().len();
            let t = step as f32 * dt;
            if t < 0.45 {
                saw_cast |= n == 1;
            }
            if (0.55..0.95).contains(&t) && n >= 1 && saw_flight_at.is_none() {
                saw_flight_at = Some(t);
            }
        }
        assert!(saw_cast, "the cast glow shows in the hand");
        assert!(saw_flight_at.is_some(), "the bolt flies");
        assert!(!world.fx_player().is_playing(h), "it ends by itself");
        assert_eq!(world.fx_volumes().len(), 0, "and leaves nothing behind");
        assert!(world.lamps().count() == 0, "its light is gone too");
    }

    #[test]
    #[ignore = "full"]
    fn an_interrupted_cast_never_flies() {
        let mut world = World::new();
        let fx = Fx::from_json(BOLT, Path::new(".")).unwrap();
        let h = world
            .play_fx(
                &fx,
                FxPlay::points((0.0, 1.5, 0.0), (0.0, 1.5, 10.0)).cast_time(1.0),
            )
            .unwrap();
        for _ in 0..20 {
            world.tick_fx(1.0 / 60.0);
        }
        world.stop_fx(h);
        for _ in 0..120 {
            world.tick_fx(1.0 / 60.0);
            assert!(world.lamps().count() == 0, "no bolt light after a fizzle");
        }
        assert!(!world.fx_player().is_playing(h));
        assert_eq!(world.fx_volumes().len(), 0);
    }
}
