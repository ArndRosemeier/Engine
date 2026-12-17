//! Signposts that are read: a post with one lettered board per way, each
//! board pointing down its own road and carrying the place's name and how
//! far it is. How a signpost looks is data ([`SignStyle`]): the post's shape
//! and stone or timber, the boards' shape, paint and wood, the lettering's
//! face and finish (cut, painted, burnt, inlaid metal or glowing), what
//! crowns the post and what stands at its foot. Ten styles come built in
//! ([`SignStyle::preset`]), one for each of the kinds of folk a game may set
//! along its roads; a game picks one per signpost or writes its own.
//!
//! ```no_run
//! use engine::prelude::*;
//! use engine::settlement::signpost::{signpost, SignArm, SignStyle};
//! # fn make(world: &mut World) -> EngineResult<()> {
//! let style = SignStyle::preset("oak_fingerpost")?;
//! let arms = [
//!     SignArm::new("Wayfarer's Rest", "300 paces", 165.0),
//!     SignArm::new("Thornwall Estate", "½ league", 297.0),
//! ];
//! // Build on a worker: lettering and meshes take a few milliseconds.
//! let sign = signpost(&style, &arms, 7)?;
//! for mesh in sign.meshes {
//!     let id = world.spawn(mesh);
//!     world.set_place(id, Place::new(10.0, 0.0, 4.0))?; // no yaw: the arms carry it
//! }
//! # Ok(()) }
//! ```

mod lettering;

use super::building::{normalise, wobble, BuildingMat, BuildingMesh, Frame, Out, Rgb, V3};
use super::draw::{engine_mesh_grown, material_growth, material_layer, oak_tint, split_by_mat};
use crate::error::{EngineError, EngineResult};
use crate::mesh::{Mesh, SurfaceMaterial};
use crate::Color;
use glam::Vec3;
use serde::{Deserialize, Serialize};

/// The lettering's face.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignFont {
    /// Roman capitals, cut deep (Cinzel, bold).
    Roman,
    /// Round, cheerful sign-painter's hand (Elsie).
    Friendly,
    /// A flowing pen hand (Fondamento).
    Calligraphy,
    /// Heavy, grown-looking pen strokes (Almendra, bold).
    Organic,
    /// Angular, rune-like capitals (Metamorphous).
    Runic,
    /// Rough blackletter (Pirata One).
    Blackletter,
    /// Stencilled capitals (Stardos Stencil, bold).
    Stencil,
    /// Ornate engraved capitals (Cinzel Decorative, bold).
    Noble,
    /// Blocky, hammered letters (Germania One).
    Block,
    /// Fine engraved small capitals (Marcellus SC).
    Engraved,
}

/// How the letters are made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Finish {
    /// Cut into the face, the cut filled with the letter colour.
    Carved,
    /// Painted on, worn with age.
    Painted,
    /// Burnt into the wood, scorched round the strokes.
    Burnt,
    /// Metal laid flush into the face (bronze, silver, brass).
    Inlaid,
    /// Inlaid with something that glows (lichen, crystal, ember).
    Glowing,
}

/// What a part is made of: each takes the engine's texture for it, tinted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignMat {
    Wood,
    Iron,
    Stone,
    Basalt,
    Blockwork,
    Rock,
    Slate,
    Shingle,
    Hide,
    Rubble,
    Flags,
}

impl SignMat {
    fn building(self) -> BuildingMat {
        match self {
            SignMat::Wood => BuildingMat::Oak,
            SignMat::Iron => BuildingMat::Iron,
            SignMat::Stone => BuildingMat::Ashlar,
            SignMat::Basalt => BuildingMat::Basalt,
            SignMat::Blockwork => BuildingMat::Blockwork,
            SignMat::Rock => BuildingMat::Rock,
            SignMat::Slate => BuildingMat::Slate,
            SignMat::Shingle => BuildingMat::Shingle,
            SignMat::Hide => BuildingMat::Hide,
            SignMat::Rubble => BuildingMat::Rubble,
            SignMat::Flags => BuildingMat::Flags,
        }
    }
}

/// The post's shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PostShape {
    /// A squared timber.
    Square,
    /// A round pole.
    Round,
    /// A tapering four-sided stone with a pointed top.
    Obelisk,
    /// A rough standing stone.
    Monolith,
    /// A metal pipe with flanged joints.
    Pipe,
    /// A living, crooked trunk.
    Trunk,
}

/// The post.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignPost {
    pub shape: PostShape,
    pub mat: SignMat,
    pub color: Rgb,
    /// Width (or diameter) at the foot, m.
    pub width: f32,
    /// How much narrower it is at the top, 0..0.8 of the width.
    #[serde(default)]
    pub taper: f32,
    /// Extra height above the top board, m.
    #[serde(default)]
    pub extra_height: f32,
}

/// A board's outline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoardShape {
    /// Square at the post, pointed at the far end.
    Arrow,
    /// Square at the post, round at the far end.
    Round,
    /// A leaf: narrow at both ends.
    Leaf,
    /// A metal plate: corners cut, pointed.
    Plate,
    /// A slab of bark or shelf fungus, uneven all round.
    Bark,
    /// A swallow's tail at the far end.
    Fishtail,
}

/// The boards.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignBoard {
    pub shape: BoardShape,
    pub mat: SignMat,
    /// Tint of the board's material.
    pub color: Rgb,
    /// The face painted this colour (chipped with age); none shows the material.
    #[serde(default)]
    pub paint: Option<Rgb>,
    /// m.
    pub height: f32,
    /// m.
    pub thickness: f32,
    /// Shortest and longest board, m: a board is as long as its words need.
    pub min_length: f32,
    pub max_length: f32,
    /// Boards hang a little askew, up to this many degrees.
    #[serde(default)]
    pub tilt_deg: f32,
    /// Space between boards, m.
    #[serde(default = "default_gap")]
    pub gap: f32,
}

fn default_gap() -> f32 {
    0.07
}

/// The lettering.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignLetters {
    pub font: SignFont,
    pub color: Rgb,
    pub finish: Finish,
    /// A line round the face's edge in this colour.
    #[serde(default)]
    pub border: Option<Rgb>,
    /// Capital height as a share of the board's height.
    #[serde(default = "default_size")]
    pub size: f32,
    /// How bright glowing letters are (linear; bloom starts near 1).
    #[serde(default)]
    pub glow: f32,
}

fn default_size() -> f32 {
    0.3
}

/// What crowns the post.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SignCap {
    #[default]
    None,
    /// The post's top cut to a point, with a little iron finial.
    Pyramid,
    /// A small gabled roof of shingles over the boards.
    Roof { color: Rgb },
    /// A turned ball.
    Ball { color: Rgb },
    /// A horned skull.
    Skull { color: Rgb },
    /// A fire bowl, burning ([`SignLightKind::Fire`]).
    Brazier { color: Rgb },
    /// A lantern hung from an iron bracket ([`SignLightKind::Lamp`]).
    Lantern { glass: Rgb },
    /// A metal leaf standing on the top.
    Leaf { color: Rgb },
    /// A glowing crystal ([`SignLightKind::Glow`]).
    Crystal { color: Rgb },
    /// A pipe elbow with a valve wheel.
    Elbow { color: Rgb },
    /// Two great curved tusks.
    Tusks { color: Rgb },
}

/// What stands at the foot.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SignFoot {
    #[default]
    None,
    /// A mortared block.
    Block { mat: SignMat, color: Rgb },
    /// A ring of field stones.
    Cairn { color: Rgb },
    /// Stepped slabs.
    Steps {
        count: u32,
        mat: SignMat,
        color: Rgb,
    },
    /// Bones heaped round it.
    Bones { color: Rgb },
    /// Roots spreading into the ground.
    Roots { color: Rgb },
}

/// Small things on a signpost.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Trinket {
    /// Iron straps on the boards and collars round the post.
    Bands { color: Rgb },
    /// Cloth streamers hanging from the top.
    Rags { color: Rgb },
    /// Wildflowers round the foot.
    Flowers,
    /// A cog bolted to the post.
    Gear { color: Rgb },
    /// Ivy winding up the post.
    Vines,
    /// A coil of rope at the foot.
    Rope,
}

/// How a signpost looks. Sizes are in metres before `scale`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SignStyle {
    pub name: String,
    /// Everything larger or smaller (giant folk, small folk).
    #[serde(default = "one")]
    pub scale: f32,
    /// 0 new .. 1 old: stains, moss, worn paint.
    #[serde(default = "default_age")]
    pub age: f32,
    pub post: SignPost,
    pub board: SignBoard,
    pub letters: SignLetters,
    #[serde(default)]
    pub cap: SignCap,
    #[serde(default)]
    pub foot: SignFoot,
    #[serde(default)]
    pub trinkets: Vec<Trinket>,
}

fn one() -> f32 {
    1.0
}

fn default_age() -> f32 {
    0.6
}

const PRESETS: &str = include_str!("signpost/presets.json");

impl SignStyle {
    /// A built-in style by name ([`SignStyle::preset_names`]).
    pub fn preset(name: &str) -> EngineResult<SignStyle> {
        let all: Vec<SignStyle> = serde_json::from_str(PRESETS)
            .map_err(|e| EngineError::InvalidValue(format!("signpost presets: {e}")))?;
        all.into_iter().find(|s| s.name == name).ok_or_else(|| {
            EngineError::InvalidValue(format!(
                "unknown signpost style '{name}' (built in: {})",
                Self::preset_names().join(", ")
            ))
        })
    }

    /// The built-in styles' names.
    pub fn preset_names() -> Vec<String> {
        let all: Vec<SignStyle> = serde_json::from_str(PRESETS).unwrap_or_default();
        all.into_iter().map(|s| s.name).collect()
    }

    /// Checks the numbers.
    pub fn validate(&self) -> EngineResult<()> {
        let bad = |what: &str| {
            Err(EngineError::InvalidValue(format!(
                "signpost style '{}': {what}",
                self.name
            )))
        };
        let fin = |v: f32| v.is_finite();
        if !(fin(self.scale) && self.scale > 0.1 && self.scale < 5.0) {
            return bad("scale must be 0.1..5");
        }
        let b = &self.board;
        if !(fin(b.height) && b.height > 0.05 && fin(b.thickness) && b.thickness > 0.005) {
            return bad("board height and thickness must be positive");
        }
        if !(fin(b.min_length)
            && b.min_length > b.height
            && fin(b.max_length)
            && b.max_length >= b.min_length)
        {
            return bad("board lengths need height < min_length <= max_length");
        }
        if !(fin(self.post.width)
            && self.post.width > 0.02
            && (0.0..0.8).contains(&self.post.taper))
        {
            return bad("post width must be positive and taper 0..0.8");
        }
        if !(fin(self.letters.size) && (0.1..0.6).contains(&self.letters.size)) {
            return bad("letter size must be 0.1..0.6 of the board's height");
        }
        if !(fin(self.letters.glow) && self.letters.glow >= 0.0 && fin(self.age)) {
            return bad("glow and age must be finite");
        }
        Ok(())
    }
}

/// One way: where it goes, a second line (a distance), and the way's
/// direction as a yaw in degrees (0 faces +Z, 90 faces +X).
#[derive(Clone, Debug, PartialEq)]
pub struct SignArm {
    pub name: String,
    pub note: String,
    pub yaw_deg: f32,
}

impl SignArm {
    pub fn new(name: impl Into<String>, note: impl Into<String>, yaw_deg: f32) -> Self {
        Self {
            name: name.into(),
            note: note.into(),
            yaw_deg,
        }
    }
}

/// A light a signpost carries, for the game to add (a lamp, a fire effect).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignLightKind {
    /// Open flame on a brazier.
    Fire,
    /// A lantern's flame behind glass.
    Lamp,
    /// A soft glow (crystal, lichen).
    Glow,
}

/// Where a signpost's light is, relative to its foot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignLight {
    pub at: Vec3,
    pub color: Rgb,
    pub kind: SignLightKind,
}

/// A built signpost: meshes made around its foot (place them with no yaw:
/// the boards point down their ways), its lights and the box it fills.
pub struct Signpost {
    pub meshes: Vec<Mesh>,
    pub lights: Vec<SignLight>,
    /// Centre and half extents of a box round the post, for a collider.
    pub solid: (Vec3, Vec3),
    /// Height of the post's top above its foot, m.
    pub height: f32,
}

/// How deep the post stands in the ground, m.
const SINK: f64 = 0.3;

/// Builds a signpost. Pure: run it on a worker. `seed` varies the small things.
pub fn signpost(style: &SignStyle, arms: &[SignArm], seed: u32) -> EngineResult<Signpost> {
    style.validate()?;
    if arms.is_empty() {
        return Err(EngineError::InvalidValue(
            "a signpost needs at least one arm".into(),
        ));
    }
    if arms.len() > 6 {
        return Err(EngineError::InvalidValue(format!(
            "a signpost carries at most 6 arms, got {}",
            arms.len()
        )));
    }
    for a in arms {
        if !a.yaw_deg.is_finite() {
            return Err(EngineError::InvalidValue(format!(
                "arm '{}': yaw must be finite",
                a.name
            )));
        }
    }
    let sc = style.scale as f64;
    let bh = (style.board.height * style.scale) as f64;
    let bt = (style.board.thickness * style.scale) as f64;
    let gap = bh + (style.board.gap * style.scale) as f64;
    let n = arms.len();
    let foot_h = match &style.foot {
        SignFoot::Block { .. } => 0.22 * sc,
        SignFoot::Steps { count, .. } => (*count).clamp(1, 5) as f64 * 0.15 * sc,
        _ => 0.0,
    };
    let low = foot_h + 1.5 * sc;
    let arm_y: Vec<f64> = (0..n).map(|i| low + (n - 1 - i) as f64 * gap).collect();
    let top = low
        + (n - 1) as f64 * gap
        + bh * 0.5
        + 0.14 * sc
        + (style.post.extra_height * style.scale) as f64;
    let w0 = (style.post.width * style.scale) as f64;
    let half_at = |y: f64| -> f64 {
        let t = (y / top).clamp(0.0, 1.0);
        w0 * 0.5 * (1.0 - style.post.taper as f64 * t)
    };

    // Letter the boards first: their words decide their lengths.
    let shape = style.board.shape;
    let margin = (margin_of(shape) * bh).max(0.12 * bh + 0.06 * sc);
    let max_len = (style.board.max_length * style.scale) as f64;
    let min_len = (style.board.min_length * style.scale) as f64;
    let wordings: Vec<lettering::Wording> = arms
        .iter()
        .map(|a| lettering::word(style, &a.name, &a.note, (max_len - 2.0 * margin) as f32))
        .collect();
    let lengths: Vec<f64> = wordings
        .iter()
        .map(|w| (w.width_m as f64 + 2.0 * margin).clamp(min_len, max_len))
        .collect();
    let outlines: Vec<Vec<[f32; 2]>> = lengths
        .iter()
        .enumerate()
        .map(|(i, &l)| outline(shape, l, bh, seed.wrapping_add(i as u32 * 31)))
        .collect();
    let faces: Vec<lettering::Face> = (0..n)
        .map(|i| lettering::Face {
            outline: &outlines[i],
            length: lengths[i] as f32,
            height: bh as f32,
            wording: &wordings[i],
            seed: seed.wrapping_add(i as u32),
        })
        .collect();
    let board_mat = style.board.mat.building();
    let layer = crate::texgen::layer(material_layer(board_mat));
    let face_tint = if board_mat == BuildingMat::Oak {
        oak_tint(style.board.color)
    } else {
        style.board.color
    };
    let lettered = lettering::letter(style, &layer, face_tint, &faces)?;

    let mut o = Out {
        t: frame_for(0.0),
        m: BuildingMesh::default(),
        dress: true,
        open: false,
    };
    let mut glow = Out {
        t: frame_for(0.0),
        m: BuildingMesh::default(),
        dress: true,
        open: false,
    };
    let mut lights = Vec::new();
    post(&mut o, style, top, w0, seed);
    let mut face_mesh = Mesh::new();
    let tex_w = lettered.maps.0.width;
    for (i, arm) in arms.iter().enumerate() {
        let tilt = (style.board.tilt_deg as f64).to_radians() * wobble(i as u32 + 3, seed);
        let a0 = half_at(arm_y[i])
            + if style.post.shape == PostShape::Trunk {
                0.02 * sc
            } else {
                0.004
            };
        let y0 = arm_y[i] - bh * 0.5;
        o.t = frame_for(arm.yaw_deg as f64);
        board_edges(&mut o, style, &outlines[i], a0, y0, tilt, bt);
        board_faces(
            &mut face_mesh,
            &o.t,
            &outlines[i],
            lengths[i],
            a0,
            y0,
            tilt,
            bt,
            lettered.strips[i],
            tex_w,
        )?;
        if let Some(Trinket::Bands { color }) = style
            .trinkets
            .iter()
            .find(|t| matches!(t, Trinket::Bands { .. }))
        {
            for k in [0.035, 0.085] {
                let a = a0 + k * sc;
                let yc = y0 + bh * 0.5 + (a - a0) * tilt.tan();
                o.cube(
                    a,
                    a + 0.028 * sc,
                    yc - bh * 0.53,
                    yc + bh * 0.53,
                    -bt * 0.6,
                    bt * 0.6,
                    BuildingMat::Iron,
                    *color,
                    true,
                );
            }
        }
        o.t = frame_for(0.0);
    }
    if let Some(Trinket::Bands { color }) = style
        .trinkets
        .iter()
        .find(|t| matches!(t, Trinket::Bands { .. }))
    {
        if matches!(
            style.post.shape,
            PostShape::Square | PostShape::Round | PostShape::Obelisk
        ) {
            for &y in &arm_y {
                let h = half_at(y) + 0.008;
                o.cube(
                    -h,
                    h,
                    y - 0.03 * sc,
                    y + 0.03 * sc,
                    -h,
                    h,
                    BuildingMat::Iron,
                    *color,
                    false,
                );
            }
        }
    }
    cap(
        &mut o,
        &mut glow,
        &mut lights,
        style,
        top,
        half_at(top),
        seed,
    );
    foot(&mut o, style, w0, foot_h, seed);
    for t in &style.trinkets {
        trinket(&mut o, style, t, top, &arm_y, &half_at, seed);
    }

    let mut meshes = Vec::new();
    let age = style.age.clamp(0.0, 1.0);
    for (k, part) in split_by_mat(&o.m).iter().enumerate() {
        if part.index.is_empty() {
            continue;
        }
        let mat = BuildingMat::ALL[k];
        meshes.push(engine_mesh_grown(part, mat, material_growth(mat, age))?);
    }
    let (albedo, maps) = lettered.maps;
    face_mesh.set_albedo_map(albedo)?;
    face_mesh.set_material_maps(maps)?;
    face_mesh.set_growth(crate::mesh::Growth {
        moss: 0.0,
        lichen: 0.0,
        stains: 0.35 * age,
    })?;
    meshes.push(face_mesh);
    if !glow.m.index.is_empty() {
        meshes.push(glow_mesh(&glow.m)?);
    }
    let reach = (w0 * 0.5 + 0.05).max(0.15) as f32;
    let foot_reach = match &style.foot {
        SignFoot::Block { .. } | SignFoot::Steps { .. } => (w0 * 0.9 + 0.12 * sc) as f32,
        _ => reach,
    };
    let half = Vec3::new(
        reach.max(foot_reach),
        top as f32 * 0.5,
        reach.max(foot_reach),
    );
    Ok(Signpost {
        meshes,
        lights,
        solid: (Vec3::new(0.0, top as f32 * 0.5, 0.0), half),
        height: top as f32,
    })
}

/// How much of the board's height each end's shape takes from the words.
fn margin_of(shape: BoardShape) -> f64 {
    match shape {
        BoardShape::Arrow | BoardShape::Plate => 0.62,
        BoardShape::Fishtail => 0.5,
        BoardShape::Round => 0.4,
        BoardShape::Leaf => 1.0,
        BoardShape::Bark => 0.45,
    }
}

/// A frame whose +a runs along yaw `deg` and +b is the board's front.
fn frame_for(deg: f64) -> Frame {
    let t = deg.to_radians();
    let (ux, uz) = (t.sin(), t.cos());
    Frame {
        cx: 0.0,
        cz: 0.0,
        ux,
        uz,
        vx: -uz,
        vz: ux,
        y: 0.0,
        o: [0.0; 3],
    }
}

/// A board's outline, counter-clockwise seen from its front: a from the
/// post end (0) to its tip (len), y from its foot (0) to its top (h).
fn outline(shape: BoardShape, len: f64, h: f64, seed: u32) -> Vec<[f32; 2]> {
    let (l, h) = (len as f32, h as f32);
    let pts: Vec<[f32; 2]> = match shape {
        BoardShape::Arrow => {
            let t = h * 0.55;
            vec![[0.0, 0.0], [l - t, 0.0], [l, h * 0.5], [l - t, h], [0.0, h]]
        }
        BoardShape::Fishtail => {
            let t = h * 0.38;
            vec![[0.0, 0.0], [l, 0.0], [l - t, h * 0.5], [l, h], [0.0, h]]
        }
        BoardShape::Plate => {
            let (t, c) = (h * 0.5, h * 0.16);
            vec![
                [0.0, c],
                [c, 0.0],
                [l - t, 0.0],
                [l, h * 0.5],
                [l - t, h],
                [c, h],
                [0.0, h - c],
            ]
        }
        BoardShape::Round => {
            let r = h * 0.5;
            let mut p = vec![[0.0, 0.0], [l - r, 0.0]];
            for k in 1..12 {
                let a = -std::f32::consts::FRAC_PI_2 + std::f32::consts::PI * k as f32 / 12.0;
                p.push([l - r + r * a.cos(), r + r * a.sin()]);
            }
            p.push([l - r, h]);
            p.push([0.0, h]);
            p
        }
        BoardShape::Leaf => {
            let steps = 14;
            let mut p = Vec::new();
            for k in 0..=steps {
                let s = k as f32 / steps as f32;
                let half = (std::f32::consts::PI * s).sin().max(0.0).powf(0.45) * h * 0.5;
                p.push([s * l, h * 0.5 - half]);
            }
            for k in (1..steps).rev() {
                let s = k as f32 / steps as f32;
                let half = (std::f32::consts::PI * s).sin().max(0.0).powf(0.45) * h * 0.5;
                p.push([s * l, h * 0.5 + half]);
            }
            // The stalk end meets the post squarely enough to be fixed to it.
            p[0] = [0.0, h * 0.3];
            p.push([0.0, h * 0.7]);
            p
        }
        BoardShape::Bark => {
            let steps = 10;
            let mut p = vec![[0.0, h * 0.04]];
            for k in 1..steps {
                let s = k as f32 / steps as f32;
                p.push([
                    s * (l - h * 0.3),
                    h * (0.04 + 0.05 * wobble(k, seed) as f32),
                ]);
            }
            for k in 0..6 {
                let a = -std::f32::consts::FRAC_PI_2 + std::f32::consts::PI * k as f32 / 5.0;
                let r = h * (0.46 + 0.04 * wobble(40 + k, seed) as f32);
                p.push([l - h * 0.3 + r * 0.65 * a.cos(), h * 0.5 + r * a.sin()]);
            }
            for k in (1..steps).rev() {
                let s = k as f32 / steps as f32;
                p.push([
                    s * (l - h * 0.3),
                    h * (0.96 + 0.04 * wobble(k + 20, seed) as f32),
                ]);
            }
            p.push([0.0, h * 0.95]);
            p
        }
    };
    pts
}

/// The board's sides: one quad per outline edge, in its material.
fn board_edges(
    o: &mut Out,
    style: &SignStyle,
    poly: &[[f32; 2]],
    a0: f64,
    y0: f64,
    tilt: f64,
    t: f64,
) {
    let m = style.board.mat.building();
    let c = style
        .board
        .paint
        .map_or(style.board.color, |p| super::building::shade_rgb(p, 0.85));
    let tan = tilt.tan();
    let p = |q: [f32; 2], b: f64| -> V3 {
        let a = q[0] as f64;
        [a0 + a, y0 + q[1] as f64 + a * tan, b]
    };
    let n = poly.len();
    for k in 0..n {
        let (q0, q1) = (poly[k], poly[(k + 1) % n]);
        let (dx, dy) = ((q1[0] - q0[0]) as f64, (q1[1] - q0[1]) as f64);
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-5 {
            continue;
        }
        let nrm = normalise([dy, -dx, 0.0]);
        o.quad(
            [
                p(q0, -t * 0.5),
                p(q1, -t * 0.5),
                p(q1, t * 0.5),
                p(q0, t * 0.5),
            ],
            nrm,
            [[0.0, 0.0], [len, 0.0], [len, t], [0.0, t]],
            m,
            c,
        );
    }
}

/// Triangles of a simple polygon (counter-clockwise), by ear clipping.
fn ears(poly: &[[f32; 2]]) -> Vec<[usize; 3]> {
    let mut idx: Vec<usize> = (0..poly.len()).collect();
    let mut out = Vec::new();
    let cross = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let mut guard = 0;
    while idx.len() > 3 && guard < 10_000 {
        guard += 1;
        let m = idx.len();
        let mut clipped = false;
        for k in 0..m {
            let (ia, ib, ic) = (idx[(k + m - 1) % m], idx[k], idx[(k + 1) % m]);
            let (a, b, c) = (poly[ia], poly[ib], poly[ic]);
            if cross(a, b, c) <= 1e-9 {
                continue;
            }
            let inside = idx.iter().any(|&j| {
                if j == ia || j == ib || j == ic {
                    return false;
                }
                let p = poly[j];
                cross(a, b, p) > 0.0 && cross(b, c, p) > 0.0 && cross(c, a, p) > 0.0
            });
            if inside {
                continue;
            }
            out.push([ia, ib, ic]);
            idx.remove(k);
            clipped = true;
            break;
        }
        if !clipped {
            break;
        }
    }
    if idx.len() == 3 {
        out.push([idx[0], idx[1], idx[2]]);
    }
    out
}

/// The board's two lettered faces, in the lettering's maps.
#[allow(clippy::too_many_arguments)]
fn board_faces(
    mesh: &mut Mesh,
    fr: &Frame,
    poly: &[[f32; 2]],
    len: f64,
    a0: f64,
    y0: f64,
    tilt: f64,
    t: f64,
    strip: [f32; 2],
    tex_w: u32,
) -> EngineResult<()> {
    let tris = ears(poly);
    let h = poly.iter().map(|p| p[1]).fold(0.0f32, f32::max).max(1e-4);
    let tan = tilt.tan();
    // The face's normal tilts with the board only about its own axis: the
    // front faces +b.
    for side in [1.0f64, -1.0] {
        let b = side * (t * 0.5 + 0.0004);
        let nrm = fr.dir(0.0, 0.0, side);
        let mut ids = Vec::with_capacity(poly.len());
        for q in poly {
            let a = q[0] as f64;
            let p = fr.point(a0 + a, y0 + q[1] as f64 + a * tan, b);
            let id = mesh.add_point(Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32))?;
            mesh.set_point_normal(id, Vec3::new(nrm[0] as f32, nrm[1] as f32, nrm[2] as f32))?;
            let along = if side > 0.0 { q[0] } else { len as f32 - q[0] };
            let u = lettering::u_of(along, tex_w);
            let v = strip[0] + (h - q[1]) / h * (strip[1] - strip[0]);
            mesh.set_point_uv(id, [u, v])?;
            mesh.set_point_color(id, Color::WHITE)?;
            ids.push(id);
        }
        for tri in &tris {
            if side > 0.0 {
                mesh.add_triangle(ids[tri[0]], ids[tri[1]], ids[tri[2]])?;
            } else {
                mesh.add_triangle(ids[tri[0]], ids[tri[2]], ids[tri[1]])?;
            }
        }
    }
    Ok(())
}

/// A plain glowing mesh of the parts that give light.
fn glow_mesh(m: &BuildingMesh) -> EngineResult<Mesh> {
    let mut mesh = Mesh::new();
    let mut ids = Vec::with_capacity(m.position.len());
    for i in 0..m.position.len() {
        let id = mesh.add_point(m.position[i])?;
        mesh.set_point_normal(id, m.normal[i])?;
        let t = m.tint[i];
        mesh.set_point_color(id, Color::rgb(t[0], t[1], t[2]))?;
        ids.push(id);
    }
    for t in m.index.chunks_exact(3) {
        mesh.add_triangle(ids[t[0] as usize], ids[t[1] as usize], ids[t[2] as usize])?;
    }
    mesh.set_surface_material(SurfaceMaterial {
        emission: 1.6,
        roughness: 0.3,
        ..SurfaceMaterial::DEFAULT
    });
    Ok(mesh)
}

/// A box from (a0, y0, b0) to (a1, y1, b1) whose top is `k` times its foot.
#[allow(clippy::too_many_arguments)]
fn tapered(
    o: &mut Out,
    half0: f64,
    half1: f64,
    y0: f64,
    y1: f64,
    jitter: f64,
    seed: u32,
    m: BuildingMat,
    c: Rgb,
) {
    let j = |i: u32| 1.0 + jitter * wobble(i, seed);
    let lo = [
        [-half0 * j(1), -half0 * j(2)],
        [half0 * j(3), -half0 * j(4)],
        [half0 * j(5), half0 * j(6)],
        [-half0 * j(7), half0 * j(8)],
    ];
    let hi = [
        [-half1 * j(9), -half1 * j(10)],
        [half1 * j(11), -half1 * j(12)],
        [half1 * j(13), half1 * j(14)],
        [-half1 * j(15), half1 * j(16)],
    ];
    for k in 0..4 {
        let k1 = (k + 1) % 4;
        let p = [
            [lo[k][0], y0, lo[k][1]],
            [lo[k1][0], y0, lo[k1][1]],
            [hi[k1][0], y1, hi[k1][1]],
            [hi[k][0], y1, hi[k][1]],
        ];
        let e = [p[1][0] - p[0][0], 0.0, p[1][2] - p[0][2]];
        let nrm = normalise([e[2], (half0 - half1) / (y1 - y0).max(1e-3) * 0.5, -e[0]]);
        let w = (e[0] * e[0] + e[2] * e[2]).sqrt();
        o.quad(p, nrm, [[0.0, y0], [w, y0], [w, y1], [0.0, y1]], m, c);
    }
    let top = [
        [hi[0][0], y1, hi[0][1]],
        [hi[1][0], y1, hi[1][1]],
        [hi[2][0], y1, hi[2][1]],
        [hi[3][0], y1, hi[3][1]],
    ];
    o.quad(top, [0.0, 1.0, 0.0], top.map(|q| [q[0], q[2]]), m, c);
}

fn post(o: &mut Out, s: &SignStyle, top: f64, w0: f64, seed: u32) {
    let m = s.post.mat.building();
    let c = s.post.color;
    let half1 = w0 * 0.5 * (1.0 - s.post.taper as f64);
    let sc = s.scale as f64;
    match s.post.shape {
        PostShape::Square => tapered(o, w0 * 0.5, half1, -SINK, top, 0.0, seed, m, c),
        PostShape::Obelisk => {
            tapered(o, w0 * 0.5, half1, -SINK, top, 0.0, seed, m, c);
            // The pyramidion.
            let p = [
                [-half1, top, -half1],
                [half1, top, -half1],
                [half1, top, half1],
                [-half1, top, half1],
            ];
            let apex = [0.0, top + half1 * 1.4, 0.0];
            for k in 0..4 {
                let (a, b) = (p[k], p[(k + 1) % 4]);
                let mid = [(a[0] + b[0]) * 0.5, 0.0, (a[2] + b[2]) * 0.5];
                let nrm = normalise([mid[0], half1 * 0.7, mid[2]]);
                o.tri(
                    [a, b, apex],
                    nrm,
                    [[0.0, 0.0], [half1 * 2.0, 0.0], [half1, half1 * 1.4]],
                    m,
                    c,
                );
            }
        }
        PostShape::Monolith => tapered(o, w0 * 0.5, half1, -SINK, top, 0.12, seed, m, c),
        PostShape::Round => o.tube(
            [0.0, -SINK, 0.0],
            [0.0, top, 0.0],
            w0 * 0.5,
            10,
            0.0,
            seed,
            m,
            c,
        ),
        PostShape::Pipe => {
            o.tube(
                [0.0, -SINK, 0.0],
                [0.0, top, 0.0],
                w0 * 0.5,
                12,
                0.0,
                seed,
                m,
                c,
            );
            let mut y = 0.25 * sc;
            while y < top - 0.1 {
                o.tube(
                    [0.0, y, 0.0],
                    [0.0, y + 0.05 * sc, 0.0],
                    w0 * 0.68,
                    12,
                    0.0,
                    seed,
                    m,
                    super::building::shade_rgb(c, 0.9),
                );
                for k in 0..6 {
                    let a = k as f64 / 6.0 * std::f64::consts::TAU;
                    let r = w0 * 0.6;
                    o.ball(
                        [a.cos() * r, y + 0.025 * sc, a.sin() * r],
                        [0.012 * sc; 3],
                        3,
                        BuildingMat::Iron,
                        [70, 66, 60],
                    );
                }
                y += 0.85 * sc;
            }
        }
        PostShape::Trunk => {
            // A crooked living trunk: short tubes that wander, thinning upward.
            let steps = 7;
            let mut prev = [0.0, -SINK, 0.0];
            for k in 1..=steps {
                let t = k as f64 / steps as f64;
                let y = -SINK + (top + 0.25 * sc + SINK) * t;
                let lean = 0.05 * sc * (t * 3.0).sin();
                let p = [
                    lean + 0.03 * sc * wobble(k, seed),
                    y,
                    0.03 * sc * wobble(k + 9, seed),
                ];
                let r = w0
                    * 0.5
                    * (1.0 - s.post.taper as f64 * t)
                    * (1.0 + 0.08 * wobble(k + 17, seed));
                o.tube(prev, p, r, 9, 0.06, seed + k, m, c);
                o.ball(p, [r; 3], 4, m, c);
                prev = p;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cap(
    o: &mut Out,
    glow: &mut Out,
    lights: &mut Vec<SignLight>,
    s: &SignStyle,
    top: f64,
    half: f64,
    seed: u32,
) {
    let sc = s.scale as f64;
    let pm = s.post.mat.building();
    match &s.cap {
        SignCap::None => {}
        SignCap::Pyramid => {
            let h = half;
            let p = [[-h, top, -h], [h, top, -h], [h, top, h], [-h, top, h]];
            let apex = [0.0, top + h * 1.1, 0.0];
            for k in 0..4 {
                let (a, b) = (p[k], p[(k + 1) % 4]);
                let mid = [(a[0] + b[0]) * 0.5, 0.0, (a[2] + b[2]) * 0.5];
                o.tri(
                    [a, b, apex],
                    normalise([mid[0], h * 0.9, mid[2]]),
                    [[0.0, 0.0], [h * 2.0, 0.0], [h, h]],
                    pm,
                    s.post.color,
                );
            }
            // An iron finial: a rod and a cross-piece.
            let y = top + h * 1.0;
            o.tube(
                [0.0, y, 0.0],
                [0.0, y + 0.2 * sc, 0.0],
                0.008 * sc,
                6,
                0.0,
                seed,
                BuildingMat::Iron,
                [60, 56, 52],
            );
            o.tube(
                [-0.05 * sc, y + 0.13 * sc, 0.0],
                [0.05 * sc, y + 0.13 * sc, 0.0],
                0.007 * sc,
                6,
                0.0,
                seed,
                BuildingMat::Iron,
                [60, 56, 52],
            );
            o.ball(
                [0.0, y + 0.21 * sc, 0.0],
                [0.016 * sc; 3],
                4,
                BuildingMat::Iron,
                [60, 56, 52],
            );
        }
        SignCap::Roof { color } => {
            let (hw, hd, rise) = (half + 0.16 * sc, half + 0.2 * sc, 0.17 * sc);
            let y = top;
            o.cube(
                -half - 0.02,
                half + 0.02,
                y - 0.04 * sc,
                y,
                -half - 0.02,
                half + 0.02,
                BuildingMat::Oak,
                s.post.color,
                true,
            );
            let ridge = y + rise;
            for side in [-1.0, 1.0] {
                let p = [
                    [0.0, ridge, -hd],
                    [0.0, ridge, hd],
                    [side * hw, y - 0.03 * sc, hd],
                    [side * hw, y - 0.03 * sc, -hd],
                ];
                o.quad(
                    p,
                    normalise([side * rise, hw, 0.0]),
                    [[0.0, 0.0], [hd * 2.0, 0.0], [hd * 2.0, hw], [0.0, hw]],
                    BuildingMat::Shingle,
                    *color,
                );
                // Underside, so it reads from below.
                o.quad(
                    p,
                    normalise([-side * rise, -hw, 0.0]),
                    [[0.0, 0.0], [hd * 2.0, 0.0], [hd * 2.0, hw], [0.0, hw]],
                    BuildingMat::Oak,
                    super::building::shade_rgb(s.post.color, 0.7),
                );
            }
            for e in [-hd, hd] {
                let t = [
                    [-hw * 0.9, y - 0.02 * sc, e],
                    [hw * 0.9, y - 0.02 * sc, e],
                    [0.0, ridge - 0.01, e],
                ];
                o.tri(
                    t,
                    [0.0, 0.0, e.signum()],
                    [[0.0, 0.0], [hw * 1.8, 0.0], [hw * 0.9, rise]],
                    BuildingMat::Oak,
                    s.post.color,
                );
            }
        }
        SignCap::Ball { color } => {
            o.cube(
                -half * 1.1,
                half * 1.1,
                top,
                top + 0.03 * sc,
                -half * 1.1,
                half * 1.1,
                pm,
                s.post.color,
                false,
            );
            o.ball(
                [0.0, top + 0.03 * sc + half * 0.9, 0.0],
                [half * 0.9; 3],
                6,
                pm,
                *color,
            );
        }
        SignCap::Skull { color } => {
            let r = 0.11 * sc;
            let y = top + r * 0.6;
            let bone = BuildingMat::Ashlar;
            o.ball(
                [0.0, y + r * 0.2, -r * 0.1],
                [r, r * 0.85, r * 1.05],
                6,
                bone,
                *color,
            );
            // Muzzle, forward along +z.
            o.ball(
                [0.0, y - r * 0.25, r * 0.75],
                [r * 0.45, r * 0.38, r * 0.65],
                5,
                bone,
                *color,
            );
            for side in [-1.0f64, 1.0] {
                o.ball(
                    [side * r * 0.38, y + r * 0.05, r * 0.82],
                    [r * 0.16, r * 0.15, r * 0.08],
                    4,
                    BuildingMat::Iron,
                    [25, 20, 18],
                );
                // A horn curving out, back and up.
                let mut prev = [side * r * 0.8, y + r * 0.35, -r * 0.1];
                for k in 1..=6 {
                    let t = k as f64 / 6.0;
                    let p = [
                        side * (r * 0.8 + r * 2.6 * t),
                        y + r * 0.35 + r * 1.9 * t * t,
                        -r * 0.1 - r * 0.9 * (t * 2.2).sin() * 0.6,
                    ];
                    let rr = r * 0.32 * (1.0 - t * 0.85);
                    o.tube(
                        prev,
                        p,
                        rr,
                        7,
                        0.0,
                        seed,
                        bone,
                        super::building::shade_rgb(*color, 0.92 - 0.25 * t),
                    );
                    prev = p;
                }
            }
        }
        SignCap::Brazier { color } => {
            let y = top;
            // A bowl on three short legs: rings widening upward.
            let rings = [(0.07, 0.0), (0.16, 0.06), (0.21, 0.13), (0.22, 0.16)];
            let sides = 12;
            for w in rings.windows(2) {
                let ((r0, h0), (r1, h1)) = (w[0], w[1]);
                for k in 0..sides {
                    let (a0, a1) = (
                        k as f64 / sides as f64 * std::f64::consts::TAU,
                        (k + 1) as f64 / sides as f64 * std::f64::consts::TAU,
                    );
                    let p =
                        |r: f64, h: f64, a: f64| [a.cos() * r * sc, y + h * sc, a.sin() * r * sc];
                    let mid = (a0 + a1) * 0.5;
                    let q = [p(r0, h0, a0), p(r0, h0, a1), p(r1, h1, a1), p(r1, h1, a0)];
                    o.quad(
                        q,
                        normalise([mid.cos(), (r1 - r0) * 0.3, mid.sin()]),
                        [[0.0, 0.0], [0.1, 0.0], [0.1, 0.1], [0.0, 0.1]],
                        BuildingMat::Iron,
                        *color,
                    );
                    o.quad(
                        q,
                        normalise([-mid.cos(), 0.6, -mid.sin()]),
                        [[0.0, 0.0], [0.1, 0.0], [0.1, 0.1], [0.0, 0.1]],
                        BuildingMat::Iron,
                        super::building::shade_rgb(*color, 0.5),
                    );
                }
            }
            // Coals heaped in it, glowing.
            for k in 0..9 {
                let a = k as f64 * 2.4;
                let rr = 0.11 * sc * (k as f64 / 9.0).sqrt();
                glow.ball(
                    [
                        a.cos() * rr,
                        y + 0.12 * sc + 0.02 * sc * wobble(k, seed),
                        a.sin() * rr,
                    ],
                    [0.05 * sc, 0.035 * sc, 0.05 * sc],
                    3,
                    BuildingMat::Rock,
                    [255, 120 + (k * 9) as u8, 40],
                );
            }
            lights.push(SignLight {
                at: Vec3::new(0.0, (y + 0.25 * sc) as f32, 0.0),
                color: [255, 150, 70],
                kind: SignLightKind::Fire,
            });
        }
        SignCap::Lantern { glass } => {
            let iron = [48, 44, 40];
            let y = top - 0.06 * sc;
            let out = half + 0.3 * sc;
            o.tube(
                [0.0, y, 0.0],
                [0.0, y, out],
                0.012 * sc,
                6,
                0.0,
                seed,
                BuildingMat::Iron,
                iron,
            );
            o.tube(
                [0.0, y - 0.18 * sc, 0.0],
                [0.0, y, out * 0.6],
                0.008 * sc,
                6,
                0.0,
                seed,
                BuildingMat::Iron,
                iron,
            );
            let lz = out - 0.03 * sc;
            let (lw, lh) = (0.065 * sc, 0.2 * sc);
            let ly = y - 0.08 * sc - lh;
            o.tube(
                [0.0, y, lz],
                [0.0, ly + lh + 0.06 * sc, lz],
                0.004 * sc,
                4,
                0.0,
                seed,
                BuildingMat::Iron,
                iron,
            );
            o.cube(
                -lw * 1.15,
                lw * 1.15,
                ly - 0.02 * sc,
                ly,
                lz - lw * 1.15,
                lz + lw * 1.15,
                BuildingMat::Iron,
                iron,
                true,
            );
            for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                o.cube(
                    sx * lw - 0.006 * sc,
                    sx * lw + 0.006 * sc,
                    ly,
                    ly + lh,
                    lz + sz * lw - 0.006 * sc,
                    lz + sz * lw + 0.006 * sc,
                    BuildingMat::Iron,
                    iron,
                    false,
                );
            }
            let ry = ly + lh;
            let p = [
                [-lw * 1.2, ry, lz - lw * 1.2],
                [lw * 1.2, ry, lz - lw * 1.2],
                [lw * 1.2, ry, lz + lw * 1.2],
                [-lw * 1.2, ry, lz + lw * 1.2],
            ];
            let apex = [0.0, ry + 0.07 * sc, lz];
            for k in 0..4 {
                let (a, b) = (p[k], p[(k + 1) % 4]);
                let mid = [(a[0] + b[0]) * 0.5, 0.0, (a[2] + b[2]) * 0.5 - lz];
                o.tri(
                    [a, b, apex],
                    normalise([mid[0], 0.06, mid[2]]),
                    [[0.0, 0.0], [0.1, 0.0], [0.05, 0.07]],
                    BuildingMat::Iron,
                    iron,
                );
            }
            glow.cube(
                -lw * 0.92,
                lw * 0.92,
                ly + 0.01,
                ly + lh - 0.01,
                lz - lw * 0.92,
                lz + lw * 0.92,
                BuildingMat::Glass,
                *glass,
                false,
            );
            lights.push(SignLight {
                at: Vec3::new(0.0, (ly + lh * 0.5) as f32, lz as f32),
                color: *glass,
                kind: SignLightKind::Lamp,
            });
        }
        SignCap::Leaf { color } => {
            let (l, w) = (0.32 * sc, 0.12 * sc);
            o.tube(
                [0.0, top, 0.0],
                [0.0, top + 0.06 * sc, 0.0],
                half * 0.7,
                8,
                0.0,
                seed,
                BuildingMat::Iron,
                *color,
            );
            let y = top + 0.06 * sc;
            let steps = 8;
            for side in [1.0f64, -1.0] {
                for k in 0..steps {
                    let (t0, t1) = (k as f64 / steps as f64, (k + 1) as f64 / steps as f64);
                    let wd = |t: f64| (std::f64::consts::PI * t).sin().max(0.0).powf(0.7) * w * 0.5;
                    let q = [
                        [0.0, y + l * t0, 0.0],
                        [side * wd(t0), y + l * t0, side * 0.01 * sc],
                        [side * wd(t1), y + l * t1, side * 0.01 * sc],
                        [0.0, y + l * t1, 0.0],
                    ];
                    o.quad(
                        q,
                        [0.0, 0.0, 1.0],
                        [[0.0, t0], [0.1, t0], [0.1, t1], [0.0, t1]],
                        BuildingMat::Iron,
                        *color,
                    );
                    o.quad(
                        q,
                        [0.0, 0.0, -1.0],
                        [[0.0, t0], [0.1, t0], [0.1, t1], [0.0, t1]],
                        BuildingMat::Iron,
                        *color,
                    );
                }
            }
        }
        SignCap::Crystal { color } => {
            let (r, h) = (0.06 * sc, 0.22 * sc);
            let y = top + 0.04 * sc;
            o.tube(
                [0.0, top, 0.0],
                [0.0, y, 0.0],
                half * 0.9,
                8,
                0.0,
                seed,
                pm,
                s.post.color,
            );
            let mid = y + h * 0.35;
            let ring: Vec<V3> = (0..6)
                .map(|k| {
                    let a = k as f64 / 6.0 * std::f64::consts::TAU;
                    [a.cos() * r, mid, a.sin() * r]
                })
                .collect();
            for k in 0..6 {
                let (a, b) = (ring[k], ring[(k + 1) % 6]);
                let m = [(a[0] + b[0]) * 0.5, 0.0, (a[2] + b[2]) * 0.5];
                glow.tri(
                    [a, b, [0.0, y + h, 0.0]],
                    normalise([m[0], 0.4 * r, m[2]]),
                    [[0.0; 2]; 3],
                    BuildingMat::Glass,
                    *color,
                );
                glow.tri(
                    [b, a, [0.0, y, 0.0]],
                    normalise([m[0], -0.4 * r, m[2]]),
                    [[0.0; 2]; 3],
                    BuildingMat::Glass,
                    *color,
                );
            }
            lights.push(SignLight {
                at: Vec3::new(0.0, (y + h * 0.5) as f32, 0.0),
                color: *color,
                kind: SignLightKind::Glow,
            });
        }
        SignCap::Elbow { color } => {
            let r = s.post.width as f64 * sc * 0.5;
            o.ball([0.0, top, 0.0], [r * 1.05; 3], 6, BuildingMat::Iron, *color);
            o.tube(
                [0.0, top, 0.0],
                [0.0, top, 0.22 * sc],
                r,
                10,
                0.0,
                seed,
                BuildingMat::Iron,
                *color,
            );
            o.tube(
                [0.0, top, 0.22 * sc],
                [0.0, top, 0.25 * sc],
                r * 1.35,
                10,
                0.0,
                seed,
                BuildingMat::Iron,
                super::building::shade_rgb(*color, 0.85),
            );
            // A valve wheel on top.
            o.tube(
                [0.0, top, 0.0],
                [0.0, top + 0.1 * sc, 0.0],
                r * 0.3,
                6,
                0.0,
                seed,
                BuildingMat::Iron,
                [70, 60, 50],
            );
            let wr = 0.08 * sc;
            for k in 0..10 {
                let (a0, a1) = (
                    k as f64 / 10.0 * std::f64::consts::TAU,
                    (k + 1) as f64 / 10.0 * std::f64::consts::TAU,
                );
                o.tube(
                    [a0.cos() * wr, top + 0.1 * sc, a0.sin() * wr],
                    [a1.cos() * wr, top + 0.1 * sc, a1.sin() * wr],
                    0.009 * sc,
                    5,
                    0.0,
                    seed,
                    BuildingMat::Iron,
                    [150, 40, 30],
                );
            }
            for k in 0..3 {
                let a = k as f64 / 3.0 * std::f64::consts::TAU;
                o.tube(
                    [0.0, top + 0.1 * sc, 0.0],
                    [a.cos() * wr, top + 0.1 * sc, a.sin() * wr],
                    0.006 * sc,
                    4,
                    0.0,
                    seed,
                    BuildingMat::Iron,
                    [150, 40, 30],
                );
            }
        }
        SignCap::Tusks { color } => {
            let bone = BuildingMat::Ashlar;
            for side in [-1.0f64, 1.0] {
                let mut prev = [side * half * 0.6, top - 0.25 * sc, 0.0];
                for k in 1..=8 {
                    let t = k as f64 / 8.0;
                    let p = [
                        side * (half * 0.6 + 0.55 * sc * t),
                        top - 0.25 * sc + 0.6 * sc * t * t,
                        0.15 * sc * (t * 3.0).sin(),
                    ];
                    o.tube(
                        prev,
                        p,
                        0.09 * sc * (1.0 - t * 0.8),
                        8,
                        0.0,
                        seed,
                        bone,
                        super::building::shade_rgb(*color, 1.0 - 0.15 * t),
                    );
                    prev = p;
                }
            }
        }
    }
}

fn foot(o: &mut Out, s: &SignStyle, w0: f64, foot_h: f64, seed: u32) {
    let sc = s.scale as f64;
    match &s.foot {
        SignFoot::None => {}
        SignFoot::Block { mat, color } => {
            let h = w0 * 0.85 + 0.12 * sc;
            tapered(
                o,
                h,
                h * 0.92,
                -0.2,
                foot_h,
                0.04,
                seed,
                mat.building(),
                *color,
            );
        }
        SignFoot::Steps { count, mat, color } => {
            let n = (*count).clamp(1, 5);
            for k in 0..n {
                let h = w0 * 0.6 + 0.1 * sc + (n - k) as f64 * 0.14 * sc;
                let y0 = if k == 0 { -0.2 } else { k as f64 * 0.15 * sc };
                tapered(
                    o,
                    h,
                    h * 0.97,
                    y0,
                    (k + 1) as f64 * 0.15 * sc,
                    0.02,
                    seed + k,
                    mat.building(),
                    *color,
                );
            }
        }
        SignFoot::Cairn { color } => {
            for k in 0..9 {
                let a = k as f64 / 9.0 * std::f64::consts::TAU + 0.3 * wobble(k, seed);
                let r = w0 * 0.5 + 0.17 * sc + 0.04 * sc * wobble(k + 9, seed);
                let size = 0.13 * sc * (1.0 + 0.3 * wobble(k + 20, seed));
                o.ball(
                    [a.cos() * r, size * 0.25, a.sin() * r],
                    [size, size * 0.65, size * 0.85],
                    4,
                    BuildingMat::Rock,
                    super::building::shade_rgb(*color, 0.9 + 0.1 * wobble(k + 31, seed)),
                );
            }
        }
        SignFoot::Bones { color } => {
            for k in 0..7 {
                let a = k as f64 / 7.0 * std::f64::consts::TAU + 0.5 * wobble(k, seed);
                let r = w0 * 0.5 + 0.12 * sc + 0.1 * sc * wobble(k + 3, seed).abs();
                let l = (0.22 + 0.12 * wobble(k + 11, seed)) * sc;
                let d = a + 1.3 + 0.8 * wobble(k + 17, seed);
                let c = [a.cos() * r, 0.03 * sc, a.sin() * r];
                let e0 = [c[0] - d.cos() * l * 0.5, c[1], c[2] - d.sin() * l * 0.5];
                let e1 = [
                    c[0] + d.cos() * l * 0.5,
                    c[1] + 0.02 * sc,
                    c[2] + d.sin() * l * 0.5,
                ];
                o.tube(
                    e0,
                    e1,
                    0.018 * sc,
                    6,
                    0.0,
                    seed,
                    BuildingMat::Ashlar,
                    *color,
                );
                for e in [e0, e1] {
                    o.ball(
                        e,
                        [0.032 * sc, 0.028 * sc, 0.032 * sc],
                        3,
                        BuildingMat::Ashlar,
                        *color,
                    );
                }
            }
            o.ball(
                [w0 * 0.5 + 0.2 * sc, 0.07 * sc, 0.1 * sc],
                [0.09 * sc, 0.075 * sc, 0.11 * sc],
                5,
                BuildingMat::Ashlar,
                *color,
            );
        }
        SignFoot::Roots { color } => {
            for k in 0..6 {
                let a = k as f64 / 6.0 * std::f64::consts::TAU + 0.4 * wobble(k, seed);
                let mut prev = [0.0, 0.35 * sc, 0.0];
                for j in 1..=4 {
                    let t = j as f64 / 4.0;
                    let r = w0 * 0.35 + 0.45 * sc * t;
                    let p = [
                        a.cos() * r,
                        0.35 * sc * (1.0 - t).powf(1.6) - 0.06 * t,
                        a.sin() * r,
                    ];
                    o.tube(
                        prev,
                        p,
                        w0 * 0.22 * (1.0 - t * 0.75),
                        7,
                        0.08,
                        seed + k * 7 + j,
                        BuildingMat::Oak,
                        *color,
                    );
                    prev = p;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn trinket(
    o: &mut Out,
    s: &SignStyle,
    t: &Trinket,
    top: f64,
    arm_y: &[f64],
    half_at: &dyn Fn(f64) -> f64,
    seed: u32,
) {
    let sc = s.scale as f64;
    let w0 = s.post.width as f64 * sc;
    match t {
        Trinket::Bands { .. } => {}
        Trinket::Rags { color } => {
            let h = half_at(top - 0.1);
            for k in 0..3u32 {
                let a = k as f64 * 2.1 + 0.4 * wobble(k, seed);
                let (dx, dz) = (a.cos(), a.sin());
                let (px, pz) = (-dz, dx);
                let y0 = top - 0.06 * sc - 0.04 * sc * k as f64;
                let len = (0.55 + 0.25 * wobble(k + 5, seed).abs()) * sc;
                let wd = 0.07 * sc;
                let steps = 5;
                for j in 0..steps {
                    let (t0, t1) = (j as f64 / steps as f64, (j + 1) as f64 / steps as f64);
                    let sway = |t: f64| 0.06 * sc * t * t + 0.02 * sc * (t * 9.0 + k as f64).sin();
                    let at = |t: f64, side: f64| {
                        let r = h + 0.01 + sway(t);
                        let narrow = 1.0 - 0.5 * t;
                        [
                            dx * r + px * side * wd * narrow,
                            y0 - len * t,
                            dz * r + pz * side * wd * narrow,
                        ]
                    };
                    let q = [at(t0, -1.0), at(t0, 1.0), at(t1, 1.0), at(t1, -1.0)];
                    let c = super::building::shade_rgb(*color, 1.0 - 0.25 * t1);
                    o.quad(
                        q,
                        [dx, 0.0, dz],
                        [[0.0, t0], [0.1, t0], [0.1, t1], [0.0, t1]],
                        BuildingMat::Hide,
                        c,
                    );
                    o.quad(
                        q,
                        [-dx, 0.0, -dz],
                        [[0.0, t0], [0.1, t0], [0.1, t1], [0.0, t1]],
                        BuildingMat::Hide,
                        c,
                    );
                }
            }
        }
        Trinket::Flowers => {
            let colours: [Rgb; 5] = [
                [230, 120, 160],
                [245, 210, 70],
                [170, 120, 220],
                [250, 245, 235],
                [235, 95, 60],
            ];
            for k in 0..22u32 {
                let a = k as f64 * 2.399 + 0.2 * wobble(k, seed);
                let r = w0 * 0.5 + 0.12 * sc + 0.32 * sc * ((k as f64 + 0.5) / 22.0).sqrt();
                let x = a.cos() * r;
                let z = a.sin() * r;
                let h = (0.1 + 0.12 * wobble(k + 40, seed).abs()) * sc;
                o.tube(
                    [x, -0.02, z],
                    [x, h, z],
                    0.005 * sc,
                    4,
                    0.0,
                    seed,
                    BuildingMat::Turf,
                    [70, 120, 50],
                );
                o.ball(
                    [x, h + 0.015 * sc, z],
                    [0.03 * sc, 0.02 * sc, 0.03 * sc],
                    3,
                    BuildingMat::Plaster,
                    colours[(k % 5) as usize],
                );
                o.ball(
                    [x + 0.03 * sc, 0.02 * sc, z],
                    [0.06 * sc, 0.035 * sc, 0.05 * sc],
                    3,
                    BuildingMat::Turf,
                    [75, 125, 55],
                );
            }
        }
        Trinket::Gear { color } => {
            let y = arm_y.last().copied().unwrap_or(1.5) - 0.42 * sc;
            let r = 0.13 * sc;
            let z = half_at(y) + 0.02 * sc;
            let teeth = 10;
            for k in 0..teeth {
                let (a0, a1) = (
                    k as f64 / teeth as f64 * std::f64::consts::TAU,
                    (k + 1) as f64 / teeth as f64 * std::f64::consts::TAU,
                );
                o.tube(
                    [a0.cos() * r, y + a0.sin() * r, z],
                    [a1.cos() * r, y + a1.sin() * r, z],
                    0.028 * sc,
                    6,
                    0.0,
                    seed,
                    BuildingMat::Iron,
                    *color,
                );
                let am = (a0 + a1) * 0.5;
                o.cube(
                    am.cos() * (r + 0.035 * sc) - 0.017 * sc,
                    am.cos() * (r + 0.035 * sc) + 0.017 * sc,
                    y + am.sin() * (r + 0.035 * sc) - 0.017 * sc,
                    y + am.sin() * (r + 0.035 * sc) + 0.017 * sc,
                    z - 0.015 * sc,
                    z + 0.015 * sc,
                    BuildingMat::Iron,
                    *color,
                    true,
                );
            }
            for k in 0..4 {
                let a = k as f64 / 4.0 * std::f64::consts::TAU + 0.4;
                o.tube(
                    [0.0, y, z],
                    [a.cos() * r, y + a.sin() * r, z],
                    0.014 * sc,
                    5,
                    0.0,
                    seed,
                    BuildingMat::Iron,
                    *color,
                );
            }
            o.tube(
                [0.0, y, z - 0.03 * sc],
                [0.0, y, z + 0.03 * sc],
                0.03 * sc,
                8,
                0.0,
                seed,
                BuildingMat::Iron,
                [60, 55, 50],
            );
        }
        Trinket::Vines => {
            let turns = 3.0;
            let steps = 30;
            let mut prev: Option<V3> = None;
            for k in 0..=steps {
                let t = k as f64 / steps as f64;
                let y = 0.05 + t * (top * 0.85);
                let a = t * turns * std::f64::consts::TAU + 0.5;
                let r = half_at(y) + 0.012 * sc;
                let p = [a.cos() * r, y, a.sin() * r];
                if let Some(q) = prev {
                    o.tube(
                        q,
                        p,
                        0.01 * sc,
                        5,
                        0.0,
                        seed,
                        BuildingMat::Oak,
                        [70, 60, 40],
                    );
                }
                if k % 2 == 0 {
                    let (lx, lz) = (a.cos(), a.sin());
                    let lw = 0.045 * sc;
                    let c = [60 + (k % 5) as u8 * 6, 110 + (k % 3) as u8 * 12, 45];
                    let base = [p[0] + lx * 0.01, y, p[2] + lz * 0.01];
                    let tip = [p[0] + lx * 0.07 * sc, y + 0.03 * sc, p[2] + lz * 0.07 * sc];
                    let side = [-lz * lw * 0.5, 0.0, lx * lw * 0.5];
                    let q = [
                        base,
                        [
                            (base[0] + tip[0]) * 0.5 + side[0],
                            (base[1] + tip[1]) * 0.5,
                            (base[2] + tip[2]) * 0.5 + side[2],
                        ],
                        tip,
                        [
                            (base[0] + tip[0]) * 0.5 - side[0],
                            (base[1] + tip[1]) * 0.5,
                            (base[2] + tip[2]) * 0.5 - side[2],
                        ],
                    ];
                    o.quad(
                        q,
                        [0.0, 1.0, 0.0],
                        [[0.0, 0.0], [0.05, 0.0], [0.05, 0.05], [0.0, 0.05]],
                        BuildingMat::Turf,
                        c,
                    );
                    o.quad(
                        q,
                        [0.0, -1.0, 0.0],
                        [[0.0, 0.0], [0.05, 0.0], [0.05, 0.05], [0.0, 0.05]],
                        BuildingMat::Turf,
                        c,
                    );
                }
                prev = Some(p);
            }
        }
        Trinket::Rope => {
            let cx = w0 * 0.5 + 0.28 * sc;
            for k in 0..4 {
                let r = (0.13 - 0.012 * k as f64) * sc;
                let y = 0.025 * sc + k as f64 * 0.035 * sc;
                let n = 14;
                for j in 0..n {
                    let (a0, a1) = (
                        j as f64 / n as f64 * std::f64::consts::TAU,
                        (j + 1) as f64 / n as f64 * std::f64::consts::TAU,
                    );
                    o.tube(
                        [cx + a0.cos() * r, y, a0.sin() * r],
                        [cx + a1.cos() * r, y, a1.sin() * r],
                        0.018 * sc,
                        5,
                        0.0,
                        seed,
                        BuildingMat::Thatch,
                        [170, 140, 95],
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn every_preset_builds_lettered_boards_that_point_their_ways() {
        let arms = [
            SignArm::new("Wayfarer's Rest", "300 paces", 0.0),
            SignArm::new("Cider-Press Commons", "1.4 leagues", 120.0),
        ];
        for name in SignStyle::preset_names() {
            let style = SignStyle::preset(&name).unwrap();
            let sign = signpost(&style, &arms, 3).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(sign.meshes.len() >= 2, "{name}: structure and faces");
            assert!(
                sign.height > 1.5 * style.scale,
                "{name}: tall enough to read"
            );
            // The lettered faces carry their own strip texture, not a square texgen tile.
            let faces = sign
                .meshes
                .iter()
                .find(|m| m.albedo().is_some_and(|a| a.width != a.height))
                .unwrap();
            let (lo, hi) = faces.bounds().unwrap();
            // The first board points down +Z, the second towards +X and -Z.
            assert!(hi.z > 0.5 * style.scale, "{name}: an arm along +Z");
            assert!(
                hi.x > 0.4 * style.scale && lo.z < 0.0,
                "{name}: an arm at 120 degrees"
            );
        }
    }
}
