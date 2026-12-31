//! Small life round the player: butterflies, moths, songbird flocks,
//! fireflies and midges.
//!
//! [`Critters`] keeps a ring of the world round a focus point (the player)
//! alive. The ground is cut into cells; each cell, from a seed and what grows
//! there ([`Habitat`]), holds a few butterflies over a meadow, a flock of
//! songbirds pecking in the grass, a swarm of midges at a wood edge or over
//! water by day, fireflies at dusk and at night, and moths round the lamps.
//! All of it lives under the open sky: nothing is dealt, lands or flies to
//! a spot with a roof over it ([`World::roof_over`]), so a house, a cave or
//! a hall keeps its air to itself, and the lamps inside draw no moths.
//! Cells come alive as the focus nears them and are let go behind it, so the
//! cost follows what is near, not the size of the world.
//!
//! Things react: a flock lifts off when someone comes within
//! [`CritterSettings::startle_m`] (or a blow lands near it, [`Critters::startle`]),
//! flies away from the threat in a loose bounding flock and lands again
//! further on; butterflies scatter from a passer-by and settle on flowers.
//!
//! Larger birds are signs one reads from afar: they circle over a carcass
//! ([`Critters::set_circles`]) and burst out of a wood where somebody walks
//! ([`Critters::flush`]).
//!
//! Butterflies, moths and birds are small instanced meshes with a few
//! wing-beat frames (one instanced entity per kind and frame), so a hundred of
//! them are a handful of draw calls; fireflies and midges are GPU particles.
//!
//! ```no_run
//! use engine::prelude::*;
//!
//! struct Meadow;
//! impl CritterGround for Meadow {
//!     fn height(&self, _x: f32, _z: f32) -> f32 { 0.0 }
//!     fn habitat(&self, _x: f32, _z: f32) -> Habitat { Habitat::Meadow }
//! }
//!
//! fn every_frame(world: &mut World, critters: &mut Critters, player: Vec3, dt: f32) -> EngineResult<()> {
//!     // daylight: 1 at noon, 0 at night (the game's clock or sun height).
//!     let scene = CritterScene { focus: player, daylight: 0.9, movers: &[player] };
//!     critters.update(world, &Meadow, &scene, dt)
//! }
//! ```

use crate::color::{rgb, Color};
use crate::error::{EngineError, EngineResult};
use crate::fast_map::HashMap;
use crate::flat;
use crate::mesh::Mesh;
use crate::particles::{
    EmitterId, ParticleBlend, ParticleEmitter, ParticleForce, ParticleShape, ParticleSilhouette,
    SizeOverLife,
};
use crate::place::Place;
use crate::world::{EntityId, World};
use glam::Vec3;

mod wheel;
pub use wheel::{BirdCircle, Wheeler};
use wheel::{Wings, SMALL_WINGS};

/// What grows at a spot, as far as small life cares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Habitat {
    /// Nothing lives here (rock, road, deep water, inside walls).
    Bare,
    /// Open grass and flowers: butterflies, ground flocks, fireflies.
    Meadow,
    /// The margin of a wood or a hedgerow: the richest place.
    WoodEdge,
    /// Under trees: midges in the light, fireflies at night, few birds on the ground.
    Wood,
    /// Banks of streams and lakes: midges, fireflies.
    Water,
    /// Streets and yards: sparrows, moths at lamps.
    Town,
}

/// The ground under the critters: its height and what grows there.
pub trait CritterGround {
    /// Ground height (metres) at `x`, `z`.
    fn height(&self, x: f32, z: f32) -> f32;
    /// What grows at `x`, `z`.
    fn habitat(&self, x: f32, z: f32) -> Habitat;
    /// How tall the grass or crop stands over the ground at `x`, `z`
    /// (metres; 0 for bare ground and paving). Birds on the ground stand in
    /// its top, so their heads and backs show above it, and resting
    /// butterflies sit on it.
    fn cover(&self, _x: f32, _z: f32) -> f32 {
        0.0
    }
    /// Where a bird stands at `x`, `z`: the ground, raised into the cover.
    fn perch(&self, x: f32, z: f32) -> f32 {
        self.height(x, z) + self.cover(x, z) * 0.75
    }
    /// How high water stands at `x`, `z` (metres), over whatever ground.
    /// Small life keeps above it, and leaves open water far from a bank and
    /// the lamps under it alone.
    fn water(&self, _x: f32, _z: f32) -> Option<f32> {
        None
    }
}

/// What small life flies over: the ground, and the water where it stands.
struct Surface<'a>(&'a dyn CritterGround);

impl Surface<'_> {
    fn height(&self, x: f32, z: f32) -> f32 {
        let ground = self.0.height(x, z);
        self.0.water(x, z).map_or(ground, |w| w.max(ground))
    }

    fn perch(&self, x: f32, z: f32) -> f32 {
        let perch = self.0.perch(x, z);
        self.0.water(x, z).map_or(perch, |w| w.max(perch))
    }

    fn cover(&self, x: f32, z: f32) -> f32 {
        self.0.cover(x, z)
    }

    fn habitat(&self, x: f32, z: f32) -> Habitat {
        self.0.habitat(x, z)
    }

    /// Whether water covers the ground.
    fn wet(&self, x: f32, z: f32) -> bool {
        let water = self.0.water(x, z);
        water.is_some_and(|w| w > self.0.height(x, z))
    }

    /// Whether `p` lies under water.
    fn drowned(&self, p: Vec3) -> bool {
        self.0.water(p.x, p.z).is_some_and(|w| p.y < w)
    }

    /// Whether there is water all round `x`, `z`, for `reach` metres.
    fn open_water(&self, x: f32, z: f32, reach: f32) -> bool {
        self.wet(x, z)
            && (0..8).all(|i| {
                let (sin, cos) = (i as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
                self.wet(x + sin * reach, z + cos * reach)
            })
    }
}

/// This frame's view of the world for [`Critters::update`].
#[derive(Clone, Copy, Debug)]
pub struct CritterScene<'a> {
    /// Where life is kept going: the player (or the camera).
    pub focus: Vec3,
    /// 1 in full day, 0 at night; dusk is about 0.2 to 0.4. Butterflies and
    /// birds want day, fireflies and moths want dark.
    pub daylight: f32,
    /// People and beasts that scare small life when they come near
    /// (the player, mobs, other players).
    pub movers: &'a [Vec3],
}

/// How much life, and how shy. All counts are per cell of [`Self::cell_m`]
/// in the best habitat; poorer ground holds less.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CritterSettings {
    /// Life is kept within this distance of the focus (metres).
    pub radius_m: f32,
    /// Cell size (metres): each cell is one draw of what lives there.
    pub cell_m: f32,
    /// Mean butterflies per meadow cell by day.
    pub butterflies: f32,
    /// Butterflies live only within this distance of the focus (metres):
    /// further off they are too small to see.
    pub butterfly_m: f32,
    /// Chance that a meadow cell holds a flock of songbirds.
    pub flocks: f32,
    /// Birds in a flock (smallest, largest).
    pub flock_size: (u32, u32),
    /// Chance that a wood-edge or waterside cell has a midge swarm by day.
    pub midges: f32,
    /// Fireflies lit per second per cell at night (meadow, edge, water).
    pub fireflies: f32,
    /// Moths round each lamp at night.
    pub moths_per_lamp: u32,
    /// A flock lifts off when a mover comes this close (metres).
    pub startle_m: f32,
    /// A butterfly flutters off when a mover comes this close (metres).
    pub shy_m: f32,
    /// Overall scale on every count (0 turns small life off).
    pub amount: f32,
}

impl Default for CritterSettings {
    fn default() -> Self {
        Self {
            radius_m: 70.0,
            cell_m: 22.0,
            butterflies: 3.0,
            butterfly_m: 32.0,
            flocks: 0.14,
            flock_size: (7, 16),
            midges: 0.35,
            fireflies: 14.0,
            moths_per_lamp: 6,
            startle_m: 15.0,
            shy_m: 1.8,
            amount: 1.0,
        }
    }
}

impl CritterSettings {
    pub fn validate(&self) -> EngineResult<()> {
        let ok = self.radius_m.is_finite()
            && self.radius_m >= 5.0
            && self.cell_m.is_finite()
            && self.cell_m >= 4.0
            && [
                self.butterflies,
                self.butterfly_m,
                self.flocks,
                self.midges,
                self.fireflies,
                self.startle_m,
                self.shy_m,
                self.amount,
            ]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0)
            && self.flocks <= 1.0
            && self.midges <= 1.0
            && self.flock_size.0 >= 1
            && self.flock_size.0 <= self.flock_size.1
            && self.flock_size.1 <= 64
            && self.moths_per_lamp <= 32;
        if ok {
            Ok(())
        } else {
            Err(EngineError::InvalidValue(format!(
                "invalid critter settings: {self:?}"
            )))
        }
    }
}

/// What lives now, for reports and checks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CritterStats {
    pub butterflies: usize,
    pub moths: usize,
    pub birds_on_ground: usize,
    pub birds_flying: usize,
    pub flocks: usize,
    /// Flocks that lifted off since the start (startled or on their own).
    pub takeoffs: u32,
    /// Birds in the air that circle or were flushed.
    pub wheeling: usize,
    pub midge_swarms: usize,
    pub firefly_patches: usize,
    pub live_cells: usize,
}

// ---------------------------------------------------------------- randomness

/// This module's dice: the shared splitmix64 stream, salted.
type Rng = crate::rng::SplitMix64;

fn dice(seed: u64) -> Rng {
    Rng::new(seed ^ 0x9E37_79B9_7F4A_7C15)
}

fn cell_seed(seed: u64, cx: i32, cz: i32, salt: u64) -> u64 {
    let mut h = seed ^ salt.wrapping_mul(0xA24B_AED4_963E_E407);
    h ^= (cx as u32 as u64).wrapping_mul(0x9FB2_1C65_1E98_DF25);
    h = h.rotate_left(29) ^ (cz as u32 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    dice(h).next_u64()
}

// ---------------------------------------------------------------- looks

/// Wing-beat frames drawn per kind; agents pick the nearest one.
const FRAMES: usize = 6;
/// Small life is drawn larger than life so it reads at game distances (a
/// sparrow is 15 cm, a cabbage white 5 cm across). At true size a flying
/// finch 15 m away is a 2 px dot in Full HD; at 2x it shows as a bird.
const BUTTERFLY_SCALE: f32 = 1.0;
const BIRD_SCALE: f32 = 2.0;
/// Frame used for folded wings (resting butterfly, bird on the ground or
/// between beats).
const FOLDED: usize = FRAMES - 1;

/// Butterfly species: wing pattern colours (base, edge, spot) and size.
#[derive(Clone, Copy, Debug)]
struct ButterflyLook {
    base: [u8; 3],
    edge: [u8; 3],
    spot: [u8; 3],
    /// Eyespots on the forewing tips (peacock).
    eyes: bool,
    size: f32,
    /// Habitats it prefers: true for meadow flowers, false for wood edges.
    meadow: bool,
}

const BUTTERFLIES: [ButterflyLook; 5] = [
    // Cabbage white: white with grey-black tips and one spot.
    ButterflyLook {
        base: [242, 240, 228],
        edge: [70, 70, 72],
        spot: [60, 60, 62],
        eyes: false,
        size: 1.0,
        meadow: true,
    },
    // Brimstone: sulphur yellow, a small orange dot.
    ButterflyLook {
        base: [236, 222, 96],
        edge: [214, 196, 70],
        spot: [212, 120, 40],
        eyes: false,
        size: 1.1,
        meadow: false,
    },
    // Small tortoiseshell: orange with black blocks and a dark rim.
    ButterflyLook {
        base: [214, 104, 36],
        edge: [40, 30, 28],
        spot: [28, 24, 22],
        eyes: false,
        size: 0.95,
        meadow: true,
    },
    // Peacock: wine red with eyespots.
    ButterflyLook {
        base: [150, 34, 34],
        edge: [52, 38, 34],
        spot: [70, 120, 190],
        eyes: true,
        size: 1.15,
        meadow: false,
    },
    // Common blue: small, sky blue with a white fringe.
    ButterflyLook {
        base: [110, 150, 230],
        edge: [235, 235, 240],
        spot: [60, 70, 110],
        eyes: false,
        size: 0.7,
        meadow: true,
    },
];

/// A dull moth: grey-brown with darker bands.
const MOTH: ButterflyLook = ButterflyLook {
    base: [168, 152, 128],
    edge: [110, 96, 80],
    spot: [90, 78, 64],
    eyes: false,
    size: 0.85,
    meadow: true,
};

/// Songbird species: back, belly, wing and head colours, body length.
#[derive(Clone, Copy, Debug)]
struct BirdLook {
    back: [u8; 3],
    belly: [u8; 3],
    wing: [u8; 3],
    head: [u8; 3],
    length: f32,
    town: bool,
}

const BIRDS: [BirdLook; 3] = [
    // House sparrow: brown streaked back, grey belly, grey crown.
    BirdLook {
        back: [128, 92, 60],
        belly: [190, 182, 168],
        wing: [96, 70, 48],
        head: [120, 116, 112],
        length: 0.15,
        town: true,
    },
    // Starling: glossy near-black.
    BirdLook {
        back: [38, 36, 40],
        belly: [52, 48, 54],
        wing: [30, 30, 34],
        head: [34, 34, 40],
        length: 0.21,
        town: false,
    },
    // Goldfinch-like: buff body, black wings with a yellow bar, red face.
    BirdLook {
        back: [176, 140, 96],
        belly: [226, 214, 190],
        wing: [36, 32, 30],
        head: [176, 46, 40],
        length: 0.13,
        town: false,
    },
];

fn c3(c: [u8; 3]) -> Color {
    rgb(c[0], c[1], c[2])
}

/// The wing pattern of a butterfly as an RGBA albedo, `N`×`N`, in wing
/// space: u across the wing from the body (0) to the tip (1), v from the
/// tail (0) to the front edge (1). Texel (0, 0) is white for the body.
fn wing_texture(look: &ButterflyLook, n: usize) -> Vec<u8> {
    let mut px = vec![0u8; n * n * 4];
    for y in 0..n {
        for x in 0..n {
            let u = (x as f32 + 0.5) / n as f32;
            let v = (y as f32 + 0.5) / n as f32;
            let mut c = look.base.map(|c| c as f32);
            // Dark rim along the outer edge.
            let rim = ((u - 0.78) * 7.0).clamp(0.0, 1.0) * if v > 0.45 { 1.0 } else { 0.6 };
            // Forewing tip (outer front corner).
            let tip =
                (((u - 0.62) * 4.0).clamp(0.0, 1.0) * ((v - 0.62) * 4.0).clamp(0.0, 1.0)).min(1.0);
            let edge = look.edge.map(|c| c as f32);
            for i in 0..3 {
                c[i] = c[i] * (1.0 - rim.max(tip * 0.9)) + edge[i] * rim.max(tip * 0.9);
            }
            // Spots: one on the forewing; eyespots for the peacock.
            let spot = look.spot.map(|c| c as f32);
            let d = ((u - 0.55).powi(2) + (v - 0.70).powi(2)).sqrt();
            if look.eyes {
                let e = ((u - 0.70).powi(2) + (v - 0.80).powi(2)).sqrt();
                let ring = if e < 0.09 { 1.0 } else { 0.0 };
                let pupil = if e < 0.045 { 1.0 } else { 0.0 };
                for i in 0..3 {
                    c[i] = c[i] * (1.0 - ring) + spot[i] * ring;
                    c[i] = c[i] * (1.0 - pupil) + 20.0 * pupil;
                }
                // The hindwing eye.
                let h = ((u - 0.55).powi(2) + (v - 0.22).powi(2)).sqrt();
                if h < 0.08 {
                    for (i, s) in spot.iter().enumerate() {
                        c[i] = s * 0.6 + 20.0 * 0.4;
                    }
                }
            } else if d < 0.07 {
                c = spot;
            }
            // Darker dusting near the body.
            let root = (1.0 - u * 3.0).clamp(0.0, 1.0) * 0.35;
            for v in c.iter_mut() {
                *v *= 1.0 - root;
            }
            let o = (y * n + x) * 4;
            px[o] = c[0].round().clamp(0.0, 255.0) as u8;
            px[o + 1] = c[1].round().clamp(0.0, 255.0) as u8;
            px[o + 2] = c[2].round().clamp(0.0, 255.0) as u8;
            px[o + 3] = 255;
        }
    }
    // White texel for the body (which takes its colour from the points).
    px[0..4].copy_from_slice(&[255, 255, 255, 255]);
    px
}

/// Outline of a right forewing + hindwing in wing space (metres at size 1),
/// x across (out from the body), z along the body (+z forward).
const FOREWING: [(f32, f32); 6] = [
    (0.002, 0.010),
    (0.018, 0.024),
    (0.036, 0.030),
    (0.046, 0.022),
    (0.040, 0.004),
    (0.004, -0.002),
];
const HINDWING: [(f32, f32); 6] = [
    (0.003, 0.000),
    (0.030, -0.002),
    (0.034, -0.016),
    (0.024, -0.030),
    (0.010, -0.032),
    (0.002, -0.012),
];

/// A smooth closed-ish outline through `pts` (Catmull-Rom, `steps` per span),
/// first and last points kept as the wing root.
fn smooth_outline(pts: &[(f32, f32)], steps: usize) -> Vec<(f32, f32)> {
    let n = pts.len();
    let mut out = Vec::with_capacity((n - 1) * steps + 1);
    for i in 0..n - 1 {
        let p0 = pts[i.saturating_sub(1)];
        let p1 = pts[i];
        let p2 = pts[i + 1];
        let p3 = pts[(i + 2).min(n - 1)];
        for k in 0..steps {
            let t = k as f32 / steps as f32;
            let (t2, t3) = (t * t, t * t * t);
            let f = |a: f32, b: f32, c: f32, d: f32| {
                0.5 * (2.0 * b
                    + (-a + c) * t
                    + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2
                    + (-a + 3.0 * b - 3.0 * c + d) * t3)
            };
            out.push((
                f(p0.0, p1.0, p2.0, p3.0).max(0.0),
                f(p0.1, p1.1, p2.1, p3.1),
            ));
        }
    }
    out.push(pts[n - 1]);
    out
}

/// A butterfly with its wings raised `angle` radians above flat (both wings
/// mirror; π/2 is upright and closed).
fn butterfly_mesh(look: &ButterflyLook, angle: f32) -> EngineResult<Mesh> {
    let mut m = Mesh::new();
    let body = rgb(40, 34, 30);
    // Body: a thin four-sided spindle along z.
    let (bw, bh) = (0.0025, 0.003);
    let nose = Vec3::new(0.0, 0.0, 0.016);
    let tail = Vec3::new(0.0, -0.001, -0.022);
    let ring = [
        Vec3::new(bw, 0.0, 0.0),
        Vec3::new(0.0, bh, 0.0),
        Vec3::new(-bw, 0.0, 0.0),
        Vec3::new(0.0, -bh, 0.0),
    ];
    let mid = Vec3::new(0.0, 0.0, 0.002);
    for i in 0..4 {
        let a = ring[i] + mid;
        let b = ring[(i + 1) % 4] + mid;
        for (tip, flip) in [(nose, false), (tail, true)] {
            let pa = m.add_point(a)?;
            let pb = m.add_point(b)?;
            let pt = m.add_point(tip)?;
            for p in [pa, pb, pt] {
                m.set_point_color(p, body)?;
            }
            if flip {
                m.add_triangle(pa, pt, pb)?;
            } else {
                m.add_triangle(pa, pb, pt)?;
            }
        }
    }
    // Wings: a fan from the root, both sides drawn.
    let (zmin, zmax) = (-0.034, 0.032);
    let span = 0.048;
    for side in [1.0f32, -1.0] {
        for outline in [smooth_outline(&FOREWING, 4), smooth_outline(&HINDWING, 4)] {
            let root = Vec3::new(
                0.0,
                0.001,
                outline[0].1 * 0.5 + outline[outline.len() - 1].1 * 0.5,
            );
            let pos =
                |x: f32, z: f32| Vec3::new(side * x * angle.cos(), x * angle.sin() + 0.001, z);
            let uv = |x: f32, z: f32| [x / span, (z - zmin) / (zmax - zmin)];
            for k in 0..outline.len() - 1 {
                let (x1, z1) = outline[k];
                let (x2, z2) = outline[k + 1];
                let p = [root, pos(x1, z1), pos(x2, z2)];
                let t = [uv(0.0, root.z), uv(x1, z1), uv(x2, z2)];
                for front in [true, false] {
                    let ids = [m.add_point(p[0])?, m.add_point(p[1])?, m.add_point(p[2])?];
                    for (id, t) in ids.iter().zip(t) {
                        m.set_point_uv(*id, t)?;
                    }
                    // Counter-clockwise from above for the right wing's top.
                    let up = (side > 0.0) != front;
                    if up {
                        m.add_triangle(ids[0], ids[1], ids[2])?;
                    } else {
                        m.add_triangle(ids[0], ids[2], ids[1])?;
                    }
                }
            }
        }
    }
    let n = 32;
    m.set_albedo_rgba(n as u32, n as u32, wing_texture(look, n))?;
    Ok(m)
}

/// A songbird, nose to +z, with wings at `angle` radians above flat (both
/// mirror) or folded along the body when `folded`.
fn bird_mesh(look: &BirdLook, wings: Wings, angle: f32, folded: bool) -> EngineResult<Mesh> {
    let mut m = Mesh::new();
    let l = look.length;
    let back = c3(look.back);
    let belly = c3(look.belly);
    let wing = c3(look.wing);
    let head = c3(look.head);
    // Body: an 8-sided spindle in 4 rings.
    let rings: [(f32, f32, f32); 5] = [
        (-0.30, 0.10, 0.10), // tail root
        (-0.10, 0.20, 0.21), // rump
        (0.10, 0.22, 0.24),  // chest
        (0.28, 0.16, 0.17),  // neck
        (0.42, 0.13, 0.13),  // head
    ];
    let sides = 8;
    let mut pts: Vec<Vec<Vec3>> = Vec::new();
    for &(z, w, h) in &rings {
        let mut r = Vec::new();
        for s in 0..sides {
            let a = s as f32 / sides as f32 * std::f32::consts::TAU;
            r.push(Vec3::new(
                a.cos() * w * 0.5 * l,
                a.sin() * h * 0.5 * l + if z > 0.35 { 0.05 * l } else { 0.0 },
                z * l,
            ));
        }
        pts.push(r);
    }
    let colour_at = |p: Vec3, ring: usize| -> Color {
        if ring >= 3 {
            if p.y < 0.0 {
                belly
            } else {
                head
            }
        } else if p.y < -0.02 * l {
            belly
        } else {
            back
        }
    };
    let quad =
        |m: &mut Mesh, a: Vec3, b: Vec3, c: Vec3, d: Vec3, col: [Color; 4]| -> EngineResult<()> {
            let ids = [
                m.add_point(a)?,
                m.add_point(b)?,
                m.add_point(c)?,
                m.add_point(d)?,
            ];
            for (id, c) in ids.iter().zip(col) {
                m.set_point_color(*id, c)?;
            }
            m.add_quad(ids[0], ids[1], ids[2], ids[3])
        };
    for r in 0..rings.len() - 1 {
        for s in 0..sides {
            let s2 = (s + 1) % sides;
            let (a, b, c, d) = (pts[r][s], pts[r][s2], pts[r + 1][s2], pts[r + 1][s]);
            quad(
                &mut m,
                a,
                b,
                c,
                d,
                [
                    colour_at(a, r),
                    colour_at(b, r),
                    colour_at(c, r + 1),
                    colour_at(d, r + 1),
                ],
            )?;
        }
    }
    // Caps: head front (with a beak) and tail root.
    let beak_tip = Vec3::new(0.0, 0.04 * l, 0.56 * l);
    let beak_col = rgb(60, 50, 40);
    let last = rings.len() - 1;
    for s in 0..sides {
        let s2 = (s + 1) % sides;
        let ids = [
            m.add_point(pts[last][s])?,
            m.add_point(pts[last][s2])?,
            m.add_point(beak_tip)?,
        ];
        m.set_point_color(ids[0], head)?;
        m.set_point_color(ids[1], head)?;
        m.set_point_color(ids[2], beak_col)?;
        m.add_triangle(ids[0], ids[1], ids[2])?;
        let tail_c = Vec3::new(0.0, 0.0, -0.32 * l);
        let ids = [
            m.add_point(pts[0][s])?,
            m.add_point(tail_c)?,
            m.add_point(pts[0][s2])?,
        ];
        for id in ids {
            m.set_point_color(id, back)?;
        }
        m.add_triangle(ids[0], ids[1], ids[2])?;
    }
    // Eyes: two dark dots on the head.
    // (Small enough that a flat triangle reads as an eye at game distances.)
    for side in [1.0f32, -1.0] {
        let e = Vec3::new(side * 0.066 * l, 0.07 * l, 0.44 * l);
        let ids = [
            m.add_point(e + Vec3::new(0.0, 0.012 * l, -0.01 * l))?,
            m.add_point(e + Vec3::new(0.0, -0.01 * l, -0.012 * l))?,
            m.add_point(e + Vec3::new(0.0, 0.0, 0.016 * l))?,
        ];
        for id in ids {
            m.set_point_color(id, rgb(12, 10, 10))?;
        }
        if side > 0.0 {
            m.add_triangle(ids[0], ids[2], ids[1])?;
        } else {
            m.add_triangle(ids[0], ids[1], ids[2])?;
        }
    }
    // Tail: a wedge fan, two-sided.
    let tail = [
        Vec3::new(0.0, 0.02 * l, -0.28 * l),
        Vec3::new(0.09 * l, 0.03 * l, -0.66 * l),
        Vec3::new(-0.09 * l, 0.03 * l, -0.66 * l),
    ];
    for front in [true, false] {
        let ids = [
            m.add_point(tail[0])?,
            m.add_point(tail[1])?,
            m.add_point(tail[2])?,
        ];
        for id in ids {
            m.set_point_color(id, wing)?;
        }
        if front {
            m.add_triangle(ids[0], ids[2], ids[1])?;
        } else {
            m.add_triangle(ids[0], ids[1], ids[2])?;
        }
    }
    // Wings: inner and outer panel, each two-sided.
    let bar = if look.town { wing } else { rgb(226, 196, 60) };
    for side in [1.0f32, -1.0] {
        let (inner, outer): ([Vec3; 4], [Vec3; 4]) = if folded {
            // Laid along the back, tips past the tail root.
            let y = 0.11 * l;
            let x = side * 0.09 * l;
            (
                [
                    Vec3::new(x * 0.6, y, 0.20 * l),
                    Vec3::new(x, y, 0.04 * l),
                    Vec3::new(x, y * 0.9, -0.22 * l),
                    Vec3::new(x * 0.5, y, 0.0),
                ],
                [
                    Vec3::new(x, y, 0.04 * l),
                    Vec3::new(x * 1.05, y * 0.95, -0.30 * l),
                    Vec3::new(x * 0.7, y * 0.9, -0.48 * l),
                    Vec3::new(x, y * 0.9, -0.22 * l),
                ],
            )
        } else {
            let half = wings.half * l;
            let mid = half * 0.45;
            let (c, s) = (angle.cos(), angle.sin());
            // The outer panel bends a little further than the inner.
            let (c2, s2) = ((angle * 1.35).cos(), (angle * 1.35).sin());
            let root_y = 0.08 * l;
            let p = |x: f32, z: f32| Vec3::new(side * x * c, root_y + x * s, z * wings.deep * l);
            let elbow = |z: f32| p(mid, z);
            let q = |x: f32, z: f32| {
                let e = Vec3::new(side * mid * c, root_y + mid * s, 0.0);
                e + Vec3::new(side * (x - mid) * c2, (x - mid) * s2, z * wings.deep * l)
            };
            (
                [
                    p(0.04 * l, 0.16),
                    elbow(0.14),
                    elbow(-0.16),
                    p(0.04 * l, -0.12),
                ],
                [
                    elbow(0.14),
                    q(half, 0.02),
                    q(half * 0.9, -0.16),
                    elbow(-0.16),
                ],
            )
        };
        for (panel, col) in [(inner, wing), (outer, wing)] {
            for front in [true, false] {
                let ids = [
                    m.add_point(panel[0])?,
                    m.add_point(panel[1])?,
                    m.add_point(panel[2])?,
                    m.add_point(panel[3])?,
                ];
                for (k, id) in ids.iter().enumerate() {
                    // A pale bar along the leading edge for the finch.
                    let c = if k == 1 && !look.town { bar } else { col };
                    m.set_point_color(*id, c)?;
                }
                let up = (side > 0.0) == front;
                if up {
                    m.add_quad(ids[0], ids[3], ids[2], ids[1])?;
                } else {
                    m.add_quad(ids[0], ids[1], ids[2], ids[3])?;
                }
            }
        }
    }
    Ok(m)
}

/// Wing angles of the beat frames, radians above flat: high, mid-high,
/// flat, mid-low, low. Frame [`FOLDED`] is wings closed.
fn beat_angle(frame: usize) -> f32 {
    [1.15, 0.6, 0.05, -0.45, -0.8][frame.min(4)]
}

/// The frame nearest a wing angle.
fn frame_for(angle: f32) -> usize {
    let mut best = 0;
    for f in 1..FOLDED {
        if (beat_angle(f) - angle).abs() < (beat_angle(best) - angle).abs() {
            best = f;
        }
    }
    best
}

// ---------------------------------------------------------------- agents

#[derive(Clone, Copy, Debug, PartialEq)]
enum FlutterState {
    Fly,
    /// Sitting on a flower; wings slowly open and close.
    Rest(f32),
}

/// How one of them is drawn. Its rules set it down, turn it round and let it
/// peck in one step; an eye must see it get there.
#[derive(Clone, Copy, Debug)]
struct Drawn {
    /// Where it left the way its speed takes it, from where it is now; how
    /// high it goes over the ground on its way, and the seconds that takes.
    off: Vec3,
    hop_m: f32,
    since_s: f32,
    lasts_s: f32,
    yaw: f32,
    pitch: f32,
    /// How fast these two change (degrees a second).
    turning: f32,
    tipping: f32,
}

impl Drawn {
    /// How soon it is turned and tipped as it means to be (1/s).
    const TURNS: f32 = 16.0;
    const TIPS: f32 = 26.0;
    /// Farther than this off its way it goes there by itself (m).
    const SET_M: f32 = 0.01;

    fn new(yaw: f32) -> Self {
        Self {
            off: Vec3::ZERO,
            hop_m: 0.0,
            since_s: 0.0,
            lasts_s: 0.0,
            yaw,
            pitch: 0.0,
            turning: 0.0,
            tipping: 0.0,
        }
    }

    /// Where it is drawn when it is at `pos`.
    fn at(&self, pos: Vec3) -> Vec3 {
        if self.since_s >= self.lasts_s {
            return pos;
        }
        let u = self.since_s / self.lasts_s;
        let left = 1.0 - crate::ease::s_curve(u);
        pos + self.off * left + Vec3::Y * (self.hop_m * 4.0 * u * (1.0 - u))
    }

    /// The rules moved it from `was` to `now` in `dt`, at a speed of `vel`;
    /// `hops`: on its legs.
    fn follow(&mut self, was: Vec3, now: Vec3, vel: Vec3, hops: bool, dt: f32) {
        let set = was + vel * dt - now;
        if set.length() > Self::SET_M {
            self.off = self.at(was) - was + set;
            let far = self.off.length();
            self.hop_m = if hops { 0.015 + far * 0.15 } else { 0.0 };
            (self.since_s, self.lasts_s) = (0.0, 0.1 + far * 0.5);
        }
        self.since_s += dt;
    }

    fn turn(&mut self, yaw: f32, pitch: f32, dt: f32) {
        let to = self.yaw + crate::angle::turn_deg(self.yaw, yaw);
        settle(&mut self.yaw, &mut self.turning, to, Self::TURNS, dt);
        settle(&mut self.pitch, &mut self.tipping, pitch, Self::TIPS, dt);
    }
}

/// Brings `x`, which changes by `v` a second, to `to` without going past it,
/// the same for any step.
fn settle(x: &mut f32, v: &mut f32, to: f32, pace: f32, dt: f32) {
    let off = *x - to;
    let k = (*v + off * pace) * dt;
    let left = (-pace * dt).exp();
    *x = to + (off + k) * left;
    *v = (*v - k * pace) * left;
}

#[derive(Clone, Copy, Debug)]
struct Flutter {
    drawn: Drawn,
    pos: Vec3,
    vel: Vec3,
    /// Wander target.
    aim: Vec3,
    home: Vec3,
    roam: f32,
    phase: f32,
    beat_hz: f32,
    species: usize,
    scale: f32,
    state: FlutterState,
    timer: f32,
    /// A moth round a lamp: its lamp's position.
    lamp: Option<Vec3>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum BirdState {
    Ground,
    /// Waiting `f32` seconds before lifting off.
    Lifting(f32),
    Flying,
    Landing,
}

#[derive(Clone, Copy, Debug)]
struct Bird {
    drawn: Drawn,
    pos: Vec3,
    vel: Vec3,
    yaw: f32,
    pitch: f32,
    // Mutate only via Critters::step_flocks.
    state: BirdState,
    phase: f32,
    /// Bounding flight: seconds left of this burst of beats (>0) or glide (<0).
    bound: f32,
    hop: f32,
    peck: f32,
    tint: Color,
}

impl Bird {
    fn can_startle(&self) -> bool {
        self.state == BirdState::Ground
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum FlockState {
    Ground,
    Flying,
}

#[derive(Clone, Debug)]
struct Flock {
    species: usize,
    birds: Vec<Bird>,
    centre: Vec3,
    target: Vec3,
    // Mutate only via Critters::step_flocks.
    state: FlockState,
    /// Seconds on the ground before the flock moves on by itself.
    restless: f32,
    /// The cell it was born in (empty while the flock is away).
    home: (i32, i32),
    rng: Rng,
}

#[derive(Debug)]
struct Cell {
    flutters: Vec<usize>,
    /// Butterflies are dealt (the cell is within `butterfly_m`).
    near: bool,
    habitat: Habitat,
    flowers: f32,
    midges: Option<EmitterId>,
    fireflies: Option<EmitterId>,
    spot: Vec3,
}

/// A flock of `n` birds of `species` on the ground round `centre`.
fn make_flock(
    ground: &Surface,
    open: &dyn Fn(Vec3) -> bool,
    species: usize,
    centre: Vec3,
    n: u32,
    home: (i32, i32),
    seed: u64,
) -> Flock {
    let mut rng = dice(seed);
    let mut flock = Flock {
        species,
        birds: Vec::new(),
        centre,
        target: centre,
        state: FlockState::Ground,
        restless: rng.range(40.0, 160.0),
        home,
        rng: dice(rng.next_u64()),
    };
    for _ in 0..n {
        let (bx, bz) = rng.disc();
        let (mut x, mut z) = (centre.x + bx * 2.2, centre.z + bz * 2.2);
        // Not through a wall into the house beside the flock.
        if !open(Vec3::new(x, ground.perch(x, z) + BIRD_EYE_M, z)) {
            (x, z) = (centre.x + bx * 0.3, centre.z + bz * 0.3);
        }
        let v = rng.range(0.85, 1.12);
        let yaw = rng.unit() * 360.0;
        flock.birds.push(Bird {
            drawn: Drawn::new(yaw),
            pos: Vec3::new(x, ground.perch(x, z), z),
            vel: Vec3::ZERO,
            yaw,
            pitch: 0.0,
            state: BirdState::Ground,
            phase: rng.unit() * std::f32::consts::TAU,
            bound: 0.0,
            hop: rng.range(0.2, 2.0),
            peck: 0.0,
            tint: Color::rgb01_unchecked(v, v, v),
        });
    }
    flock
}

/// Where a bird on the ground is tested for a roof: over its back (m).
const BIRD_EYE_M: f32 = 0.5;

/// How far up a roof is looked for (m): a hall's ceiling, a barn's ridge.
const ROOF_M: f32 = 14.0;

/// Whether `p` is indoors: under a roof, in a cave, inside a wall.
fn roofed(world: &World, p: Vec3) -> bool {
    world.roof_over(p, ROOF_M)
}

/// [`roofed`] remembered on a half-metre grid for a few seconds: every
/// butterfly asks it twice a frame, and on streamed voxel ground each ask
/// casts a 14 m ray through the land's density (about 10 ms a frame in
/// a town on a laptop, 2026-12-11). Roofs stand still; the memo is
/// forgotten every [`ROOF_MEMO_S`] for those that come and go.
#[derive(Default)]
struct RoofMemo(std::sync::Mutex<HashMap<(i32, i32, i32), bool>>);

/// Grid of the roof memo (m).
const ROOF_CELL_M: f32 = 0.5;
/// How long a remembered roof stands (s).
const ROOF_MEMO_S: f32 = 5.0;

impl RoofMemo {
    fn roofed(&self, world: &World, p: Vec3) -> bool {
        let key = (
            (p.x / ROOF_CELL_M).floor() as i32,
            (p.y / ROOF_CELL_M).floor() as i32,
            (p.z / ROOF_CELL_M).floor() as i32,
        );
        let mut memo = self.0.lock().unwrap_or_else(|e| e.into_inner());
        *memo.entry(key).or_insert_with(|| {
            roofed(
                world,
                Vec3::new(
                    (key.0 as f32 + 0.5) * ROOF_CELL_M,
                    (key.1 as f32 + 0.5) * ROOF_CELL_M,
                    (key.2 as f32 + 0.5) * ROOF_CELL_M,
                ),
            )
        })
    }

    fn forget(&self) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

/// Kinds of songbird a flock can be.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Songbird {
    /// Brown, grey-bellied: towns and farmyards.
    Sparrow,
    /// Glossy near-black, larger: open meadows.
    Starling,
    /// Buff with black wings, a yellow bar and a red face: field edges.
    Finch,
}

/// Butterflies, moths, songbird flocks, fireflies and midges round a focus.
/// See the [module docs](self).
pub struct Critters {
    settings: CritterSettings,
    seed: u64,
    time: f32,
    cells: HashMap<(i32, i32), Cell>,
    flutters: Vec<Option<Flutter>>,
    free_flutters: Vec<usize>,
    flocks: Vec<Flock>,
    moths: Vec<Flutter>,
    moth_lamps: Vec<Vec3>,
    /// Seconds until the lamps are looked over again.
    moth_look: f32,
    /// Whether moths were out when the lamps were last looked over.
    moths_on: bool,
    takeoffs: u32,
    roofs: RoofMemo,
    roofs_since: f32,
    rng: Rng,
    /// Instanced entities: [species][frame].
    butterfly_ents: Vec<Vec<EntityId>>,
    moth_ents: Vec<EntityId>,
    bird_ents: Vec<Vec<EntityId>>,
    built: bool,
    places: Vec<Vec<Place>>,
    startles: Vec<(Vec3, f32)>,
    wheels: wheel::Wheels,
    was_day: Option<bool>,
    was_dark: Option<bool>,
}

impl Critters {
    /// Small life with these settings; `seed` decides where everything lives.
    pub fn new(settings: CritterSettings, seed: u64) -> EngineResult<Self> {
        settings.validate()?;
        Ok(Self {
            settings,
            seed,
            time: 0.0,
            cells: HashMap::default(),
            flutters: Vec::new(),
            free_flutters: Vec::new(),
            flocks: Vec::new(),
            moths: Vec::new(),
            moth_lamps: Vec::new(),
            moth_look: 0.0,
            moths_on: false,
            takeoffs: 0,
            rng: dice(seed ^ 0x5151),
            roofs: RoofMemo::default(),
            roofs_since: 0.0,
            butterfly_ents: Vec::new(),
            moth_ents: Vec::new(),
            bird_ents: Vec::new(),
            built: false,
            places: Vec::new(),
            startles: Vec::new(),
            wheels: Default::default(),
            was_day: None,
            was_dark: None,
        })
    }

    pub fn settings(&self) -> &CritterSettings {
        &self.settings
    }

    /// Change the settings; cells are dealt again from the next update.
    pub fn set_settings(
        &mut self,
        world: &mut World,
        settings: CritterSettings,
    ) -> EngineResult<()> {
        settings.validate()?;
        self.clear(world);
        self.settings = settings;
        Ok(())
    }

    /// Something loud happened at `at` (a blow, a spell, a shout): flocks
    /// within `radius` lift off and butterflies scatter.
    pub fn startle(&mut self, at: Vec3, radius: f32) {
        if at.is_finite() && radius.is_finite() && radius > 0.0 {
            self.startles.push((at, radius));
        }
    }

    /// Puts a flock of `count` birds down at `at` (a town square, a
    /// threshing floor, a fresh furrow, a carcass). It behaves like the
    /// dealt ones: lifts off when startled, lands further on, and goes
    /// when the focus leaves it behind.
    pub fn add_flock(
        &mut self,
        ground: &dyn CritterGround,
        at: Vec3,
        kind: Songbird,
        count: u32,
    ) -> EngineResult<()> {
        let ground = &Surface(ground);
        if !at.is_finite() || count == 0 || count > 64 {
            return Err(EngineError::InvalidValue(format!(
                "a flock needs a finite place and 1..=64 birds (got {count})"
            )));
        }
        let species = match kind {
            Songbird::Sparrow => 0,
            Songbird::Starling => 1,
            Songbird::Finch => 2,
        };
        let cm = self.settings.cell_m;
        let home = ((at.x / cm).floor() as i32, (at.z / cm).floor() as i32);
        let seed = self.rng.next_u64();
        self.flocks.push(make_flock(
            ground,
            &|_| true,
            species,
            at,
            count,
            home,
            seed,
        ));
        Ok(())
    }

    /// What lives now.
    pub fn stats(&self) -> CritterStats {
        let mut s = CritterStats {
            butterflies: self.flutters.iter().flatten().count(),
            moths: self.moths.len(),
            flocks: self.flocks.len(),
            takeoffs: self.takeoffs,
            wheeling: self.wheeling_positions().count(),
            live_cells: self.cells.len(),
            ..Default::default()
        };
        for f in &self.flocks {
            for b in &f.birds {
                if b.state == BirdState::Ground || matches!(b.state, BirdState::Lifting(_)) {
                    s.birds_on_ground += 1;
                } else {
                    s.birds_flying += 1;
                }
            }
        }
        for c in self.cells.values() {
            s.midge_swarms += c.midges.is_some() as usize;
            s.firefly_patches += c.fireflies.is_some() as usize;
        }
        s
    }

    /// Where the birds are, for games that want to check on them (all
    /// flocks, ground and air).
    pub fn bird_positions(&self) -> impl Iterator<Item = Vec3> + '_ {
        self.flocks
            .iter()
            .flat_map(|f| f.birds.iter().map(|b| b.pos))
    }

    /// Where the butterflies are (moths not included).
    pub fn butterfly_positions(&self) -> impl Iterator<Item = Vec3> + '_ {
        self.flutters.iter().flatten().map(|f| f.pos)
    }

    /// Let go of everything: entities stay (empty), emitters stop.
    pub fn clear(&mut self, world: &mut World) {
        for (_, cell) in self.cells.drain() {
            for id in [cell.midges, cell.fireflies].into_iter().flatten() {
                let _ = world.particles_mut().stop(id);
            }
        }
        self.flutters.clear();
        self.free_flutters.clear();
        self.flocks.clear();
        self.moths.clear();
        self.moth_lamps.clear();
        self.moth_look = 0.0;
        self.moths_on = false;
        if self.built {
            for list in &mut self.places {
                list.clear();
            }
            let _ = self.draw(world);
        }
    }

    fn build(&mut self, world: &mut World) -> EngineResult<()> {
        let spawn = |world: &mut World, mesh: Mesh| -> EngineResult<EntityId> {
            let id = world.spawn_instanced(mesh);
            world.set_casts_shadow(id, false)?;
            // Wings and birds are not ground: feet never stand on them, and
            // their flight every frame must not make feet look again.
            world.set_walkable(id, false);
            world.set_airborne(id, true)?;
            Ok(id)
        };
        let frame_angle = |f: usize| if f == FOLDED { 1.45 } else { beat_angle(f) };
        for look in &BUTTERFLIES {
            let mut ents = Vec::with_capacity(FRAMES);
            for f in 0..FRAMES {
                ents.push(spawn(world, butterfly_mesh(look, frame_angle(f))?)?);
            }
            self.butterfly_ents.push(ents);
        }
        for f in 0..FRAMES {
            // A resting moth lays its wings flat like a roof, not upright.
            let a = if f == FOLDED { 0.25 } else { beat_angle(f) };
            self.moth_ents
                .push(spawn(world, butterfly_mesh(&MOTH, a)?)?);
        }
        for look in &BIRDS {
            let mut ents = Vec::with_capacity(FRAMES);
            for f in 0..FRAMES {
                ents.push(spawn(
                    world,
                    bird_mesh(look, SMALL_WINGS, beat_angle(f), f == FOLDED)?,
                )?);
            }
            self.bird_ents.push(ents);
        }
        for frames in wheel::meshes(beat_angle)? {
            let ents = frames
                .into_iter()
                .map(|m| spawn(world, m))
                .collect::<EngineResult<_>>()?;
            self.bird_ents.push(ents);
        }
        let lists = (BUTTERFLIES.len() + 1 + BIRDS.len() + wheel::KINDS) * FRAMES;
        self.places = vec![Vec::new(); lists];
        self.built = true;
        Ok(())
    }

    /// Keep life going round `scene.focus` for `dt` seconds.
    pub fn update(
        &mut self,
        world: &mut World,
        ground: &dyn CritterGround,
        scene: &CritterScene,
        dt: f32,
    ) -> EngineResult<()> {
        let ground = &Surface(ground);
        if !scene.focus.is_finite() || !dt.is_finite() || dt < 0.0 {
            return Err(EngineError::InvalidValue(
                "critter scene needs a finite focus and dt >= 0".into(),
            ));
        }
        if !self.built {
            self.build(world)?;
        }
        let dt = dt.min(0.1);
        self.time += dt;
        if self.time - self.roofs_since > ROOF_MEMO_S {
            self.roofs.forget();
            self.roofs_since = self.time;
        }
        let daylight = scene.daylight.clamp(0.0, 1.0);
        let day = daylight > 0.45;
        let dark = daylight < 0.3;
        // Day and dark switch whole kinds on and off: deal the cells again.
        if self.was_day != Some(day) || self.was_dark != Some(dark) {
            let had = self.was_day.is_some();
            self.was_day = Some(day);
            self.was_dark = Some(dark);
            if had {
                let keep_flocks = std::mem::take(&mut self.flocks);
                self.clear(world);
                if day {
                    self.flocks = keep_flocks;
                }
            }
        }
        let mut t = crate::platform::time::Instant::now();
        self.cells_round(world, ground, scene.focus, day, dark)?;
        world.step_spans.mark("critters.cells", &mut t);
        self.moths_round(world, ground, scene.focus, dark, dt);
        world.step_spans.mark("critters.moths", &mut t);
        let startles = std::mem::take(&mut self.startles);
        self.step_flutters(world, ground, scene, &startles, dt);
        world.step_spans.mark("critters.flutters", &mut t);
        self.step_flocks(world, ground, scene, &startles, dt);
        world.step_spans.mark("critters.flocks", &mut t);
        self.step_wheels(dt);
        self.fill_places();
        self.fill_wheels(scene.focus);
        let drawn = self.draw(world);
        world.step_spans.mark("critters.draw", &mut t);
        drawn
    }

    fn cells_round(
        &mut self,
        world: &mut World,
        ground: &Surface,
        focus: Vec3,
        day: bool,
        dark: bool,
    ) -> EngineResult<()> {
        let s = self.settings;
        let r = s.radius_m;
        let cm = s.cell_m;
        let (fx, fz) = ((focus.x / cm).floor() as i32, (focus.z / cm).floor() as i32);
        let reach = (r / cm).ceil() as i32 + 1;
        // Let go of cells far behind (a little past the radius, so a step
        // back and forth does not churn them).
        let far = (r + cm * 1.5).powi(2);
        let gone: Vec<(i32, i32)> = self
            .cells
            .iter()
            .filter(|(_, c)| {
                let d = c.spot - focus;
                d.x * d.x + d.z * d.z > far
            })
            .map(|(k, _)| *k)
            .collect();
        for k in gone {
            if let Some(cell) = self.cells.remove(&k) {
                self.drop_cell(world, cell);
            }
        }
        for cz in fz - reach..=fz + reach {
            for cx in fx - reach..=fx + reach {
                if self.cells.contains_key(&(cx, cz)) {
                    continue;
                }
                let centre = Vec3::new((cx as f32 + 0.5) * cm, 0.0, (cz as f32 + 0.5) * cm);
                let d = centre - focus;
                if d.x * d.x + d.z * d.z > r * r {
                    continue;
                }
                let cell = self.deal_cell(world, ground, cx, cz, day, dark)?;
                self.cells.insert((cx, cz), cell);
            }
        }
        // Butterflies near the focus only: deal them as a cell comes within
        // reach, let them go when it falls behind.
        let near = s.butterfly_m;
        let far = (near + cm).powi(2);
        let mut deal = Vec::new();
        let mut drop = Vec::new();
        for (k, c) in &self.cells {
            let d = (c.spot - focus).with_y(0.0).length_squared();
            if day && !c.near && d < near * near {
                deal.push(*k);
            } else if c.near && (d > far || !day) {
                drop.push(*k);
            }
        }
        for k in drop {
            if let Some(c) = self.cells.get_mut(&k) {
                c.near = false;
                for i in std::mem::take(&mut c.flutters) {
                    if let Some(slot) = self.flutters.get_mut(i) {
                        if slot.take().is_some() {
                            self.free_flutters.push(i);
                        }
                    }
                }
            }
        }
        for k in deal {
            self.deal_butterflies(world, ground, k);
        }
        Ok(())
    }

    fn drop_cell(&mut self, world: &mut World, cell: Cell) {
        for i in cell.flutters {
            if let Some(slot) = self.flutters.get_mut(i) {
                if slot.take().is_some() {
                    self.free_flutters.push(i);
                }
            }
        }
        for id in [cell.midges, cell.fireflies].into_iter().flatten() {
            let _ = world.particles_mut().stop(id);
        }
        // A flock on the ground in that cell goes too; one in the air keeps flying.
        let cm = self.settings.cell_m;
        let home = (
            (cell.spot.x / cm).floor() as i32,
            (cell.spot.z / cm).floor() as i32,
        );
        self.flocks
            .retain(|f| !(f.state == FlockState::Ground && f.home == home));
    }

    /// Butterflies round a flower patch of a cell that came near.
    fn deal_butterflies(&mut self, world: &World, ground: &Surface, key: (i32, i32)) {
        let s = self.settings;
        let cm = s.cell_m;
        let Some(cell) = self.cells.get(&key) else {
            return;
        };
        let (spot, habitat, flowers) = (cell.spot, cell.habitat, cell.flowers);
        let mut rng = dice(cell_seed(self.seed, key.0, key.1, 2));
        let amount = s.amount;
        let mut dealt = Vec::new();
        // Butterflies round a flower patch.
        let mean = s.butterflies * flowers * amount;
        let n = (mean + rng.unit() - 0.5).round().max(0.0) as usize;
        let (px, pz) = rng.disc();
        let patch = Vec3::new(spot.x + px * cm * 0.3, 0.0, spot.z + pz * cm * 0.3);
        for _ in 0..n.min(12) {
            let species = if rng.unit() < 0.5 {
                // Habitat favourites first.
                let want_meadow = habitat != Habitat::WoodEdge && habitat != Habitat::Wood;
                let fits: Vec<usize> = (0..BUTTERFLIES.len())
                    .filter(|&i| BUTTERFLIES[i].meadow == want_meadow)
                    .collect();
                fits[(rng.next_u64() % fits.len() as u64) as usize]
            } else {
                (rng.next_u64() % BUTTERFLIES.len() as u64) as usize
            };
            let (dx, dz) = rng.disc();
            let x = patch.x + dx * 3.0;
            let z = patch.z + dz * 3.0;
            let y = ground.height(x, z) + rng.range(0.3, 1.2);
            // A patch that reaches into a house: fewer butterflies, none inside.
            if roofed(world, Vec3::new(x, y, z)) {
                continue;
            }
            let f = Flutter {
                drawn: Drawn::new(rng.unit() * 360.0),
                pos: Vec3::new(x, y, z),
                vel: Vec3::ZERO,
                aim: Vec3::new(x, y, z),
                home: Vec3::new(patch.x, 0.0, patch.z),
                roam: rng.range(2.5, 5.0),
                phase: rng.unit() * std::f32::consts::TAU,
                beat_hz: rng.range(7.0, 10.0),
                species,
                scale: BUTTERFLIES[species].size * rng.range(0.85, 1.2),
                state: if rng.unit() < 0.4 && !ground.wet(x, z) {
                    FlutterState::Rest(rng.unit())
                } else {
                    FlutterState::Fly
                },
                timer: rng.range(1.0, 6.0),
                lamp: None,
            };
            let i = match self.free_flutters.pop() {
                Some(i) => {
                    self.flutters[i] = Some(f);
                    i
                }
                None => {
                    self.flutters.push(Some(f));
                    self.flutters.len() - 1
                }
            };
            dealt.push(i);
        }
        if let Some(cell) = self.cells.get_mut(&key) {
            cell.flutters = dealt;
            cell.near = true;
        }
    }

    fn deal_cell(
        &mut self,
        world: &mut World,
        ground: &Surface,
        cx: i32,
        cz: i32,
        day: bool,
        dark: bool,
    ) -> EngineResult<Cell> {
        let s = self.settings;
        let cm = s.cell_m;
        let mut rng = dice(cell_seed(self.seed, cx, cz, 1));
        let (ox, oz) = rng.disc();
        let spot_x = (cx as f32 + 0.5 + ox * 0.35) * cm;
        let spot_z = (cz as f32 + 0.5 + oz * 0.35) * cm;
        let habitat = ground.habitat(spot_x, spot_z);
        let spot = Vec3::new(spot_x, ground.height(spot_x, spot_z), spot_z);
        let mut cell = Cell {
            flutters: Vec::new(),
            near: false,
            habitat,
            flowers: 0.0,
            midges: None,
            fireflies: None,
            spot,
        };
        let amount = s.amount;
        if amount <= 0.0 || habitat == Habitat::Bare || ground.open_water(spot_x, spot_z, cm * 0.5)
        {
            return Ok(cell);
        }
        // How rich each habitat is for each kind.
        let (flowers, birds, midges, fireflies) = match habitat {
            Habitat::Meadow => (1.0, 1.0, 0.0, 1.0),
            Habitat::WoodEdge => (1.2, 0.9, 1.0, 1.2),
            Habitat::Wood => (0.15, 0.2, 0.7, 0.8),
            Habitat::Water => (0.4, 0.3, 1.0, 1.0),
            Habitat::Town => (0.3, 1.2, 0.0, 0.0),
            Habitat::Bare => (0.0, 0.0, 0.0, 0.0),
        };
        cell.habitat = habitat;
        cell.flowers = flowers;
        if day {
            // A flock pecking in the grass.
            let home = (cx, cz);
            let away = self.flocks.iter().any(|f| f.home == home);
            if !away && rng.unit() < s.flocks * birds * amount.min(1.0) {
                let town = habitat == Habitat::Town;
                let species = if town {
                    0
                } else {
                    (rng.next_u64() % BIRDS.len() as u64) as usize
                };
                let (lo, hi) = s.flock_size;
                let n = lo + (rng.next_u64() % (hi - lo + 1) as u64) as u32;
                let (fx, fz) = rng.disc();
                let centre = Vec3::new(spot.x + fx * cm * 0.25, 0.0, spot.z + fz * cm * 0.25);
                let seed = rng.next_u64();
                let open = |p: Vec3| !roofed(world, p) && !ground.wet(p.x, p.z);
                let at = Vec3::new(
                    centre.x,
                    ground.perch(centre.x, centre.z) + BIRD_EYE_M,
                    centre.z,
                );
                if open(at) {
                    self.flocks
                        .push(make_flock(ground, &open, species, centre, n, home, seed));
                }
            }
            // Midges dancing in the light at an edge or over water.
            if midges > 0.0 && rng.unit() < s.midges * midges * amount.min(1.0) {
                let at = spot + Vec3::new(0.0, rng.range(1.2, 2.2), 0.0);
                let seed = rng.next_u64() as u32;
                let open_air = !roofed(world, at);
                let e = ParticleEmitter::new(at)
                    .with_seed(seed)
                    .with_rate(26.0)
                    .with_lifetime(3.0)
                    .with_shape(ParticleShape::Sphere)
                    .with_spread(Vec3::new(0.7, 0.8, 0.7))
                    .with_velocity_jitter(Vec3::splat(0.25))
                    .with_force(ParticleForce::Vortex {
                        axis: Vec3::Y,
                        strength: 2.2,
                    })
                    .with_turbulence(3.5)
                    .with_drag(0.5)
                    .with_size(0.012)
                    .with_size_variation(0.3)
                    .with_size_over_life(SizeOverLife::FadeInOut)
                    .with_silhouette(ParticleSilhouette::SoftOrb)
                    .with_blend(ParticleBlend::Alpha)
                    .with_lighting(1.0)
                    .with_color(rgb(40, 36, 30))
                    .with_secondary_color(rgb(70, 64, 52))
                    .validate()?;
                if open_air {
                    cell.midges = Some(world.particles_mut().start(e)?);
                }
            }
        }
        if dark && fireflies > 0.0 && s.fireflies > 0.0 {
            // Fireflies low over the grass: short glows at scattered spots.
            let rate = s.fireflies * fireflies * amount;
            let at = spot + Vec3::new(0.0, 0.7, 0.0);
            // They glow all over the cell: none where a house stands in it
            // (the middle and two rings of eight spots round it are tried).
            let housed = (0..17).any(|i| {
                let (dx, dz) = if i == 0 {
                    (0.0, 0.0)
                } else {
                    let a = i as f32 * std::f32::consts::TAU / 8.0;
                    let r = cm * if i > 8 { 0.5 } else { 0.25 };
                    (a.cos() * r, a.sin() * r)
                };
                let (x, z) = (spot.x + dx, spot.z + dz);
                roofed(world, Vec3::new(x, ground.height(x, z) + 0.7, z))
            });

            let e = ParticleEmitter::new(at)
                .with_seed(rng.next_u64() as u32)
                .with_rate(rate)
                .with_lifetime(1.6)
                .with_shape(ParticleShape::Sphere)
                .with_spread(Vec3::new(cm * 0.5, 0.6, cm * 0.5))
                .with_velocity(Vec3::new(0.0, 0.05, 0.0))
                .with_velocity_jitter(Vec3::new(0.25, 0.12, 0.25))
                .with_turbulence(0.6)
                .with_drag(0.3)
                .with_size(0.035)
                .with_size_variation(0.35)
                .with_size_over_life(SizeOverLife::FadeInOut)
                .with_silhouette(ParticleSilhouette::SoftOrb)
                .with_blend(ParticleBlend::Additive)
                .with_color(rgb(214, 255, 90))
                .with_secondary_color(rgb(250, 230, 80))
                .with_emissive_intensity(4.0)
                .validate()?;
            if !housed {
                cell.fireflies = Some(world.particles_mut().start(e)?);
            }
        }
        Ok(cell)
    }

    fn moths_round(&mut self, world: &World, ground: &Surface, focus: Vec3, dark: bool, dt: f32) {
        let n = self.settings.moths_per_lamp as usize;
        let on = dark && n > 0 && self.settings.amount > 0.0;
        // Which lamps have moths is looked at twice a second (a ray per
        // lamp near the focus), and at once when night falls or ends.
        self.moth_look -= dt;
        if on == self.moths_on && self.moth_look > 0.0 {
            return;
        }
        self.moths_on = on;
        self.moth_look = 0.5;
        let r2 = self.settings.radius_m.powi(2);
        let mut lamps: Vec<Vec3> = if on {
            world
                .lamps()
                .filter(|(_, l, _)| l.intensity > 0.0)
                .map(|(_, l, _)| l.position)
                .filter(|p| (*p - focus).length_squared() < r2)
                .collect()
        } else {
            Vec::new()
        };
        lamps.sort_by(|a, b| {
            (*a - focus)
                .length_squared()
                .total_cmp(&(*b - focus).length_squared())
        });
        // The nearest twelve under the open sky: a lamp in a room, a hall, a
        // cave or under water draws none.
        let mut open = Vec::with_capacity(12);
        for lamp in lamps {
            if open.len() == 12 {
                break;
            }
            if !ground.drowned(lamp) && !roofed(world, lamp) {
                open.push(lamp);
            }
        }
        let lamps = open;
        // Keep moths whose lamp is still near; add moths at new lamps.
        self.moths.retain(|m| {
            m.lamp
                .is_some_and(|l| lamps.iter().any(|p| p.distance_squared(l) < 0.01))
        });
        for lamp in &lamps {
            if self
                .moth_lamps
                .iter()
                .any(|p| p.distance_squared(*lamp) < 0.01)
                && self
                    .moths
                    .iter()
                    .any(|m| m.lamp.is_some_and(|l| l.distance_squared(*lamp) < 0.01))
            {
                continue;
            }
            let count = (n as f32 * self.settings.amount).round() as usize;
            for _ in 0..count {
                let rng = &mut self.rng;
                let d = Vec3::new(
                    rng.range(-1.0, 1.0),
                    rng.range(-0.6, 0.6),
                    rng.range(-1.0, 1.0),
                );
                self.moths.push(Flutter {
                    drawn: Drawn::new(rng.unit() * 360.0),
                    pos: *lamp + d * 0.6,
                    vel: Vec3::ZERO,
                    aim: *lamp,
                    home: *lamp,
                    roam: rng.range(0.3, 0.9),
                    phase: rng.unit() * std::f32::consts::TAU,
                    beat_hz: rng.range(14.0, 20.0),
                    species: 0,
                    scale: MOTH.size * rng.range(1.0, 1.5),
                    state: FlutterState::Fly,
                    timer: rng.range(0.2, 1.0),
                    lamp: Some(*lamp),
                });
            }
        }
        self.moth_lamps = lamps;
    }

    fn step_flutters(
        &mut self,
        world: &World,
        ground: &Surface,
        scene: &CritterScene,
        startles: &[(Vec3, f32)],
        dt: f32,
    ) {
        let shy = self.settings.shy_m;
        let mut rng = self.rng;
        let roofs = &self.roofs;
        let scared_at = |p: Vec3| -> Option<Vec3> {
            for m in scene.movers {
                if (*m - p).length_squared() < shy * shy {
                    return Some(*m);
                }
            }
            for (at, r) in startles {
                if (*at - p).length_squared() < r * r {
                    return Some(*at);
                }
            }
            None
        };
        let step = |f: &mut Flutter, rng: &mut Rng| {
            let threat = scared_at(f.pos);
            let was = f.pos;
            match f.state {
                FlutterState::Rest(open) => {
                    f.timer -= dt;
                    // Wings open slowly in the sun, then close.
                    f.state = FlutterState::Rest((open + dt * 0.4) % 1.0);
                    if f.timer <= 0.0 || threat.is_some() {
                        f.state = FlutterState::Fly;
                        f.timer = rng.range(3.0, 9.0);
                        f.vel = Vec3::new(rng.range(-0.5, 0.5), 1.2, rng.range(-0.5, 0.5));
                    }
                }
                FlutterState::Fly => {
                    f.timer -= dt;
                    if (f.aim - f.pos).length_squared() < 0.09 || rng.unit() < dt * 0.8 {
                        let (dx, dz) = rng.disc();
                        let x = f.home.x + dx * f.roam;
                        let z = f.home.z + dz * f.roam;
                        let (lo, hi) = if f.lamp.is_some() {
                            (-0.5, 0.5)
                        } else {
                            (0.25, 1.6)
                        };
                        let base = if let Some(l) = f.lamp {
                            l.y
                        } else {
                            ground.height(x, z)
                        };
                        let aim = Vec3::new(x, base + rng.range(lo, hi), z);
                        // A butterfly keeps its old aim rather than fly in
                        // under a roof (a moth stays by its lamp anyway).
                        if f.lamp.is_some() || !roofs.roofed(world, aim) {
                            f.aim = aim;
                        }
                    }
                    let mut want = (f.aim - f.pos).normalize_or_zero()
                        * if f.lamp.is_some() { 1.6 } else { 1.2 };
                    if let Some(th) = threat {
                        let away = (f.pos - th).with_y(0.0).normalize_or_zero();
                        want = away * 2.6 + Vec3::Y * 1.0;
                        f.timer = f.timer.max(2.0);
                    }
                    // Erratic: jitter every frame, a bob with each beat.
                    let jitter = Vec3::new(
                        rng.range(-1.0, 1.0),
                        rng.range(-1.0, 1.0),
                        rng.range(-1.0, 1.0),
                    );
                    f.vel += (want - f.vel) * (dt * 2.5).min(1.0)
                        + jitter * dt * if f.lamp.is_some() { 9.0 } else { 5.0 };
                    f.pos += f.vel * dt;
                    f.pos.y += (f.phase).sin() * 0.25 * dt;
                    // A butterfly turns back at an eave or a wall, whatever
                    // it was after or fleeing from.
                    if f.lamp.is_none() && roofs.roofed(world, f.pos) {
                        f.pos = was;
                        f.vel = Vec3::new(-f.vel.x, f.vel.y, -f.vel.z);
                        f.aim = was + f.vel.with_y(0.0).normalize_or_zero() * 2.0;
                    }
                    if f.lamp.is_none() {
                        let g = ground.height(f.pos.x, f.pos.z);
                        let top = g + ground.cover(f.pos.x, f.pos.z) + 0.1;
                        if f.pos.y < top {
                            f.pos.y = top;
                            f.vel.y = f.vel.y.abs();
                        }
                        // Settle on a flower now and then (not while scared).
                        let settles = f.timer <= 0.0 && threat.is_none() && f.pos.y < g + 0.9;
                        if settles && !ground.wet(f.pos.x, f.pos.z) {
                            f.state = FlutterState::Rest(0.0);
                            f.pos.y = g + ground.cover(f.pos.x, f.pos.z) + rng.range(0.02, 0.2);
                            f.vel = Vec3::ZERO;
                            f.timer = rng.range(2.0, 8.0);
                        }
                    }
                }
            }
            f.phase = (f.phase + f.beat_hz * std::f32::consts::TAU * dt) % std::f32::consts::TAU;
            f.drawn.follow(was, f.pos, f.vel, false, dt);
            let flies = f.state == FlutterState::Fly;
            let ahead = f.vel.with_y(0.0);
            let yaw = if ahead.length_squared() > 0.01 {
                flat::yaw_of(ahead)
            } else {
                f.drawn.yaw
            };
            f.drawn.turn(yaw, if flies { -8.0 } else { 0.0 }, dt);
        };
        for f in self.flutters.iter_mut().flatten() {
            step(f, &mut rng);
        }
        for f in &mut self.moths {
            step(f, &mut rng);
        }
        self.rng = rng;
    }

    fn step_flocks(
        &mut self,
        world: &World,
        ground: &Surface,
        scene: &CritterScene,
        startles: &[(Vec3, f32)],
        dt: f32,
    ) {
        let s = self.settings;
        let keep = (s.radius_m * 1.6).powi(2);
        let focus = scene.focus;
        let mut takeoffs = 0;
        let roofs = &self.roofs;
        for flock in &mut self.flocks {
            let mut threat: Option<Vec3> = None;
            // The first bird down can sound the alarm while the others are
            // still landing. Birds waiting to lift already have a destination.
            if flock.birds.iter().any(Bird::can_startle) {
                for m in scene.movers {
                    if (m.with_y(0.0) - flock.centre.with_y(0.0)).length() < s.startle_m {
                        threat = Some(*m);
                    }
                }
                for (at, r) in startles {
                    if (*at - flock.centre).with_y(0.0).length() < *r {
                        threat = Some(*at);
                    }
                }
            }
            if flock.state == FlockState::Ground {
                flock.restless -= dt;
                if threat.is_none() && flock.restless <= 0.0 {
                    // Moves on by itself: as if startled from a random side.
                    let a = flock.rng.unit() * std::f32::consts::TAU;
                    threat = Some(flock.centre + Vec3::new(a.cos(), 0.0, a.sin()) * 5.0);
                }
            }
            if let Some(th) = threat {
                // Away from the threat, ±40°, 40 to 100 m off, onto living ground.
                let away = (flock.centre - th).with_y(0.0).normalize_or(Vec3::X);
                let mut target = None;
                for _ in 0..6 {
                    let turn = flock.rng.range(-0.7, 0.7);
                    let dir = Vec3::new(
                        away.x * turn.cos() - away.z * turn.sin(),
                        0.0,
                        away.x * turn.sin() + away.z * turn.cos(),
                    );
                    let d = flock.rng.range(40.0, 100.0);
                    let p = flock.centre + dir * d;
                    let h = ground.habitat(p.x, p.z);
                    let at = Vec3::new(p.x, ground.perch(p.x, p.z), p.z);
                    if matches!(h, Habitat::Meadow | Habitat::Town)
                        && !ground.wet(p.x, p.z)
                        && !roofs.roofed(world, at + Vec3::Y * BIRD_EYE_M)
                    {
                        target = Some(at);
                        break;
                    }
                }
                // Nowhere to land: fly far off and away.
                let target = target.unwrap_or_else(|| flock.centre + away * 220.0);
                flock.target = target;
                flock.state = FlockState::Flying;
                takeoffs += 1;
                // Birds still in the air turn towards the new target in flight.
                for b in flock.birds.iter_mut().filter(|b| b.can_startle()) {
                    // The nearest birds go first.
                    let d = (b.pos - th).length();
                    b.state =
                        BirdState::Lifting(flock.rng.range(0.0, 0.25) + (d - 2.0).max(0.0) * 0.02);
                }
            }
            // The flock's centre: mean of its birds.
            let n = flock.birds.len().max(1) as f32;
            let centre = flock.birds.iter().map(|b| b.pos).sum::<Vec3>() / n;
            let avg_vel = flock.birds.iter().map(|b| b.vel).sum::<Vec3>() / n;
            flock.centre = centre;
            let snapshot: Vec<Vec3> = flock.birds.iter().map(|b| b.pos).collect();
            let target = flock.target;
            let mut landed = 0;
            for (i, b) in flock.birds.iter_mut().enumerate() {
                let rng = &mut flock.rng;
                let was = b.pos;
                match b.state {
                    BirdState::Ground => {
                        landed += 1;
                        b.hop -= dt;
                        b.peck = (b.peck - dt * 3.0).max(0.0);
                        if b.hop <= 0.0 {
                            // Hop a little, mostly towards the flock.
                            let to = (flock.centre - b.pos).with_y(0.0);
                            let (dx, dz) = rng.disc();
                            let step = Vec3::new(dx, 0.0, dz) * 0.22
                                + to.normalize_or_zero() * (to.length() * 0.06).min(0.15);
                            let mut to = b.pos + step;
                            to.y = ground.perch(to.x, to.z);
                            // Not through a doorway or a wall into a house, nor
                            // into the water.
                            if !roofs.roofed(world, to + Vec3::Y * BIRD_EYE_M)
                                && !ground.wet(to.x, to.z)
                            {
                                b.pos = to;
                                if step.length_squared() > 1e-6 {
                                    b.yaw = flat::yaw_of(step);
                                }
                            }
                            b.hop = rng.range(0.3, 1.8);
                            if rng.unit() < 0.5 {
                                b.peck = 1.0;
                            }
                        }
                        b.pitch = b.peck * 35.0;
                    }
                    BirdState::Lifting(wait) => {
                        let w = wait - dt;
                        if w <= 0.0 {
                            b.state = BirdState::Flying;
                            let away = (target - b.pos).with_y(0.0).normalize_or_zero();
                            b.vel = away * rng.range(2.5, 4.0) + Vec3::Y * rng.range(2.5, 3.8);
                            b.bound = rng.range(0.4, 0.7);
                        } else {
                            b.state = BirdState::Lifting(w);
                        }
                    }
                    BirdState::Flying | BirdState::Landing => {
                        let to = target - b.pos;
                        let flat = to.with_y(0.0);
                        let dist = flat.length();
                        let g = ground.perch(b.pos.x, b.pos.z);
                        let landing = dist < 7.0 && target.y > -1.0e4;
                        b.state = if landing {
                            BirdState::Landing
                        } else {
                            BirdState::Flying
                        };
                        // Up to 4 to 9 m over open ground, over the canopy
                        // above trees, and down near the end.
                        let over = match ground.habitat(b.pos.x, b.pos.z) {
                            // Over the canopy, and over a town's roofs.
                            Habitat::Wood | Habitat::WoodEdge | Habitat::Town => 16.0,
                            _ => 8.0,
                        };
                        let cruise = g + (dist * 0.2).clamp(1.0, over);
                        let speed = if landing {
                            (dist * 0.8).clamp(1.2, 4.0)
                        } else {
                            8.5
                        };
                        let mut want = flat.normalize_or_zero() * speed;
                        // Flocking: keep apart, keep together, fly alike.
                        let mut push = Vec3::ZERO;
                        for (j, p) in snapshot.iter().enumerate() {
                            if j != i {
                                let d = b.pos - *p;
                                let l2 = d.length_squared();
                                if l2 < 0.6 * 0.6 && l2 > 1e-6 {
                                    push += d / l2.sqrt() * (0.6 - l2.sqrt());
                                }
                            }
                        }
                        want += push * 6.0 + (centre - b.pos) * 0.3 + (avg_vel - b.vel) * 0.2;
                        // On descent, steer apart horizontally but settle onto
                        // the local perch. A neighbour below can otherwise hold
                        // the last bird up indefinitely.
                        if landing {
                            want.y = (g + 0.1 - b.pos.y) * 1.2;
                        } else {
                            want.y += (cruise - b.pos.y) * 1.2;
                        }
                        // Bounding flight: bursts of beats, then a short dip with wings shut.
                        b.bound -= dt;
                        if b.bound < -0.22 {
                            b.bound = rng.range(0.3, 0.6);
                        }
                        if b.bound < 0.0 && !landing {
                            want.y -= 2.2;
                        }
                        b.vel += (want - b.vel) * (dt * 2.2).min(1.0);
                        b.pos += b.vel * dt;
                        // A step can cross the edge of a crop or a bank.
                        let touchdown = landing && dist < 1.5;
                        let g = if touchdown {
                            ground.perch(b.pos.x, b.pos.z)
                        } else {
                            g
                        };
                        if b.pos.y < g + 0.05 {
                            b.pos.y = g + 0.05;
                            b.vel.y = b.vel.y.max(0.0);
                        }
                        let hv = b.vel.with_y(0.0);
                        if hv.length_squared() > 0.01 {
                            b.yaw = flat::yaw_of(hv);
                        }
                        b.pitch = (-b.vel.y)
                            .atan2(hv.length().max(0.5))
                            .to_degrees()
                            .clamp(-40.0, 40.0);
                        if touchdown && b.pos.y - g < 0.25 {
                            b.state = BirdState::Ground;
                            b.pos.y = g;
                            b.vel = Vec3::ZERO;
                            b.pitch = 0.0;
                            b.hop = rng.range(0.3, 1.5);
                        }
                    }
                }
                let hz = match b.state {
                    BirdState::Landing => 16.0,
                    _ => 13.0,
                };
                b.phase = (b.phase + hz * std::f32::consts::TAU * dt) % std::f32::consts::TAU;
                let hops = b.state == BirdState::Ground && b.vel == Vec3::ZERO;
                b.drawn.follow(was, b.pos, b.vel, hops, dt);
                b.drawn.turn(b.yaw, b.pitch, dt);
            }
            if flock.state == FlockState::Flying && landed == flock.birds.len() {
                flock.state = FlockState::Ground;
                flock.restless = flock.rng.range(40.0, 160.0);
                flock.centre = target;
                // It lives where it landed now: let go with that cell.
                flock.home = (
                    (target.x / s.cell_m).floor() as i32,
                    (target.z / s.cell_m).floor() as i32,
                );
            }
        }
        self.takeoffs += takeoffs;
        // Flocks that flew out of reach are gone.
        self.flocks.retain(|f| {
            let d = (f.centre - focus).with_y(0.0).length_squared();
            d < keep
        });
    }

    fn fill_places(&mut self) {
        for list in &mut self.places {
            list.clear();
        }
        let nb = BUTTERFLIES.len();
        let flutter_place = |f: &Flutter| -> (usize, Place) {
            let frame = match f.state {
                FlutterState::Rest(open) => {
                    // Wings mostly shut, opening flat now and then.
                    let o = (open * std::f32::consts::TAU).sin();
                    if o > 0.6 {
                        1
                    } else {
                        FOLDED
                    }
                }
                FlutterState::Fly => frame_for(0.2 + 0.95 * f.phase.sin()),
            };
            let at = f.drawn.at(f.pos);
            let place = Place::new(at.x, at.y, at.z)
                .with_yaw_deg(f.drawn.yaw)
                .with_pitch_deg(f.drawn.pitch)
                .with_scale(f.scale * BUTTERFLY_SCALE);
            (frame, place)
        };
        for f in self.flutters.iter().flatten() {
            let (frame, place) = flutter_place(f);
            self.places[f.species * FRAMES + frame].push(place);
        }
        for f in &self.moths {
            let (frame, place) = flutter_place(f);
            self.places[nb * FRAMES + frame].push(place);
        }
        let birds0 = (nb + 1) * FRAMES;
        for flock in &self.flocks {
            for b in &flock.birds {
                let frame = match b.state {
                    BirdState::Ground | BirdState::Lifting(_) => FOLDED,
                    BirdState::Landing => frame_for(0.3 + 0.8 * b.phase.sin()),
                    BirdState::Flying => {
                        if b.bound < 0.0 {
                            FOLDED
                        } else {
                            frame_for(0.15 + 0.95 * b.phase.sin())
                        }
                    }
                };
                let at = b.drawn.at(b.pos);
                let place = Place::new(at.x, at.y, at.z)
                    .with_yaw_deg(b.drawn.yaw)
                    .with_pitch_deg(b.drawn.pitch)
                    .with_scale(BIRD_SCALE)
                    .with_tint(b.tint);
                self.places[birds0 + flock.species * FRAMES + frame].push(place);
            }
        }
    }

    fn draw(&mut self, world: &mut World) -> EngineResult<()> {
        let ents = self
            .butterfly_ents
            .iter()
            .flatten()
            .chain(self.moth_ents.iter())
            .chain(self.bird_ents.iter().flatten());
        for (id, places) in ents.zip(&self.places) {
            world.set_instances(*id, places)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Flat(Habitat);
    impl CritterGround for Flat {
        fn height(&self, _x: f32, _z: f32) -> f32 {
            0.0
        }
        fn habitat(&self, _x: f32, _z: f32) -> Habitat {
            self.0
        }
    }

    #[test]
    fn settings_reject_nonsense() {
        let bad = CritterSettings {
            flocks: 2.0,
            ..Default::default()
        };
        assert!(bad.validate().is_err());
        assert!(CritterSettings::default().validate().is_ok());
    }

    #[test]
    #[ignore = "full"]
    fn meshes_build() {
        for look in &BUTTERFLIES {
            for f in 0..FRAMES {
                let m = butterfly_mesh(look, beat_angle(f)).unwrap();
                assert!(m.face_count() > 20);
            }
        }
        for look in &BIRDS {
            for f in 0..FRAMES {
                let m = bird_mesh(look, SMALL_WINGS, beat_angle(f), f == FOLDED).unwrap();
                assert!(m.face_count() > 40);
            }
        }
    }

    #[test]
    fn frames_pick_nearest_angle() {
        assert_eq!(frame_for(1.2), 0);
        assert_eq!(frame_for(0.0), 2);
        assert_eq!(frame_for(-1.0), 4);
    }

    /// A hall with no walls: a slab 60 m square, 4 m up, over the origin.
    fn under_slab(p: Vec3) -> bool {
        p.x.abs() < 30.0 && p.z.abs() < 30.0 && p.y < 4.0
    }

    fn world_with_a_hall() -> World {
        let mut world = World::new();
        world
            .add_collider_box(Place::new(0.0, 4.0, 0.0), Vec3::new(30.0, 0.1, 30.0))
            .unwrap();
        // Rays see new solids after a physics step, and a step needs a body.
        let post = world.spawn(
            crate::mesh::Shape::box_at((0.0, 0.0, 0.0), (0.2, 1.0, 0.2), rgb(90, 90, 90)).unwrap(),
        );
        world
            .set_place(post, Place::new(500.0, 0.5, 500.0))
            .unwrap();
        world.add_body(post, crate::physics::Body::fixed()).unwrap();
        world.tick_physics(1.0 / 60.0);
        assert!(world.roof_over((0.0, 1.0, 0.0), ROOF_M));
        world
    }

    #[test]
    #[ignore = "full"]
    fn nothing_lives_under_a_roof_by_day() {
        let mut world = world_with_a_hall();
        let settings = CritterSettings {
            flocks: 1.0,
            butterflies: 6.0,
            butterfly_m: 60.0,
            midges: 1.0,
            ..Default::default()
        };
        let mut c = Critters::new(settings, 11).unwrap();
        // A wood edge: butterflies, flocks and midges all live there.
        let ground = Flat(Habitat::WoodEdge);
        let scene = CritterScene {
            focus: Vec3::ZERO,
            daylight: 1.0,
            movers: &[],
        };
        let (mut butterflies, mut birds) = (0, 0);
        for _ in 0..60 * 40 {
            c.update(&mut world, &ground, &scene, 1.0 / 60.0).unwrap();
            for p in c.butterfly_positions() {
                assert!(!under_slab(p), "a butterfly under the roof at {p}");
            }
            butterflies = butterflies.max(c.stats().butterflies);
            for f in &c.flocks {
                for b in f.birds.iter().filter(|b| b.state == BirdState::Ground) {
                    assert!(!under_slab(b.pos), "a bird under the roof at {}", b.pos);
                    birds += 1;
                }
            }
        }
        assert!(
            butterflies > 10 && birds > 0,
            "{butterflies} butterflies, {birds} bird frames"
        );
        for cell in c.cells.values() {
            let inside = cell.spot.x.abs() < 28.0 && cell.spot.z.abs() < 28.0;
            assert!(
                !(inside && cell.midges.is_some()),
                "midges under the roof at {}",
                cell.spot
            );
        }
        assert!(
            c.cells.values().any(|c| c.midges.is_some()),
            "midges outside it"
        );
    }

    #[test]
    #[ignore = "full"]
    fn indoor_lamps_draw_no_moths_and_no_fireflies_glow_in_the_hall() {
        use crate::lamps::Lamp;
        let mut world = world_with_a_hall();
        let indoors = Vec3::new(3.0, 2.0, -4.0);
        let outdoors = Vec3::new(40.0, 2.5, 5.0);
        world.add_lamp(Lamp::fire(indoors)).unwrap();
        world.add_lamp(Lamp::fire(outdoors)).unwrap();
        let mut c = Critters::new(CritterSettings::default(), 5).unwrap();
        let ground = Flat(Habitat::Meadow);
        let night = CritterScene {
            focus: Vec3::ZERO,
            daylight: 0.0,
            movers: &[],
        };
        for _ in 0..120 {
            c.update(&mut world, &ground, &night, 1.0 / 60.0).unwrap();
            assert_eq!(c.stats().butterflies, 0, "butterflies fly by day only");
        }
        assert_eq!(c.stats().moths, 6, "one lamp's moths");
        for m in &c.moths {
            assert_eq!(m.lamp, Some(outdoors));
        }
        for cell in c.cells.values() {
            // Fireflies glow 11 m round a cell's spot: none where the hall
            // reaches well into that.
            let (dx, dz) = (
                (cell.spot.x.abs() - 30.0).max(0.0),
                (cell.spot.z.abs() - 30.0).max(0.0),
            );
            let touches = dx.hypot(dz) < 9.5;
            assert!(
                !(touches && cell.fireflies.is_some()),
                "fireflies in the hall at {}",
                cell.spot
            );
        }
        assert!(
            c.cells.values().any(|c| c.fireflies.is_some()),
            "fireflies outside it"
        );
        // Day comes: the moths go.
        let day = CritterScene {
            daylight: 1.0,
            ..night
        };
        c.update(&mut world, &ground, &day, 1.0 / 60.0).unwrap();
        assert_eq!(c.stats().moths, 0);
    }

    fn landing_pair() -> Critters {
        let mut c = Critters::new(CritterSettings::default(), 7).unwrap();
        c.add_flock(&Flat(Habitat::Meadow), Vec3::ZERO, Songbird::Sparrow, 2)
            .unwrap();
        let flock = &mut c.flocks[0];
        flock.state = FlockState::Flying;
        flock.birds[0].pos = Vec3::ZERO;
        flock.birds[0].hop = 3.0;
        flock.birds[1].state = BirdState::Landing;
        flock.birds[1].pos = Vec3::Y * 0.5;
        c
    }

    #[test]
    fn first_bird_down_can_flush_the_flock_once() {
        let world = World::new();
        let ground = Flat(Habitat::Meadow);
        let near = [Vec3::X * 2.0];
        for loud in [false, true] {
            let mut c = landing_pair();
            let far = [Vec3::X * c.settings.startle_m];
            let mut scene = CritterScene {
                focus: Vec3::ZERO,
                daylight: 1.0,
                movers: &far,
            };
            let rest = c.flocks[0].restless;
            c.step_flocks(&world, &Surface(&ground), &scene, &[], 0.05);
            assert_eq!(c.stats().takeoffs, 0);
            assert_eq!(c.flocks[0].restless, rest);

            let noise = [(near[0], 3.0)];
            let alarms = if loud {
                &noise[..]
            } else {
                scene.movers = &near;
                &[]
            };
            c.step_flocks(&world, &Surface(&ground), &scene, alarms, 0.05);
            assert_eq!(c.stats().takeoffs, 1);
            // The airborne bird keeps flying without another takeoff delay.
            assert_eq!(c.flocks[0].birds[1].state, BirdState::Flying);
            let target = c.flocks[0].target;
            for _ in 0..10 {
                c.step_flocks(&world, &Surface(&ground), &scene, alarms, 0.05);
            }
            assert_eq!(c.stats().takeoffs, 1);
            assert_eq!(c.flocks[0].target, target);
            assert!(c.bird_positions().all(|p| p.y > 0.1));
        }
    }

    #[test]
    fn the_last_bird_settles_at_local_ground_height() {
        let world = World::new();
        let quiet = CritterScene {
            focus: Vec3::ZERO,
            daylight: 1.0,
            movers: &[],
        };
        for target_y in [0.0, 0.4] {
            let mut c = landing_pair();
            // The selected target may be higher than the ground at touchdown.
            c.flocks[0].target.y = target_y;
            for _ in 0..40 {
                c.step_flocks(&world, &Surface(&Flat(Habitat::Meadow)), &quiet, &[], 0.05);
            }
            assert_eq!(c.flocks[0].state, FlockState::Ground);
            assert_eq!(c.stats().birds_on_ground, 2);
            assert!(c.bird_positions().all(|p| p.y == 0.0));
        }
    }

    #[test]
    fn touchdown_uses_the_perch_after_crossing_a_bank() {
        struct Bank;
        impl CritterGround for Bank {
            fn height(&self, x: f32, _z: f32) -> f32 {
                if x < 0.0 {
                    0.0
                } else {
                    0.15
                }
            }
            fn habitat(&self, _x: f32, _z: f32) -> Habitat {
                Habitat::Meadow
            }
        }

        let mut c = landing_pair();
        let birds = &mut c.flocks[0].birds;
        birds[0].pos.y = 0.15;
        birds[1].pos = Vec3::new(-0.01, 0.2, 0.0);
        birds[1].vel = Vec3::X;
        let quiet = CritterScene {
            focus: Vec3::ZERO,
            daylight: 1.0,
            movers: &[],
        };
        c.step_flocks(&World::new(), &Surface(&Bank), &quiet, &[], 0.05);
        let b = c.flocks[0].birds[1];
        assert!(b.pos.x > 0.0);
        assert_eq!(b.state, BirdState::Ground);
        assert_eq!(b.pos.y, Bank.perch(b.pos.x, b.pos.z));
    }

    /// Three minutes in a meadow with somebody walking about: a flock hops,
    /// pecks, lifts off and lands, butterflies settle and fly up, and
    /// nobody's eye sees one of them somewhere else in the next frame.
    #[test]
    #[ignore = "full"]
    fn no_small_animal_jumps_or_spins() {
        use crate::jitter::{Fault, Track};
        let mut world = World::new();
        let mut c = Critters::new(CritterSettings::default(), 7).unwrap();
        let ground = Flat(Habitat::Meadow);
        c.add_flock(&ground, Vec3::ZERO, Songbird::Sparrow, 9)
            .unwrap();
        // By flock and bird, or a butterfly's home: how each is followed.
        let mut tracks: HashMap<(u32, u32), Track> = HashMap::default();
        let mut wrong = vec![];
        let dt = 1.0 / 60.0;
        for i in 0..60 * 180 {
            let t = i as f32 * dt;
            let who = Vec3::new((t * 0.05).sin() * 40.0, 0.0, (t * 0.08).cos() * 40.0);
            let scene = CritterScene {
                focus: who,
                daylight: 1.0,
                movers: &[who],
            };
            let flocks = c.flocks.len();
            c.update(&mut world, &ground, &scene, dt).unwrap();
            if c.flocks.len() != flocks {
                tracks.clear();
            }
            let before = std::mem::take(&mut tracks);
            let birds = (c.flocks.iter().enumerate())
                .flat_map(|(k, f)| (0u32..).zip(&f.birds).map(move |(j, b)| ((k as u32, j), b)))
                .map(|(key, b)| (key, b.drawn, b.pos));
            let flutters = (c.flutters.iter().flatten())
                .map(|f| ((f.home.x.to_bits(), f.scale.to_bits()), f.drawn, f.pos));
            for (key, drawn, pos) in birds.chain(flutters) {
                // One whose cell was left and dealt again is another.
                let track = before.get(&key).cloned();
                let track = tracks
                    .entry(key)
                    .or_insert(track.unwrap_or_else(|| Track::new(0.15)));
                let had: u32 = track.finds().iter().map(|f| f.times).sum();
                track.step(drawn.at(pos), drawn.yaw, dt);
                // A butterfly goes to and fro; that is how it flies.
                let new =
                    (track.finds().iter()).filter(|f| matches!(f.fault, Fault::Jump | Fault::Spin));
                if track.finds().iter().map(|f| f.times).sum::<u32>() > had {
                    wrong.extend(new.map(|f| format!("{key:?} at {t:.2}: {f:?}")));
                }
            }
        }
        assert!(tracks.len() > 20 && c.stats().takeoffs > 0);
        assert!(
            wrong.is_empty(),
            "{}: {:#?}",
            wrong.len(),
            &wrong[..wrong.len().min(12)]
        );
    }

    #[test]
    #[ignore = "full"]
    fn flock_lifts_off_and_lands_elsewhere() {
        let mut world = World::new();
        let settings = CritterSettings {
            flocks: 1.0,
            butterflies: 0.0,
            midges: 0.0,
            ..Default::default()
        };
        let mut c = Critters::new(settings, 7).unwrap();
        let ground = Flat(Habitat::Meadow);
        let quiet = CritterScene {
            focus: Vec3::ZERO,
            daylight: 1.0,
            movers: &[],
        };
        c.update(&mut world, &ground, &quiet, 0.016).unwrap();
        let s = c.stats();
        assert!(s.flocks > 0 && s.birds_on_ground > 0, "{s:?}");
        // Walk into the first flock.
        let at = c.flocks[0].centre;
        let movers = [at + Vec3::new(2.0, 0.0, 0.0)];
        let scene = CritterScene {
            focus: Vec3::ZERO,
            daylight: 1.0,
            movers: &movers,
        };
        c.update(&mut world, &ground, &scene, 0.016).unwrap();
        assert!(c.stats().takeoffs >= 1);
        let mut flew = false;
        for _ in 0..60 * 30 {
            c.update(&mut world, &ground, &quiet, 1.0 / 60.0).unwrap();
            flew |= c.stats().birds_flying > 0;
        }
        assert!(flew);
        assert_eq!(c.stats().birds_flying, 0, "all landed again");
    }

    /// A shore along x = 0: meadow to the east, a sea bed falling away west.
    struct Shore;

    impl CritterGround for Shore {
        fn height(&self, x: f32, _z: f32) -> f32 {
            (x * 0.2).clamp(-9.0, 2.0)
        }
        fn habitat(&self, x: f32, z: f32) -> Habitat {
            if self.height(x, z) < 0.0 {
                Habitat::Water
            } else {
                Habitat::Meadow
            }
        }
        fn water(&self, _x: f32, _z: f32) -> Option<f32> {
            Some(0.0)
        }
    }

    #[test]
    #[ignore = "full"]
    fn nothing_small_lives_under_water() {
        use crate::lamps::Lamp;
        let mut world = World::new();
        world.add_lamp(Lamp::fire((-20.0, -2.0, 0.0))).unwrap();
        world.add_lamp(Lamp::fire((6.0, 3.0, 0.0))).unwrap();
        let settings = CritterSettings {
            flocks: 1.0,
            ..CritterSettings::default()
        };
        let mut c = Critters::new(settings, 5).unwrap();
        let (mut glows, mut flies, mut pecks) = (0, 0, 0);
        for daylight in [0.0, 1.0] {
            for i in 0..600 {
                let scene = CritterScene {
                    focus: Vec3::new(-10.0 + i as f32 * 0.03, 0.0, 0.0),
                    daylight,
                    movers: &[],
                };
                c.update(&mut world, &Shore, &scene, 1.0 / 30.0).unwrap();
                for m in &c.moths {
                    assert!(m.lamp.unwrap().y > 0.0, "a moth at a drowned lamp");
                }
                for f in c.flutters.iter().flatten() {
                    assert!(f.pos.y > 0.0, "a butterfly at {}", f.pos);
                    flies += 1;
                }
                for b in c.flocks.iter().flat_map(|f| &f.birds) {
                    assert!(b.pos.y > 0.0, "a bird at {}", b.pos);
                    let stands = matches!(b.state, BirdState::Ground);
                    assert!(!stands || b.pos.x > 0.0, "a bird on the water at {}", b.pos);
                    pecks += stands as usize;
                }
                for cell in c.cells.values() {
                    let lives = cell.fireflies.is_some() || cell.midges.is_some();
                    glows += cell.fireflies.is_some() as usize;
                    assert!(
                        !lives || cell.spot.y >= 0.0,
                        "a swarm in the sea at {}",
                        cell.spot
                    );
                    assert!(
                        !lives || cell.spot.x > -16.0,
                        "a swarm out at sea at {}",
                        cell.spot
                    );
                }
            }
        }
        assert!(
            glows > 0 && flies > 0 && pecks > 0,
            "{glows} glows, {flies} flies, {pecks} pecks"
        );
    }
}
