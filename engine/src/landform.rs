//! Landforms that a plain heightmap does not make: flat-topped mesas and
//! buttes with sheer cliff sides and talus aprons at their feet, in tiers.
//!
//! Noise heightmaps give rolling hills. Desert and canyon country reads by
//! its *profile* instead: a level top, a cliff that falls a few tens of
//! metres in a few metres, and below it a concave apron of fallen rock that
//! runs out into the flats. [`Mesas`] gives that profile anywhere: it finds
//! the edge of a noise "mass" field, measures the distance to it in metres
//! (the field divided by its slope), and shapes the height by that distance,
//! so the cliffs keep the same width however the noise wanders.
//!
//! It is pure maths (no GPU): call it from a
//! [`crate::stream::WorldGenerator::height`] and add the rise to the
//! ground. The [`MesaSample`] also says how much of a point is cliff,
//! talus or top, for painting (a layered cliff set with
//! [`crate::ground_paint::GroundLayers::with_strata`], rubble on the talus)
//! and for scattering fallen blocks.
//!
//! ```
//! use engine::landform::Mesas;
//! let mesas = Mesas::new(7).scale(320.0).cover(0.3).height(40.0).tiers(2);
//! let s = mesas.sample(120.0, -40.0);
//! assert!(s.rise >= 0.0 && s.rise <= mesas.total_height());
//! ```
//!
//! A game keeps mesas off its roads, towns and lakes by lowering the mass
//! there ([`Mesas::sample_biased`]): a road between mesas then runs along a
//! canyon floor instead of climbing over them.

use crate::proc::Noise;
use glam::Vec3;

/// The least slope of the broad mass (per metre, times the scale) an eased
/// face measures its distance from the edge by: where the mass levels off,
/// the edge is taken as no farther than that slope says.
const EASE_GRAD_SCALE: f32 = 2.0;

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Samples used to find the mass level that leaves `cover` of the land on top.
const QUANTILE_SAMPLES: usize = 4096;

/// A field of mesas and buttes. Build with [`Mesas::new`] and the setters,
/// then sample anywhere; the same seed and settings give the same land.
#[derive(Clone, Debug)]
pub struct Mesas {
    noise: Noise,
    detail: Noise,
    scale_m: f32,
    cover: f32,
    height_m: f32,
    tiers: u32,
    tier_cover: f32,
    tier_height: f32,
    cliff: f32,
    cliff_m: f32,
    talus_m: f32,
    ragged: f32,
    /// Steepest slope of an eased face (rise per metre), see [`Mesas::sample_eased`].
    ease_slope: f32,
    /// Mass level of each tier's edge.
    levels: Vec<f32>,
}

/// What [`Mesas::sample`] finds at a point.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MesaSample {
    /// Height to add to the ground, metres (0 on the flats).
    pub rise: f32,
    /// 1 on a sheer cliff face, 0 elsewhere (soft at its top and foot).
    pub cliff: f32,
    /// 1 at the top of a talus apron, falling to 0 where it runs out.
    pub talus: f32,
    /// 1 on a flat top (any tier), 0 elsewhere.
    pub top: f32,
    /// Signed distance to the nearest cliff top, metres: positive on a top,
    /// negative outside (on the cliff, the talus and the flats).
    pub edge_m: f32,
    /// The highest tier whose top or slopes hold the point (0: the flats).
    pub tier: u32,
}

impl Mesas {
    /// Mesas about 380 m apart covering 30% of the land, 45 m high in one
    /// tier, cliffs 60% of the rise over 3 m, a 28 m talus apron.
    pub fn new(seed: u32) -> Self {
        let mut m = Self {
            noise: Noise::new(seed),
            detail: Noise::new(seed ^ 0x6D65_7361),
            scale_m: 380.0,
            cover: 0.3,
            height_m: 45.0,
            tiers: 1,
            tier_cover: 0.4,
            tier_height: 0.55,
            cliff: 0.6,
            cliff_m: 3.0,
            talus_m: 28.0,
            ragged: 0.25,
            ease_slope: 0.35,
            levels: vec![],
        };
        m.relevel();
        m
    }

    /// Typical size of a mesa and the gaps between them, metres.
    pub fn scale(mut self, metres: f32) -> Self {
        self.scale_m = metres.max(10.0);
        self.relevel();
        self
    }

    /// How much of the land lies on a first-tier top, 0..1.
    pub fn cover(mut self, fraction: f32) -> Self {
        self.cover = fraction.clamp(0.0, 0.95);
        self.relevel();
        self
    }

    /// Rise of the first tier from the flats to its top, metres.
    pub fn height(mut self, metres: f32) -> Self {
        self.height_m = metres.max(0.0);
        self
    }

    /// Tiers stacked on each other (1..4): each next one covers
    /// `tier_cover` of the one below (0.4) and rises `tier_height` of its
    /// height (0.55): buttes and benches on top of the broad mesas.
    pub fn tiers(mut self, n: u32) -> Self {
        self.tiers = n.clamp(1, 4);
        self.relevel();
        self
    }

    /// See [`Self::tiers`].
    pub fn tier_shape(mut self, cover: f32, height: f32) -> Self {
        self.tier_cover = cover.clamp(0.05, 0.95);
        self.tier_height = height.clamp(0.05, 2.0);
        self.relevel();
        self
    }

    /// The sheer part of a tier: `fraction` of its rise (the rest is the
    /// talus apron below), over `width_m` metres across.
    pub fn cliff(mut self, fraction: f32, width_m: f32) -> Self {
        self.cliff = fraction.clamp(0.0, 1.0);
        self.cliff_m = width_m.max(0.5);
        self
    }

    /// How far the talus apron reaches out from the foot of a cliff, metres.
    pub fn talus(mut self, metres: f32) -> Self {
        self.talus_m = metres.max(0.0);
        self
    }

    /// How notched and ragged the outlines are (0 smooth, 1 very).
    pub fn ragged(mut self, amount: f32) -> Self {
        self.ragged = amount.clamp(0.0, 1.0);
        self.relevel();
        self
    }

    /// How steep a fully eased face is, rise per metre (0.35, about 19
    /// degrees: a slope one plainly walks up; where tiers stack or the
    /// mass bends sharply it can be a few times that). See
    /// [`Self::sample_eased`].
    pub fn ease_slope(mut self, slope: f32) -> Self {
        self.ease_slope = slope.clamp(0.05, 5.0);
        self
    }

    /// The highest any point rises (every tier stacked).
    pub fn total_height(&self) -> f32 {
        (0..self.tiers).map(|k| self.tier_rise(k)).sum()
    }

    fn tier_rise(&self, k: u32) -> f32 {
        self.height_m * self.tier_height.powi(k as i32)
    }

    /// The mass field: high where mesas stand. Its level for each tier's
    /// edge comes from the cover.
    pub fn mass(&self, x: f32, z: f32) -> f32 {
        let s = 1.0 / self.scale_m;
        let broad = self.broad(x, z);
        // Notches and spurs: a finer field, about a tenth of the size.
        let fine = self.detail.fbm2(x * s * 10.0, z * s * 10.0, 2, 2.0, 0.5);
        broad + fine * self.ragged * 0.08
    }

    /// The mass without its notches.
    fn broad(&self, x: f32, z: f32) -> f32 {
        let s = 1.0 / self.scale_m;
        self.noise.fbm2(x * s, z * s, 3, 2.0, 0.45)
    }

    fn relevel(&mut self) {
        // A fixed scatter of points over a wide square: the mass levels that
        // leave the asked-for cover above them.
        let mut v: Vec<f32> = (0..QUANTILE_SAMPLES)
            .map(|i| {
                let a = (i as f32 * 0.618_034).fract();
                let b = (i as f32 * 0.754_878).fract();
                self.mass(a * self.scale_m * 40.0, b * self.scale_m * 40.0)
            })
            .collect();
        v.sort_by(f32::total_cmp);
        let mut cover = self.cover;
        self.levels = (0..self.tiers)
            .map(|_| {
                let q = ((1.0 - cover) * (v.len() - 1) as f32).round() as usize;
                cover *= self.tier_cover;
                v[q.min(v.len() - 1)]
            })
            .collect();
    }

    /// The landform at (x, z).
    pub fn sample(&self, x: f32, z: f32) -> MesaSample {
        self.sample_biased(x, z, |_, _| 0.0)
    }

    /// The landform with `bias(x, z)` added to the mass: negative keeps
    /// mesas away (roads, towns, water, a region's border), positive raises
    /// them. A bias of about -0.3 clears any point; keep it smooth over
    /// tens of metres so the cliffs stay sheer.
    pub fn sample_biased(&self, x: f32, z: f32, bias: impl Fn(f32, f32) -> f32) -> MesaSample {
        self.sample_eased(x, z, bias, 0.0)
    }

    /// [`Self::sample_biased`] with the faces eased by `ease` (0..1) at
    /// this point: 0 is the sheer cliff over its talus, 1 lays cliff and
    /// apron back into one slope no steeper than [`Self::ease_slope`], a
    /// way up onto the top (beside a town's gate, at a pass). The foot of
    /// the slope stays about where the talus ran out and the top's edge
    /// moves back; an eased outline drops the notches.
    /// Vary `ease` smoothly over a few hundred metres, so the face turns
    /// from cliff to slope along its length.
    pub fn sample_eased(
        &self,
        x: f32,
        z: f32,
        bias: impl Fn(f32, f32) -> f32,
        ease: f32,
    ) -> MesaSample {
        let ease = if ease.is_finite() {
            ease.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut out = MesaSample {
            edge_m: f32::NEG_INFINITY,
            ..Default::default()
        };
        if self.height_m <= 0.0 || self.cover <= 0.0 {
            out.edge_m = -1.0e6;
            return out;
        }
        let m = |x: f32, z: f32| self.mass(x, z) + bias(x, z);
        let h = 1.5;
        let m0 = m(x, z);
        let gx = (m(x + h, z) - m(x - h, z)) / (2.0 * h);
        let gz = (m(x, z + h) - m(x, z - h)) / (2.0 * h);
        let grad = (gx * gx + gz * gz).sqrt().max(1.0e-6);
        // The broad mass's slope (no notches), for eased faces.
        // Eased faces follow the broad mass (no notches: a slope one walks
        // up runs smooth), and measure from its slope.
        let (smooth, broad) = if ease > 0.0 {
            let b = |x: f32, z: f32| self.broad(x, z) + bias(x, z);
            let h = 6.0;
            let bx = (b(x + h, z) - b(x - h, z)) / (2.0 * h);
            let bz = (b(x, z + h) - b(x, z - h)) / (2.0 * h);
            (b(x, z), bx.hypot(bz))
        } else {
            (m0, 0.0)
        };
        let mut base = 0.0;
        for (k, level) in self.levels.iter().enumerate() {
            let rise = self.tier_rise(k as u32);
            let foot = rise * (1.0 - self.cliff);
            // Eased: the face and the apron widen until neither is steeper
            // than ease_slope, their foot kept where the apron ran out.
            let lip = 0.8 + 0.2 * ease;
            let cliff_m = lerp(
                self.cliff_m,
                self.cliff_m.max((rise - foot) / self.ease_slope),
                ease,
            );
            let talus_m = lerp(
                self.talus_m,
                self.talus_m.max(foot * 1.6 / self.ease_slope),
                ease,
            );
            let back = cliff_m + talus_m - self.cliff_m - self.talus_m;
            // Metres from this tier's cliff top, positive inside. An eased
            // face reaches far back onto the top, where the fine notches
            // make the mass's slope jump about: there the broad mass's
            // slope measures it (kept above a floor where the mesa levels
            // off), so the slope down stays smooth.
            let d = (m0 - level) / grad;
            let d = if ease > 0.0 {
                let far = (smooth - level) / broad.hypot(EASE_GRAD_SCALE / self.scale_m);
                lerp(d, far, ease)
            } else {
                d
            } - back;
            let (r, cliff, talus) = if d >= 0.0 {
                (rise, 0.0, 0.0)
            } else if d > -cliff_m {
                // The face: nearly straight down, its lip a little rounded.
                let t = (d + cliff_m) / cliff_m;
                (foot + (rise - foot) * t.powf(lip), 1.0 - ease, ease * t)
            } else if d > -(cliff_m + talus_m) && talus_m > 0.0 {
                // The apron: concave, steepest under the cliff.
                let t = (d + cliff_m + talus_m) / talus_m;
                (foot * t.powf(1.6), 0.0, t)
            } else {
                (0.0, 0.0, 0.0)
            };
            if r <= 0.0 && k > 0 {
                break;
            }
            base += r;
            out.edge_m = out.edge_m.max(d);
            if r > 0.0 {
                out.tier = k as u32 + 1;
                out.cliff = cliff;
                out.talus = talus;
                out.top = if d >= 0.0 { 1.0 } else { 0.0 };
            }
        }
        out.rise = base;
        out
    }
}

/// Rock on steep ground: beds of rock in courses, each split into blocks
/// by joints, standing out of the face, where a smooth heightmap wall
/// would be. Return one from
/// [`crate::stream::WorldGenerator::cliff_face`] and the voxel ground
/// near the camera pushes its steep faces out by [`Self::relief`]: the
/// wall itself gets ledges, overhangs and blocks, in the ground's own
/// painted rock, solid to walk against. Gentle ground is left as it is.
///
/// ```
/// use engine::landform::CliffFace;
/// let granite = CliffFace::new(1.0).beds(3.0).depth(1.6).joints(5.0);
/// let r = granite.relief(glam::Vec3::new(10.0, 4.0, -3.0));
/// assert!(r >= 0.0 && r <= granite.max_relief());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CliffFace {
    /// How fully the face is rock (0 none, 1 all of it).
    pub amount: f32,
    /// Thickness of one bed (course), metres.
    pub bed_m: f32,
    /// How far the blocks stand out of the face at most, metres.
    pub depth_m: f32,
    /// Usual length of a block along a bed, metres.
    pub joint_m: f32,
    /// Small knobs and hollows on every block, metres.
    pub rough_m: f32,
    /// How far the beds wander up and down along the face, metres.
    pub wander_m: f32,
    /// Ground steeper than this (metres of rise per metre) starts to show
    /// rock; it is fully rock from 0.8 steeper.
    pub min_slope: f32,
    pub seed: u32,
}

impl CliffFace {
    /// Granite-like courses at `amount` (0..1) of their full depth.
    pub fn new(amount: f32) -> Self {
        Self {
            amount: amount.clamp(0.0, 1.0),
            bed_m: 3.0,
            depth_m: 1.6,
            joint_m: 5.0,
            rough_m: 0.3,
            wander_m: 1.2,
            min_slope: 1.1,
            seed: 0,
        }
    }

    /// Bed thickness in metres (at least 0.5).
    pub fn beds(mut self, m: f32) -> Self {
        self.bed_m = m.max(0.5);
        self
    }

    /// How far the blocks stand out at most, metres.
    pub fn depth(mut self, m: f32) -> Self {
        self.depth_m = m.clamp(0.0, CLIFF_FACE_MAX_DEPTH_M);
        self
    }

    /// Block length along a bed, metres (at least 0.5).
    pub fn joints(mut self, m: f32) -> Self {
        self.joint_m = m.max(0.5);
        self
    }

    /// Knobs and hollows on the blocks, metres.
    pub fn rough(mut self, m: f32) -> Self {
        self.rough_m = m.clamp(0.0, 1.0);
        self
    }

    /// How far the beds wander up and down along the face, metres.
    pub fn wander(mut self, m: f32) -> Self {
        self.wander_m = m.max(0.0);
        self
    }

    /// Slope (rise per run) where the rock starts.
    pub fn min_slope(mut self, s: f32) -> Self {
        self.min_slope = s.max(0.0);
        self
    }

    pub fn seed(mut self, seed: u32) -> Self {
        self.seed = seed;
        self
    }

    /// The most [`Self::relief`] gives, metres.
    pub fn max_relief(&self) -> f32 {
        self.amount * (self.depth_m + self.rough_m)
    }

    /// How far the rock stands out of a steep face at `p`, metres (0 in a
    /// joint, up to [`Self::max_relief`] on a block's face).
    pub fn relief(&self, p: Vec3) -> f32 {
        use crate::vegetation::rng::{noise2, noise3, smoothstep};
        if self.amount <= 0.0 {
            return 0.0;
        }
        let s = self.seed.wrapping_mul(0x9e37_79b9);
        let wander = noise2(s ^ 0x51, p.x / 45.0, p.z / 45.0) * self.wander_m;
        let t = (p.y + wander) / self.bed_m;
        let bed = t.floor();
        let f = t - bed;
        let bs = s ^ (bed as i32 as u32).wrapping_mul(0x85eb_ca6b);
        // Upright joints split a bed into blocks; each block its own depth.
        let j = noise2(bs ^ 0x1f, p.x / self.joint_m, p.z / self.joint_m);
        let joint = smoothstep(0.03, 0.22, j.abs());
        let deep = 0.5
            + 0.5
                * noise2(
                    bs ^ 0x2b,
                    p.x / (self.joint_m * 1.6),
                    p.z / (self.joint_m * 1.6),
                );
        // Across a bed: a rounded foot, a broad face, a worn top edge with
        // the bedding joint above it.
        let across = smoothstep(0.0, 0.28, f) * (1.0 - 0.9 * smoothstep(0.78, 1.0, f));
        let block = across * joint;
        let knobs = noise3(s ^ 0x77, p / 1.1) * 0.6 + noise3(s ^ 0x99, p / 0.45) * 0.4;
        let r = self.depth_m * (0.3 + 0.7 * deep) * block
            + self.rough_m * (0.5 + 0.5 * knobs) * (0.3 + 0.7 * block);
        (r * self.amount).max(0.0)
    }
}

/// The deepest [`CliffFace::depth`] allows, metres: the voxel ground looks
/// this far (and a little more) round a column for the face it pushes out.
pub const CLIFF_FACE_MAX_DEPTH_M: f32 = 4.0;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn mesas_have_flat_tops_sheer_cliffs_and_the_cover_asked_for() {
        let m = Mesas::new(3)
            .scale(200.0)
            .cover(0.3)
            .height(40.0)
            .cliff(0.6, 3.0)
            .talus(20.0);
        let (mut tops, mut n) = (0, 0);
        let mut steepest: f32 = 0.0;
        for i in 0..60 {
            for j in 0..60 {
                let (x, z) = (i as f32 * 37.0, j as f32 * 41.0);
                let s = m.sample(x, z);
                assert!(s.rise >= 0.0 && s.rise <= m.total_height() + 1e-3);
                if s.top > 0.0 {
                    tops += 1;
                    assert_eq!(s.rise, 40.0, "one tier: a top is level");
                }
                n += 1;
                if s.cliff > 0.0 {
                    let a = m.sample(x + 0.5, z).rise - m.sample(x - 0.5, z).rise;
                    let b = m.sample(x, z + 0.5).rise - m.sample(x, z - 0.5).rise;
                    steepest = steepest.max(a.hypot(b));
                }
            }
        }
        let cover = tops as f32 / n as f32;
        assert!((0.18..0.42).contains(&cover), "cover {cover}");
        // Somewhere a cliff falls several metres per metre.
        assert!(steepest > 3.0, "steepest {steepest} m/m");
    }

    #[test]
    #[ignore = "full"]
    fn a_strong_negative_bias_clears_the_land() {
        let m = Mesas::new(9).cover(0.5);
        for i in 0..200 {
            let s = m.sample_biased(i as f32 * 13.0, i as f32 * 7.0, |_, _| -2.0);
            assert_eq!(s.rise, 0.0);
        }
    }

    #[test]
    #[ignore = "full"]
    fn eased_faces_are_slopes_one_walks_up() {
        // Red Crags numbers (Solvane): two tiers, ragged, tall cliffs.
        let m = Mesas::new(61)
            .scale(520.0)
            .cover(0.42)
            .height(48.0)
            .tiers(2)
            .cliff(0.62, 5.0)
            .talus(32.0)
            .ragged(0.4);
        let rise = |x: f32, z: f32, e: f32| m.sample_eased(x, z, |_, _| 0.0, e).rise;
        let slope = |x: f32, z: f32, e: f32| {
            let a = rise(x + 0.5, z, e) - rise(x - 0.5, z, e);
            let b = rise(x, z + 0.5, e) - rise(x, z - 0.5, e);
            a.hypot(b)
        };
        let (mut sheer, mut eased_sheer, mut worst) = (0, 0, 0.0f32);
        for i in 0..200 {
            for j in 0..200 {
                let (x, z) = (i as f32 * 11.0, j as f32 * 13.0);
                let flat = m.sample(x, z);
                assert_eq!(rise(x, z, 0.0), flat.rise, "ease 0 is the cliff");
                sheer += (slope(x, z, 0.0) > 1.0) as u32;
                let s = slope(x, z, 1.0);
                eased_sheer += (s > 1.0) as u32;
                worst = worst.max(s);
            }
        }
        // Steeper than a character climbs (45 degrees): a tenth as much
        // ground as the cliffs, and nothing sheer.
        assert!(sheer > 500, "cliffs to ease: {sheer}");
        assert!(eased_sheer * 10 < sheer, "{eased_sheer} of {sheer}");
        assert!(worst < 2.5, "eased steepest {worst} m/m");
    }
}
