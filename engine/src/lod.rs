//! Per-instance level of detail with a dithered cross-fade.
//!
//! A LOD set is one placement list drawn with several meshes, from detailed
//! to coarse. Each instance picks its level from its distance to the camera
//! and fades into the next one over a band at the end of its range: both
//! levels draw it there, and a screen-space dither splits the pixels between
//! them, so there is no pop and no blending. Past the last level instances
//! fade out the same way.
//!
//! The fade travels in the instance tint's alpha (see [`fade_code`]); the
//! mesh shader decodes it. Levels are ordinary instanced entities whose
//! instance lists are rewritten when the camera has moved, without touching
//! the scene epoch (so GI and shadow sources aren't rebuilt for a LOD swap).

use crate::error::{EngineError, EngineResult};
use crate::mesh::Mesh;
use crate::place::{largest_scale, MeshInstance, Place};
use crate::world::EntityId;
use glam::Vec3;

/// One level of a [`LodSet`]: its mesh and the camera distance (metres) up
/// to which it draws. The last level's distance is where instances fade out
/// completely; use `f32::INFINITY` to keep them forever.
pub struct LodLevel {
    pub mesh: Mesh,
    pub max_distance: f32,
}

impl LodLevel {
    pub fn new(mesh: Mesh, max_distance: f32) -> Self {
        Self { mesh, max_distance }
    }
}

/// Handle to a LOD set spawned with [`crate::world::World::spawn_lod`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LodId(pub(crate) u64);

/// Tint alpha for an instance in a cross-fade at progress `t` (0 = only the
/// nearer level, 1 = only the farther one). The nearer (outgoing) level keeps
/// pixels whose dither value is at least `t`, the farther (incoming) one the
/// rest, so every pixel is drawn by exactly one of them. Normal alphas are
/// 0..=1, so negative codes never clash with real translucency.
pub(crate) fn fade_code(t: f32, incoming: bool) -> f32 {
    let t = t.clamp(0.0, 1.0);
    if incoming {
        -3.0 - t
    } else {
        -1.0 - t
    }
}

/// Moves the instances of each parked level (bit per level in `parked`)
/// to the next level that is not parked. Past the last one they are drawn
/// nowhere: a parked last level is farther away than anything of the set
/// is drawn, or on its way back.
pub(crate) fn lend_parked(lists: &mut [Vec<MeshInstance>], parked: u64) {
    let mut carried: Vec<MeshInstance> = Vec::new();
    for (k, list) in lists.iter_mut().enumerate() {
        if k < 64 && parked & (1 << k) != 0 {
            carried.append(list);
        } else if !carried.is_empty() {
            list.append(&mut carried);
        }
    }
}

/// CPU twin of the shader's `lod_dither_keep`: whether a pixel with dither
/// value `h` (0..1) draws for an instance whose tint alpha is `code`.
#[cfg(test)]
pub(crate) fn dither_keep(code: f32, h: f32) -> bool {
    if code >= 0.0 {
        return true;
    }
    if code >= -2.0 {
        return h >= -code - 1.0;
    }
    h < -code - 3.0
}

/// Shared WGSL: decodes [`fade_code`] against an interleaved-gradient dither
/// of the pixel position.
pub(crate) const LOD_DITHER_WGSL: &str = r#"
fn lod_dither_keep(code: f32, frag: vec2<f32>, frame: f32) -> bool {
    if code >= 0.0 {
        return true;
    }
    // Interleaved gradient noise, stepped every frame (Jimenez 2014).
    let q = floor(frag) + vec2<f32>(5.588238 * frame);
    let h = fract(52.9829189 * fract(dot(q, vec2<f32>(0.06711056, 0.00583715))));
    if code >= -2.0 {
        return h >= -code - 1.0;
    }
    return h < -code - 3.0;
}

// Whether the pixel's whole 2x2 block is dithered away. A block with one
// pixel left must be shaded in all four: what tells how a picture or a
// surface runs across the screen (dpdx, textureSample) reads the neighbours,
// and a neighbour that left early holds rubbish.
fn lod_dither_block_gone(code: f32, frag: vec2<f32>, frame: f32) -> bool {
    let at = floor(frag * 0.5) * 2.0;
    return !(lod_dither_keep(code, at, frame)
        || lod_dither_keep(code, at + vec2<f32>(1.0, 0.0), frame)
        || lod_dither_keep(code, at + vec2<f32>(0.0, 1.0), frame)
        || lod_dither_keep(code, at + vec2<f32>(1.0, 1.0), frame));
}
"#;

/// Taken off every rest, for what rounding adds to a long way (metres).
const REST_SLACK_M: f32 = 0.01;

/// What a set's levels were last assigned for.
#[derive(Clone, Debug, Default)]
pub(crate) struct Assigned {
    /// The eyes that could decide a level ([`LodSet::deciding`]) and
    /// the bias.
    by: Option<(Vec<Vec3>, f32)>,
    /// At the last assignment, every instance lay between the same two
    /// level thresholds: their index. While that still holds the levels
    /// cannot have changed, so far sets skip the work entirely.
    zone: Option<usize>,
    /// How far an eye may move before the set has to be looked at again
    /// (metres; 0: look now). A world has thousands of sets, and nearly all
    /// of them rest.
    rest: f32,
}

/// When a level of a set can be due to leave the card or come back: only
/// once the nearest eye is no longer between `beyond` and `within` metres
/// from the set. The default is due at once.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Residency {
    pub beyond: f32,
    pub within: f32,
    /// How far an eye may move before that has to be looked at (metres).
    pub rest: f32,
}

impl Residency {
    /// Whether nothing is due with the nearest eye `d` metres away; it then
    /// rests again.
    pub fn quiet_at(&mut self, d: f32) -> bool {
        let quiet = d > self.beyond && d < self.within;
        if quiet {
            self.rest = (d - self.beyond).min(self.within - d);
        }
        quiet
    }
}

#[derive(Debug)]
#[cfg_attr(test, derive(Clone))]
pub(crate) struct LodSet {
    pub levels: Vec<(EntityId, f32)>,
    pub places: Vec<MeshInstance>,
    /// World-space limit for finite models on streamed tiles, independent
    /// of quality. Ordinary sets and always-visible models have no limit.
    pub stream_limit: f32,
    /// What its levels were last assigned for. Mutate only via
    /// [`Self::due`] and [`Self::forget_levels`].
    pub assigned: Assigned,
    /// Sphere around every instance position (centre, radius).
    pub bounds: Option<(Vec3, f32)>,
    /// The largest scale of any instance (with [`Self::bounds`], how far
    /// the meshes can reach), set with the bounds.
    pub max_scale: f32,
    /// Its detailed levels leave the graphics card while the camera is far
    /// from every instance (see `World::set_lod_detail_unload`).
    pub detail_unload: bool,
    /// Nobody has decided `detail_unload` yet: the world may turn it on
    /// (`World::let_lod_leave`).
    pub unload_undecided: bool,
    /// When a level of it can be due to park or come back. Mutate only via
    /// the residency pass and [`Self::update_bounds`].
    pub residency: Residency,
    /// Residency passes since it has no places (counted as far as needed).
    /// Mutate only via the residency pass and [`Self::update_bounds`].
    pub empty_passes: u32,
    /// Levels whose mesh is off the graphics card now (bit per level).
    /// Mutate only via World::mark_parked.
    pub parked: u64,
    /// A shared instance or like-set ([`crate::World::spawn_lod_like`]) draws its meshes.
    pub liked: bool,
}

impl LodSet {
    /// A set of these levels (entity and end distance) with no places yet.
    pub fn new(levels: Vec<(EntityId, f32)>) -> Self {
        Self {
            levels,
            places: Vec::new(),
            stream_limit: f32::INFINITY,
            assigned: Assigned::default(),
            bounds: None,
            max_scale: 0.0,
            detail_unload: false,
            unload_undecided: true,
            residency: Residency::default(),
            empty_passes: 0,
            parked: 0,
            liked: false,
        }
    }

    pub fn validate_levels(levels: &[LodLevel]) -> EngineResult<()> {
        Self::validate_distances(levels.iter().map(|l| l.max_distance))
    }

    /// Checks the levels' end distances: at least one, positive, rising.
    pub fn validate_distances(ends: impl ExactSizeIterator<Item = f32>) -> EngineResult<()> {
        if ends.len() == 0 {
            return Err(EngineError::InvalidValue(
                "a LOD set needs at least one level".into(),
            ));
        }
        let mut last = 0.0;
        for (i, d) in ends.enumerate() {
            if d.is_nan() || d <= last {
                return Err(EngineError::InvalidValue(format!(
                    "LOD level {i} ends at {d} m; distances must be positive and increasing"
                )));
            }
            last = d;
        }
        Ok(())
    }

    /// Recompute [`Self::bounds`] after the places changed.
    pub fn update_bounds(&mut self) {
        self.residency = Residency::default();
        self.empty_passes = 0;
        if self.places.is_empty() {
            self.bounds = None;
            return;
        }
        let n = self.places.len() as f32;
        let centre = self
            .places
            .iter()
            .map(|p| p.transform.w_axis.truncate())
            .sum::<Vec3>()
            / n;
        let radius = self
            .places
            .iter()
            .map(|p| p.transform.w_axis.truncate().distance(centre))
            .fold(0.0, f32::max);
        self.bounds = Some((centre, radius));
        self.max_scale = self
            .places
            .iter()
            .map(|p| largest_scale(&p.transform))
            .fold(0.0, f32::max);
        // (The assignment stays, but where the eye may go has changed.)
        self.assigned.zone = None;
        self.assigned.rest = 0.0;
    }

    /// Keep the fade inside the populated radius even at Ultra. Return
    /// model distances so assignment and zone caching apply the same bias.
    pub fn ends(&self, bias: f32) -> impl Iterator<Item = f32> + '_ {
        let limit = self.stream_limit / bias;
        self.levels.iter().map(move |(_, d)| d.min(limit))
    }

    /// Distances where some instance changes level or fade (sorted).
    fn thresholds(&self, bias: f32, fade: f32) -> impl Iterator<Item = f32> + '_ {
        let mut start = 0.0;
        self.ends(bias).flat_map(move |d| {
            let end = d * bias;
            let pair = end.is_finite().then(|| {
                let band = (end * fade).min((end - start) * 0.5);
                [end - band.max(0.0), end]
            });
            start = end;
            pair.into_iter().flatten()
        })
    }

    /// Its levels have to be assigned again, whatever the camera does.
    pub fn forget_levels(&mut self) {
        self.assigned.by = None;
        self.assigned.zone = None;
        self.assigned.rest = 0.0;
    }

    /// Which eyes could decide the level of some instance, and how far eyes
    /// may move before that can be others (metres). An eye that is farther
    /// from every instance than another one, or beyond the last level,
    /// decides nothing: a doorway to the other end of the world opens and
    /// closes without a look at the thousands of sets that stand here.
    fn deciding(&self, eyes: &[Vec3], bias: f32) -> (impl Fn(&Vec3) -> bool, f32) {
        let (c, r) = self.bounds.unwrap_or((Vec3::ZERO, f32::INFINITY));
        let last = self.ends(bias).last().unwrap_or(f32::INFINITY) * bias;
        let first = (eyes.iter().map(|e| c.distance(*e))).fold(f32::INFINITY, f32::min);
        // How far beyond deciding anything an eye is. (Both of two eyes move,
        // so the gap between them closes twice as fast.)
        let out = move |eye: &Vec3| {
            let d = c.distance(*eye);
            let beside = if d > first {
                (d - r - (first + r)) * 0.5
            } else {
                f32::NEG_INFINITY
            };
            beside.max(d - r - last)
        };
        let margin = (eyes.iter().map(|e| out(e).abs())).fold(f32::INFINITY, f32::min);
        let decides = move |eye: &Vec3| {
            let out = out(eye);
            out <= 0.0 || out.is_nan()
        };
        (decides, margin)
    }

    /// Whether its levels have to be assigned for these eyes (the camera
    /// first, then the far views), and books that they are. `moved` is how
    /// far an eye went since the last call, infinitely far when an eye came
    /// or went or the bias changed.
    pub fn due(&mut self, eyes: &[Vec3], moved: f32, bias: f32, fade: f32) -> bool {
        self.assigned.rest -= moved;
        if self.assigned.rest > 0.0 {
            return false;
        }
        let (decides, others) = self.deciding(eyes, bias);
        let others = others - REST_SLACK_M;
        let deciding = || eyes.iter().filter(|e| decides(e));
        // Far sets need a proportionally longer move to change visibly
        // (a metre at a kilometre moves a fade by a fraction of a percent).
        let near = self.bounds.map_or(0.0, |(c, r)| {
            deciding()
                .map(|e| (c.distance(*e) - r).max(0.0))
                .fold(f32::INFINITY, f32::min)
        });
        let threshold = self.move_threshold(bias, fade).max(near * 0.01);
        let gone = match &self.assigned.by {
            Some((by, b)) if *b == bias && by.len() == deciding().count() => (by.iter())
                .zip(deciding())
                .map(|(a, e)| a.distance(*e))
                .fold(0.0, f32::max),
            _ => f32::INFINITY,
        };
        // The threshold itself shrinks by a hundredth of what the eye nears.
        let free = |gone: f32| (threshold - gone) / 1.01 - REST_SLACK_M;
        if gone < threshold {
            self.assigned.rest = free(gone).min(others);
            return false;
        }
        // Wholly within the same pair of thresholds as last time: no
        // instance can have changed level (one eye only).
        let mut only = deciding();
        let zone = match (only.next(), only.next()) {
            (Some(eye), None) => self.zone(*eye, bias, fade),
            // (None decides: every instance is beyond the last level.)
            _ => None,
        };
        let same = zone.is_some_and(|(z, _)| Some(z) == self.assigned.zone)
            && matches!(&self.assigned.by, Some((_, b)) if *b == bias);
        let within = zone.map_or(0.0, |(_, margin)| margin - REST_SLACK_M);
        if same {
            self.assigned.rest = within.min(others);
            return false;
        }
        let by: Vec<Vec3> = deciding().copied().collect();
        self.assigned = Assigned {
            by: Some((by, bias)),
            zone: zone.map(|(z, _)| z),
            rest: within.max(free(0.0)).min(others),
        };
        true
    }

    /// A zone where every instance keeps the same level and opacity, and how
    /// far the eye may move before it can be left (metres).
    /// A group straddling a threshold or inside a fade cannot be reused.
    fn zone(&self, eye: Vec3, bias: f32, fade: f32) -> Option<(usize, f32)> {
        let (c, r) = self.bounds?;
        let d = c.distance(eye);
        let (near, far) = ((d - r).max(0.0), d + r);
        let (mut a, mut b) = (0usize, 0usize);
        let mut margin = f32::INFINITY;
        for x in self.thresholds(bias, fade) {
            a += usize::from(x <= near);
            b += usize::from(x < far);
            margin = margin.min(if x <= near { near - x } else { x - far });
        }
        // Each finite level contributes a pair (fade start, level end).
        // Odd zones are inside a fade, even for one isolated tree.
        (a == b && a.is_multiple_of(2)).then_some((a, margin))
    }

    /// Smallest camera move that can change an assignment noticeably.
    fn move_threshold(&self, bias: f32, fade: f32) -> f32 {
        let shortest = self
            .levels
            .iter()
            .map(|(_, d)| *d)
            .filter(|d| d.is_finite())
            .fold(f32::INFINITY, f32::min);
        if shortest.is_finite() {
            (shortest * bias * fade * 0.05).clamp(0.02, 0.5)
        } else {
            f32::INFINITY
        }
    }
}

/// Which level(s) draw each instance, as per-level instance lists.
///
/// `fade` is the width of the cross-fade band as a fraction of each level's
/// range end; `bias` scales every distance (above 1 keeps detail further out).
/// With several eyes (the camera and the far side of portals) each instance
/// takes its level from the nearest.
pub(crate) fn assign(
    places: &[MeshInstance],
    ends: &[f32],
    eyes: &[Vec3],
    bias: f32,
    fade: f32,
) -> Vec<Vec<MeshInstance>> {
    let mut out: Vec<Vec<MeshInstance>> = vec![Vec::new(); ends.len()];
    let last = ends.len() - 1;
    for inst in places {
        let at = inst.transform.w_axis.truncate();
        let d = eyes
            .iter()
            .map(|e| at.distance(*e))
            .fold(f32::INFINITY, f32::min);
        let Some(i) = ends.iter().position(|e| d < e * bias) else {
            continue;
        };
        let end = ends[i] * bias;
        let start = if i == 0 { 0.0 } else { ends[i - 1] * bias };
        // The band never reaches back past the level's own start.
        let band = (end * fade).min((end - start) * 0.5);
        let band_start = end - band;
        if !end.is_finite() || d < band_start || band <= 0.0 {
            out[i].push(*inst);
            continue;
        }
        let t = (d - band_start) / band;
        let mut outgoing = *inst;
        outgoing.tint.a = fade_code(t, false);
        out[i].push(outgoing);
        // The stream limit can collapse several levels onto one end.
        // Fade out there without drawing a level with no range left.
        if i < last && ends[i + 1] > ends[i] {
            let mut incoming = *inst;
            incoming.tint.a = fade_code(t, true);
            out[i + 1].push(incoming);
        }
    }
    out
}

pub(crate) fn instances_from(places: &[Place]) -> Vec<MeshInstance> {
    places.iter().copied().map(Place::to_instance).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat4;

    fn at(x: f32) -> MeshInstance {
        MeshInstance::from_matrix(Mat4::from_translation(Vec3::new(x, 0.0, 0.0)))
    }

    /// Resting sets are assigned in the very frames they would be if every
    /// set were looked at in every frame, wherever the eyes go.
    #[test]
    #[ignore = "full"]
    fn a_resting_set_wakes_in_the_frame_it_is_due() {
        let mut rng = crate::rng::SplitMix64::new(7);
        let mut unit = move || rng.unit();
        let (mut due, mut looks, mut frames) = (0u32, 0u32, 0u32);
        for n in 0..60 {
            let wide = [0.0, 3.0, 60.0][n % 3];
            let ends = [15.0 + 60.0 * unit(), 90.0 + 300.0 * unit(), 700.0];
            let mut set = LodSet::new(ends.iter().map(|d| (EntityId::from_raw(1), *d)).collect());
            set.places = (0..if wide > 0.0 { 4 } else { 1 })
                .map(|_| at(800.0 * unit() + wide * unit()))
                .collect();
            set.update_bounds();
            let mut looked_at = set.clone();
            let mut eyes = vec![Vec3::new(400.0, 2.0, 0.0)];
            let (mut bias, fade) = (1.0, 0.1);
            for f in 0..1500 {
                let before = (eyes.clone(), bias);
                let step = [0.0, 0.05, 0.3, 4.0][(f / 100) % 4];
                eyes[0] += Vec3::new(unit() - 0.3, 0.0, unit() - 0.5) * step;
                match f {
                    400 => eyes.push(Vec3::new(700.0, 2.0, 30.0)),
                    700 => drop(eyes.pop()),
                    900 => bias = 0.8,
                    1200 => eyes[0].x = 100.0,
                    _ => {}
                }
                let moved = match before.0.len() == eyes.len() && before.1 == bias && f > 0 {
                    true => (before.0.iter().zip(&eyes))
                        .map(|(a, b)| a.distance(*b))
                        .fold(0.0, f32::max),
                    false => f32::INFINITY,
                };
                looked_at.assigned.rest = 0.0;
                let want = looked_at.due(&eyes, 0.0, bias, fade);
                looks += u32::from(set.assigned.rest - moved <= 0.0);
                assert_eq!(
                    set.due(&eyes, moved, bias, fade),
                    want,
                    "set {n}, frame {f}"
                );
                assert_eq!(set.assigned.by, looked_at.assigned.by);
                due += u32::from(want);
                frames += 1;
            }
        }
        assert!(
            due > 100 && looks < frames / 2,
            "{due} due, {looks} of {frames} looked at"
        );
    }

    /// Guards against the jolt of every set assigned anew whenever a doorway
    /// comes into range: only sets the new eye could change are.
    #[test]
    fn a_doorway_wakes_only_the_sets_it_shows() {
        let (bias, fade) = (1.0, 0.1);
        let ends = [20.0, 100.0, 700.0];
        let here = Vec3::ZERO;
        for (door, wakes) in [(5000.0, 0), (400.0, 4)] {
            let eyes = [here, Vec3::new(door, 0.0, 0.0)];
            let mut woken = 0;
            for k in 0..80 {
                let mut set = LodSet::new(ends.map(|d| (EntityId::from_raw(1), d)).to_vec());
                set.places = vec![at(k as f32 * 10.0 + 5.0)];
                set.update_bounds();
                assert!(set.due(&[here], f32::INFINITY, bias, fade));
                let levels = |eyes: &[Vec3]| assign(&set.places, &ends, eyes, bias, fade);
                let same = levels(&[here]) == levels(&eyes);
                let opened = set.due(&eyes, f32::INFINITY, bias, fade);
                assert!(opened || same, "{door} m: set {k} shows an old level");
                woken += usize::from(opened);
                // Shut again, it is as before.
                let shut = set.due(&[here], f32::INFINITY, bias, fade);
                assert!(opened || !shut, "{door} m: set {k}");
            }
            assert!(woken >= wakes && woken <= 60, "{door} m: {woken} woken");
            assert!(door < 1000.0 || woken == 0, "a far doorway woke {woken}");
        }
    }

    #[test]
    fn levels_split_by_distance() {
        let places = [at(5.0), at(30.0), at(80.0), at(500.0)];
        let lists = assign(&places, &[20.0, 100.0], &[Vec3::ZERO], 1.0, 0.1);
        assert_eq!(lists[0].len(), 1);
        assert_eq!(lists[1].len(), 2);
        assert!(lists.iter().flatten().all(|i| i.tint.a == 1.0));
    }

    #[test]
    fn fade_band_draws_both_levels_with_complementary_pixels() {
        // Level 0 ends at 20 m with a 2 m band: 19 m is half way.
        let lists = assign(&[at(19.0)], &[20.0, 100.0], &[Vec3::ZERO], 1.0, 0.1);
        let (a, b) = (lists[0][0].tint.a, lists[1][0].tint.a);
        assert!(a < 0.0 && b < 0.0);
        for k in 0..100 {
            let h = k as f32 / 100.0;
            assert!(
                dither_keep(a, h) != dither_keep(b, h),
                "pixel {h} drawn once"
            );
        }
        let share = (0..100)
            .filter(|k| dither_keep(a, *k as f32 / 100.0))
            .count();
        assert_eq!(share, 50);
    }

    #[test]
    fn the_nearest_eye_picks_the_level() {
        // A portal's far side lends a second eye: an instance next to it
        // keeps its detail however far the camera is.
        let places = [at(1000.0), at(50.0)];
        let lists = assign(
            &places,
            &[20.0, 100.0],
            &[Vec3::ZERO, Vec3::new(995.0, 0.0, 0.0)],
            1.0,
            0.1,
        );
        assert_eq!(lists[0].len(), 1, "the far instance at full detail");
        assert_eq!(lists[1].len(), 1, "the near one by the camera");
    }

    #[test]
    fn last_level_fades_out_and_bias_scales() {
        let lists = assign(&[at(97.0)], &[20.0, 100.0], &[Vec3::ZERO], 1.0, 0.1);
        assert!(lists[1][0].tint.a < 0.0, "fading out");
        let biased = assign(&[at(97.0)], &[20.0, 100.0], &[Vec3::ZERO], 2.0, 0.1);
        assert_eq!(biased[1][0].tint.a, 1.0, "bias 2 keeps it fully in");
        let biased = assign(&[at(30.0)], &[20.0, 100.0], &[Vec3::ZERO], 2.0, 0.1);
        assert_eq!((biased[0].len(), biased[1].len()), (1, 0));
    }

    #[test]
    fn rejects_bad_levels() {
        let lvl = |d| LodLevel::new(Mesh::new(), d);
        assert!(LodSet::validate_levels(&[]).is_err());
        assert!(LodSet::validate_levels(&[lvl(20.0), lvl(10.0)]).is_err());
        assert!(LodSet::validate_levels(&[lvl(20.0), lvl(f32::INFINITY)]).is_ok());
    }
}
