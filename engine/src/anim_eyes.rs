//! Eyes that live: blinks, the small darts eyes make when they rest on
//! something, a gaze that leads the head, and upper lids that follow the
//! eyes down. Set with [`crate::World::set_eyes`]; the look of the eye
//! itself (a wet cornea over an iris with depth) is
//! [`SurfaceLook::eye`](crate::mesh::SurfaceLook::eye).
//!
//! The eyes turn their own joints (`FACIAL_L_Eye`, `eye_l`, `LeftEye`,
//! `eye.L`, ...) after look-at and aim, and blink with the model's blink
//! morph (`blink`, `eyeBlink`, `eyeBlinkLeft` and `eyeBlinkRight`, ...).
//! A model with eye meshes but no eye joints gets them from
//! [`AnimatedModel::rig_eyes`].

use crate::anim::{globals_from_locals, AnimatedModel, JointChannels, Skeleton};
use crate::error::{EngineError, EngineResult};
use glam::{Mat4, Quat, Vec3};

/// How a character's eyes move and blink; see [`crate::World::set_eyes`].
///
/// ```no_run
/// # use engine::prelude::*;
/// # fn f(world: &mut World, hero: EntityId, stranger: Vec3) -> EngineResult<()> {
/// // Blinks, small darts and the gaze following whatever the head looks at:
/// world.set_eyes(hero, Some(Eyes::new()))?;
/// // The eyes on someone else's face (the head follows if a look-at is set):
/// world.set_eyes(hero, Some(Eyes::new().look_at(stranger + Vec3::Y * 1.65)))?;
/// world.blink(hero)?; // one blink now (a flinch, dust)
/// # Ok(()) }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Eyes {
    /// A world point the eyes rest on. `None`: whatever the head's look-at
    /// looks at, or straight ahead.
    pub look: Option<Vec3>,
    /// Blinks a minute on average (people: 15 to 20; 0: only
    /// [`crate::World::blink`]).
    pub blinks_per_minute: f32,
    /// Seconds one blink takes, closing fast and opening slower.
    pub blink_s: f32,
    /// How far the small darts go, in degrees (0: the eyes hold still).
    pub darts_deg: f32,
    /// Seconds between darts on average.
    pub dart_every_s: f32,
    /// How far the upper lids follow the eyes down, 0 to 1 (as a share of
    /// a blink at the lowest look).
    pub lid_follow: f32,
    /// Most the eyes turn left or right of the head, in degrees.
    pub max_yaw_deg: f32,
    /// Most the eyes turn up or down, in degrees.
    pub max_pitch_deg: f32,
    /// How fast the gaze moves to a new point, per second (eyes are much
    /// quicker than a head: they arrive first, and the head follows).
    pub response: f32,
    /// The morph targets that close the lids. Empty: found by name.
    pub blink_morphs: Vec<String>,
    /// Varies the blink and dart timing between characters (0: from the
    /// entity).
    pub seed: u64,
}

impl Default for Eyes {
    fn default() -> Self {
        Self {
            look: None,
            blinks_per_minute: 17.0,
            blink_s: 0.24,
            darts_deg: 1.2,
            dart_every_s: 0.9,
            lid_follow: 0.4,
            max_yaw_deg: 35.0,
            max_pitch_deg: 25.0,
            response: 18.0,
            blink_morphs: Vec::new(),
            seed: 0,
        }
    }
}

impl Eyes {
    /// Blinks, darts and a gaze that follows the head's look-at.
    pub fn new() -> Self {
        Self::default()
    }
    /// Rest the eyes on a world point (call again to follow it).
    pub fn look_at(mut self, target: impl Into<Vec3>) -> Self {
        self.look = Some(target.into());
        self
    }
    pub fn blinks_per_minute(mut self, n: f32) -> Self {
        self.blinks_per_minute = n;
        self
    }
    pub fn blink_time(mut self, seconds: f32) -> Self {
        self.blink_s = seconds;
        self
    }
    /// Dart size in degrees (0: none).
    pub fn darts(mut self, deg: f32) -> Self {
        self.darts_deg = deg;
        self
    }
    pub fn lid_follow(mut self, share: f32) -> Self {
        self.lid_follow = share;
        self
    }
    pub fn limits(mut self, max_yaw_deg: f32, max_pitch_deg: f32) -> Self {
        self.max_yaw_deg = max_yaw_deg;
        self.max_pitch_deg = max_pitch_deg;
        self
    }
    pub fn response(mut self, per_second: f32) -> Self {
        self.response = per_second;
        self
    }
    /// The morph targets that close the lids, when their names aren't
    /// one of the usual ones.
    pub fn blink_morphs(mut self, names: &[&str]) -> Self {
        self.blink_morphs = names.iter().map(|s| s.to_string()).collect();
        self
    }
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn validate(&self) -> EngineResult<()> {
        let bad = |what: &str, v: f32| {
            Err(EngineError::InvalidValue(format!(
                "eyes: {what} {v} is out of range"
            )))
        };
        if let Some(p) = self.look {
            if !p.is_finite() {
                return Err(EngineError::InvalidValue(
                    "eyes: look point is not finite".into(),
                ));
            }
        }
        for (what, v, lo, hi) in [
            ("blinks_per_minute", self.blinks_per_minute, 0.0, 120.0),
            ("blink_s", self.blink_s, 0.05, 2.0),
            ("darts_deg", self.darts_deg, 0.0, 15.0),
            ("dart_every_s", self.dart_every_s, 0.05, 30.0),
            ("lid_follow", self.lid_follow, 0.0, 1.0),
            ("max_yaw_deg", self.max_yaw_deg, 0.0, 60.0),
            ("max_pitch_deg", self.max_pitch_deg, 0.0, 50.0),
            ("response", self.response, 0.1, 200.0),
        ] {
            if !(v.is_finite() && (lo..=hi).contains(&v)) {
                return bad(what, v);
            }
        }
        Ok(())
    }
}

/// What a character's eyes are doing, for checks and HUDs
/// ([`crate::World::eyes`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EyeReport {
    /// How closed the lids are now, 0 open to 1 shut (blink and lid follow).
    pub lids: f32,
    /// Blinks begun since the eyes were set.
    pub blinks: u32,
    /// Darts made since the eyes were set.
    pub darts: u32,
    /// Eye joints turned (0 when the model has none: blinks only).
    pub eye_joints: usize,
    /// Blink morphs found (0: the eyes move but don't blink).
    pub blink_morphs: usize,
}

/// One eye: its joint and the way it looks, in its own frame.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Eye {
    pub joint: usize,
    pub forward: Vec3,
}

/// The eyes' running state on an animator.
#[derive(Clone, Debug)]
pub(crate) struct EyeState {
    pub settings: Eyes,
    pub eyes: Vec<Eye>,
    /// Joint the eyes are measured against (the head), its forward and up
    /// in its own frame.
    pub head: Option<(usize, Vec3, Vec3)>,
    /// The eyes' midpoint in the bind pose (model space).
    pub center: Vec3,
    pub blink_morphs: Vec<usize>,
    rng: u64,
    next_blink: f32,
    blink_t: Option<f32>,
    last_blink: f32,
    next_dart: f32,
    /// Current dart (yaw, pitch) in degrees.
    pub dart: (f32, f32),
    /// The eased gaze point (model space); `None`: straight ahead.
    pub gaze: Option<Vec3>,
    /// Lids closed now, 0..1.
    pub lids: f32,
    pub blinks: u32,
    pub darts: u32,
}

/// Squash a joint or morph name into lowercase words: `FACIAL_L_Eye` ->
/// facial, l, eye; `mixamorig:LeftEye` -> mixamorig, left, eye.
fn words(name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut prev_lower = false;
    for c in name.chars() {
        if !c.is_alphanumeric() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            prev_lower = false;
            continue;
        }
        if c.is_uppercase() && prev_lower && !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
        prev_lower = c.is_lowercase() || c.is_ascii_digit();
        cur.extend(c.to_lowercase());
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Which side a set of name words is on: Some(true) left, Some(false) right.
fn side(w: &[String]) -> Option<bool> {
    if w.iter().any(|s| s == "l" || s == "left") {
        Some(true)
    } else if w.iter().any(|s| s == "r" || s == "right") {
        Some(false)
    } else {
        None
    }
}

/// The eye joints, left first: names with the word "eye" (or "eyeball")
/// and a side, but no lid, brow, lash, target or control.
pub(crate) fn find_eye_joints(skeleton: &Skeleton) -> Vec<usize> {
    let mut found: [Option<usize>; 2] = [None, None];
    for (i, name) in skeleton.joint_names.iter().enumerate() {
        let w = words(name);
        let is_eye = w.iter().any(|s| s == "eye" || s == "eyeball");
        let other = w.iter().any(|s| {
            matches!(
                s.as_str(),
                "lid"
                    | "eyelid"
                    | "brow"
                    | "lash"
                    | "socket"
                    | "target"
                    | "parallel"
                    | "ctrl"
                    | "control"
                    | "look"
                    | "aim"
                    | "end"
                    | "tip"
                    | "nub"
            )
        });
        if !is_eye || other {
            continue;
        }
        if let Some(left) = side(&w) {
            let slot = &mut found[if left { 0 } else { 1 }];
            if slot.is_none() {
                *slot = Some(i);
            }
        }
    }
    found.into_iter().flatten().collect()
}

/// The morph targets that close the lids: a both-eyes blink if there is
/// one, else a left and right pair.
pub(crate) fn find_blink_morphs(model: &AnimatedModel, wanted: &[String]) -> Vec<usize> {
    let targets = &model.morph_targets;
    if !wanted.is_empty() {
        return wanted
            .iter()
            .filter_map(|w| targets.iter().position(|t| t == w))
            .collect();
    }
    let closes = |w: &[String]| {
        let joined: String = w.concat();
        joined.contains("blink")
            || joined.contains("eyesclosed")
            || joined.contains("eyeclose")
            || joined.contains("eyesclose")
    };
    let mut both = Vec::new();
    let mut sided = Vec::new();
    for (i, t) in targets.iter().enumerate() {
        let w = words(t);
        if !closes(&w) {
            continue;
        }
        let joined: String = w.concat();
        let sided_name =
            side(&w).is_some() || joined.ends_with("left") || joined.ends_with("right");
        if sided_name {
            sided.push(i);
        } else {
            both.push(i);
        }
    }
    if !both.is_empty() {
        both.truncate(1);
        both
    } else {
        sided.truncate(2);
        sided
    }
}

fn rotation_of(m: Mat4) -> Quat {
    m.to_scale_rotation_translation().1.normalize()
}

/// A number in 0..1 from a splitmix64 stream.
fn next(rng: &mut u64) -> f32 {
    *rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *rng;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 40) as f32 / (1u64 << 24) as f32
}

impl EyeState {
    pub(crate) fn new(model: &AnimatedModel, settings: Eyes, seed: u64) -> EngineResult<Self> {
        settings.validate()?;
        let skeleton = &model.skeleton;
        let mut bind = Vec::new();
        globals_from_locals(skeleton, &model.bind_local, &mut bind);
        let eyes: Vec<Eye> = find_eye_joints(skeleton)
            .into_iter()
            .map(|j| Eye {
                joint: j,
                forward: rotation_of(bind[j]).inverse() * Vec3::Z,
            })
            .collect();
        let blink_morphs = find_blink_morphs(model, &settings.blink_morphs);
        if eyes.is_empty() && blink_morphs.is_empty() {
            return Err(EngineError::InvalidValue(
                "eyes: the model has no eye joints (FACIAL_L_Eye, eye_l, LeftEye, eye.L; \
                 AnimatedModel::rig_eyes makes them from eye meshes) and no blink morph"
                    .into(),
            ));
        }
        if !settings.blink_morphs.is_empty() && blink_morphs.len() != settings.blink_morphs.len() {
            return Err(EngineError::InvalidValue(format!(
                "eyes: blink morphs {:?} not all found (the model has {:?})",
                settings.blink_morphs, model.morph_targets
            )));
        }
        // The head: the eyes' common parent, else a joint named head.
        let head = eyes
            .first()
            .and_then(|e| skeleton.parents[e.joint])
            .or_else(|| skeleton.joint_index("head"))
            .map(|h| {
                let r = rotation_of(bind[h]).inverse();
                (h, r * Vec3::Z, r * Vec3::Y)
            });
        let center = if eyes.is_empty() {
            head.map_or(Vec3::ZERO, |(h, _, _)| bind[h].w_axis.truncate())
        } else {
            eyes.iter()
                .map(|e| bind[e.joint].w_axis.truncate())
                .sum::<Vec3>()
                / eyes.len() as f32
        };
        let mut rng = seed ^ settings.seed.rotate_left(17) ^ 0x5EED_E7E5;
        let first_blink = 0.3 + next(&mut rng) * 2.5;
        let first_dart = next(&mut rng) * settings.dart_every_s;
        Ok(Self {
            settings,
            eyes,
            head,
            center,
            blink_morphs,
            rng,
            next_blink: first_blink,
            blink_t: None,
            last_blink: 10.0,
            next_dart: first_dart,
            dart: (0.0, 0.0),
            gaze: None,
            lids: 0.0,
            blinks: 0,
            darts: 0,
        })
    }

    /// New settings, keeping the timers and gaze running.
    pub(crate) fn update(&mut self, model: &AnimatedModel, settings: Eyes) -> EngineResult<()> {
        let fresh = Self::new(model, settings.clone(), 0)?;
        self.blink_morphs = fresh.blink_morphs;
        self.settings = settings;
        Ok(())
    }

    /// The model changed (an outfit): find the blink morphs again by name.
    pub(crate) fn rebind_morphs(&mut self, model: &AnimatedModel) {
        self.blink_morphs = find_blink_morphs(model, &self.settings.blink_morphs);
    }

    pub(crate) fn report(&self) -> EyeReport {
        EyeReport {
            lids: self.lids,
            blinks: self.blinks,
            darts: self.darts,
            eye_joints: self.eyes.len(),
            blink_morphs: self.blink_morphs.len(),
        }
    }

    /// Start a blink now (unless one is closing the lids already).
    pub(crate) fn blink(&mut self) {
        if self.blink_t.is_none_or(|t| t > self.settings.blink_s * 0.5) {
            self.blink_t = Some(0.0);
            self.blinks += 1;
            self.last_blink = 0.0;
        }
    }

    /// How closed a blink is `t` seconds after it began.
    fn blink_curve(&self, t: f32) -> f32 {
        let d = self.settings.blink_s;
        let (close, hold) = (d * 0.3, d * 0.08);
        let open = d - close - hold;
        let s = |x: f32| {
            let x = x.clamp(0.0, 1.0);
            x * x * (3.0 - 2.0 * x)
        };
        if t < close {
            s(t / close)
        } else if t < close + hold {
            1.0
        } else {
            1.0 - s((t - close - hold) / open)
        }
    }

    /// Advance blinks and darts and ease the gaze. `to_model` takes world
    /// points into the character's space; `look` is the head's look-at, if
    /// any: (its eased point in model space, its weight, its pitch limit).
    pub(crate) fn tick(&mut self, dt: f32, to_model: Mat4, look: Option<(Vec3, f32, f32)>) {
        let dt = dt.max(0.0);
        let s = &self.settings;
        let own_look = s.look;
        let (response, dart_every, darts_deg, bpm, lid_follow, max_pitch) = (
            s.response,
            s.dart_every_s,
            s.darts_deg,
            s.blinks_per_minute,
            s.lid_follow,
            s.max_pitch_deg,
        );
        // Where to look.
        let want = match (own_look, look) {
            (Some(p), _) => Some(to_model.transform_point3(p)),
            (None, Some((p, w, _))) if w > 0.05 => Some(p),
            _ => None,
        };
        let center = self.center;
        let dir = move |p: Vec3| (p - center).normalize_or_zero();
        // A big jump of the gaze comes with a blink, as it does in people.
        if let (Some(w), Some(g)) = (want, self.gaze) {
            if dir(w).dot(dir(g)) < 25f32.to_radians().cos() && self.last_blink > 0.6 {
                self.blink();
            }
        }
        let k = 1.0 - (-response * dt).exp();
        self.gaze = match (want, self.gaze) {
            (Some(w), Some(g)) => Some(g + (w - g) * k),
            (Some(w), None) => {
                // From straight ahead: start at a point ahead at the same distance.
                let ahead = self.center + Vec3::Z * (w - self.center).length().max(0.3);
                Some(ahead + (w - ahead) * k)
            }
            (None, Some(g)) => {
                let ahead = self.center + Vec3::Z * (g - self.center).length().max(0.3);
                let n = g + (ahead - g) * k;
                (n.distance(ahead) > 1e-3).then_some(n)
            }
            (None, None) => None,
        };
        // Darts: small quick jumps, then rest.
        self.next_dart -= dt;
        if self.next_dart <= 0.0 {
            self.next_dart = dart_every * (0.35 + 1.3 * next(&mut self.rng));
            if darts_deg > 0.0 {
                let a = next(&mut self.rng) * std::f32::consts::TAU;
                let r = darts_deg * (0.3 + 0.7 * next(&mut self.rng));
                // Back toward the middle half the time, as eyes do.
                self.dart = if next(&mut self.rng) < 0.4 {
                    (0.0, 0.0)
                } else {
                    (r * a.cos(), r * 0.6 * a.sin())
                };
                self.darts += 1;
            }
        }
        // Blinks.
        self.last_blink += dt;
        match self.blink_t {
            Some(t) => {
                let t = t + dt;
                self.blink_t = (t < self.settings.blink_s).then_some(t);
            }
            None if bpm > 0.0 => {
                self.next_blink -= dt;
                if self.next_blink <= 0.0 {
                    let mean = 60.0 / bpm;
                    // Now and then a double blink.
                    self.next_blink = if next(&mut self.rng) < 0.1 {
                        self.settings.blink_s + 0.12
                    } else {
                        mean * (0.3 + 1.4 * next(&mut self.rng))
                    };
                    self.blink();
                }
            }
            None => {}
        }
        let blink = self.blink_t.map_or(0.0, |t| self.blink_curve(t));
        // Upper lids follow the eyes down: the eyes' pitch below the head,
        // less what a look-at turned the head itself.
        let mut pitch = self.dart.1;
        if let Some(g) = self.gaze {
            let mut p = dir(g).y.clamp(-1.0, 1.0).asin().to_degrees();
            if let Some((lp, w, head_max)) = look {
                let hp = dir(lp).y.clamp(-1.0, 1.0).asin().to_degrees();
                p -= hp.clamp(-head_max, head_max) * w.clamp(0.0, 1.0);
            }
            pitch += p.clamp(-max_pitch, max_pitch);
        }
        let down = (-pitch / max_pitch.max(1.0)).clamp(0.0, 1.0);
        self.lids = blink.max(down * lid_follow);
    }

    /// Turn the eye joints toward the gaze (after look-at and aim turned
    /// the head), within the limits, plus the current dart.
    pub(crate) fn apply(
        &self,
        skeleton: &Skeleton,
        locals: &mut [(Vec3, Quat, Vec3)],
        global: &mut [Mat4],
    ) {
        let Some((head, head_fwd, head_up)) = self.head else {
            return;
        };
        let hr = rotation_of(global[head]);
        let fwd = (hr * head_fwd).normalize();
        let up = (hr * head_up - fwd * (hr * head_up).dot(fwd)).normalize_or_zero();
        if up == Vec3::ZERO {
            return;
        }
        let right = up.cross(fwd);
        let s = &self.settings;
        for eye in &self.eyes {
            let pos = global[eye.joint].w_axis.truncate();
            let d = self.gaze.map_or(fwd, |g| (g - pos).normalize_or(fwd));
            // Into the head's frame: yaw about up (left positive) and pitch.
            let (x, y, z) = (d.dot(right), d.dot(up), d.dot(fwd));
            let yaw = x.atan2(z.max(1e-4)).to_degrees();
            let pitch = y.clamp(-1.0, 1.0).asin().to_degrees();
            let yaw = (yaw.clamp(-s.max_yaw_deg, s.max_yaw_deg) + self.dart.0).to_radians();
            let pitch = (pitch.clamp(-s.max_pitch_deg, s.max_pitch_deg) + self.dart.1).to_radians();
            let want = (fwd * (yaw.cos() * pitch.cos())
                + right * (yaw.sin() * pitch.cos())
                + up * pitch.sin())
            .normalize();
            let now = (rotation_of(global[eye.joint]) * eye.forward).normalize();
            let turn = Quat::from_rotation_arc(now, want);
            crate::anim_ik::turn_joint(skeleton, locals, global, eye.joint, turn);
        }
    }
}

impl AnimatedModel {
    /// Gives a model whose eyes are plain meshes on the head (MakeHuman,
    /// many exports) an eye joint for each, so [`crate::World::set_eyes`]
    /// can turn them: the meshes whose material (or node) name starts with
    /// `material` are split into left and right, each side gets a joint
    /// `eye_l` / `eye_r` at its eyeball's centre under the joint that
    /// moved it, and its vertices follow that joint alone. Returns how many
    /// joints it added: 0 when the model has eye joints already. Call before
    /// spawning (and before [`AnimatedModel::attach`]).
    pub fn rig_eyes(&mut self, material: &str) -> EngineResult<usize> {
        if !find_eye_joints(&self.skeleton).is_empty() {
            return Ok(0);
        }
        let meshes: Vec<usize> = (0..self.meshes.len())
            .filter(|&i| self.meshes[i].material.starts_with(material))
            .collect();
        if meshes.is_empty() {
            return Err(EngineError::InvalidValue(format!(
                "rig_eyes: no mesh whose material starts with {material:?}"
            )));
        }
        let n = self.skeleton.joint_names.len();
        if n + 2 > crate::anim::MAX_JOINTS {
            return Err(EngineError::ResourceLimit(format!(
                "rig_eyes: the skeleton has {n} joints; two more pass {}",
                crate::anim::MAX_JOINTS
            )));
        }
        // The middle between the eyes, then each side's bounds and the
        // joint that moved most of it.
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for &m in &meshes {
            for p in &self.meshes[m].positions {
                lo = lo.min(p.x);
                hi = hi.max(p.x);
            }
        }
        if lo > hi {
            return Err(EngineError::InvalidValue(
                "rig_eyes: the eye meshes are empty".into(),
            ));
        }
        let mid = (lo + hi) * 0.5;
        let mut bounds = [(Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)); 2];
        let mut votes = vec![[0.0f32; 2]; n];
        for &m in &meshes {
            let mesh = &self.meshes[m];
            for (v, p) in mesh.positions.iter().enumerate() {
                let s = usize::from(p.x < mid); // 0 left (+X), 1 right
                bounds[s].0 = bounds[s].0.min(*p);
                bounds[s].1 = bounds[s].1.max(*p);
                for k in 0..4 {
                    let j = mesh.joints[v][k] as usize;
                    if j < n {
                        votes[j][s] += mesh.weights[v][k];
                    }
                }
            }
        }
        let mut added = 0;
        let mut new_joint = [None; 2];
        for s in 0..2 {
            let (a, b) = bounds[s];
            if a.x > b.x {
                continue; // nothing on this side (a single eye)
            }
            let parent = (0..n)
                .max_by(|&x, &y| votes[x][s].total_cmp(&votes[y][s]))
                .filter(|&j| votes[j][s] > 0.0);
            let Some(parent) = parent else {
                return Err(EngineError::InvalidValue(
                    "rig_eyes: the eye meshes aren't skinned to any joint".into(),
                ));
            };
            let center = (a + b) * 0.5;
            // At rest the joint sits on the eyeball's centre, turned like its
            // parent, so the vertices stay where they were.
            let at = self.skeleton.inverse_bind[parent].transform_point3(center);
            let inverse_bind = Mat4::from_translation(-at) * self.skeleton.inverse_bind[parent];
            self.skeleton
                .joint_names
                .push(if s == 0 { "eye_l" } else { "eye_r" }.to_string());
            self.skeleton.parents.push(Some(parent));
            self.skeleton.inverse_bind.push(inverse_bind);
            self.skeleton.joint_node_indices.push(usize::MAX);
            self.skeleton.root_transforms.push(Mat4::IDENTITY);
            self.bind_local.push((at, Quat::IDENTITY, Vec3::ONE));
            for clip in &mut self.clips {
                clip.channels.push(JointChannels::default());
            }
            new_joint[s] = Some((self.skeleton.joint_names.len() - 1) as u16);
            added += 1;
        }
        for &m in &meshes {
            let mesh = &mut self.meshes[m];
            for v in 0..mesh.positions.len() {
                let s = usize::from(mesh.positions[v].x < mid);
                if let Some(j) = new_joint[s] {
                    mesh.joints[v] = [j, 0, 0, 0];
                    mesh.weights[v] = [1.0, 0.0, 0.0, 0.0];
                }
            }
        }
        Ok(added)
    }
}

impl AnimatedModel {
    /// Repairs low-detail eye meshes (decimated exports, distant LODs)
    /// whose material (or node) name starts with `material`: each triangle
    /// is split in sixteen with the new points on the eyeball, the texture
    /// coordinates are rebuilt from the shape as a polar map around each
    /// eyeball's axis (the iris at `iris_center` in UV, as far out per
    /// degree as the old map was on the whole), and the normals point
    /// straight out from the eyeball's centre. A damaged map draws the iris
    /// as a jagged star; big triangles bend a round iris into a polygon;
    /// facetted normals break the white's shading and the catchlight into
    /// triangles. The texture must be painted as a polar map, as
    /// MetaHuman's and most eye textures are. Morph targets keep working.
    /// Returns how many eyes it repaired.
    pub fn repair_eyes(&mut self, material: &str, iris_center: [f32; 2]) -> EngineResult<usize> {
        let mut eyes = 0;
        for mesh in self
            .meshes
            .iter_mut()
            .filter(|m| m.material.starts_with(material))
        {
            eyes += repair_eye_mesh(mesh, iris_center);
        }
        if eyes == 0 {
            return Err(EngineError::InvalidValue(format!(
                "repair_eyes: no eye mesh whose material starts with {material:?}"
            )));
        }
        Ok(eyes)
    }
}

/// One eyeball of a mesh: its centre, axis, frame and texture scale.
struct Ball {
    center: Vec3,
    axis: Vec3,
    right: Vec3,
    up: Vec3,
    /// UV radius per radian from the axis.
    rate: f32,
}

fn repair_eye_mesh(mesh: &mut crate::anim::SkinMesh, iris_center: [f32; 2]) -> usize {
    let n = mesh.positions.len();
    if n < 8 || mesh.uvs.len() != n || mesh.normals.len() != n {
        return 0;
    }
    // One eye per mesh, or both side by side (split down the middle).
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for p in &mesh.positions {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    let size = hi - lo;
    let mid = (lo.x + hi.x) * 0.5;
    let two = size.x > 1.6 * size.y;
    let side = |p: Vec3| usize::from(two && p.x < mid);
    let mut balls: [Option<Ball>; 2] = [None, None];
    for (s, slot) in balls.iter_mut().enumerate() {
        let group: Vec<usize> = (0..n).filter(|&i| side(mesh.positions[i]) == s).collect();
        if group.len() < 8 {
            continue;
        }
        let Some(center) = fit_sphere(group.iter().map(|&i| mesh.positions[i])) else {
            continue;
        };
        // The axis: through the vertices mapped nearest the iris now.
        let dist = |i: usize| {
            let [u, v] = mesh.uvs[i];
            ((u - iris_center[0]).powi(2) + (v - iris_center[1]).powi(2)).sqrt()
        };
        let mut near = group.clone();
        near.sort_by(|&a, &b| dist(a).total_cmp(&dist(b)));
        let axis = near
            .iter()
            .take(6)
            .map(|&i| (mesh.positions[i] - center).normalize_or_zero())
            .sum::<Vec3>()
            .normalize_or_zero();
        if axis == Vec3::ZERO {
            continue;
        }
        let angle = |p: Vec3| {
            (p - center)
                .normalize_or(axis)
                .dot(axis)
                .clamp(-1.0, 1.0)
                .acos()
        };
        // How far out the texture goes per radian: as the old map had it,
        // by the median (damaged spots don't move it).
        let mut rates: Vec<f32> = group
            .iter()
            .filter_map(|&i| {
                let theta = angle(mesh.positions[i]);
                (theta > 0.2).then(|| dist(i) / theta)
            })
            .collect();
        if rates.is_empty() {
            continue;
        }
        rates.sort_by(f32::total_cmp);
        let right = Vec3::Y.cross(axis).normalize_or(Vec3::X);
        *slot = Some(Ball {
            center,
            axis,
            right,
            up: axis.cross(right),
            rate: rates[rates.len() / 2],
        });
    }
    if balls.iter().all(Option::is_none) {
        return 0;
    }
    // Split every triangle in four, twice; new points sit on the ball.
    let mut ball_of: Vec<usize> = mesh.positions.iter().map(|&p| side(p)).collect();
    for _ in 0..2 {
        let mut mids: std::collections::HashMap<(u32, u32), u32> = Default::default();
        let mut indices = Vec::with_capacity(mesh.indices.len() * 4);
        for tri in mesh.indices.chunks_exact(3) {
            let mut m = [0u32; 3];
            for (k, slot) in m.iter_mut().enumerate() {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                let key = (a.min(b), a.max(b));
                *slot = *mids.entry(key).or_insert_with(|| {
                    let (ia, ib) = (a as usize, b as usize);
                    let s = ball_of[ia];
                    let (pa, pb) = (mesh.positions[ia], mesh.positions[ib]);
                    let mut p = (pa + pb) * 0.5;
                    if let Some(ball) = &balls[s] {
                        let r = ((pa - ball.center).length() + (pb - ball.center).length()) * 0.5;
                        p = ball.center + (p - ball.center).normalize_or(ball.axis) * r;
                    }
                    mesh.positions.push(p);
                    mesh.normals.push(Vec3::Z);
                    let ca = mesh.colors.get(ia).copied();
                    let cb = mesh.colors.get(ib).copied();
                    if let (Some(ca), Some(cb)) = (ca, cb) {
                        mesh.colors.push((ca + cb) * 0.5);
                    }
                    mesh.uvs.push([0.0, 0.0]);
                    let (j, w) = (mesh.joints[ia], mesh.weights[ia]);
                    mesh.joints.push(j);
                    mesh.weights.push(w);
                    ball_of.push(s);
                    (mesh.positions.len() - 1) as u32
                });
            }
            let [a, b, c] = [tri[0], tri[1], tri[2]];
            indices.extend_from_slice(&[
                a, m[0], m[2], m[0], b, m[1], m[2], m[1], c, m[0], m[1], m[2],
            ]);
        }
        mesh.indices = indices;
    }
    // The polar map and the normals, from the shape.
    for i in 0..mesh.positions.len() {
        let Some(ball) = &balls[ball_of[i]] else {
            continue;
        };
        let d = (mesh.positions[i] - ball.center).normalize_or(ball.axis);
        let theta = d.dot(ball.axis).clamp(-1.0, 1.0).acos();
        let flat = (d - ball.axis * d.dot(ball.axis)).normalize_or_zero();
        let r = ball.rate * theta;
        mesh.uvs[i] = [
            iris_center[0] - r * flat.dot(ball.right),
            iris_center[1] - r * flat.dot(ball.up),
        ];
        mesh.normals[i] = d;
    }
    balls.iter().flatten().count()
}

/// The centre of the sphere that fits `points` best (least squares).
fn fit_sphere(points: impl Iterator<Item = Vec3>) -> Option<Vec3> {
    // |p|^2 = 2 c.p + (r^2 - |c|^2): linear in (c, k).
    let mut ata = [[0.0f64; 4]; 4];
    let mut atb = [0.0f64; 4];
    for p in points {
        let row = [2.0 * p.x as f64, 2.0 * p.y as f64, 2.0 * p.z as f64, 1.0];
        let b = p.length_squared() as f64;
        for i in 0..4 {
            for j in 0..4 {
                ata[i][j] += row[i] * row[j];
            }
            atb[i] += row[i] * b;
        }
    }
    // Gaussian elimination with partial pivoting.
    let mut m = [[0.0f64; 5]; 4];
    for i in 0..4 {
        m[i][..4].copy_from_slice(&ata[i]);
        m[i][4] = atb[i];
    }
    for col in 0..4 {
        let pivot = (col..4).max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))?;
        if m[pivot][col].abs() < 1e-18 {
            return None;
        }
        m.swap(col, pivot);
        for row in 0..4 {
            if row != col {
                let f = m[row][col] / m[col][col];
                let pivot_row = m[col];
                for (x, p) in m[row].iter_mut().zip(pivot_row).skip(col) {
                    *x -= f * p;
                }
            }
        }
    }
    let c = Vec3::new(
        (m[0][4] / m[0][0]) as f32,
        (m[1][4] / m[1][1]) as f32,
        (m[2][4] / m[2][2]) as f32,
    );
    c.is_finite().then_some(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "full"]
    fn words_split_names() {
        assert_eq!(words("FACIAL_L_Eye"), ["facial", "l", "eye"]);
        assert_eq!(words("mixamorig:LeftEye"), ["mixamorig", "left", "eye"]);
        assert_eq!(words("eyeBlinkLeft"), ["eye", "blink", "left"]);
        assert_eq!(words("eye.R"), ["eye", "r"]);
    }

    fn skeleton(names: &[&str]) -> Skeleton {
        let n = names.len();
        Skeleton {
            joint_names: names.iter().map(|s| s.to_string()).collect(),
            parents: (0..n).map(|i| i.checked_sub(1).map(|_| 0)).collect(),
            inverse_bind: vec![Mat4::IDENTITY; n],
            joint_node_indices: (0..n).collect(),
            root_transforms: vec![Mat4::IDENTITY; n],
        }
    }

    #[test]
    #[ignore = "full"]
    fn a_sphere_fit_finds_the_centre() {
        let c = Vec3::new(0.03, 1.6, 0.09);
        let pts = (0..40).map(|i| {
            let a = i as f32 * 0.7;
            let b = i as f32 * 0.31 - 1.0;
            c + Vec3::new(a.cos() * b.cos(), b.sin(), a.sin() * b.cos()) * 0.012
        });
        let got = fit_sphere(pts).unwrap();
        assert!(got.distance(c) < 1e-4, "{got}");
    }

    /// A head joint with two little eyeballs (8 points each) skinned to it,
    /// 3 cm apart, and a blink morph.
    fn two_eyes_on_a_head() -> AnimatedModel {
        use crate::anim::MeshMorph;
        let blink = MeshMorph {
            target: 0,
            vertices: vec![0],
            positions: vec![Vec3::new(0.0, -0.001, 0.0)],
            normals: vec![],
        };
        let mut m = crate::anim::tests::morph_model(vec![blink], &["eyeBlink"]);
        m.skeleton.joint_names = vec!["head".into()];
        let mesh = &mut m.meshes[0];
        mesh.material = "eyes".into();
        let (mut pos, mut idx) = (Vec::new(), Vec::new());
        for side in [-0.03f32, 0.03] {
            let base = pos.len() as u32;
            let c = Vec3::new(side, 1.6, 0.1);
            for i in 0..8 {
                let a = i as f32 * std::f32::consts::FRAC_PI_4;
                let y = if i % 2 == 0 { 0.006 } else { -0.006 };
                pos.push(c + Vec3::new(a.cos() * 0.01, y, a.sin() * 0.01));
            }
            for i in 0..6 {
                idx.extend_from_slice(&[base, base + i + 1, base + i + 2]);
            }
        }
        let n = pos.len();
        mesh.normals = vec![Vec3::Z; n];
        mesh.colors = vec![glam::Vec4::ONE; n];
        mesh.uvs = vec![[0.5, 0.5]; n];
        mesh.joints = vec![[0; 4]; n];
        mesh.weights = vec![[1.0, 0.0, 0.0, 0.0]; n];
        mesh.positions = pos;
        mesh.indices = idx;
        m
    }

    #[test]
    fn rig_eyes_adds_joints_that_keep_the_eyes_in_place() {
        let mut m = two_eyes_on_a_head();
        let before = m.meshes[0].positions.clone();
        assert_eq!(m.rig_eyes("eyes").unwrap(), 2);
        assert_eq!(m.rig_eyes("eyes").unwrap(), 0, "a second call adds none");
        assert_eq!(find_eye_joints(&m.skeleton).len(), 2);
        let a = crate::anim::Animator::new(std::sync::Arc::new(m.clone())).unwrap();
        let skin = a.joint_matrices();
        let mesh = &m.meshes[0];
        for (i, p) in before.iter().enumerate() {
            let j = mesh.joints[i][0] as usize;
            let moved = skin[j].transform_point3(mesh.positions[i]);
            assert!(moved.distance(*p) < 1e-5, "vertex {i}: {moved} vs {p}");
        }
        // The left eye (+X) is eye_l, at its ball's middle.
        let mut g = Vec::new();
        globals_from_locals(&m.skeleton, &m.bind_local, &mut g);
        let l = m.skeleton.joint_index("eye_l").unwrap();
        assert!(g[l].w_axis.truncate().distance(Vec3::new(0.03, 1.6, 0.1)) < 1e-4);
    }

    #[test]
    fn eyes_blink_dart_and_lay_the_blink_over_the_game_weights() {
        let mut m = two_eyes_on_a_head();
        m.rig_eyes("eyes").unwrap();
        let model = std::sync::Arc::new(m);
        let mut a = crate::anim::Animator::new(model.clone()).unwrap();
        a.set_morph_weight(0, 0.2).unwrap();
        let mut eyes = EyeState::new(&model, Eyes::new().blinks_per_minute(30.0), 7).unwrap();
        assert_eq!(eyes.report().eye_joints, 2);
        assert_eq!(eyes.report().blink_morphs, 1);
        let mut closed = 0.0f32;
        for _ in 0..600 {
            eyes.tick(1.0 / 60.0, Mat4::IDENTITY, None);
            closed = closed.max(eyes.lids);
        }
        let r = eyes.report();
        assert!(r.blinks >= 2 && r.darts >= 3, "{r:?}");
        assert!(closed > 0.95, "a blink shuts the lids: {closed}");
        // The drawn weight is the larger of the game's and the blink's.
        eyes.blink();
        eyes.tick(0.07, Mat4::IDENTITY, None);
        let lids = eyes.lids;
        a.eyes = Some(Box::new(eyes));
        assert!((a.shown_morph_weights()[0] - lids.max(0.2)).abs() < 1e-6);
        assert_eq!(a.morph_weights()[0], 0.2, "the game's own weight stays");
        // The eyes turn toward a point to the side.
        let mut e = EyeState::new(
            &model,
            Eyes::new().darts(0.0).look_at(Vec3::new(1.0, 1.6, 1.0)),
            1,
        )
        .unwrap();
        for _ in 0..60 {
            e.tick(1.0 / 60.0, Mat4::IDENTITY, None);
        }
        a.eyes = Some(Box::new(e));
        let mut scratch = crate::anim::PoseScratch::default();
        let mut out = Vec::new();
        a.write_pose(&mut scratch, &mut out);
        let l = model.skeleton.joint_index("eye_l").unwrap();
        let look = scratch.global[l].transform_vector3(Vec3::Z).normalize();
        let yaw = look.x.atan2(look.z).to_degrees();
        assert!((yaw - 35.0).abs() < 1.0, "turned to the yaw limit: {yaw}");
    }

    #[test]
    #[ignore = "full"]
    fn a_model_without_eyes_is_refused() {
        let m = crate::anim::tests::morph_model(Vec::new(), &[]);
        assert!(EyeState::new(&m, Eyes::new(), 0).is_err());
        assert!(Eyes::new().blinks_per_minute(-1.0).validate().is_err());
    }

    #[test]
    #[ignore = "full"]
    fn eye_joints_by_name() {
        let names = |s: &Skeleton, v: Vec<usize>| -> Vec<String> {
            v.into_iter().map(|i| s.joint_names[i].clone()).collect()
        };
        let mh = skeleton(&[
            "head",
            "FACIAL_L_EyelidUpperA",
            "FACIAL_R_Eye",
            "FACIAL_L_EyeParallel",
            "FACIAL_L_Eye",
        ]);
        assert_eq!(
            names(&mh, find_eye_joints(&mh)),
            ["FACIAL_L_Eye", "FACIAL_R_Eye"]
        );
        let mixamo = skeleton(&["mixamorig:Head", "mixamorig:LeftEye", "mixamorig:RightEye"]);
        assert_eq!(find_eye_joints(&mixamo), [1, 2]);
        let blender = skeleton(&["head", "eye.L", "eye.R", "eyebrow.L"]);
        assert_eq!(find_eye_joints(&blender), [1, 2]);
        let none = skeleton(&["head", "brow_l", "lid_l"]);
        assert!(find_eye_joints(&none).is_empty());
    }
}
