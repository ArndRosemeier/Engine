//! Which patches of a planet are drawn this frame, and which are made next.
//!
//! A patch gives way to its four children once the eye is nearer than
//! [`reach`] of theirs. Children are drawn only when all that show of them
//! are on the card; until then their parent stands in. At the far end of its
//! reach a patch has folded into its parent's shape, and a new one starts
//! folded, so neither a border between two levels nor a patch that comes in
//! late shows.

use super::cube::PatchKey;
use super::patch::Patch;
use super::{Globe, GlobePlace};
use crate::fast_map::{HashMap, HashSet};
use glam::{DVec3, Vec3};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

/// Patches the card holds.
pub(crate) const SLOTS: usize = 768;
/// Finest level: patches of 150 m on a planet of Earth's size, a texel a
/// metre. Nearer by there is streamed land.
const FINEST: u8 = 16;
/// Jobs under way at once: few, so a turn of the eye is soon served.
const JOBS: usize = 12;
/// Seconds a new patch takes to unfold.
const UNFOLD_S: f32 = 0.5;

/// Metres from the eye to which patches of `size` metres are drawn.
pub(crate) fn reach(size: f64, detail: f32) -> f64 {
    size * 6.0 * f64::from(detail)
}

/// What is asked of the tree for one frame.
pub(crate) struct Look {
    /// The eye from the planet's middle, on its axes.
    pub eye: DVec3,
    /// The view's edges through the eye, pointing in, on the planet's axes.
    pub sides: [Vec3; 4],
    /// Nothing nearer than this needs to be finer than there: the streamed
    /// land covers it.
    pub covered_m: f64,
    pub time: f32,
}

/// One patch to draw.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Draw {
    pub key: PatchKey,
    pub slot: u32,
    /// Its parent's slot, whose maps it starts out with.
    pub parent: u32,
    /// Its middle, from the planet's.
    pub middle: DVec3,
    /// 1 when new, 0 once unfolded.
    pub folded: f32,
}

struct Held {
    slot: u32,
    middle: DVec3,
    /// About its middle, from it, raised ground and all.
    around: f64,
    used: u64,
    shown_at: Option<f32>,
}

/// A patch that has just been made, for the card.
pub(crate) struct Upload {
    pub slot: u32,
    pub patch: Patch,
}

pub(crate) struct Tree {
    globe: Globe,
    held: HashMap<PatchKey, Held>,
    free: Vec<u32>,
    /// Being made.
    under_way: HashSet<PatchKey>,
    done: Sender<(PatchKey, Patch)>,
    made: Mutex<Receiver<(PatchKey, Patch)>>,
    pub uploads: Vec<Upload>,
    pub draws: Vec<Draw>,
    /// Nearest and largest first.
    wanted: Vec<(f64, PatchKey)>,
    frame: u64,
    /// A patch found no room.
    full: bool,
}

impl Tree {
    pub fn new(globe: Globe) -> Self {
        let (done, made) = channel();
        Self {
            globe,
            held: HashMap::default(),
            free: (0..SLOTS as u32).rev().collect(),
            under_way: HashSet::default(),
            done,
            made: Mutex::new(made),
            uploads: Vec::new(),
            draws: Vec::new(),
            wanted: Vec::new(),
            frame: 0,
            full: false,
        }
    }

    pub fn globe(&self) -> &Globe {
        &self.globe
    }

    /// Whether anything the last look asked for is still being made.
    pub fn is_behind(&self) -> bool {
        !self.wanted.is_empty() || !self.under_way.is_empty()
    }

    /// Choose what is drawn and start on what is missing. With `all` it waits
    /// until nothing is.
    pub fn look(&mut self, look: &Look, all: bool) {
        self.full = false;
        loop {
            self.frame += 1;
            self.take_made();
            self.draws.clear();
            self.wanted.clear();
            for root in PatchKey::roots() {
                self.visit(root, look);
            }
            self.wanted.sort_by(|a, b| a.0.total_cmp(&b.0));
            self.start();
            if !all || !self.is_behind() || self.full {
                break;
            }
            // Wait for one, and take what else is there.
            let next = self.made.get_mut().expect("only held here").recv();
            if let Ok((key, patch)) = next {
                self.hold(key, patch);
            }
        }
        for d in &mut self.draws {
            let held = self.held.get_mut(&d.key).expect("drawn ones are held");
            // The same picture every time where it waits for all: nothing is
            // caught unfolding.
            let shown = *held.shown_at.get_or_insert(look.time);
            d.folded = match all {
                true => 0.0,
                false => 1.0 - ((look.time - shown) / UNFOLD_S).clamp(0.0, 1.0),
            };
        }
    }

    /// Draws `key`, or its children where they are wanted and there. False
    /// when it is not there itself.
    fn visit(&mut self, key: PatchKey, look: &Look) -> bool {
        let radius = self.globe.radius_m();
        let size = key.size(radius);
        let (middle, around) = match self.held.get_mut(&key) {
            Some(h) => {
                h.used = self.frame;
                (h.middle, h.around)
            }
            None => {
                let high = f64::from(self.globe.land.highest_m());
                (key.direction(0.5, 0.5) * radius, size * 0.78 + high)
            }
        };
        let to = middle - look.eye;
        let far = (to.length() - around).max(1.0);
        if !self.in_sight(middle, around, to, look) {
            // Out of sight, it is missed by nobody.
            return true;
        }
        let here = self.held.contains_key(&key);
        if !here {
            self.wanted.push((far / size, key));
            return false;
        }
        let split =
            key.level < FINEST && far.max(look.covered_m) < reach(size * 0.5, self.globe.detail);
        if split {
            let children = key.children();
            let before = self.draws.len();
            let mut whole = true;
            for child in children {
                whole &= self.visit(child, look);
            }
            if whole {
                return true;
            }
            self.draws.truncate(before);
        }
        let parent = key.parent().and_then(|p| self.held.get(&p)).map(|p| p.slot);
        let h = &self.held[&key];
        self.draws.push(Draw {
            key,
            slot: h.slot,
            parent: parent.unwrap_or(h.slot),
            middle: h.middle,
            folded: 0.0,
        });
        true
    }

    fn in_sight(&self, middle: DVec3, around: f64, to: DVec3, look: &Look) -> bool {
        let near = to.as_vec3();
        if look.sides.iter().any(|s| f64::from(s.dot(near)) < -around) {
            return false;
        }
        // Behind the planet's own bulge: farther round it than the eye sees
        // and the highest ground looks over.
        let radius = self.globe.radius_m();
        let floor = if self.globe.land.has_sea() {
            radius
        } else {
            radius - f64::from(self.globe.land.highest_m())
        };
        let eye = look.eye.length();
        let over = |r: f64| (floor / r.max(floor)).acos();
        let sees = over(eye) + over(radius + f64::from(self.globe.land.highest_m()));
        let angle = look.eye.angle_between(middle);
        angle < sees + around / radius
    }

    fn start(&mut self) {
        let room = JOBS.saturating_sub(self.under_way.len());
        let mut started = 0;
        for i in 0..self.wanted.len() {
            if started == room {
                break;
            }
            let key = self.wanted[i].1;
            if self.under_way.contains(&key) {
                continue;
            }
            started += 1;
            self.under_way.insert(key);
            let (land, done) = (self.globe.land.clone(), self.done.clone());
            crate::parallel::background_pool().spawn(move || {
                // Nobody listens once the globe is gone.
                let _ = done.send((key, Patch::build(&*land, key)));
            });
        }
    }

    fn take_made(&mut self) {
        loop {
            let next = self.made.get_mut().expect("only held here").try_recv();
            let Ok((key, patch)) = next else { break };
            self.hold(key, patch);
        }
    }

    fn hold(&mut self, key: PatchKey, patch: Patch) {
        self.under_way.remove(&key);
        let Some(slot) = self.free.pop().or_else(|| self.forget_oldest()) else {
            // More is in sight than the card holds: the coarser one stays.
            self.full = true;
            return;
        };
        let size = key.size(self.globe.radius_m());
        // The middle of its ground, and a ball round it.
        let high = f64::from(patch.low.abs().max(patch.high.abs()));
        self.held.insert(
            key,
            Held {
                slot,
                middle: patch.middle,
                around: size * 0.78 + high,
                used: self.frame,
                shown_at: None,
            },
        );
        self.uploads.retain(|u| u.slot != slot);
        self.uploads.push(Upload { slot, patch });
    }

    /// Frees the slot nobody has looked at for longest: none that was drawn,
    /// or led to one drawn, in the last frames.
    fn forget_oldest(&mut self) -> Option<u32> {
        let (key, used) = self
            .held
            .iter()
            .map(|(k, h)| (*k, h.used))
            .min_by_key(|&(k, used)| (used, std::cmp::Reverse(k.level), k))?;
        (used + 2 < self.frame).then(|| self.held.remove(&key).expect("just found").slot)
    }
}

/// What lights a globe with air where its sun is down: the night that
/// everything near the eye stands in, so the two look alike.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct NightLight {
    /// Towards the moons, or overhead without any.
    pub toward: Vec3,
    pub key: Vec3,
    /// What level ground gets from the sky.
    pub sky: Vec3,
    /// The air's own glow where it is thick.
    pub glow: Vec3,
    /// How much of the sky's air is above the eye: 0 out in space.
    pub air: f32,
}

/// One frame of a globe, as the renderer draws it.
#[derive(Clone, Debug)]
pub(crate) struct GlobeFrame {
    pub night: NightLight,
    pub place: GlobePlace,
    pub radius: f64,
    pub detail: f32,
    pub sea: bool,
    pub water: Vec3,
    /// The eye's height above the radius, and the way up there.
    pub altitude: f64,
    pub up: Vec3,
    pub sun: Vec3,
    /// How much of the sky is the globe's own air (the rest is the sky's).
    pub own_sky: f32,
    /// Metres round the eye that streamed land covers (0: none).
    pub ground_reach: f32,
    pub draws: Arc<Vec<Draw>>,
    pub air: Option<Arc<crate::atmosphere::GlobeAir>>,
    pub clouds: Option<CloudFrame>,
}

/// A globe's clouds in one frame.
#[derive(Clone, Debug)]
pub(crate) struct CloudFrame {
    pub map: Arc<super::sky_map::CloudMap>,
    pub like: crate::clouds::VolumetricClouds,
    /// The eye in the clouds' noise, in periods of it, on the planet's axes.
    pub eye: Vec3,
}
