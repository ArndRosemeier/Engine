//! Finds things that look solid and stop nobody: a pillar without a body, a
//! wreck one swims through, a stall whose counter is only a picture.
//!
//! What a scene draws and what it lets a body bump into are two lists, and
//! nothing says so when something is missing from the second. The finder
//! compares them: wherever a body could stand or swim, a firm surface must
//! have something solid within reach. What has not is reported in spots.
//!
//! - **In a running app, no code:** `ENGINE_WALK_THROUGH=1` (or a radius in
//!   metres) prints what one can walk through round the camera and marks it
//!   with orange posts, the way `ENGINE_FLOATING` does for what hangs.
//! - **In code:** [`World::find_walk_through`](crate::world::World::find_walk_through).
//! - **What is passed on purpose** (a curtain, a heap of straw) says so:
//!   [`World::set_passable`](crate::world::World::set_passable).
//!
//! To give a thing its body, take the boxes from its own mesh:
//! [`crate::solids::fit::fit`].
//!
//! Left out by themselves: leaves, grass and weed that swing, glass and other
//! see-through parts, cut-out pictures, what shines (flames, runes), what a
//! character wears, and everything too low to stop a step.

use crate::fast_map::{HashMap, HashSet};
use crate::mesh::BuiltMesh;
use crate::platform::time::Duration;
use crate::solids::fit::{cut, firm_triangles};
use glam::{IVec3, Mat4, Vec3};
use rayon::prelude::*;
use std::fmt;

/// How closely to look, and what is too small to matter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// A surface with something solid this near (m) is solid: about the
    /// radius of a body, for its middle never comes nearer to the solid.
    pub reach: f32,
    /// Spots less than this from end to end (m) are left out.
    pub min_size: f32,
    /// Spots thinner than this in two directions (m) are left out: ropes,
    /// wires, a flagpole's stay.
    pub min_width: f32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            reach: 0.3,
            min_size: 0.5,
            min_width: 0.1,
        }
    }
}

/// Surfaces are looked at once in every cube of this size (m).
pub(crate) const CELL_M: f32 = 0.25;
/// What ends lower than this over the floor is stepped over (m).
pub(crate) const STEP_M: f32 = 0.35;
/// How high over its floor a body reaches (m).
pub(crate) const TALL_M: f32 = 1.8;

/// A part of one thing that a body can pass through.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spot {
    pub lo: Vec3,
    pub hi: Vec3,
    /// How much of its surface it is, in cubes of a quarter metre.
    pub cells: usize,
    /// Index into [`WalkThroughReport::sources`].
    pub source: u32,
}

impl Spot {
    pub fn centre(&self) -> Vec3 {
        (self.lo + self.hi) * 0.5
    }

    /// Longest side of its box (m).
    pub fn size(&self) -> f32 {
        (self.hi - self.lo).max_element()
    }

    /// The middle one of the three sides of its box (m).
    fn width(&self) -> f32 {
        let d = self.hi - self.lo;
        d.element_sum() - d.max_element() - d.min_element()
    }
}

/// What a check found.
#[derive(Clone, Debug, Default)]
pub struct WalkThroughReport {
    /// The most of them first.
    pub spots: Vec<Spot>,
    pub sources: Vec<String>,
    /// Pieces of surface within a body's reach that were looked at.
    pub cells: usize,
    /// What was left out, and why.
    pub notes: Vec<String>,
    pub elapsed: Duration,
}

impl WalkThroughReport {
    pub fn is_clean(&self) -> bool {
        self.spots.is_empty()
    }

    pub fn source_name(&self, source: u32) -> &str {
        (self.sources.get(source as usize)).map_or("?", String::as_str)
    }

    /// The headline and up to `max` spots, one per line.
    pub fn summary(&self, max: usize) -> String {
        let mut s = format!(
            "walk-through: {} bits of surface checked in {:.0} ms, {} spots stop nobody",
            self.cells,
            self.elapsed.as_secs_f64() * 1000.0,
            self.spots.len(),
        );
        for note in &self.notes {
            s.push_str(&format!("\n  note: {note}"));
        }
        for i in self.spots.iter().take(max) {
            let (c, d) = (i.centre(), i.hi - i.lo);
            s.push_str(&format!(
                "\n  at ({:.2}, {:.2}, {:.2})  {:.2} x {:.2} x {:.2} m  {}",
                c.x,
                c.y,
                c.z,
                d.x,
                d.y,
                d.z,
                self.source_name(i.source),
            ));
        }
        if self.spots.len() > max {
            s.push_str(&format!("\n  ... and {} more", self.spots.len() - max));
        }
        s
    }

    /// Panics with the biggest spots if there are any. For tests.
    #[track_caller]
    pub fn assert_clean(&self) {
        if !self.is_clean() {
            panic!("{}", self.summary(12));
        }
    }
}

impl fmt::Display for WalkThroughReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.summary(25))
    }
}

/// One mesh standing somewhere.
pub(crate) struct Standing<'a> {
    pub mesh: &'a BuiltMesh,
    pub transform: Mat4,
    pub source: u32,
}

/// What a finder asks the scene about a place.
pub(crate) struct Scene<'a> {
    /// Whether something solid, or the ground, is within so many metres.
    pub stops: &'a (dyn Fn(Vec3, f32) -> bool + Sync),
    /// Whether a body that stands or swims can touch a surface here.
    pub within_reach: &'a (dyn Fn(Vec3) -> bool + Sync),
}

/// Where a body passes through one of `standing`.
pub(crate) fn find(standing: &[Standing], scene: &Scene, options: &Options) -> (Vec<Spot>, usize) {
    let looked: Vec<(Vec<Spot>, usize)> = standing
        .par_iter()
        .map(|s| {
            let mut cells: HashMap<IVec3, (Vec3, Vec3)> = HashMap::default();
            for t in firm_triangles(s.mesh) {
                let t = t.map(|p| s.transform.transform_point3(p));
                cut(t, CELL_M, &mut |c, lo, hi| {
                    let own = cells
                        .entry(c)
                        .or_insert((Vec3::INFINITY, Vec3::NEG_INFINITY));
                    *own = (own.0.min(lo), own.1.max(hi));
                });
            }
            cells.retain(|_, (lo, hi)| (scene.within_reach)((*lo + *hi) * 0.5));
            let n = cells.len();
            cells.retain(|_, (lo, hi)| !(scene.stops)((*lo + *hi) * 0.5, options.reach));
            (spots(&cells, s.source), n)
        })
        .collect();
    let checked = looked.iter().map(|l| l.1).sum();
    let mut out: Vec<Spot> = (looked.into_iter().flat_map(|l| l.0))
        .filter(|s| s.size() >= options.min_size && s.width() >= options.min_width)
        .collect();
    out.sort_by(|a, b| b.cells.cmp(&a.cells).then(a.source.cmp(&b.source)));
    (out, checked)
}

/// Cubes that touch each other, as one spot.
fn spots(cells: &HashMap<IVec3, (Vec3, Vec3)>, source: u32) -> Vec<Spot> {
    let mut keys: Vec<IVec3> = cells.keys().copied().collect();
    keys.sort_unstable_by_key(|k| k.to_array());
    let mut seen: HashSet<IVec3> = HashSet::default();
    let mut out = Vec::new();
    for first in keys {
        if !seen.insert(first) {
            continue;
        }
        let mut spot = Spot {
            lo: Vec3::INFINITY,
            hi: Vec3::NEG_INFINITY,
            cells: 0,
            source,
        };
        let mut open = vec![first];
        while let Some(c) = open.pop() {
            let (lo, hi) = cells[&c];
            (spot.lo, spot.hi) = (spot.lo.min(lo), spot.hi.max(hi));
            spot.cells += 1;
            for k in 0..27 {
                let next = c + IVec3::new(k % 3, k / 3 % 3, k / 9) - 1;
                if cells.contains_key(&next) && seen.insert(next) {
                    open.push(next);
                }
            }
        }
        out.push(spot);
    }
    out
}
