//! An ancient tree around a planned approach. All positions are local metres,
//! Y up. Generation is independent of visual detail and needs no GPU.
mod growth;
#[cfg(test)]
mod tests;

use glam::Vec3;

/// Approximate mature height, seed and heading of the low supporting limb.
/// Zero degrees points along +Z and 90 degrees along +X.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GreatTree {
    pub seed: u64,
    pub height: f32,
    pub heading_deg: f32,
}

/// A joint on the centreline. The radius is nominal, before bark relief.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Joint {
    pub center: Vec3,
    pub radius: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LimbKind {
    Trunk,
    Root,
    Bough,
    Fork,
    Twig,
}

#[derive(Debug, PartialEq)]
pub struct Limb {
    pub kind: LimbKind,
    /// Index into the same plan. Parents always precede their children.
    pub parent: Option<usize>,
    pub joints: Vec<Joint>,
}

/// An envelope for a cluster of leaves. The attachment point is the limb tip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crown {
    pub limb: usize,
    pub radii: Vec3,
}

/// A terrace can rest here. The clear approach extends radially outwards
/// along `out` at deck level. The bearing branch ends just underneath it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Landing {
    pub deck: Vec3,
    pub out: Vec3,
    pub radius: f32,
    pub limb: usize,
}

/// A ring can surround the trunk here. Both values use local metres.
/// Keep the deck outside the opening and connect it to the plan's landing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerraceSite {
    /// Centre of the leaning trunk at deck elevation.
    pub center: Vec3,
    /// Allow for the fluted bark and the lean below and above the deck.
    pub opening_radius: f32,
}

#[derive(Debug, PartialEq)]
pub struct TreePlan {
    pub(super) tree: GreatTree,
    limbs: Vec<Limb>,
    crowns: Vec<Crown>,
    landing: Landing,
}

/// What the tree grew up for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Habit {
    /// One clear approach to a deck on its lowest bough.
    Landing,
    /// A full circuit clear at the height of the deck.
    Terrace,
    /// A tree among others, its boughs so many times as long.
    Forest(f32),
}

impl TreePlan {
    pub fn limbs(&self) -> &[Limb] {
        &self.limbs
    }
    pub fn crowns(&self) -> &[Crown] {
        &self.crowns
    }
    pub fn landing(&self) -> Landing {
        self.landing
    }
    pub fn seed(&self) -> u64 {
        self.tree.seed
    }
    pub fn height(&self) -> f32 {
        self.tree.height
    }
    /// How far the crown reaches from the foot of the trunk (m): nine in ten
    /// of its clusters, the odd long bough aside.
    pub fn crown_radius(&self) -> f32 {
        let reach = |c: &Crown| {
            let tip = self.limbs[c.limb].joints.last().map(|j| j.center);
            tip.map_or(0., |p| p.x.hypot(p.z) + c.radii.x)
        };
        let mut all: Vec<f32> = self.crowns.iter().map(reach).collect();
        all.sort_by(f32::total_cmp);
        all.get(all.len() * 9 / 10).copied().unwrap_or(0.)
    }
}

impl GreatTree {
    /// Plan in local space. The height range covers garden trees through
    /// city-scale trees and keeps the geometry well within f32 precision.
    pub fn plan(self) -> Result<TreePlan, &'static str> {
        self.checked_plan(Habit::Landing)
    }

    /// The same old tree as one of a wood: no approach and no deck, its
    /// boughs `spread` times as long (1 to 1.6) under a crown closed all
    /// round, its trunk slimmer and its roots deep enough for a slope. At
    /// 75 m high and a spread of 1.3 its crown is about 70 m across.
    /// [`TreePlan::landing`] is only where its lowest bough ends.
    pub fn plan_in_forest(self, spread: f32) -> Result<TreePlan, &'static str> {
        if !(1.0..=1.6).contains(&spread) {
            return Err("a forest tree spreads 1 to 1.6 times as wide as a lone one");
        }
        self.checked_plan(Habit::Forest(spread))
    }

    /// Keep a full circuit clear at the height of the landing by growing
    /// the low fans and first boughs above it. Use this same plan at all LODs.
    /// Tall structures still need to account for the canopy.
    pub fn plan_for_terrace(self) -> Result<(TreePlan, TerraceSite), &'static str> {
        let plan = self.checked_plan(Habit::Terrace)?;
        let trunk = &plan.limbs[0].joints;
        let y = plan.landing.deck.y;
        let i = trunk.partition_point(|j| j.center.y < y);
        let (a, b) = (trunk[i - 1].center, trunk[i].center);
        let center = a.lerp(b, (y - a.y) / (b.y - a.y)).with_y(y);
        // Bound each swept segment by its two end rings. Include nominal
        // relief, and the space from the underside up to a walker's head.
        let margin = self.height * 0.025;
        let opening_radius = trunk
            .windows(2)
            .filter(|pair| {
                pair[0].center.y - 1.25 * pair[0].radius < y + margin
                    && pair[1].center.y + 1.25 * pair[0].radius > y - margin * 0.25
            })
            .flatten()
            .map(|j| j.center.with_y(y).distance(center) + 1.25 * j.radius)
            .fold(0., f32::max);
        Ok((
            plan,
            TerraceSite {
                center,
                opening_radius,
            },
        ))
    }

    fn checked_plan(self, habit: Habit) -> Result<TreePlan, &'static str> {
        if !(20.0..=1000.0).contains(&self.height) || !self.heading_deg.is_finite() {
            return Err("great tree needs a finite heading and height in 20..=1000 metres");
        }
        Ok(growth::plan(self, habit))
    }
}
