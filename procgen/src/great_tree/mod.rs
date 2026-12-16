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

#[derive(Debug, PartialEq)]
pub struct TreePlan {
    pub(super) tree: GreatTree,
    limbs: Vec<Limb>,
    crowns: Vec<Crown>,
    landing: Landing,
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
}

impl GreatTree {
    /// Plan in local space. The height range covers garden trees through
    /// city-scale trees and keeps the geometry well within f32 precision.
    pub fn plan(self) -> Result<TreePlan, &'static str> {
        if !(20.0..=1000.0).contains(&self.height) || !self.heading_deg.is_finite() {
            return Err("great tree needs a finite heading and height in 20..=1000 metres");
        }
        Ok(growth::plan(self))
    }
}
