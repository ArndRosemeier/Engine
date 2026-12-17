//! An old broadleaf at architectural scale. Keep one plan for all levels of
//! detail and use its landing in the same local coordinates as the mesh.
mod crown;
mod wood;

use super::{grow::Part, textured_mesh_core};
use crate::{tree::TreeLod, EngineResult, Mesh};
pub use engine_procgen::great_tree::{
    GreatTree, Joint, Landing, Limb, LimbKind, TerraceSite, TreePlan,
};

/// Build only the requested detail level. The plan stays independent of
/// graphics. Prepare the resulting mesh on the same worker before handoff.
pub fn mesh(plan: &TreePlan, detail: TreeLod) -> EngineResult<Mesh> {
    let mut wood = Part::default();
    let mut leaves = Part::default();
    let mut core = Part::default();
    wood::build(&mut wood, plan.limbs(), detail);
    crown::build(&mut leaves, &mut core, plan, detail);
    let moss = crown::undergrowth(&mut leaves, plan, detail);
    textured_mesh_core(
        &wood,
        &leaves,
        crown::SPRAY,
        0.83,
        None,
        0.78,
        Some(&core),
        (!moss.verts.is_empty()).then_some(&moss),
    )
}

/// Dress surveyed limbs (for example, roots reaching a specific bank)
/// with the same fluted wood, bark atlas and lichen as a growing tree.
pub fn limb_mesh(limbs: &[Limb]) -> EngineResult<Mesh> {
    if limbs.is_empty()
        || limbs.iter().any(|l| {
            l.joints.len() < 2
                || l.joints
                    .iter()
                    .any(|j| !j.center.is_finite() || !j.radius.is_finite() || j.radius <= 0.)
                || l.joints
                    .windows(2)
                    .any(|p| p[0].center.distance_squared(p[1].center) < 1e-8)
        })
    {
        return Err(crate::EngineError::InvalidMesh(
            "invalid great tree limb".into(),
        ));
    }
    let mut wood = Part::default();
    wood::build(&mut wood, limbs, TreeLod::Hero);
    super::textured_mesh(&wood, &Part::default(), 0, 0., None)
}

#[cfg(test)]
mod tests;
