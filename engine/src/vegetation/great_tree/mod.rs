//! An old broadleaf at architectural scale. Keep one plan for all levels of
//! detail and use its landing in the same local coordinates as the mesh.
mod crown;
mod wood;

use super::{grow::Part, textured_mesh_core};
use crate::{tree::TreeLod, EngineResult, Mesh};
pub use engine_procgen::great_tree::{GreatTree, Landing, TerraceSite, TreePlan};

/// Build only the requested detail level. The plan stays independent of
/// graphics. Prepare the resulting mesh on the same worker before handoff.
pub fn mesh(plan: &TreePlan, detail: TreeLod) -> EngineResult<Mesh> {
    let mut wood = Part::default();
    let mut leaves = Part::default();
    let mut core = Part::default();
    wood::build(&mut wood, plan, detail);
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

#[cfg(test)]
mod tests;
