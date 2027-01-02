//! An old broadleaf at architectural scale. Keep one plan for all levels of
//! detail and use its landing in the same local coordinates as the mesh.
mod crown;
mod wood;

use super::{grow::Part, textured_mesh, textured_mesh_core, Bloom, TreeModel};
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
    wood::build(&mut wood, plan.limbs(), wood::alone(detail));
    crown::build(&mut leaves, &mut core, plan, &crown::Leafage::alone(detail));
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
    wood::build(&mut wood, limbs, wood::alone(TreeLod::Hero));
    textured_mesh(&wood, &Part::default(), 0, 0., None)
}

/// A giant for a wood of giants: three levels of detail light enough to
/// stand by the hundred, down to about a thousand triangles, its crown in
/// `bloom` or green that turns in autumn. Plan it with
/// [`GreatTree::plan_in_forest`]; it scatters and streams like any
/// [`TreeModel`], and [`foot`] says where its trunk and roots stop a walker.
///
/// One such tree of 75 m roofs the ground of a hundred common trees for a
/// small part of their triangles.
pub fn forest_model(plan: &TreePlan, bloom: Option<Bloom>) -> EngineResult<TreeModel> {
    let level = |detail: TreeLod| {
        let (mut wood, mut leaves) = (Part::default(), Part::default());
        let (mut core, mut moss) = (Part::default(), Part::default());
        wood::build(&mut wood, plan.limbs(), wood::in_a_wood(detail));
        wood::weather(&mut wood);
        if detail == TreeLod::Far {
            crown::masses(&mut leaves, plan);
        } else {
            let look = crown::Leafage::in_a_wood(detail == TreeLod::Hero, bloom);
            crown::build(&mut leaves, &mut core, plan, &look);
        }
        if detail == TreeLod::Hero {
            moss = crown::undergrowth(&mut leaves, plan, TreeLod::Mid);
        }
        textured_mesh_core(
            &wood,
            &leaves,
            crown::SPRAY,
            0.83,
            bloom,
            0.78,
            (!core.verts.is_empty()).then_some(&core),
            (!moss.verts.is_empty()).then_some(&moss),
        )
    };
    let trunk = &plan.limbs()[0].joints;
    let breast = trunk.iter().find(|j| j.center.y > 1.3);
    let top = |c: &engine_procgen::great_tree::Crown| {
        let tip = plan.limbs()[c.limb].joints.last();
        tip.map_or(0., |j| j.center.y + c.radii.y)
    };
    Ok(TreeModel {
        near: level(TreeLod::Hero)?,
        mid: level(TreeLod::Mid)?,
        far: level(TreeLod::Far)?,
        distant: None,
        height: plan.crowns().iter().map(top).fold(0., f32::max),
        trunk_radius: breast.map_or(0., |j| j.radius),
        crown_radius: plan.crown_radius(),
    })
}

/// The trunk up to `up_to` metres and the roots, without a leaf: the shape
/// to fit solids to, for a tree one walks round and climbs over the roots of.
pub fn foot(plan: &TreePlan, up_to: f32) -> EngineResult<Mesh> {
    let low = |limb: &Limb| {
        let joints: Vec<Joint> = (limb.joints.iter())
            .take_while(|j| limb.kind == LimbKind::Root || j.center.y < up_to)
            .copied()
            .collect();
        (joints.len() > 1).then_some(Limb {
            kind: limb.kind,
            parent: limb.parent,
            joints,
        })
    };
    let limbs: Vec<Limb> = (plan.limbs().iter())
        .filter(|l| matches!(l.kind, LimbKind::Trunk | LimbKind::Root))
        .filter_map(low)
        .collect();
    limb_mesh(&limbs)
}

#[cfg(test)]
mod tests;
