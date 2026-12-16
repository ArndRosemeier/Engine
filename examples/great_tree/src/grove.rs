use crate::{
    crossing,
    valley::{Relief, Valley, TREE_OFFSET},
};
use engine::{
    prelude::*,
    tree::TreeLod,
    vegetation::great_tree::{self, GreatTree},
};

pub struct Grove {
    trees: Vec<(PreparedMesh, Place)>,
    walk: crossing::Bridge,
    valley: Valley,
}

impl Grove {
    pub fn install(self, world: &mut World) -> EngineResult<()> {
        world.report(
            "tree triangles",
            self.trees
                .iter()
                .map(|(tree, _)| tree.triangle_count())
                .collect::<Vec<_>>(),
        );
        for (tree, place) in self.trees {
            world.place_prepared(tree, place)?;
        }
        self.walk.install(world)?;
        self.valley.install(world)
    }
}

fn tree(seed: u64, height: f32, heading_deg: f32) -> EngineResult<great_tree::TreePlan> {
    GreatTree {
        seed,
        height,
        heading_deg,
    }
    .plan()
    .map_err(|s| EngineError::InvalidValue(s.into()))
}

pub fn prepare() -> EngineResult<Grove> {
    let mut trees = Vec::new();
    let relief = Relief::new();
    let mut landings = [Vec3::ZERO; 2];
    for (i, side) in [-1., 1.].into_iter().enumerate() {
        let plan = tree([73, 132][i], 154., -90. * side)?;
        let base = Place::new(side * TREE_OFFSET, 0., 0.);
        landings[i] = base.position + plan.landing().deck;
        trees.push((great_tree::mesh(&plan, TreeLod::Hero)?.prepare(), base));
    }
    for (i, (x, z, height)) in [
        (-213.0_f32, 128., 121.),
        (-89., 201., 176.),
        (136., 196., 133.),
        (215., -11., 157.),
        (-224., -72., 166.),
        (244., 191., 194.),
        (61., 318., 203.),
        (-110., 348., 212.),
    ]
    .into_iter()
    .enumerate()
    {
        let plan = tree(i as u64, height, x.atan2(z).to_degrees())?;
        trees.push((
            great_tree::mesh(&plan, TreeLod::Far)?.prepare(),
            Place::new(x, relief.height(x, z) - 5., z),
        ));
    }
    Ok(Grove {
        trees,
        valley: relief.build()?,
        walk: crossing::build(landings)?,
    })
}
