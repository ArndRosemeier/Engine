use crate::{
    city, crossing,
    valley::{Relief, Valley},
};
use engine::{architecture::FloorIndex, prelude::*, tree::TreeLod, vegetation::great_tree};

pub struct Grove {
    trees: Vec<(PreparedMesh, Place)>,
    walk: crossing::City,
    valley: Valley,
}

impl Grove {
    pub fn crossing(&self) -> crossing::Crossing {
        self.walk.crossing
    }

    pub fn install(self, world: &mut World) -> EngineResult<FloorIndex> {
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
        self.valley.install(world)?;
        self.walk.install(world)
    }
}

pub fn prepare() -> EngineResult<Grove> {
    let mut trees = Vec::new();
    let relief = Relief::new();
    let sites = city::sites()?;
    let mut design = engine_canopy::Design::default();
    if engine::env::text("GREAT_TREE_STYLE").as_deref() == Some("arbor") {
        design.style = engine_canopy::Style::Arbor;
    }
    for (i, site) in sites.iter().enumerate() {
        let lod = if i < 2 { TreeLod::Hero } else { TreeLod::Mid };
        trees.push((great_tree::mesh(&site.tree, lod)?.prepare(), site.base));
    }
    Ok(Grove {
        trees,
        valley: relief.build()?,
        walk: crossing::build(&sites, design)?,
    })
}
