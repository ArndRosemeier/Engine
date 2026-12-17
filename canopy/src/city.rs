//! Positions of the founding trees, in metres. Only the roots are authored.
//! Each street meets the measured trunk centre at its own deck elevation.
use engine::{
    prelude::*,
    vegetation::great_tree::{GreatTree, TerraceSite, TreePlan},
};

pub const COURT: usize = TREES.len();
// x, root elevation, z, height, seed
pub const TREES: [(f32, f32, f32, f32, u64); 14] = [
    (-67., 0., 0., 154., 73),
    (67., 0., 0., 154., 132),
    (-192., 8., 33., 136., 80),
    (194., 5., -19., 155., 92),
    (-111., 13., 124., 164., 44),
    (116., 14., 113., 162., 69),
    (-239., 20., 161., 150., 36),
    (246., 17., 102., 160., 70),
    (-67., 27., 243., 154., 3),
    (63., 26., 238., 164., 8),
    (-195., 33., 288., 150., 74),
    (209., 30., 257., 169., 56),
    (-116., 46., 390., 177., 2),
    (122., 45., 384., 175., 7),
];

pub const HEART: Vec3 = Vec3::new(0., 63., 121.);

// The first span sits directly on the two original bearing branches.
pub const STREETS: &[(usize, usize)] = &[
    (0, 1),
    (0, 2),
    (1, 3),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
    (4, 6),
    (5, 7),
    (4, 8),
    (5, 9),
    (6, 10),
    (7, 11),
    (8, 10),
    (9, 11),
    (8, 9),
    (8, 12),
    (9, 13),
    (10, 12),
    (11, 13),
    (12, 13),
    (0, COURT),
    (1, COURT),
    (4, COURT),
    (5, COURT),
    (8, COURT),
    (9, COURT),
];

pub struct Site {
    pub base: Place,
    pub tree: TreePlan,
    pub terrace: TerraceSite,
}

impl Site {
    pub fn landing(&self) -> Vec3 {
        self.base.position + self.tree.landing().deck
    }
}

pub fn sites() -> EngineResult<Vec<Site>> {
    plant(&TREES)
}

/// Plant a surveyed district. Each pair faces across its bearing branches.
/// Positions are (x, y, z, mature height, seed) in local metres.
pub fn plant(roots: &[(f32, f32, f32, f32, u64); COURT]) -> EngineResult<Vec<Site>> {
    roots
        .iter()
        .enumerate()
        .map(|(index, &(x, y, z, height, seed))| {
            let (tx, _, tz, _, _) = roots[index ^ 1];
            if !Vec3::new(x, y, z).is_finite() || (tx == x && tz == z) {
                return Err(EngineError::InvalidValue(
                    "invalid canopy tree position".into(),
                ));
            }
            let (tree, mut terrace) = GreatTree {
                seed,
                height,
                heading_deg: (tx - x).atan2(tz - z).to_degrees(),
            }
            .plan_for_terrace()
            .map_err(|why| EngineError::InvalidValue(why.into()))?;
            let base = Place::new(x, y, z);
            terrace.center += base.position;
            Ok(Site {
                base,
                tree,
                terrace,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "full"]
    fn closing_any_one_bridge_leaves_every_district_connected() {
        for closed in STREETS {
            let mut seen = [false; COURT + 1];
            seen[0] = true;
            for _ in 0..COURT {
                for &(a, b) in STREETS.iter().filter(|edge| *edge != closed) {
                    seen[a] |= seen[b];
                    seen[b] |= seen[a];
                }
            }
            assert!(seen.into_iter().all(|v| v), "closed {closed:?}");
        }
    }
}
