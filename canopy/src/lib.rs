//! High streets on living trees. Prepare in local metres on a worker.
//! A streamed town can take the batches and own the handles it installs.
pub mod city;
pub mod crossing;
mod gardens;
mod gate;
mod life;
mod pavilion;
mod resident;
mod spire;
mod terrace;
mod wood;
use engine::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    Crystal,
    Arbor,
}

/// The optional walk starts at street level west of the first district.
/// Turn off scale figures in games that place their own inhabitants.
#[derive(Clone, Copy)]
pub struct Design {
    pub style: Style,
    pub approach: Option<Vec3>,
    pub figures: bool,
}

impl Default for Design {
    fn default() -> Self {
        Self {
            style: Style::Crystal,
            approach: None,
            figures: true,
        }
    }
}

/// Local-space assets, to publish at one common origin. The deck is also
/// the physical floor. Register the glass material once per world.
pub struct Batches {
    pub floor: engine::architecture::FloorIndex,
    pub deck: PreparedMesh,
    pub solids: Vec<Solid>,
    pub opaque: Vec<PreparedMesh>,
    pub panes: Vec<PreparedMesh>,
    pub lamps: Vec<Vec3>,
    pub orchard: Vec<(PreparedMesh, f32)>,
    pub plants: Vec<Place>,
}

pub fn glass() -> CustomMaterial {
    CustomMaterial::new("Crown glass", include_str!("crystal.wgsl")).see_through()
}

/// The same crystal, stained: it glows in the colours of its faces, as
/// windows do with an evening sky or a lit hall behind them.
pub fn stained_glass() -> CustomMaterial {
    let mut glass = glass().param(0, [1., 0., 0., 0.]);
    glass.name = "Stained crystal".into();
    glass
}

#[test]
fn both_crystals_compile() {
    glass().check().unwrap();
    stained_glass().check().unwrap();
}
