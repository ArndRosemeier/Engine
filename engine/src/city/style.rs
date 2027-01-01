//! What the walls are like, as data: one row a kind of front. The near
//! geometry and the far shader read the same rows, so they agree.

/// How the parts of a storey are put together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Build {
    /// A wall with openings in it.
    Openings,
    /// Glass from floor to floor behind the edges of the slabs.
    Glazed,
}

/// One kind of front.
#[derive(Clone, Copy, Debug)]
pub struct Style {
    pub build: Build,
    /// Metres along the wall and up it that one bay takes.
    pub bay: f32,
    pub storey: f32,
    /// The glass, as shares of the bay: from left, to left, from below, to.
    pub glass: [f32; 4],
    /// How far back the glass stands.
    pub recess: f32,
    /// Radius of an opening's upper corners.
    pub round: f32,
    /// The slab's edge: how far out of the glass and how thick.
    pub slab: (f32, f32),
    /// How many bays one room behind them takes, and how deep it is.
    pub room: (f32, f32),
    /// The share of bays with a balcony, and how deep it is.
    pub balcony: (f32, f32),
}

pub const SHOP: usize = 0;
pub const CURTAIN: usize = 1;
pub const GARDEN: usize = 2;
pub const LOGGIA: usize = 3;
pub const PUNCHED: usize = 4;
pub const OLD: usize = 5;
pub const HALL: usize = 6;
pub const FRAMED: usize = 7;

pub const STYLES: [Style; 8] = [
    // Ground floors: shops, cafés, lobbies.
    Style {
        build: Build::Openings,
        bay: 5.2,
        storey: 4.6,
        glass: [0.07, 0.93, 0.02, 0.80],
        recess: 0.7,
        round: 0.0,
        slab: (0.0, 0.3),
        room: (1.0, 8.0),
        balcony: (0.0, 0.0),
    },
    // Towers of glass.
    Style {
        build: Build::Glazed,
        bay: 1.5,
        storey: 3.9,
        glass: [0.03, 0.97, 0.09, 0.97],
        recess: 0.0,
        round: 0.0,
        slab: (0.14, 0.42),
        room: (3.0, 7.0),
        balcony: (0.0, 0.0),
    },
    // Glass behind deep, planted terraces.
    Style {
        build: Build::Glazed,
        bay: 3.0,
        storey: 3.7,
        glass: [0.02, 0.98, 0.06, 0.93],
        recess: 0.0,
        round: 0.0,
        slab: (1.9, 0.55),
        room: (1.0, 6.0),
        balcony: (1.0, 1.9),
    },
    // Homes with a loggia each.
    Style {
        build: Build::Openings,
        bay: 4.3,
        storey: 3.25,
        glass: [0.09, 0.91, 0.03, 0.90],
        recess: 1.5,
        round: 0.45,
        slab: (0.0, 0.3),
        room: (1.0, 5.5),
        balcony: (1.0, 0.0),
    },
    // Homes with windows, some with a balcony before them.
    Style {
        build: Build::Openings,
        bay: 3.3,
        storey: 3.2,
        glass: [0.2, 0.8, 0.04, 0.84],
        recess: 0.38,
        round: 0.0,
        slab: (0.0, 0.3),
        room: (1.0, 5.0),
        balcony: (0.4, 1.35),
    },
    // Houses older than all of it.
    Style {
        build: Build::Openings,
        bay: 2.7,
        storey: 3.4,
        glass: [0.31, 0.69, 0.22, 0.82],
        recess: 0.2,
        round: 0.0,
        slab: (0.0, 0.3),
        room: (1.0, 5.0),
        balcony: (0.08, 0.7),
    },
    // Works, stores and halls: a band of light under the eaves.
    Style {
        build: Build::Openings,
        bay: 6.0,
        storey: 7.0,
        glass: [0.03, 0.97, 0.7, 0.92],
        recess: 0.25,
        round: 0.0,
        slab: (0.0, 0.3),
        room: (1.0, 12.0),
        balcony: (0.0, 0.0),
    },
    // Offices in a deep frame of ceramic.
    Style {
        build: Build::Openings,
        bay: 3.2,
        storey: 3.8,
        glass: [0.1, 0.9, 0.08, 0.9],
        recess: 0.8,
        round: 0.25,
        slab: (0.0, 0.3),
        room: (1.0, 6.5),
        balcony: (0.0, 0.0),
    },
];

/// The rows as WGSL constants.
pub fn wgsl() -> String {
    let row = |v: [f32; 4]| format!("vec4<f32>({:?}, {:?}, {:?}, {:?})", v[0], v[1], v[2], v[3]);
    let all = |f: &dyn Fn(&Style) -> [f32; 4]| {
        STYLES
            .iter()
            .map(|s| row(f(s)))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let n = STYLES.len();
    format!(
        "const GLASS = array<vec4<f32>, {n}>({});\nconst SIZES = array<vec4<f32>, {n}>({});\nconst DEPTHS = array<vec4<f32>, {n}>({});\n",
        all(&|s| s.glass),
        all(&|s| [s.bay, s.storey, s.room.0, s.room.1]),
        all(&|s| [s.recess, s.slab.0, s.slab.1, s.balcony.0]),
    )
}
