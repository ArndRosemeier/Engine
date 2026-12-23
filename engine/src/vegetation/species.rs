//! Per-species growth parameters, ported from AssetGenerator's vegetation package.

use std::f32::consts::PI;

/// The tree species the generator knows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TreeSpecies {
    Plane,
    Linden,
    Maple,
    Oak,
    Birch,
    Pine,
    Palm,
    Cypress,
    Chestnut,
    Ginkgo,
    /// Umbrella thorn: a forked trunk under a wide, flat crown.
    Acacia,
    /// A low, gnarled, twisted evergreen of dry heights.
    Juniper,
    /// Weeping willow: long branchlets hanging to the ground.
    Willow,
    /// Bottle tree: a swollen trunk under a small crown of stubby limbs.
    Baobab,
    /// Norway spruce: a tall dark spire, branches sweeping down and up
    /// again at their tips, hung with drooping branchlets; scaly grey-brown
    /// bark.
    Spruce,
    /// Silver fir: tiers of flat, level sprays round a straight stem, the
    /// crown blunter with age; smooth grey bark with resin blisters.
    Fir,
    /// Ponderosa pine: a tall straight stem in orange-plated bark, bare
    /// for half its height, under an open, clumpy crown of drooping limbs
    /// that turn up at the tips into tufts of long needles.
    Ponderosa,
    /// Stone pine (umbrella pine): a tall bare reddish stem, often leaning
    /// or forked high up, under one wide, flat, dense umbrella of dark
    /// needle tufts.
    StonePine,
    /// Olive: a short, thick, twisted grey trunk, low and wide, under a
    /// loose, airy crown of small silver-grey-green leaves.
    Olive,
    /// Bald cypress: a swamp tree on a hugely flared, fluted foot, a tall
    /// straight stem and crooked level limbs hung with long curtains of grey
    /// Spanish moss (its crown is the moss); `Decay::fen()` adds beards and
    /// lichen.
    BaldCypress,
}

impl TreeSpecies {
    pub const ALL: [TreeSpecies; 20] = [
        TreeSpecies::Plane,
        TreeSpecies::Linden,
        TreeSpecies::Maple,
        TreeSpecies::Oak,
        TreeSpecies::Birch,
        TreeSpecies::Pine,
        TreeSpecies::Palm,
        TreeSpecies::Cypress,
        TreeSpecies::Chestnut,
        TreeSpecies::Ginkgo,
        TreeSpecies::Acacia,
        TreeSpecies::Juniper,
        TreeSpecies::Willow,
        TreeSpecies::Baobab,
        TreeSpecies::Spruce,
        TreeSpecies::Fir,
        TreeSpecies::Ponderosa,
        TreeSpecies::StonePine,
        TreeSpecies::Olive,
        TreeSpecies::BaldCypress,
    ];

    pub fn name(self) -> &'static str {
        match self {
            TreeSpecies::Plane => "plane",
            TreeSpecies::Linden => "linden",
            TreeSpecies::Maple => "maple",
            TreeSpecies::Oak => "oak",
            TreeSpecies::Birch => "birch",
            TreeSpecies::Pine => "pine",
            TreeSpecies::Palm => "palm",
            TreeSpecies::Cypress => "cypress",
            TreeSpecies::Chestnut => "chestnut",
            TreeSpecies::Ginkgo => "ginkgo",
            TreeSpecies::Acacia => "acacia",
            TreeSpecies::Juniper => "juniper",
            TreeSpecies::Willow => "willow",
            TreeSpecies::Baobab => "baobab",
            TreeSpecies::Spruce => "spruce",
            TreeSpecies::Fir => "fir",
            TreeSpecies::Ponderosa => "ponderosa",
            TreeSpecies::StonePine => "stone_pine",
            TreeSpecies::Olive => "olive",
            TreeSpecies::BaldCypress => "bald_cypress",
        }
    }

    /// Needle and scale-leaf trees let less light through their crowns.
    pub fn is_conifer(self) -> bool {
        matches!(
            self,
            TreeSpecies::Pine
                | TreeSpecies::Cypress
                | TreeSpecies::Juniper
                | TreeSpecies::Spruce
                | TreeSpecies::Fir
                | TreeSpecies::Ponderosa
                | TreeSpecies::StonePine
                | TreeSpecies::BaldCypress
        )
    }
}

/// What the generator builds: a tree species or a shrub.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Tree(TreeSpecies),
    Shrub,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Tree(s) => s.name(),
            Kind::Shrub => "shrub",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum LenRef {
    Width,
    Parent,
}

/// One branching level: how many children, where on the parent, at what angle.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Level {
    pub n: (u32, u32),
    pub start: f32,
    pub end: f32,
    pub angle: f32,
    pub angle_var: f32,
    /// Multiple of the crown radius (`Width`) or of the parent's length.
    pub len: f32,
    pub len_ref: LenRef,
    /// Child base radius as a fraction of the parent's radius there.
    pub rr: f32,
    pub segs: u32,
    pub radial: u32,
    pub up: f32,
    pub curve: f32,
    pub phyllo: f32,
    pub whorl: Option<u32>,
}

const fn lv(n: (u32, u32)) -> Level {
    Level {
        n,
        start: 0.2,
        end: 1.0,
        angle: 45.0,
        angle_var: 12.0,
        len: 0.5,
        len_ref: LenRef::Parent,
        rr: 0.55,
        segs: 4,
        radial: 5,
        up: 0.05,
        curve: 0.25,
        phyllo: 137.5,
        whorl: None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CardMode {
    Cluster,
    Flat,
    Up,
    Tuft,
    /// Curtains: chains of tall cards hanging from the leafy branches
    /// nearly to the ground (weeping willow).
    Hang,
}

#[derive(Clone, Debug)]
pub(crate) struct SpeciesCfg {
    pub height: (f32, f32),
    pub trunk_r: f32,
    /// Bark atlas strip.
    pub bark: u32,
    /// Leaf atlas cell.
    pub leaf_cell: u32,
    pub leaf_size: f32,
    pub density: f32,
    pub leaf_start: f32,
    pub card_mode: CardMode,
    /// Crown radius (m).
    pub width: f32,
    /// Crown base as a fraction of the height.
    pub crown_base: f32,
    /// Crown radius profile over its height (0 base, 1 top).
    pub prof: fn(f32) -> f32,
    pub trunk_top: f32,
    pub trunk_up: f32,
    pub trunk_curve: f32,
    pub lean: f32,
    pub flare: f32,
    /// How high the flare and the lobes reach up the foot (m, e-folding):
    /// a hand's breadth on most trees, metres on a swamp cypress.
    pub flare_m: f32,
    /// How high above the ground hanging curtains (`CardMode::Hang`) end at
    /// the least (m): 0 lets a willow's tresses sweep the ground; a swamp
    /// cypress's moss stops well above the water.
    pub hem_m: f32,
    pub lobes: f32,
    pub levels: Vec<Level>,
    /// Levels whose branches carry leaves (default: the last level).
    pub leaf_levels: Option<Vec<usize>>,
    /// Cards on the trunk itself per metre (columnar conifers).
    pub trunk_leaves: Option<f32>,
    /// Far canopy colour and autumn colour (sRGB).
    pub far_color: [f32; 3],
    pub autumn: [f32; 3],
    pub evergreen: bool,
    /// Crossed cards per tuft.
    pub cross: u32,
    /// Target number of leaf tufts (overrides density).
    pub cards: Option<u32>,
}

fn sin_prof(t: f32, a: f32, b: f32) -> f32 {
    (PI * t.powf(a)).sin().max(0.0).powf(b)
}

pub(crate) fn species_cfg(kind: Kind, variant: u32) -> SpeciesCfg {
    let base = SpeciesCfg {
        height: (13.0, 16.0),
        trunk_r: 0.3,
        bark: 0,
        leaf_cell: 1,
        leaf_size: 1.15,
        density: 5.5,
        leaf_start: 0.2,
        card_mode: CardMode::Cluster,
        width: 4.6,
        crown_base: 0.2,
        prof: |t| sin_prof(t, 0.85, 0.7),
        trunk_top: 0.93,
        trunk_up: 0.02,
        trunk_curve: 0.05,
        lean: 0.02,
        flare: 0.3,
        flare_m: 0.45,
        hem_m: 0.0,
        lobes: 0.03,
        levels: Vec::new(),
        leaf_levels: None,
        trunk_leaves: None,
        far_color: [0.3, 0.42, 0.18],
        autumn: [0.82, 0.68, 0.22],
        evergreen: false,
        cross: 1,
        cards: None,
    };
    match kind {
        Kind::Tree(TreeSpecies::Plane) => SpeciesCfg {
            height: (14.0, 18.0),
            trunk_r: 0.36,
            bark: 3,
            leaf_cell: 0,
            cards: Some(1700),
            leaf_size: 1.35,
            density: 4.2,
            leaf_start: 0.25,
            width: 7.2,
            crown_base: 0.24,
            prof: |t| sin_prof(t, 0.8, 0.55),
            trunk_top: 0.3,
            trunk_up: 0.0,
            trunk_curve: 0.08,
            lean: 0.04,
            flare: 0.35,
            lobes: 0.06,
            levels: vec![
                Level {
                    start: 1.0,
                    end: 1.0,
                    whorl: Some(4),
                    angle: 32.0,
                    angle_var: 10.0,
                    len: 1.25,
                    len_ref: LenRef::Width,
                    rr: 0.72,
                    segs: 8,
                    radial: 8,
                    up: 0.06,
                    curve: 0.22,
                    ..lv((3, 4))
                },
                Level {
                    start: 0.18,
                    end: 0.98,
                    angle: 52.0,
                    angle_var: 15.0,
                    len: 0.55,
                    rr: 0.5,
                    segs: 4,
                    radial: 5,
                    up: 0.04,
                    curve: 0.3,
                    ..lv((8, 10))
                },
                Level {
                    start: 0.3,
                    end: 1.0,
                    angle: 48.0,
                    angle_var: 15.0,
                    len: 0.45,
                    rr: 0.55,
                    segs: 2,
                    radial: 3,
                    up: 0.0,
                    curve: 0.3,
                    ..lv((3, 4))
                },
            ],
            far_color: [0.36, 0.45, 0.22],
            autumn: [0.72, 0.55, 0.25],
            ..base
        },
        Kind::Tree(TreeSpecies::Linden) => SpeciesCfg {
            cards: Some(1600),
            levels: vec![
                Level {
                    start: 0.2,
                    end: 0.92,
                    angle: 58.0,
                    angle_var: 12.0,
                    len: 1.5,
                    len_ref: LenRef::Width,
                    rr: 0.42,
                    segs: 5,
                    radial: 6,
                    up: 0.1,
                    curve: 0.2,
                    ..lv((15, 19))
                },
                Level {
                    start: 0.2,
                    end: 0.95,
                    angle: 48.0,
                    angle_var: 14.0,
                    len: 0.5,
                    rr: 0.55,
                    segs: 3,
                    radial: 4,
                    up: -0.04,
                    curve: 0.3,
                    ..lv((5, 7))
                },
            ],
            leaf_levels: Some(vec![1, 2]),
            ..base
        },
        Kind::Tree(TreeSpecies::Maple) => SpeciesCfg {
            height: (11.0, 14.0),
            leaf_cell: 2,
            cards: Some(1500),
            leaf_size: 1.2,
            density: 4.6,
            leaf_start: 0.25,
            width: 5.2,
            crown_base: 0.26,
            prof: |t| sin_prof(t, 0.9, 0.5),
            trunk_top: 0.3,
            trunk_up: 0.0,
            trunk_curve: 0.06,
            lean: 0.03,
            lobes: 0.04,
            levels: vec![
                Level {
                    start: 1.0,
                    end: 1.0,
                    whorl: Some(5),
                    angle: 30.0,
                    angle_var: 10.0,
                    len: 1.3,
                    len_ref: LenRef::Width,
                    rr: 0.65,
                    segs: 7,
                    radial: 7,
                    up: 0.08,
                    curve: 0.2,
                    ..lv((4, 5))
                },
                Level {
                    start: 0.2,
                    end: 0.98,
                    angle: 50.0,
                    angle_var: 14.0,
                    len: 0.55,
                    rr: 0.5,
                    segs: 3,
                    radial: 4,
                    up: 0.05,
                    curve: 0.3,
                    ..lv((7, 9))
                },
                Level {
                    start: 0.35,
                    end: 1.0,
                    angle: 45.0,
                    angle_var: 12.0,
                    len: 0.45,
                    rr: 0.55,
                    segs: 2,
                    radial: 3,
                    up: 0.02,
                    curve: 0.3,
                    ..lv((3, 3))
                },
            ],
            far_color: [0.27, 0.4, 0.16],
            autumn: [0.85, 0.3, 0.08],
            ..base
        },
        Kind::Tree(TreeSpecies::Oak) => SpeciesCfg {
            height: (12.0, 15.0),
            trunk_r: 0.46,
            bark: 1,
            leaf_cell: 3,
            cards: Some(1700),
            density: 4.6,
            leaf_start: 0.25,
            width: 8.0,
            prof: |t| sin_prof(t, 0.72, 0.45),
            trunk_top: 0.26,
            trunk_up: 0.0,
            trunk_curve: 0.14,
            lean: 0.06,
            flare: 0.45,
            lobes: 0.1,
            levels: vec![
                Level {
                    start: 0.7,
                    end: 1.0,
                    whorl: Some(1),
                    phyllo: 140.0,
                    angle: 66.0,
                    angle_var: 12.0,
                    len: 1.3,
                    len_ref: LenRef::Width,
                    rr: 0.62,
                    segs: 9,
                    radial: 8,
                    up: 0.0,
                    curve: 0.95,
                    ..lv((4, 5))
                },
                Level {
                    start: 0.15,
                    end: 0.98,
                    angle: 60.0,
                    angle_var: 18.0,
                    len: 0.55,
                    rr: 0.5,
                    segs: 4,
                    radial: 4,
                    up: 0.02,
                    curve: 0.85,
                    ..lv((7, 9))
                },
                Level {
                    start: 0.3,
                    end: 1.0,
                    angle: 50.0,
                    angle_var: 18.0,
                    len: 0.45,
                    rr: 0.55,
                    segs: 2,
                    radial: 3,
                    up: 0.02,
                    curve: 0.5,
                    ..lv((3, 4))
                },
            ],
            far_color: [0.26, 0.36, 0.15],
            autumn: [0.55, 0.36, 0.12],
            ..base
        },
        Kind::Tree(TreeSpecies::Birch) => SpeciesCfg {
            trunk_r: 0.17,
            bark: 2,
            leaf_cell: 4,
            cards: Some(1150),
            leaf_size: 0.95,
            density: 6.5,
            leaf_start: 0.15,
            width: 3.0,
            crown_base: 0.3,
            prof: |t| sin_prof(t, 0.75, 0.9) * (1.0 - 0.25 * t),
            trunk_top: 0.96,
            lean: 0.05,
            trunk_curve: 0.07,
            flare: 0.15,
            lobes: 0.0,
            levels: vec![
                Level {
                    start: 0.28,
                    end: 0.95,
                    angle: 48.0,
                    angle_var: 12.0,
                    len: 1.6,
                    len_ref: LenRef::Width,
                    rr: 0.36,
                    segs: 5,
                    radial: 4,
                    up: 0.02,
                    curve: 0.25,
                    ..lv((20, 26))
                },
                Level {
                    start: 0.25,
                    end: 0.95,
                    angle: 40.0,
                    angle_var: 14.0,
                    len: 0.6,
                    rr: 0.55,
                    segs: 3,
                    radial: 3,
                    up: -0.22,
                    curve: 0.2,
                    ..lv((4, 5))
                },
            ],
            leaf_levels: Some(vec![1, 2]),
            far_color: [0.38, 0.5, 0.22],
            autumn: [0.9, 0.75, 0.25],
            ..base
        },
        Kind::Tree(TreeSpecies::Pine) if variant & 1 == 0 => SpeciesCfg {
            // Stone / umbrella pine: tall bare trunk, flat spreading crown.
            height: (12.0, 15.0),
            bark: 4,
            leaf_cell: 8,
            cards: Some(950),
            leaf_size: 1.05,
            density: 5.0,
            leaf_start: 0.35,
            card_mode: CardMode::Tuft,
            width: 6.0,
            crown_base: 0.58,
            prof: |t| {
                if t < 0.45 {
                    (t / 0.45).powf(0.6)
                } else {
                    (1.0 - ((t - 0.45) / 0.55).powf(2.4)).max(0.0).sqrt()
                }
            },
            trunk_top: 0.6,
            trunk_up: 0.03,
            trunk_curve: 0.12,
            lean: 0.1,
            flare: 0.25,
            levels: vec![
                Level {
                    start: 1.0,
                    end: 1.0,
                    whorl: Some(5),
                    angle: 42.0,
                    angle_var: 10.0,
                    len: 1.3,
                    len_ref: LenRef::Width,
                    rr: 0.65,
                    segs: 6,
                    radial: 6,
                    up: 0.1,
                    curve: 0.3,
                    ..lv((4, 5))
                },
                Level {
                    start: 0.35,
                    end: 0.98,
                    angle: 45.0,
                    angle_var: 14.0,
                    len: 0.5,
                    rr: 0.5,
                    segs: 3,
                    radial: 4,
                    up: 0.08,
                    curve: 0.3,
                    ..lv((5, 7))
                },
                Level {
                    start: 0.4,
                    end: 1.0,
                    angle: 40.0,
                    angle_var: 14.0,
                    len: 0.4,
                    rr: 0.55,
                    segs: 2,
                    radial: 3,
                    up: 0.1,
                    curve: 0.3,
                    ..lv((3, 4))
                },
            ],
            far_color: [0.17, 0.3, 0.14],
            autumn: [0.17, 0.3, 0.14],
            evergreen: true,
            cross: 2,
            ..base
        },
        Kind::Tree(TreeSpecies::Pine) => SpeciesCfg {
            // Conical, whorled pine / spruce form.
            height: (12.0, 16.0),
            trunk_r: 0.27,
            bark: 4,
            leaf_cell: 10,
            cards: Some(1800),
            leaf_size: 1.1,
            density: 3.4,
            leaf_start: 0.1,
            card_mode: CardMode::Flat,
            width: 3.4,
            crown_base: 0.1,
            prof: |t| (1.0 - t).max(0.0).powf(0.95) * (0.55 + t * 4.0).min(1.0),
            trunk_top: 1.0,
            trunk_up: 0.03,
            trunk_curve: 0.03,
            lean: 0.015,
            flare: 0.25,
            lobes: 0.02,
            levels: vec![Level {
                whorl: Some(4),
                phyllo: 41.0,
                start: 0.1,
                end: 0.97,
                angle: 82.0,
                angle_var: 8.0,
                len: 1.4,
                len_ref: LenRef::Width,
                rr: 0.32,
                segs: 4,
                radial: 4,
                up: -0.02,
                curve: 0.12,
                ..lv((22, 26))
            }],
            leaf_levels: Some(vec![1]),
            trunk_leaves: Some(3.0),
            far_color: [0.13, 0.25, 0.14],
            autumn: [0.13, 0.25, 0.14],
            evergreen: true,
            ..base
        },
        Kind::Tree(TreeSpecies::Ponderosa) => SpeciesCfg {
            // Tall, bare below, an open ragged crown above; limbs droop and
            // turn up at their ends into needle tufts (the stone pine's cells).
            height: (20.0, 27.0),
            trunk_r: 0.4,
            bark: 4,
            leaf_cell: 8,
            cards: Some(3200),
            leaf_size: 0.75,
            density: 4.0,
            leaf_start: 0.4,
            card_mode: CardMode::Tuft,
            width: 3.8,
            crown_base: 0.45,
            prof: |t| (PI * t.powf(0.8)).sin().max(0.0).powf(0.55),
            trunk_top: 1.0,
            trunk_up: 0.02,
            trunk_curve: 0.04,
            lean: 0.02,
            flare: 0.3,
            lobes: 0.15,
            levels: vec![
                Level {
                    phyllo: 137.5,
                    start: 0.42,
                    end: 0.97,
                    angle: 76.0,
                    angle_var: 16.0,
                    len: 0.75,
                    len_ref: LenRef::Width,
                    rr: 0.34,
                    segs: 4,
                    radial: 4,
                    up: -0.16,
                    curve: 0.4,
                    ..lv((24, 30))
                },
                Level {
                    start: 0.45,
                    end: 1.0,
                    angle: 38.0,
                    angle_var: 14.0,
                    len: 0.3,
                    rr: 0.5,
                    segs: 2,
                    radial: 3,
                    up: 0.18,
                    curve: 0.2,
                    ..lv((5, 8))
                },
            ],
            far_color: [0.15, 0.27, 0.13],
            autumn: [0.15, 0.27, 0.13],
            evergreen: true,
            cross: 2,
            ..base
        },
        Kind::Tree(TreeSpecies::StonePine) => SpeciesCfg {
            // A tall bare stem that forks high up into a few long limbs,
            // spreading into one wide, flat-topped umbrella of needle tufts.
            height: (13.0, 17.5),
            trunk_r: 0.5,
            bark: 4,
            leaf_cell: 8,
            cards: Some(4200),
            leaf_size: 0.9,
            density: 6.5,
            leaf_start: 0.35,
            card_mode: CardMode::Tuft,
            width: 9.0,
            crown_base: 0.77,
            // A shallow dish: narrow where the limbs leave the stem, full
            // width just under a flat top.
            prof: |t| {
                (0.25 + 0.75 * t.powf(0.8)).min(1.0) * (1.0 - t.powf(4.0)).max(0.0).powf(0.35)
            },
            trunk_top: 0.75,
            trunk_up: 0.0,
            trunk_curve: 0.12,
            lean: 0.1,
            flare: 0.25,
            lobes: 0.06,
            levels: vec![
                Level {
                    start: 1.0,
                    end: 1.0,
                    whorl: Some(4),
                    angle: 62.0,
                    angle_var: 10.0,
                    len: 1.0,
                    len_ref: LenRef::Width,
                    rr: 0.68,
                    segs: 7,
                    radial: 6,
                    up: -0.02,
                    curve: 0.3,
                    ..lv((5, 6))
                },
                Level {
                    start: 0.3,
                    end: 0.98,
                    angle: 72.0,
                    angle_var: 14.0,
                    len: 0.5,
                    rr: 0.5,
                    segs: 4,
                    radial: 4,
                    up: 0.0,
                    curve: 0.3,
                    ..lv((7, 9))
                },
                Level {
                    start: 0.25,
                    end: 1.0,
                    angle: 50.0,
                    angle_var: 16.0,
                    len: 0.42,
                    rr: 0.55,
                    segs: 2,
                    radial: 3,
                    up: 0.06,
                    curve: 0.3,
                    ..lv((4, 6))
                },
            ],
            far_color: [0.14, 0.25, 0.12],
            autumn: [0.14, 0.25, 0.12],
            evergreen: true,
            cross: 2,
            ..base
        },
        Kind::Tree(TreeSpecies::BaldCypress) => SpeciesCfg {
            // A swamp tree: a foot flared out into fluted buttresses metres
            // up, a tall straight stem, and crooked, nearly level limbs
            // shrouded in long curtains of grey Spanish moss that end well
            // above the water.
            height: (15.0, 20.0),
            trunk_r: 0.42,
            bark: 6,
            leaf_cell: 20,
            cards: Some(4200),
            leaf_size: 0.9,
            density: 4.0,
            leaf_start: 0.4,
            card_mode: CardMode::Hang,
            width: 5.6,
            crown_base: 0.38,
            // Full width early, a flat top, gaps between the limbs.
            prof: |t| (0.4 + 0.6 * t.powf(0.6)).min(1.0) * (1.0 - t.powf(5.0)).max(0.0).powf(0.4),
            trunk_top: 0.95,
            trunk_up: 0.02,
            trunk_curve: 0.06,
            lean: 0.04,
            flare: 2.2,
            flare_m: 1.3,
            hem_m: 6.0,
            lobes: 0.45,
            levels: vec![
                Level {
                    start: 0.38,
                    end: 0.98,
                    angle: 80.0,
                    angle_var: 18.0,
                    len: 0.85,
                    len_ref: LenRef::Width,
                    rr: 0.36,
                    segs: 5,
                    radial: 5,
                    up: -0.04,
                    curve: 0.5,
                    ..lv((18, 26))
                },
                Level {
                    start: 0.3,
                    end: 1.0,
                    angle: 48.0,
                    angle_var: 16.0,
                    len: 0.42,
                    rr: 0.5,
                    segs: 3,
                    radial: 3,
                    up: 0.04,
                    curve: 0.35,
                    ..lv((6, 10))
                },
            ],
            far_color: [0.17, 0.24, 0.12],
            autumn: [0.17, 0.24, 0.12],
            evergreen: true,
            cross: 2,
            ..base
        },
        Kind::Tree(TreeSpecies::Olive) => SpeciesCfg {
            // Low and wide: a short, thick, gnarled trunk splitting into a
            // few twisting limbs, under a loose crown you see light through.
            height: (5.0, 7.0),
            trunk_r: 0.42,
            bark: 10,
            leaf_cell: 22,
            cards: Some(800),
            leaf_size: 0.95,
            density: 4.0,
            leaf_start: 0.3,
            width: 3.8,
            crown_base: 0.3,
            prof: |t| sin_prof(t, 0.7, 0.55),
            trunk_top: 0.32,
            trunk_up: 0.0,
            trunk_curve: 0.55,
            lean: 0.18,
            flare: 0.6,
            lobes: 0.28,
            levels: vec![
                Level {
                    start: 1.0,
                    end: 1.0,
                    whorl: Some(3),
                    angle: 42.0,
                    angle_var: 18.0,
                    len: 1.2,
                    len_ref: LenRef::Width,
                    rr: 0.72,
                    segs: 7,
                    radial: 7,
                    up: 0.08,
                    curve: 0.9,
                    ..lv((3, 4))
                },
                Level {
                    start: 0.2,
                    end: 0.98,
                    angle: 55.0,
                    angle_var: 20.0,
                    len: 0.55,
                    rr: 0.5,
                    segs: 4,
                    radial: 4,
                    up: 0.04,
                    curve: 0.8,
                    ..lv((6, 8))
                },
                Level {
                    start: 0.3,
                    end: 1.0,
                    angle: 50.0,
                    angle_var: 18.0,
                    len: 0.42,
                    rr: 0.55,
                    segs: 2,
                    radial: 3,
                    up: 0.0,
                    curve: 0.5,
                    ..lv((3, 4))
                },
            ],
            far_color: [0.46, 0.5, 0.38],
            autumn: [0.46, 0.5, 0.38],
            evergreen: true,
            ..base
        },
        Kind::Tree(TreeSpecies::Spruce) => SpeciesCfg {
            // A narrow dark spire to the ground; branches droop and turn up
            // at the tips, with branchlets hanging from them.
            height: (17.0, 24.0),
            trunk_r: 0.3,
            bark: 8,
            leaf_cell: 10,
            cards: Some(2300),
            leaf_size: 1.0,
            density: 3.8,
            leaf_start: 0.12,
            card_mode: CardMode::Flat,
            width: 5.2,
            crown_base: 0.04,
            prof: |t| (1.0 - t).max(0.0).powf(1.05) * (0.75 + t * 5.0).min(1.0),
            trunk_top: 1.0,
            trunk_up: 0.02,
            trunk_curve: 0.02,
            lean: 0.01,
            flare: 0.3,
            lobes: 0.03,
            levels: vec![
                Level {
                    whorl: Some(5),
                    phyllo: 37.0,
                    start: 0.05,
                    end: 0.98,
                    angle: 96.0,
                    angle_var: 8.0,
                    len: 1.35,
                    len_ref: LenRef::Width,
                    rr: 0.3,
                    segs: 5,
                    radial: 4,
                    up: -0.1,
                    curve: 0.35,
                    ..lv((28, 34))
                },
                Level {
                    start: 0.2,
                    end: 0.95,
                    angle: 70.0,
                    angle_var: 14.0,
                    len: 0.35,
                    rr: 0.45,
                    segs: 3,
                    radial: 3,
                    up: -0.3,
                    curve: 0.2,
                    ..lv((5, 7))
                },
            ],
            leaf_levels: Some(vec![1, 2]),
            trunk_leaves: Some(2.5),
            far_color: [0.08, 0.17, 0.11],
            autumn: [0.08, 0.17, 0.11],
            evergreen: true,
            ..base
        },
        Kind::Tree(TreeSpecies::Fir) => SpeciesCfg {
            // Level tiers of flat sprays round a straight stem.
            height: (19.0, 27.0),
            trunk_r: 0.32,
            bark: 9,
            leaf_cell: 10,
            cards: Some(2100),
            leaf_size: 1.15,
            density: 3.4,
            leaf_start: 0.15,
            card_mode: CardMode::Flat,
            width: 5.6,
            crown_base: 0.12,
            prof: |t| (1.0 - t).max(0.0).powf(0.85) * (0.7 + t * 4.0).min(1.0),
            trunk_top: 1.0,
            trunk_up: 0.02,
            trunk_curve: 0.015,
            lean: 0.008,
            flare: 0.22,
            lobes: 0.01,
            levels: vec![
                Level {
                    whorl: Some(5),
                    phyllo: 72.0,
                    start: 0.12,
                    end: 0.97,
                    angle: 88.0,
                    angle_var: 5.0,
                    len: 1.3,
                    len_ref: LenRef::Width,
                    rr: 0.3,
                    segs: 4,
                    radial: 4,
                    up: 0.01,
                    curve: 0.08,
                    ..lv((18, 22))
                },
                Level {
                    start: 0.15,
                    end: 0.95,
                    angle: 62.0,
                    angle_var: 10.0,
                    len: 0.45,
                    rr: 0.45,
                    segs: 2,
                    radial: 3,
                    up: 0.0,
                    curve: 0.05,
                    ..lv((6, 8))
                },
            ],
            leaf_levels: Some(vec![1, 2]),
            trunk_leaves: Some(2.0),
            far_color: [0.1, 0.21, 0.13],
            autumn: [0.1, 0.21, 0.13],
            evergreen: true,
            ..base
        },
        Kind::Tree(TreeSpecies::Cypress) => SpeciesCfg {
            height: (12.0, 16.0),
            trunk_r: 0.24,
            bark: 6,
            leaf_cell: 9,
            cards: Some(1500),
            leaf_size: 0.72,
            density: 9.0,
            leaf_start: 0.0,
            card_mode: CardMode::Up,
            width: 1.0,
            crown_base: 0.03,
            prof: |t| (t * 5.0 + 0.25).min(1.0).powf(0.5) * (1.0 - t).max(0.0).powf(0.62),
            trunk_top: 0.98,
            trunk_up: 0.05,
            trunk_curve: 0.02,
            lean: 0.01,
            flare: 0.2,
            lobes: 0.04,
            levels: vec![Level {
                start: 0.04,
                end: 0.96,
                angle: 22.0,
                angle_var: 8.0,
                len: 2.2,
                len_ref: LenRef::Width,
                rr: 0.32,
                segs: 3,
                radial: 3,
                up: 0.25,
                curve: 0.15,
                ..lv((44, 56))
            }],
            leaf_levels: Some(vec![1]),
            trunk_leaves: Some(9.0),
            far_color: [0.11, 0.22, 0.1],
            autumn: [0.11, 0.22, 0.1],
            evergreen: true,
            ..base
        },
        Kind::Tree(TreeSpecies::Chestnut) => SpeciesCfg {
            height: (14.0, 17.0),
            trunk_r: 0.42,
            bark: 1,
            leaf_cell: 5,
            cards: Some(1700),
            leaf_size: 1.35,
            density: 4.4,
            leaf_start: 0.25,
            width: 6.2,
            crown_base: 0.24,
            prof: |t| sin_prof(t, 0.8, 0.55),
            trunk_top: 0.32,
            trunk_up: 0.0,
            trunk_curve: 0.08,
            lean: 0.03,
            flare: 0.35,
            lobes: 0.06,
            levels: vec![
                Level {
                    start: 1.0,
                    end: 1.0,
                    whorl: Some(4),
                    angle: 30.0,
                    angle_var: 9.0,
                    len: 1.3,
                    len_ref: LenRef::Width,
                    rr: 0.7,
                    segs: 8,
                    radial: 8,
                    up: 0.07,
                    curve: 0.2,
                    ..lv((3, 4))
                },
                Level {
                    start: 0.15,
                    end: 0.98,
                    angle: 55.0,
                    angle_var: 14.0,
                    len: 0.55,
                    rr: 0.5,
                    segs: 4,
                    radial: 4,
                    up: -0.03,
                    curve: 0.25,
                    ..lv((8, 10))
                },
                Level {
                    start: 0.3,
                    end: 1.0,
                    angle: 45.0,
                    angle_var: 12.0,
                    len: 0.45,
                    rr: 0.55,
                    segs: 2,
                    radial: 3,
                    up: 0.06,
                    curve: 0.25,
                    ..lv((3, 4))
                },
            ],
            far_color: [0.24, 0.36, 0.14],
            autumn: [0.62, 0.42, 0.16],
            ..base
        },
        Kind::Tree(TreeSpecies::Ginkgo) => SpeciesCfg {
            height: (12.0, 15.0),
            trunk_r: 0.27,
            bark: 7,
            leaf_cell: 6,
            cards: Some(1150),
            leaf_size: 1.0,
            density: 4.6,
            width: 3.6,
            prof: |t| sin_prof(t, 0.62, 0.75) * (1.0 - 0.3 * t),
            trunk_top: 0.94,
            lean: 0.03,
            flare: 0.2,
            levels: vec![
                Level {
                    start: 0.2,
                    end: 0.9,
                    angle: 48.0,
                    angle_var: 20.0,
                    len: 1.5,
                    len_ref: LenRef::Width,
                    rr: 0.42,
                    segs: 5,
                    radial: 5,
                    up: 0.16,
                    curve: 0.3,
                    ..lv((10, 13))
                },
                Level {
                    start: 0.2,
                    end: 0.95,
                    angle: 48.0,
                    angle_var: 16.0,
                    len: 0.45,
                    rr: 0.55,
                    segs: 3,
                    radial: 3,
                    up: 0.1,
                    curve: 0.3,
                    ..lv((4, 5))
                },
            ],
            leaf_levels: Some(vec![1, 2]),
            far_color: [0.36, 0.48, 0.2],
            autumn: [0.98, 0.78, 0.12],
            ..base
        },
        Kind::Tree(TreeSpecies::Acacia) => SpeciesCfg {
            // Umbrella thorn: the trunk forks low into a few long limbs that
            // spread into a wide, flat-topped crown.
            height: (7.5, 9.5),
            trunk_r: 0.3,
            bark: 1,
            leaf_cell: 11,
            cards: Some(1500),
            leaf_size: 0.95,
            density: 7.0,
            leaf_start: 0.45,
            card_mode: CardMode::Flat,
            width: 7.4,
            crown_base: 0.3,
            // A dish on a stem: narrow where the limbs leave the trunk, full
            // width just under the flat top.
            prof: |t| (0.1 + 0.9 * t.powf(1.7)).min(1.0) * (1.0 - t.powf(10.0)).max(0.0).powf(0.35),
            trunk_top: 0.34,
            trunk_up: 0.0,
            trunk_curve: 0.16,
            lean: 0.12,
            flare: 0.3,
            lobes: 0.05,
            levels: vec![
                Level {
                    start: 1.0,
                    end: 1.0,
                    whorl: Some(4),
                    angle: 40.0,
                    angle_var: 9.0,
                    len: 1.25,
                    len_ref: LenRef::Width,
                    rr: 0.7,
                    segs: 8,
                    radial: 7,
                    up: 0.03,
                    curve: 0.3,
                    ..lv((3, 4))
                },
                Level {
                    start: 0.3,
                    end: 0.98,
                    angle: 55.0,
                    angle_var: 16.0,
                    len: 0.6,
                    rr: 0.5,
                    segs: 4,
                    radial: 4,
                    up: 0.0,
                    curve: 0.4,
                    ..lv((7, 9))
                },
                Level {
                    start: 0.25,
                    end: 1.0,
                    angle: 55.0,
                    angle_var: 16.0,
                    len: 0.5,
                    rr: 0.55,
                    segs: 2,
                    radial: 3,
                    up: -0.04,
                    curve: 0.4,
                    ..lv((4, 5))
                },
            ],
            far_color: [0.3, 0.42, 0.16],
            autumn: [0.3, 0.42, 0.16],
            evergreen: true,
            ..base
        },
        Kind::Tree(TreeSpecies::Juniper) => SpeciesCfg {
            // Low and gnarled: a twisted, leaning trunk, dense dark sprays.
            height: (5.2, 7.0),
            trunk_r: 0.3,
            bark: 6,
            leaf_cell: 9,
            cards: Some(1100),
            leaf_size: 0.8,
            density: 8.0,
            leaf_start: 0.25,
            card_mode: CardMode::Tuft,
            width: 3.3,
            crown_base: 0.22,
            prof: |t| sin_prof(t, 0.7, 0.5) * (1.0 - 0.2 * t),
            trunk_top: 0.5,
            trunk_up: 0.0,
            trunk_curve: 0.5,
            lean: 0.3,
            flare: 0.45,
            lobes: 0.12,
            levels: vec![
                Level {
                    start: 0.3,
                    end: 1.0,
                    angle: 55.0,
                    angle_var: 22.0,
                    len: 1.3,
                    len_ref: LenRef::Width,
                    rr: 0.6,
                    segs: 6,
                    radial: 6,
                    up: 0.12,
                    curve: 0.9,
                    ..lv((7, 9))
                },
                Level {
                    start: 0.25,
                    end: 0.98,
                    angle: 50.0,
                    angle_var: 20.0,
                    len: 0.55,
                    rr: 0.5,
                    segs: 3,
                    radial: 4,
                    up: 0.1,
                    curve: 0.6,
                    ..lv((5, 7))
                },
                Level {
                    start: 0.3,
                    end: 1.0,
                    angle: 45.0,
                    angle_var: 16.0,
                    len: 0.45,
                    rr: 0.55,
                    segs: 2,
                    radial: 3,
                    up: 0.1,
                    curve: 0.4,
                    ..lv((3, 4))
                },
            ],
            far_color: [0.16, 0.27, 0.15],
            autumn: [0.16, 0.27, 0.15],
            evergreen: true,
            cross: 2,
            ..base
        },
        Kind::Tree(TreeSpecies::Willow) => SpeciesCfg {
            // Weeping: stout limbs climb and arch out, and from all their
            // outer twigs hang curtains of thin leafy strands nearly to the
            // ground, so the tree is a green fountain, not a ball.
            height: (9.0, 12.0),
            trunk_r: 0.42,
            bark: 1,
            leaf_cell: super::atlas::WILLOW,
            card_mode: CardMode::Hang,
            cards: Some(2600),
            leaf_size: 1.05,
            density: 6.0,
            leaf_start: 0.15,
            width: 7.4,
            crown_base: 0.35,
            // A dome over the arching limbs; the curtains hang below it.
            prof: |t| sin_prof(t, 0.6, 0.45),
            trunk_top: 0.32,
            trunk_up: 0.0,
            trunk_curve: 0.14,
            lean: 0.07,
            flare: 0.4,
            lobes: 0.08,
            levels: vec![
                Level {
                    start: 1.0,
                    end: 1.0,
                    whorl: Some(5),
                    angle: 34.0,
                    angle_var: 10.0,
                    len: 1.15,
                    len_ref: LenRef::Width,
                    rr: 0.66,
                    segs: 8,
                    radial: 7,
                    up: -0.06,
                    curve: 0.22,
                    ..lv((4, 5))
                },
                Level {
                    start: 0.25,
                    end: 1.0,
                    angle: 55.0,
                    angle_var: 16.0,
                    len: 0.55,
                    rr: 0.45,
                    segs: 5,
                    radial: 4,
                    up: -0.22,
                    curve: 0.3,
                    ..lv((7, 9))
                },
            ],
            leaf_levels: Some(vec![1, 2]),
            far_color: [0.44, 0.54, 0.22],
            autumn: [0.86, 0.74, 0.24],
            ..base
        },
        Kind::Tree(TreeSpecies::Baobab) => SpeciesCfg {
            // Bottle tree: a swollen, smooth trunk, a few stubby limbs and a
            // small crown on top.
            height: (10.0, 13.0),
            trunk_r: 1.0,
            bark: 0,
            leaf_cell: 7,
            cards: Some(900),
            leaf_size: 1.0,
            density: 5.0,
            leaf_start: 0.4,
            width: 4.6,
            crown_base: 0.58,
            prof: |t| sin_prof(t, 0.7, 0.5),
            trunk_top: 0.62,
            trunk_up: 0.0,
            trunk_curve: 0.03,
            lean: 0.02,
            flare: 0.55,
            lobes: 0.1,
            levels: vec![
                Level {
                    start: 1.0,
                    end: 1.0,
                    whorl: Some(6),
                    angle: 50.0,
                    angle_var: 12.0,
                    len: 1.1,
                    len_ref: LenRef::Width,
                    rr: 0.3,
                    segs: 6,
                    radial: 7,
                    up: 0.1,
                    curve: 0.35,
                    ..lv((5, 6))
                },
                Level {
                    start: 0.35,
                    end: 1.0,
                    angle: 50.0,
                    angle_var: 18.0,
                    len: 0.55,
                    rr: 0.5,
                    segs: 3,
                    radial: 4,
                    up: 0.1,
                    curve: 0.4,
                    ..lv((5, 6))
                },
                Level {
                    start: 0.3,
                    end: 1.0,
                    angle: 45.0,
                    angle_var: 16.0,
                    len: 0.45,
                    rr: 0.55,
                    segs: 2,
                    radial: 3,
                    up: 0.08,
                    curve: 0.4,
                    ..lv((3, 4))
                },
            ],
            far_color: [0.3, 0.44, 0.17],
            autumn: [0.78, 0.6, 0.2],
            ..base
        },
        Kind::Shrub => {
            let boxwood = variant & 1 == 1;
            SpeciesCfg {
                height: (1.2, 1.8),
                trunk_r: 0.035,
                bark: 7,
                leaf_cell: if boxwood { 11 } else { 7 },
                cards: Some(320),
                leaf_size: 0.5,
                density: 15.0,
                leaf_start: 0.1,
                width: 0.85,
                crown_base: 0.04,
                prof: |t| sin_prof(t, 0.75, 0.55),
                trunk_top: 0.02,
                trunk_up: 0.0,
                trunk_curve: 0.0,
                lean: 0.0,
                flare: 0.0,
                lobes: 0.0,
                levels: vec![
                    Level {
                        start: 1.0,
                        end: 1.0,
                        whorl: Some(7),
                        angle: 38.0,
                        angle_var: 16.0,
                        len: 1.6,
                        len_ref: LenRef::Width,
                        rr: 1.0,
                        segs: 4,
                        radial: 4,
                        up: 0.2,
                        curve: 0.3,
                        ..lv((6, 7))
                    },
                    Level {
                        start: 0.25,
                        end: 0.95,
                        angle: 45.0,
                        angle_var: 14.0,
                        len: 0.5,
                        rr: 0.6,
                        segs: 2,
                        radial: 3,
                        up: 0.1,
                        curve: 0.3,
                        ..lv((3, 4))
                    },
                ],
                leaf_levels: Some(vec![1, 2]),
                far_color: if boxwood {
                    [0.24, 0.37, 0.16]
                } else {
                    [0.3, 0.44, 0.18]
                },
                autumn: if boxwood {
                    [0.16, 0.28, 0.12]
                } else {
                    [0.7, 0.35, 0.12]
                },
                evergreen: boxwood,
                ..base
            }
        }
        // The palm has its own builder; this is only a fallback.
        Kind::Tree(TreeSpecies::Palm) => species_cfg(Kind::Tree(TreeSpecies::Linden), variant),
    }
}
