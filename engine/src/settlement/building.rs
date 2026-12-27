//! A planned building's shape: its look (washes, timbers, paint), its storeys
//! (jettied out over the street), every window and door on every wall, and
//! the chimney. The mesh ([`super::building_mesh`]) draws it from outside; an
//! interior planner can furnish it from within, and both read this, so they
//! agree.

mod crest;
pub(crate) mod ends;
mod fallen;
pub(crate) mod fittings;
pub(in crate::settlement) mod greenery;

use super::rng::Rng;
use super::town::Crest;
use super::town::{BuildingForm, BuildingKind, RoofCover, RoofKind, TownBuilding, WallKind};
use ends::Ends;
pub use ends::{free_stretches, FreeStretch};

/// Surface materials. A game maps each to a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BuildingMat {
    /// Lime plaster (its wash is the tint).
    Plaster = 0,
    /// Rubble stone.
    Rubble = 1,
    /// Dressed stone.
    Ashlar = 2,
    /// Oak: frames, beams, doors, the roof's underside.
    Oak = 3,
    /// Thatch.
    Thatch = 4,
    /// Clay tiles.
    Tile = 5,
    /// Slate.
    Slate = 6,
    /// Wooden shingles.
    Shingle = 7,
    /// Leaded glass.
    Glass = 8,
    /// Turf: grass growing on earth (hill homes, turf roofs).
    Turf = 9,
    /// Kiln-fired brick (chimneys).
    Brick = 10,
    /// Stitched hide (tents, banners).
    Hide = 11,
    /// Wrought iron (cages, chains, bands).
    Iron = 12,
    /// Raw rock (standing stones, boulders).
    Rock = 13,
    /// Laid flagstones: a quay's or a square's paving.
    Flags = 14,
    /// Dark cut stone (dwarves' basalt): takes little lichen.
    Basalt = 15,
    /// Huge roughly squared blocks with deep joints (orc fortresses); pale,
    /// so the tint gives basalt or red sandstone.
    Blockwork = 16,
    /// Sprays of leaves and blossoms, cut out of a picture (window boxes,
    /// climbing roses, pots).
    Leaf = 17,
    /// Woven cloth: awnings, washing, sacks, bedding, banners.
    Cloth = 18,
    /// Wickerwork: baskets.
    Wicker = 19,
}

/// How many [`BuildingMat`]s there are.
pub const BUILDING_MAT_COUNT: usize = 20;

impl BuildingMat {
    /// Every material, in order.
    pub const ALL: [BuildingMat; BUILDING_MAT_COUNT] = [
        BuildingMat::Plaster,
        BuildingMat::Rubble,
        BuildingMat::Ashlar,
        BuildingMat::Oak,
        BuildingMat::Thatch,
        BuildingMat::Tile,
        BuildingMat::Slate,
        BuildingMat::Shingle,
        BuildingMat::Glass,
        BuildingMat::Turf,
        BuildingMat::Brick,
        BuildingMat::Hide,
        BuildingMat::Iron,
        BuildingMat::Rock,
        BuildingMat::Flags,
        BuildingMat::Basalt,
        BuildingMat::Blockwork,
        BuildingMat::Leaf,
        BuildingMat::Cloth,
        BuildingMat::Wicker,
    ];
}

/// An sRGB colour, 0..255.
pub type Rgb = [u8; 3];

/// Lime washes, ochres and pale earth colours for plaster.
pub(crate) const WASHES: [Rgb; 8] = [
    [244, 238, 224],
    [238, 228, 204],
    [232, 214, 178],
    [226, 206, 170],
    [236, 222, 212],
    [214, 222, 214],
    [240, 232, 214],
    [222, 196, 160],
];
/// Old oak, from weathered silver-brown to almost black.
pub(crate) const TIMBERS: [Rgb; 5] = [
    [150, 120, 96],
    [110, 82, 62],
    [86, 62, 48],
    [66, 48, 38],
    [128, 104, 86],
];
/// Painted shutters and doors.
pub(crate) const PAINTS: [Rgb; 6] = [
    [120, 150, 110],
    [150, 70, 54],
    [80, 104, 130],
    [176, 140, 74],
    [116, 92, 70],
    [96, 120, 96],
];
pub(crate) const STONES: [Rgb; 4] = [
    [236, 228, 214],
    [222, 214, 200],
    [210, 204, 196],
    [232, 220, 196],
];

/// A hole in a wall: from `s0` to `s1` along it (m from its first corner),
/// `t0` to `t1` up from the storey's floor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WallOpening {
    /// Start along the wall.
    pub s0: f64,
    /// End along the wall.
    pub s1: f64,
    /// Bottom over the storey's floor.
    pub t0: f64,
    /// Top over the storey's floor.
    pub t1: f64,
    /// A door (else a window).
    pub door: bool,
}

/// The look of one building, rolled from its seed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    /// Plaster's wash.
    pub wash: Rgb,
    /// The timbers.
    pub timber: Rgb,
    /// Shutters and doors.
    pub paint: Rgb,
    /// Stone.
    pub stone: Rgb,
    /// How many windows have shutters (0..1).
    pub shutters: f64,
    /// How far each upper storey stands out (m), 0 for none.
    pub jetty: f64,
    /// Window spacing (m).
    pub bay: f64,
    /// The front door's outside colour.
    pub door: Rgb,
    /// The door is painted (else bare wood).
    pub door_painted: bool,
    /// Shutters painted this colour (else they match the window frames).
    pub shutter_paint: Option<Rgb>,
    /// Flower boxes and climbing roses when dressed (dwarves keep none).
    pub flowers: bool,
    /// Render comes off its bare walls when dressed (elves keep theirs whole).
    pub worn: bool,
}

/// Which wall of a storey: the front has the door.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WallSide {
    /// The street front.
    Front = 0,
    /// The right (+a).
    Right = 1,
    /// The back.
    Back = 2,
    /// The left (-a).
    Left = 3,
}

/// One wall of a storey: from (a0, b0) to (a1, b1) in the building's frame,
/// counter-clockwise seen from above.
#[derive(Clone, Debug, PartialEq)]
pub struct HouseWall {
    /// Which side.
    pub id: WallSide,
    /// Start, along u.
    pub a0: f64,
    /// Start, along v.
    pub b0: f64,
    /// End, along u.
    pub a1: f64,
    /// End, along v.
    pub b1: f64,
    /// Its windows and door.
    pub opens: Vec<WallOpening>,
}

/// One storey: its floor and the walls' top over the building's floor (m),
/// and its front and back (v).
#[derive(Clone, Debug, PartialEq)]
pub struct HouseStorey {
    /// Floor.
    pub y0: f64,
    /// Walls' top.
    pub y1: f64,
    /// Front (v).
    pub front: f64,
    /// Back (v).
    pub back: f64,
    /// The wall's material.
    pub mat: BuildingMat,
    /// The wall's colour (plaster's wash or the stone's).
    pub tint: Rgb,
    /// Plaster between timber framing.
    pub timbered: bool,
    /// Front, right, back, left.
    pub walls: Vec<HouseWall>,
}

/// The wall a hearth is built against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChimneyWall {
    /// -a.
    Left,
    /// +a.
    Right,
    /// The back.
    Back,
}

/// Where the chimney's stack stands (its middle in the building's frame).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HouseChimney {
    /// Along u.
    pub a: f64,
    /// Along v.
    pub b: f64,
    /// The hearth's wall.
    pub wall: ChimneyWall,
}

/// A building's shape as the outside shows it and the inside must match.
#[derive(Clone, Debug, PartialEq)]
pub struct HouseShape {
    /// Colours and rolls.
    pub look: Look,
    /// Bottom up.
    pub storeys: Vec<HouseStorey>,
    /// The walls' top, where the roof sits.
    pub top: f64,
    /// The top storey's front (v).
    pub front: f64,
    /// The top storey's back (v).
    pub back: f64,
    /// The chimney, if any.
    pub chimney: Option<HouseChimney>,
    /// A balcony, if any.
    pub balcony: Option<Balcony>,
    /// A warehouse's hoist beam over its loading doors, if any.
    pub hoist: Option<Hoist>,
}

/// A hoist beam jutting from the middle of a warehouse's front under its
/// eaves, a pulley at its tip and a load on the rope.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hoist {
    /// The front it juts from (v).
    pub front: f64,
    /// The beam's top.
    pub y: f64,
    /// How high the load hangs (its bottom).
    pub load: f64,
    /// The walls' top: a hatch opens in the gable between it and the beam where there is room.
    pub eaves: f64,
}

/// A timber balcony before a storey's front, from `a0` to `a1` along u.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Balcony {
    /// Which storey it stands at.
    pub storey: usize,
    /// Start along u.
    pub a0: f64,
    /// End along u.
    pub a1: f64,
    /// How far it stands out (m).
    pub depth: f64,
}

/// Inner wall thickness (m): the inside faces stand this far in from the outside ones.
pub const WALL_THICK: f64 = 0.28;

/// How high a house door's lintel is (m over the wall's foot): a 2.1 m hero
/// clears it with a hand to spare.
pub const DOOR_TOP: f64 = 2.35;

fn pick<T: Copy>(r: &mut Rng, items: &[T]) -> T {
    items[(r.float() * items.len() as f64).floor() as usize]
}

/// The look of `b`, rolled from its seed, and the rng left after it (the
/// shape keeps rolling from there).
fn look_of(b: &TownBuilding, r: &mut Rng) -> Look {
    let wash = pick(r, &WASHES);
    let timber = pick(r, &TIMBERS);
    let paint = pick(r, &PAINTS);
    let stone = pick(r, &STONES);
    let stone = b.style.stone.unwrap_or(stone);
    let shutters = r.range(0.2, 0.8);
    let jetty = if b.kind != BuildingKind::Temple
        && b.floors > 1
        && b.wall != WallKind::Stone
        && r.chance(if b.attached { 0.7 } else { 0.4 })
    {
        r.range(0.3, 0.5)
    } else {
        0.0
    };
    let bay = r.range(2.4, 3.1);
    let door_painted = Rng::new(b.seed ^ 0xd00e).chance(0.5);
    // The people's colours over the rolled ones (rolled first, so the stream holds).
    let st = &b.style;
    let (wash, timber, paint) = (
        st.wash.unwrap_or(wash),
        st.timber.unwrap_or(timber),
        st.paint.unwrap_or(paint),
    );
    let shutters = st.shutters.unwrap_or(shutters);
    let jetty = if st.no_jetty { 0.0 } else { jetty };
    // Banded fortress blocks: few windows, far apart.
    let bay = if st.band.is_some() { bay * 1.8 } else { bay };
    Look {
        wash,
        timber,
        paint,
        stone,
        shutters,
        jetty,
        bay,
        door: if st.crest.is_some() {
            [149, 74, 26]
        } else if door_painted {
            paint
        } else {
            timber
        },
        door_painted: door_painted && st.crest.is_none(),
        shutter_paint: st.paint,
        flowers: !st.heavy,
        worn: st.crest.is_none() && !st.pointed,
    }
}

/// The shape of `b` (see [`HouseShape`]). Pure and seeded.
pub fn house_shape(b: &TownBuilding) -> HouseShape {
    let mut r = Rng::new(b.seed);
    let look = look_of(b, &mut r);
    let (hu, hv) = (b.hu, b.hv);
    if b.kind == BuildingKind::Temple {
        // The hall: a low square of stone, small windows high up, a wide door at the front.
        let h = b.floor_h;
        let sides = [
            (hu, -hv, hu, hv, WallSide::Right),
            (hu, hv, -hu, hv, WallSide::Back),
            (-hu, hv, -hu, -hv, WallSide::Left),
            (-hu, -hv, hu, -hv, WallSide::Front),
        ];
        // A game's hall is higher than a real one (over 6.5 m): its door
        // and windows grow with it, the windows taller than wide.
        let g = (h / 6.5).max(1.0);
        let tall = (g - 1.0) * 6.0;
        let mut walls = Vec::new();
        for (a0, b0, a1, b1, id) in sides {
            let len = (a1 - a0).hypot(b1 - b0);
            let mut opens = Vec::new();
            if id != WallSide::Front {
                let mut s = 1.8 * g;
                while s < len - 1.2 * g {
                    opens.push(WallOpening {
                        s0: s - 0.35 * g,
                        s1: s + 0.35 * g,
                        t0: h - 2.1 * g - tall,
                        t1: h - 1.3 * g,
                        door: false,
                    });
                    s += 2.6 * g;
                }
            } else {
                opens.push(WallOpening {
                    s0: len / 2.0 - 1.1 * g,
                    s1: len / 2.0 + 1.1 * g,
                    t0: 0.0,
                    t1: 3.2 * g,
                    door: true,
                });
            }
            walls.push(HouseWall {
                id,
                a0,
                b0,
                a1,
                b1,
                opens,
            });
        }
        return HouseShape {
            look,
            storeys: vec![HouseStorey {
                y0: 0.0,
                y1: h,
                front: -hv,
                back: hv,
                mat: BuildingMat::Ashlar,
                tint: look.stone,
                timbered: false,
                walls,
            }],
            top: h,
            front: -hv,
            back: hv,
            chimney: None,
            balcony: None,
            hoist: None,
        };
    }
    let wall_mat = if b.wall == WallKind::Stone {
        // (Rolled even for cut stone, so the rest of the shape rolls as before.)
        if r.chance(0.6) && !b.style.ashlar {
            BuildingMat::Rubble
        } else {
            BuildingMat::Ashlar
        }
    } else {
        BuildingMat::Plaster
    };
    let tint = if b.wall == WallKind::Stone {
        look.stone
    } else {
        look.wash
    };
    // The chimney first: no window where its breast stands against the wall inside.
    let chim = chimney_of(b, &mut r);
    // (Half its width with the mantel beam: the fireplace below, the flue above it.)
    let breast = |ground: bool| match chim {
        None => 0.0,
        Some(_) if matches!(b.kind, BuildingKind::Smithy | BuildingKind::Bakery) => 1.2,
        Some(_) if ground => super::interior::widest_hearth(b) / 2.0 + 0.1,
        Some(_) => 0.9,
    };
    let mut storeys = Vec::new();
    let (mut y, mut front, mut back) = (0.0, -hv, hv);
    let mut balcony = None;
    for f in 0..b.floors {
        // An arcade's ground floor is tall enough for its arches.
        let h = if f == 0 && b.style.arcade {
            ARCADE_STOREY.max(b.floor_h)
        } else {
            b.floor_h
        };
        // A jetty: each upper storey stands out over the street (and on free-standing houses over the back too).
        if f > 0 && look.jetty > 0.0 {
            front -= look.jetty;
            if !b.attached {
                back += look.jetty * 0.6;
            }
        }
        let ground = f == 0;
        // A stone ground floor under plastered or timbered upper floors, now and then.
        let mat = if ground
            && b.wall != WallKind::Stone
            && b.floors > 1
            && (b.style.stone_base || r.chance(0.3))
        {
            BuildingMat::Rubble
        } else {
            wall_mat
        };
        let sides = [
            (-hu, front, hu, front, WallSide::Front),
            (hu, front, hu, back, WallSide::Right),
            (hu, back, -hu, back, WallSide::Back),
            (-hu, back, -hu, front, WallSide::Left),
        ];
        let mut walls = Vec::new();
        for (a0, b0, a1, b1, id) in sides {
            let len = (a1 - a0).hypot(b1 - b0);
            let blind = b.attached && matches!(id, WallSide::Right | WallSide::Left);
            // Where the breast is along this wall (s from its first corner).
            let at = chim.and_then(|c| match (c.wall, id) {
                (ChimneyWall::Back, WallSide::Back) => Some(hu - c.a),
                (ChimneyWall::Right, WallSide::Right) => Some(c.b - front),
                (ChimneyWall::Left, WallSide::Left) => Some(back - c.b),
                _ => None,
            });
            let door = if ground && id == WallSide::Front {
                Some(door_at(a0, a1, len))
            } else {
                None
            };
            let mut opens = if blind {
                Vec::new()
            } else if ground && b.style.arcade && id == WallSide::Front {
                arcade_bays(len, h, door.unwrap_or(len / 2.0))
            } else {
                openings(len, h, look.bay, door, ground, b.kind, &mut r)
            };
            // A balcony before the middle window of the first upper floor, which opens to it.
            if f == 1 && b.style.balcony && id == WallSide::Front && balcony.is_none() {
                let mid = len / 2.0;
                if let Some(q) = opens.iter_mut().filter(|q| !q.door).min_by(|p, q| {
                    ((p.s0 + p.s1) / 2.0 - mid)
                        .abs()
                        .total_cmp(&((q.s0 + q.s1) / 2.0 - mid).abs())
                }) {
                    q.t0 = 0.08;
                    q.t1 = q.t1.max(2.1).min(h - 0.3);
                    let (s0, s1) = ((q.s0 - 0.7).max(0.15), (q.s1 + 0.7).min(len - 0.15));
                    balcony = Some(Balcony {
                        storey: 1,
                        a0: a0 + s0,
                        a1: a0 + s1,
                        depth: 0.85,
                    });
                }
            }
            // A warehouse: a cart door and loading doors one over another in the front's middle.
            if b.style.hoist && id == WallSide::Front && !blind {
                let mid = len / 2.0;
                let (half, t0, t1) = if ground {
                    (1.0, 0.0, (h - 0.35).min(2.8))
                } else {
                    (0.65, 0.1, (h - 0.45).min(2.2))
                };
                opens.retain(|q| q.s1 < mid - half - 0.35 || q.s0 > mid + half + 0.35);
                opens.push(WallOpening {
                    s0: mid - half,
                    s1: mid + half,
                    t0,
                    t1,
                    door: true,
                });
            }
            if let Some(at) = at {
                let half = breast(ground);
                opens.retain(|q| q.s1 < at - half || q.s0 > at + half);
            }
            walls.push(HouseWall {
                id,
                a0,
                b0,
                a1,
                b1,
                opens,
            });
        }
        // Dwarves build in dark cut basalt, top to bottom.
        let mat = if let Some(crest) = b.style.crest {
            crest.masonry()
        } else if b.style.heavy && matches!(mat, BuildingMat::Rubble | BuildingMat::Ashlar) {
            // (Orcs lay theirs in huge blocks, banded.)
            if b.style.band.is_some() {
                BuildingMat::Blockwork
            } else {
                BuildingMat::Basalt
            }
        } else {
            mat
        };
        let timbered = b.wall == WallKind::Timber && mat == BuildingMat::Plaster;
        storeys.push(HouseStorey {
            y0: y,
            y1: y + h,
            front,
            back,
            mat,
            tint: if mat == BuildingMat::Plaster {
                tint
            } else {
                look.stone
            },
            timbered,
            walls,
        });
        y += h;
    }
    // The load hangs somewhere between the cart door and the top loading door.
    let hoist = (b.style.hoist && storeys.len() > 1).then(|| {
        let lo = storeys[0].y1 - 0.4;
        let hi = storeys[storeys.len() - 1].y0 + 0.2;
        // Under the gable's peak where the ridge runs back from the front, else under the eaves.
        let rise = if b.ridge_along_u {
            0.0
        } else {
            roof_rise(b, front, back)
        };
        Hoist {
            front,
            y: y - 0.04 + rise * 0.5,
            load: lo + (hi - lo).max(0.0) * (0.5 + 0.5 * wobble(7, b.seed)),
            eaves: y,
        }
    });
    HouseShape {
        look,
        storeys,
        top: y,
        front,
        back,
        chimney: chim,
        balcony,
        hoist,
    }
}

/// How tall an arcade's ground floor is (m).
const ARCADE_STOREY: f64 = 4.2;

/// A ground-floor front in round arches, one centred on the door: each
/// opening's top is the arch's crown, its spring half its width lower.
fn arcade_bays(len: f64, h: f64, door: f64) -> Vec<WallOpening> {
    let pier = 0.62;
    let span = ((len - pier) / ((len - pier) / 2.9).round().max(1.0) - pier).clamp(1.6, 2.5);
    let crown = h - 0.45;
    let fits = |c: f64| c - span / 2.0 >= pier * 0.75 && c + span / 2.0 <= len - pier * 0.75;
    let mut out = Vec::new();
    let pitch = span + pier;
    let mut k = -((door / pitch).ceil() as i64) - 1;
    while (k as f64) * pitch + door < len {
        let c = door + k as f64 * pitch;
        if fits(c) {
            out.push(WallOpening {
                s0: c - span / 2.0,
                s1: c + span / 2.0,
                t0: 0.0,
                t1: crown,
                door: k == 0,
            });
        }
        k += 1;
    }
    out
}

/// Where the hearth and its chimney go: over the forge or the oven at the back
/// of a smithy or bakery, else against a gable wall; the inn's on its left
/// wall, clear of the counter across the back.
fn chimney_of(b: &TownBuilding, r: &mut Rng) -> Option<HouseChimney> {
    if matches!(
        b.kind,
        BuildingKind::Stable | BuildingKind::Barn | BuildingKind::Temple
    ) {
        return None;
    }
    let ha = (b.hu - WALL_THICK).max(1.6);
    let hb = (b.hv - WALL_THICK).max(1.6);
    if b.kind == BuildingKind::Smithy {
        let s = if r.chance(0.5) { -1.0 } else { 1.0 };
        return Some(HouseChimney {
            a: s * (ha - 1.0).min(1.2),
            b: hb - 0.6,
            wall: ChimneyWall::Back,
        });
    }
    if b.kind == BuildingKind::Bakery {
        return Some(HouseChimney {
            a: 0.0,
            b: hb - 0.7,
            wall: ChimneyWall::Back,
        });
    }
    if b.kind == BuildingKind::Inn {
        return Some(if b.ridge_along_u {
            HouseChimney {
                a: -(ha - 0.45),
                b: r.range(-0.5, 0.5),
                wall: ChimneyWall::Left,
            }
        } else {
            HouseChimney {
                a: r.range(-0.5, 0.5),
                b: hb - 0.45,
                wall: ChimneyWall::Back,
            }
        });
    }
    let side = if r.chance(0.5) { -1.0 } else { 1.0 };
    if b.ridge_along_u || hb < 2.2 {
        return Some(HouseChimney {
            a: side * (ha - 0.45),
            b: r.range(-0.3, 0.3),
            wall: if side < 0.0 {
                ChimneyWall::Left
            } else {
                ChimneyWall::Right
            },
        });
    }
    Some(HouseChimney {
        a: side * r.range(0.25, 0.5) * ha,
        b: hb - 0.45,
        wall: ChimneyWall::Back,
    })
}

/// Where the door goes along the front wall (s from a0): the middle.
fn door_at(a0: f64, a1: f64, len: f64) -> f64 {
    if a1 > a0 {
        -a0
    } else {
        len + a0
    }
}

/// Windows (and the door) on a wall `len` long and `h` high.
fn openings(
    len: f64,
    h: f64,
    bay: f64,
    door: Option<f64>,
    ground: bool,
    kind: BuildingKind,
    r: &mut Rng,
) -> Vec<WallOpening> {
    let mut out: Vec<WallOpening> = Vec::new();
    // Openings grow with the storey: game storeys are taller than real ones
    // (real ones, up to 2.9 m, keep the real sizes).
    let g = (h / 2.9).max(1.0);
    let shop = ground
        && matches!(
            kind,
            BuildingKind::Workshop
                | BuildingKind::Bakery
                | BuildingKind::Smithy
                | BuildingKind::Inn
        );
    if let Some(door) = door {
        // A barn's doors take a loaded wagon.
        let w = match kind {
            BuildingKind::Barn => 3.4,
            BuildingKind::Stable | BuildingKind::Smithy | BuildingKind::Mill => 1.9,
            BuildingKind::Inn => 1.3,
            _ => 1.05,
        } * g;
        let top = match kind {
            BuildingKind::Barn => 3.4,
            BuildingKind::Stable => 2.5,
            _ => DOOR_TOP,
        } * g;
        out.push(WallOpening {
            s0: door - w / 2.0,
            s1: door + w / 2.0,
            t0: 0.0,
            t1: (h - 0.3).min(top),
            door: true,
        });
    }
    // Barns are dark inside: a few small vents high up, no windows.
    if kind == BuildingKind::Barn {
        for c in [len * 0.2, len * 0.8] {
            if door.is_none_or(|d| (c - d).abs() > 2.6) {
                out.push(WallOpening {
                    s0: c - 0.3,
                    s1: c + 0.3,
                    t0: h - 1.2,
                    t1: h - 0.7,
                    door: false,
                });
            }
        }
        return out;
    }
    let n = ((len / bay).round() as i64).max(1);
    for i in 0..n {
        let c = (i as f64 + 0.5) * (len / n as f64);
        let w = if shop {
            1.4
        } else if ground {
            0.75
        } else {
            0.85
        };
        let hh = if shop {
            1.2
        } else if ground {
            0.95
        } else {
            1.1
        };
        let t0 = if shop {
            0.75
        } else if ground {
            1.0
        } else {
            0.85
        };
        let (w, hh, t0) = (w * g.sqrt(), hh * g, t0 * g.sqrt());
        if c - w / 2.0 < 0.45 || c + w / 2.0 > len - 0.45 {
            continue;
        }
        if out
            .iter()
            .any(|q| q.door && c + w / 2.0 > q.s0 - 0.5 && c - w / 2.0 < q.s1 + 0.5)
        {
            continue;
        }
        if !shop && r.chance(0.12) {
            continue; // a blank bay now and then
        }
        out.push(WallOpening {
            s0: c - w / 2.0,
            s1: c + w / 2.0,
            t0,
            t1: (h - 0.3).min(t0 + hh),
            door: false,
        });
    }
    out
}

/// How far the roof reaches out past the walls (m).
pub fn eave_of(b: &TownBuilding) -> f64 {
    match b.cover {
        RoofCover::Thatch => 0.6,
        RoofCover::Turf => 0.5,
        RoofCover::Flat => 0.0,
        _ => 0.42,
    }
}

/// The roof's rise over the walls' top (m) for the rectangle front..back.
pub fn roof_rise(b: &TownBuilding, front: f64, back: f64) -> f64 {
    (if b.ridge_along_u {
        (back - front) / 2.0
    } else {
        b.hu
    }) * b.pitch
}

/// The roof's top surface over (a, b) of a house (m over its floor).
pub fn roof_at(b: &TownBuilding, s: &HouseShape, a: f64, bb: f64) -> f64 {
    let along_u = b.ridge_along_u;
    let mid = (s.front + s.back) / 2.0;
    let (p_half, q_half) = if along_u {
        (b.hu, (s.back - s.front) / 2.0)
    } else {
        ((s.back - s.front) / 2.0, b.hu)
    };
    let (p, q) = if along_u {
        (a, bb - mid)
    } else {
        (bb - mid, a)
    };
    let rise = q_half * b.pitch;
    let mut h = rise - q.abs() * b.pitch;
    if b.roof == RoofKind::Hip && p_half > q_half * 0.6 {
        // The hip ends fall from the ridge's ends to the eaves.
        let ridge = (p_half - q_half).max(0.0);
        let e = eave_of(b);
        h = h.min(rise - (p.abs() - ridge).max(0.0) * (rise + e * b.pitch) / (p_half + e - ridge));
    }
    s.top + h
}

/// A house's chimney stack: its middle, half width, and from where it comes
/// out of the roof to its top.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChimneyStack {
    /// Middle along u.
    pub a: f64,
    /// Middle along v.
    pub b: f64,
    /// Half its side.
    pub half: f64,
    /// Bottom (inside the roof), over the floor.
    pub y0: f64,
    /// Top, over the floor.
    pub y1: f64,
}

/// The chimney stack of `b` with shape `s`, if it has one.
pub fn chimney_stack(b: &TownBuilding, s: &HouseShape) -> Option<ChimneyStack> {
    if b.form == BuildingForm::Burrow {
        return Some(super::burrow::burrow_chimney(b));
    }
    let c = s.chimney?;
    let mut r = Rng::new(b.seed ^ 0xc41e);
    let half = if b.style.heavy { 0.55 } else { 0.32 };
    let mut y1 = s.top + roof_rise(b, s.front, s.back) + r.range(0.7, 1.2);
    if b.cover == RoofCover::Flat {
        y1 += 0.65; // clear of the parapet it may stand in
    }
    let mut y0 = f64::INFINITY;
    for da in [-half, half] {
        for db in [-half, half] {
            y0 = y0.min(roof_at(b, s, c.a + da, c.b + db));
        }
    }
    Some(ChimneyStack {
        a: c.a,
        b: c.b,
        half,
        y0: y0 - 0.25,
        y1,
    })
}

// ---------------------------------------------------------------- the mesh

/// A building as triangles: positions relative to an origin, normals, uv in
/// metres (divide by a texture's tile size), a material and a tint per vertex.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BuildingMesh {
    /// Positions (m, relative to the origin given).
    pub position: Vec<[f32; 3]>,
    /// Unit normals.
    pub normal: Vec<[f32; 3]>,
    /// Texture coordinates in metres.
    pub uv: Vec<[f32; 2]>,
    /// Material per vertex.
    pub mat: Vec<BuildingMat>,
    /// Tint per vertex (multiplies the texture).
    pub tint: Vec<Rgb>,
    /// Triangles.
    pub index: Vec<u32>,
    /// The line of code that drew each vertex (test builds only), so the
    /// flicker test names what fights.
    #[cfg(test)]
    pub(crate) drawn_at: Vec<&'static std::panic::Location<'static>>,
}

impl BuildingMesh {
    /// Triangles in it.
    pub fn triangle_count(&self) -> usize {
        self.index.len() / 3
    }
    /// Appends `other` (positions already relative to the same origin).
    pub fn append(&mut self, other: &BuildingMesh) {
        let base = self.position.len() as u32;
        self.position.extend_from_slice(&other.position);
        self.normal.extend_from_slice(&other.normal);
        self.uv.extend_from_slice(&other.uv);
        self.mat.extend_from_slice(&other.mat);
        self.tint.extend_from_slice(&other.tint);
        #[cfg(test)]
        self.drawn_at.extend_from_slice(&other.drawn_at);
        self.index.extend(other.index.iter().map(|i| i + base));
    }
}

pub(crate) type V3 = [f64; 3];
pub(crate) type V2 = [f64; 2];
const WHITE: Rgb = [255, 255, 255];
/// The tint of a window pane with someone home behind it: it looks like
/// any pane by day, and a town drawn with [`super::draw::TownLook::lit_windows`]
/// glows there at night (the tint is the mark; see [`lit_window`]).
pub(crate) const LIT_PANE: Rgb = [255, 254, 252];

/// Whether the window at `at` (the building's frame) has a light behind it
/// of an evening: three houses in four have someone home, and they light
/// a little over half their windows. Rolled from where it is, so the
/// building's own rolls (and meshes) stay as they were.
pub(crate) fn lit_window(t: &Frame, at: V3) -> bool {
    let q = |v: f64| (v * 20.0).round() as i64 as u32;
    let house = q(t.cx).wrapping_mul(31) ^ q(t.cz).wrapping_mul(0x0100_0193);
    let home = wobble(house, 0x11e7) > -0.5;
    let window = q(at[0]) ^ q(at[1]).wrapping_mul(7919) ^ q(at[2]).wrapping_mul(104_729);
    home && wobble(window, house) > -0.15
}
/// The dome's tint over slate: weathered copper green.
const DOME: Rgb = [150, 200, 178];
/// How far timber framing stands out of the plaster, m.
const FRAME_D: f64 = 0.045;
/// How far one thing stands out of another that ends in the same plane, m:
/// drawn flush, the two flicker ([`crate::zfight`]).
pub(crate) const PROUD: f64 = 0.012;

/// The building's frame: local a along u, b along v, y up from the floor.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Frame {
    pub(crate) cx: f64,
    pub(crate) cz: f64,
    pub(crate) ux: f64,
    pub(crate) uz: f64,
    pub(crate) vx: f64,
    pub(crate) vz: f64,
    pub(crate) y: f64,
    pub(crate) o: V3,
}

impl Frame {
    pub(crate) fn point(&self, a: f64, y: f64, b: f64) -> V3 {
        [
            self.cx + self.ux * a + self.vx * b - self.o[0],
            self.y + y - self.o[1],
            self.cz + self.uz * a + self.vz * b - self.o[2],
        ]
    }
    pub(crate) fn dir(&self, a: f64, y: f64, b: f64) -> V3 {
        let x = self.ux * a + self.vx * b;
        let z = self.uz * a + self.vz * b;
        let l = (x * x + y * y + z * z).sqrt();
        let l = if l == 0.0 { 1.0 } else { l };
        [x / l, y / l, z / l]
    }
}

pub(crate) fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub(crate) fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub(crate) fn normalise(v: V3) -> V3 {
    let l = dot(v, v).sqrt();
    let l = if l == 0.0 { 1.0 } else { l };
    [v[0] / l, v[1] / l, v[2] / l]
}
fn neg(v: V3) -> V3 {
    [-v[0], -v[1], -v[2]]
}
fn f32s(v: V3) -> [f32; 3] {
    [v[0] as f32, v[1] as f32, v[2] as f32]
}

/// UV in metres for a planar face with normal n: the two axes in its plane.
fn plane_uv(q: V3, n: V3) -> V2 {
    if n[1].abs() > 0.5 {
        [q[0], q[2]]
    } else if n[0].abs() > 0.5 {
        [q[2], q[1]]
    } else {
        [q[0], q[1]]
    }
}

/// Collects triangles in a building's frame.
pub(crate) struct Out {
    pub(crate) t: Frame,
    pub(crate) m: BuildingMesh,
    /// Draw the dressing as well: thatch rolls, ridge tiles, wares (see
    /// [`building_mesh_with`]).
    pub(crate) dress: bool,
    /// Drawn to be walked into ([`open_building_mesh`]): no door leaf in
    /// the doorway, the plinth's top at the floor (the inside is drawn by
    /// [`super::interior::interior_mesh`]).
    pub(crate) open: bool,
}

/// A repeatable number in -1..1 from two integers (lumps on thatch rolls, heaps of wares).
pub(crate) fn wobble(i: u32, seed: u32) -> f64 {
    let mut h = i.wrapping_mul(0x9e37_79b9) ^ seed.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    (h as f64 / u32::MAX as f64) * 2.0 - 1.0
}

impl Out {
    #[cfg_attr(test, track_caller)]
    fn vertex(&mut self, p: V3, n: [f32; 3], uv: V2, m: BuildingMat, c: Rgb) {
        self.m.position.push(f32s(p));
        self.m.normal.push(n);
        self.m.uv.push([uv[0] as f32, uv[1] as f32]);
        self.m.mat.push(m);
        self.m.tint.push(c);
        #[cfg(test)]
        self.m.drawn_at.push(std::panic::Location::caller());
    }

    /// A quad from four local corners (any winding: turned to face `n`).
    #[cfg_attr(test, track_caller)]
    pub(crate) fn quad(&mut self, p: [V3; 4], n: V3, uv: [V2; 4], m: BuildingMat, c: Rgb) {
        let w = p.map(|q| self.t.point(q[0], q[1], q[2]));
        let wn = self.t.dir(n[0], n[1], n[2]);
        let base = self.m.position.len() as u32;
        for i in 0..4 {
            self.vertex(w[i], f32s(wn), uv[i], m, c);
        }
        let cr = cross(sub(w[2], w[0]), sub(w[3], w[1]));
        if dot(cr, wn) >= 0.0 {
            self.m
                .index
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        } else {
            self.m
                .index
                .extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        }
    }

    /// A smooth-shaded quad: four local corners, each with its own local normal.
    #[cfg_attr(test, track_caller)]
    pub(crate) fn quad_smooth(
        &mut self,
        p: [V3; 4],
        n: [V3; 4],
        uv: [V2; 4],
        m: BuildingMat,
        c: Rgb,
    ) {
        let w = p.map(|q| self.t.point(q[0], q[1], q[2]));
        let wn = n.map(|q| self.t.dir(q[0], q[1], q[2]));
        let base = self.m.position.len() as u32;
        for i in 0..4 {
            self.vertex(w[i], f32s(wn[i]), uv[i], m, c);
        }
        let avg = [
            wn[0][0] + wn[1][0] + wn[2][0] + wn[3][0],
            wn[0][1] + wn[1][1] + wn[2][1] + wn[3][1],
            wn[0][2] + wn[1][2] + wn[2][2] + wn[3][2],
        ];
        let cr = cross(sub(w[2], w[0]), sub(w[3], w[1]));
        if dot(cr, avg) >= 0.0 {
            self.m
                .index
                .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        } else {
            self.m
                .index
                .extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        }
    }

    /// A round tube from `a` to `b` (local), `sides` facets round, smooth
    /// shaded, with flat ends. `lumps` (0..0.3) lets its radius wander along
    /// it, as a hand-laid roll of thatch does.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(test, track_caller)]
    pub(crate) fn tube(
        &mut self,
        a: V3,
        b: V3,
        r: f64,
        sides: usize,
        lumps: f64,
        seed: u32,
        m: BuildingMat,
        c: Rgb,
    ) {
        let d = sub(b, a);
        let len = dot(d, d).sqrt();
        if len < 1e-6 || r <= 0.0 {
            return;
        }
        let d = [d[0] / len, d[1] / len, d[2] / len];
        let up = if d[1].abs() < 0.9 {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let e1 = normalise(cross(d, up));
        let e2 = cross(e1, d);
        let steps = ((len / 0.45).ceil() as usize).max(1);
        let sides = sides.max(3);
        let ring = |j: usize| -> (V3, f64) {
            let t = j as f64 / steps as f64;
            let w = if j == 0 || j == steps {
                0.0
            } else {
                lumps * wobble(j as u32, seed)
            };
            (
                [
                    a[0] + d[0] * len * t,
                    a[1] + d[1] * len * t,
                    a[2] + d[2] * len * t,
                ],
                r * (1.0 + w),
            )
        };
        let off = |k: usize| -> V3 {
            let th = k as f64 / sides as f64 * std::f64::consts::TAU;
            let (cs, sn) = (th.cos(), th.sin());
            [
                e1[0] * cs + e2[0] * sn,
                e1[1] * cs + e2[1] * sn,
                e1[2] * cs + e2[2] * sn,
            ]
        };
        let at = |c: V3, rr: f64, o: V3| [c[0] + o[0] * rr, c[1] + o[1] * rr, c[2] + o[2] * rr];
        let round = r * std::f64::consts::TAU;
        if self.dress {
            let row = |j: usize| {
                let (cj, rj) = ring(j);
                (0..=sides)
                    .map(|k| {
                        let v = [
                            len * j as f64 / steps as f64,
                            round * k as f64 / sides as f64,
                        ];
                        (at(cj, rj, off(k)), off(k), v)
                    })
                    .collect()
            };
            self.net(&(0..=steps).map(row).collect::<Vec<_>>(), m, c);
        }
        for j in 0..(if self.dress { 0 } else { steps }) {
            let ((c0, r0), (c1, r1)) = (ring(j), ring(j + 1));
            let (v0, v1) = (
                len * j as f64 / steps as f64,
                len * (j + 1) as f64 / steps as f64,
            );
            for k in 0..sides {
                let (o0, o1) = (off(k), off(k + 1));
                let (u0, u1) = (
                    round * k as f64 / sides as f64,
                    round * (k + 1) as f64 / sides as f64,
                );
                self.quad_smooth(
                    [
                        at(c0, r0, o0),
                        at(c1, r1, o0),
                        at(c1, r1, o1),
                        at(c0, r0, o1),
                    ],
                    [o0, o0, o1, o1],
                    [[v0, u0], [v1, u0], [v1, u1], [v0, u1]],
                    m,
                    c,
                );
            }
        }
        for (cn, n) in [(a, neg(d)), (b, d)] {
            for k in 0..sides {
                let (o0, o1) = (off(k), off(k + 1));
                self.tri(
                    [cn, at(cn, r, o0), at(cn, r, o1)],
                    n,
                    [[0.0, 0.0], [o0[0] * r, o0[2] * r], [o1[0] * r, o1[2] * r]],
                    m,
                    c,
                );
            }
        }
    }

    /// A smooth ball (an ellipsoid with radii `r`) round `c` (local): fruit,
    /// cabbages, sacks.
    #[cfg_attr(test, track_caller)]
    pub(crate) fn ball(&mut self, at: V3, r: V3, rings: usize, m: BuildingMat, c: Rgb) {
        let rings = rings.max(3);
        let segs = rings * 2;
        let uv = |i: usize, k: usize| [k as f64 * 0.1, i as f64 * 0.1];
        let p = |i: usize, k: usize| -> (V3, V3) {
            let la = std::f64::consts::PI * (i as f64 / rings as f64) - std::f64::consts::FRAC_PI_2;
            let lo = std::f64::consts::TAU * k as f64 / segs as f64;
            let u = [la.cos() * lo.cos(), la.sin(), la.cos() * lo.sin()];
            (
                [
                    at[0] + u[0] * r[0],
                    at[1] + u[1] * r[1],
                    at[2] + u[2] * r[2],
                ],
                normalise([u[0] / r[0], u[1] / r[1], u[2] / r[2]]),
            )
        };
        if self.dress {
            let row = |i: usize| {
                (0..=segs)
                    .map(|k| {
                        let (q, n) = p(i, k);
                        (q, n, uv(i, k))
                    })
                    .collect()
            };
            self.net(&(0..=rings).map(row).collect::<Vec<_>>(), m, c);
            return;
        }
        for i in 0..rings {
            for k in 0..segs {
                let (a, na) = p(i, k);
                let (b, nb) = p(i + 1, k);
                let (cc, nc) = p(i + 1, k + 1);
                let (d, nd) = p(i, k + 1);
                self.quad_smooth(
                    [a, b, cc, d],
                    [na, nb, nc, nd],
                    [uv(i, k), uv(i + 1, k), uv(i + 1, k + 1), uv(i, k + 1)],
                    m,
                    c,
                );
            }
        }
    }

    /// A triangle that faces `face` (sets which side is drawn) but is lit as
    /// if it faced `lit`: grass blades lit like the ground they grow from.
    #[cfg_attr(test, track_caller)]
    pub(crate) fn tri_lit(
        &mut self,
        p: [V3; 3],
        face: V3,
        lit: V3,
        uv: [V2; 3],
        m: BuildingMat,
        c: Rgb,
    ) {
        let w = p.map(|q| self.t.point(q[0], q[1], q[2]));
        let wf = self.t.dir(face[0], face[1], face[2]);
        let wl = self.t.dir(lit[0], lit[1], lit[2]);
        let base = self.m.position.len() as u32;
        for i in 0..3 {
            self.vertex(w[i], f32s(wl), uv[i], m, c);
        }
        let cr = cross(sub(w[1], w[0]), sub(w[2], w[0]));
        if dot(cr, wf) >= 0.0 {
            self.m.index.extend_from_slice(&[base, base + 1, base + 2]);
        } else {
            self.m.index.extend_from_slice(&[base, base + 2, base + 1]);
        }
    }

    /// A smooth net: rows of (point, normal, uv), each row joined to the
    /// next. Its corners are shared, so it takes a quarter of the vertices
    /// of as many [`Self::quad_smooth`]s.
    #[cfg_attr(test, track_caller)]
    pub(crate) fn net(&mut self, rows: &[Vec<(V3, V3, V2)>], m: BuildingMat, c: Rgb) {
        let base = self.m.position.len() as u32;
        let wide = rows.first().map_or(0, Vec::len);
        let mut at = Vec::with_capacity(rows.len() * wide);
        for &(p, n, uv) in rows.iter().flatten() {
            let (w, wn) = (self.t.point(p[0], p[1], p[2]), self.t.dir(n[0], n[1], n[2]));
            self.vertex(w, f32s(wn), uv, m, c);
            at.push((w, wn));
        }
        for i in 0..rows.len().saturating_sub(1) {
            for k in 0..wide.saturating_sub(1) {
                let q = [
                    i * wide + k,
                    (i + 1) * wide + k,
                    (i + 1) * wide + k + 1,
                    i * wide + k + 1,
                ];
                for t in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
                    let [a, b, d] = t.map(|j| at[j]);
                    let cr = cross(sub(b.0, a.0), sub(d.0, a.0));
                    if dot(cr, cr) < 1e-16 {
                        continue; // run together at a tip
                    }
                    let n = [0, 1, 2].map(|j| a.1[j] + b.1[j] + d.1[j]);
                    let t = t.map(|j| base + j as u32);
                    if dot(cr, n) >= 0.0 {
                        self.m.index.extend_from_slice(&t);
                    } else {
                        self.m.index.extend_from_slice(&[t[0], t[2], t[1]]);
                    }
                }
            }
        }
    }

    #[cfg_attr(test, track_caller)]
    pub(crate) fn tri(&mut self, p: [V3; 3], n: V3, uv: [V2; 3], m: BuildingMat, c: Rgb) {
        let w = p.map(|q| self.t.point(q[0], q[1], q[2]));
        let wn = self.t.dir(n[0], n[1], n[2]);
        let base = self.m.position.len() as u32;
        for i in 0..3 {
            self.vertex(w[i], f32s(wn), uv[i], m, c);
        }
        let cr = cross(sub(w[1], w[0]), sub(w[2], w[0]));
        if dot(cr, wn) >= 0.0 {
            self.m.index.extend_from_slice(&[base, base + 1, base + 2]);
        } else {
            self.m.index.extend_from_slice(&[base, base + 2, base + 1]);
        }
    }

    /// An axis-aligned box in local space; `bottom` false leaves the underside out.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(test, track_caller)]
    pub(crate) fn cube(
        &mut self,
        a0: f64,
        a1: f64,
        y0: f64,
        y1: f64,
        b0: f64,
        b1: f64,
        m: BuildingMat,
        c: Rgb,
        bottom: bool,
    ) {
        self.block([a0, a1], [y0, y1], [b0, b1], m, c, [bottom, true]);
    }

    /// A box that ends under a ceiling (`y1`): no face is drawn up there,
    /// where nobody sees it and all that ends there would flicker.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(test, track_caller)]
    pub(crate) fn cube_to_ceiling(
        &mut self,
        a0: f64,
        a1: f64,
        y0: f64,
        y1: f64,
        b0: f64,
        b1: f64,
        m: BuildingMat,
        c: Rgb,
        bottom: bool,
    ) {
        self.block([a0, a1], [y0, y1], [b0, b1], m, c, [bottom, false]);
    }

    /// The box over `a`, `y` and `b`, with its underside and its top or not.
    #[cfg_attr(test, track_caller)]
    fn block(
        &mut self,
        [a0, a1]: V2,
        [y0, y1]: V2,
        [b0, b1]: V2,
        m: BuildingMat,
        c: Rgb,
        [bottom, top]: [bool; 2],
    ) {
        let mut faces: Vec<([V3; 4], V3)> = vec![
            (
                [[a0, y0, b0], [a1, y0, b0], [a1, y1, b0], [a0, y1, b0]],
                [0.0, 0.0, -1.0],
            ),
            (
                [[a1, y0, b1], [a0, y0, b1], [a0, y1, b1], [a1, y1, b1]],
                [0.0, 0.0, 1.0],
            ),
            (
                [[a0, y0, b1], [a0, y0, b0], [a0, y1, b0], [a0, y1, b1]],
                [-1.0, 0.0, 0.0],
            ),
            (
                [[a1, y0, b0], [a1, y0, b1], [a1, y1, b1], [a1, y1, b0]],
                [1.0, 0.0, 0.0],
            ),
        ];
        if top {
            faces.push((
                [[a0, y1, b0], [a1, y1, b0], [a1, y1, b1], [a0, y1, b1]],
                [0.0, 1.0, 0.0],
            ));
        }
        if bottom {
            faces.push((
                [[a0, y0, b1], [a1, y0, b1], [a1, y0, b0], [a0, y0, b0]],
                [0.0, -1.0, 0.0],
            ));
        }
        // Dressed timber: the grain runs along each piece.
        let timber = self.dress && m == BuildingMat::Oak;
        let (corner, size) = ([a0, y0, b0], [a1 - a0, y1 - y0, b1 - b0]);
        for (p, n) in faces {
            let axis = (0..3).find(|&k| n[k].abs() > 0.5).unwrap_or(1);
            let uv = |q: V3| {
                if timber {
                    fittings::grain(sub(q, corner), size, axis, corner)
                } else {
                    plane_uv(q, n)
                }
            };
            self.quad(p, n, p.map(uv), m, c);
        }
    }
}

/// One wall's run in the frame: its start, direction and outward normal.
#[derive(Clone, Copy)]
struct Run {
    a0: f64,
    b0: f64,
    da: f64,
    db: f64,
    na: f64,
    nb: f64,
}

impl Run {
    fn p(&self, s: f64, t: f64, d: f64) -> V3 {
        [
            self.a0 + self.da * s + self.na * d,
            t,
            self.b0 + self.db * s + self.nb * d,
        ]
    }
    fn n(&self) -> V3 {
        [self.na, 0.0, self.nb]
    }
}

pub(crate) fn shade_rgb(c: Rgb, k: f64) -> Rgb {
    c.map(|v| (v as f64 * k).clamp(0.0, 255.0) as u8)
}

/// Walls darken towards the ground where rain splashes and damp rises:
/// plaster and stone tints fall off over the lowest metre.
fn rising_damp(m: &mut BuildingMesh, ground: f64) {
    for i in 0..m.position.len() {
        if !matches!(
            m.mat[i],
            BuildingMat::Plaster | BuildingMat::Rubble | BuildingMat::Ashlar
        ) {
            continue;
        }
        let h = (m.position[i][1] as f64 - ground).clamp(0.0, 1.4) / 1.4;
        let k = 0.72 + 0.28 * crate::ease::s_curve(h);
        let c = &mut m.tint[i];
        *c = [
            (c[0] as f64 * k) as u8,
            (c[1] as f64 * (k + 0.02)) as u8,
            (c[2] as f64 * (k - 0.02).max(0.0)) as u8,
        ];
    }
}

/// A box on a wall run: along `s0..s1`, height `t0..t1`, out from the face `d0..d1`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(test, track_caller)]
fn run_box(
    o: &mut Out,
    w: &Run,
    s0: f64,
    s1: f64,
    t0: f64,
    t1: f64,
    d0: f64,
    d1: f64,
    m: BuildingMat,
    c: Rgb,
) {
    let (n, along) = (w.n(), [w.da, 0.0, w.db]);
    let faces: [([V3; 4], V3); 5] = [
        (
            [
                w.p(s0, t0, d1),
                w.p(s1, t0, d1),
                w.p(s1, t1, d1),
                w.p(s0, t1, d1),
            ],
            n,
        ),
        (
            [
                w.p(s0, t1, d0),
                w.p(s1, t1, d0),
                w.p(s1, t1, d1),
                w.p(s0, t1, d1),
            ],
            [0.0, 1.0, 0.0],
        ),
        (
            [
                w.p(s0, t0, d0),
                w.p(s1, t0, d0),
                w.p(s1, t0, d1),
                w.p(s0, t0, d1),
            ],
            [0.0, -1.0, 0.0],
        ),
        (
            [
                w.p(s0, t0, d0),
                w.p(s0, t0, d1),
                w.p(s0, t1, d1),
                w.p(s0, t1, d0),
            ],
            neg(along),
        ),
        (
            [
                w.p(s1, t0, d0),
                w.p(s1, t0, d1),
                w.p(s1, t1, d1),
                w.p(s1, t1, d0),
            ],
            along,
        ),
    ];
    for (p, fnl) in faces {
        let uv = [[s0, t0], [s1, t0], [s1, t1], [s0, t1]];
        o.quad(p, fnl, uv, m, c);
    }
}

/// Flowers in bloom: red and pink geraniums, white, yellow.
pub(crate) const BLOOMS: [Rgb; 5] = [
    [206, 40, 44],
    [232, 96, 140],
    [244, 240, 232],
    [240, 196, 60],
    [176, 70, 150],
];
/// Copper roofs gone green.
pub(crate) const COPPER_GREEN: Rgb = [124, 174, 154];

/// What grows on a wall: boxes of flowers under some windows, a climbing
/// rose by some doors (only drawn with the dressing).
fn wall_dressing(o: &mut Out, w: &Run, len: f64, y0: f64, y1: f64, opens: &[WallOpening]) {
    let seed = ((w.a0 * 113.0) as i64 as u32)
        ^ ((w.b0 * 71.0) as i64 as u32).rotate_left(11)
        ^ ((y0 * 31.0) as i64 as u32).rotate_left(22);
    for (i, q) in opens.iter().enumerate() {
        let i = i as u32;
        if !q.door {
            if wobble(i, seed) < 0.2 {
                continue;
            }
            // A trough under the sill, flowers heaped over its rim.
            let (s0, s1) = (q.s0 - 0.06, q.s1 + 0.06);
            let t = y0 + q.t0;
            run_box(
                o,
                w,
                s0,
                s1,
                t - 0.24,
                t - 0.04,
                0.0,
                0.24,
                BuildingMat::Oak,
                [150, 112, 80],
            );
            let bloom = BLOOMS[((wobble(i + 50, seed) * 0.5 + 0.5) * 4.99) as usize];
            greenery::box_of_flowers(o, w, s0, s1, t - 0.06, bloom, seed ^ i);
        } else if y0 < 0.6 && wobble(i + 300, seed) > 0.1 {
            // A climbing rose beside the door, arching over it.
            let side = if q.s1 + 0.45 < len {
                q.s1 + 0.28
            } else {
                q.s0 - 0.28
            };
            if side < 0.2 {
                continue;
            }
            // Under the eaves, which hang below the wall's top.
            let top = (y0 + q.t1 + 0.35).min(y1 - 0.85);
            let mid = (q.s0 + q.s1) / 2.0;
            let mut pts: Vec<V3> = Vec::new();
            let mut t = y0 - 0.32;
            while t < top {
                let k = pts.len() as u32;
                pts.push(w.p(
                    side + 0.12 * wobble(k, seed),
                    t,
                    0.14 + 0.05 * wobble(k + 60, seed),
                ));
                t += 0.22;
            }
            let steps = 4;
            for j in 1..=steps {
                let f = j as f64 / steps as f64;
                let s = side + (mid - side) * f;
                pts.push(w.p(s, top + 0.12 * (f * std::f64::consts::PI).sin(), 0.12));
            }
            let bloom = if wobble(i + 400, seed) > 0.0 {
                [214, 70, 110]
            } else {
                [236, 150, 170]
            };
            greenery::climbing_rose(o, w, &pts, bloom, seed ^ i);
            // Its foot goes down past the plinth into the ground.
            let foot = [pts[0][0], pts[0][1] - 1.5, pts[0][2]];
            pts.insert(0, foot);
            for pair in pts.windows(2) {
                o.tube(
                    pair[0],
                    pair[1],
                    0.018,
                    4,
                    0.0,
                    seed,
                    BuildingMat::Oak,
                    [96, 80, 56],
                );
            }
        }
    }
}

/// The front door's outside: paint on the plaster layer, bare wood on oak (lifted).
fn door_face(l: &Look) -> (BuildingMat, Rgb) {
    if l.door_painted {
        (
            BuildingMat::Plaster,
            l.door.map(|v| (v as f64 * 0.9).round() as u8),
        )
    } else {
        (
            BuildingMat::Oak,
            l.door
                .map(|v| (255.0 * (v as f64 / 150.0).min(1.0).sqrt()).round() as u8),
        )
    }
}

/// A plastered wall seen from afar: its tint carries frames and windows on average.
fn far_wall(c: Rgb, l: &Look, timbered: bool) -> Rgb {
    let k = if timbered { 0.3 } else { 0.0 };
    let dim = 0.86;
    [0, 1, 2].map(|i| ((c[i] as f64 * (1.0 - k) + l.timber[i] as f64 * k) * dim).round() as u8)
}

/// A shut plinth's top over the floor, on a lattice that keeps neighbours apart.
fn plinth_top(b: &TownBuilding) -> f64 {
    ((b.floor_y + 0.05) / 0.02).ceil() * 0.02 + 0.004 * (b.id % 5) as f64 - b.floor_y
}

/// A box lying on the wall face from (s0, t0) to (s1, t1), `d` thick (outwards).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(test, track_caller)]
fn frame_box(
    o: &mut Out,
    w: &Run,
    s0: f64,
    s1: f64,
    t0: f64,
    t1: f64,
    d: f64,
    m: BuildingMat,
    c: Rgb,
) {
    let n = w.n();
    // Dressed timber: the grain runs along each piece.
    let timber = o.dress && m == BuildingMat::Oak;
    let corner = w.p(s0, t0, 0.0);
    let uv = |axis: usize, at: [V3; 4], plain: [V2; 4]| {
        if timber {
            at.map(|q| fittings::grain(q, [s1 - s0, t1 - t0, d], axis, corner))
        } else {
            plain
        }
    };
    let (sw, th) = (s1 - s0, t1 - t0);
    o.quad(
        [
            w.p(s0, t0, d),
            w.p(s1, t0, d),
            w.p(s1, t1, d),
            w.p(s0, t1, d),
        ],
        n,
        uv(
            2,
            [[0.0, 0.0, d], [sw, 0.0, d], [sw, th, d], [0.0, th, d]],
            [[s0, t0], [s1, t0], [s1, t1], [s0, t1]],
        ),
        m,
        c,
    );
    o.quad(
        [
            w.p(s0, t1, 0.0),
            w.p(s1, t1, 0.0),
            w.p(s1, t1, d),
            w.p(s0, t1, d),
        ],
        [0.0, 1.0, 0.0],
        uv(
            1,
            [[0.0, th, 0.0], [sw, th, 0.0], [sw, th, d], [0.0, th, d]],
            [[s0, 0.0], [s1, 0.0], [s1, d], [s0, d]],
        ),
        m,
        c,
    );
    o.quad(
        [
            w.p(s0, t0, 0.0),
            w.p(s1, t0, 0.0),
            w.p(s1, t0, d),
            w.p(s0, t0, d),
        ],
        [0.0, -1.0, 0.0],
        uv(
            1,
            [[0.0, 0.0, 0.0], [sw, 0.0, 0.0], [sw, 0.0, d], [0.0, 0.0, d]],
            [[s0, 0.0], [s1, 0.0], [s1, d], [s0, d]],
        ),
        m,
        c,
    );
    o.quad(
        [
            w.p(s0, t0, 0.0),
            w.p(s0, t1, 0.0),
            w.p(s0, t1, d),
            w.p(s0, t0, d),
        ],
        [-w.da, 0.0, -w.db],
        uv(
            0,
            [[0.0, 0.0, 0.0], [0.0, th, 0.0], [0.0, th, d], [0.0, 0.0, d]],
            [[t0, 0.0], [t1, 0.0], [t1, d], [t0, d]],
        ),
        m,
        c,
    );
    o.quad(
        [
            w.p(s1, t0, 0.0),
            w.p(s1, t1, 0.0),
            w.p(s1, t1, d),
            w.p(s1, t0, d),
        ],
        [w.da, 0.0, w.db],
        uv(
            0,
            [[sw, 0.0, 0.0], [sw, th, 0.0], [sw, th, d], [sw, 0.0, d]],
            [[t0, 0.0], [t1, 0.0], [t1, d], [t0, d]],
        ),
        m,
        c,
    );
}

/// One storey of one wall: the face with holes for its openings, their
/// reveals, glass, frames, sills and shutters, the door leaf, timber framing.
#[allow(clippy::too_many_arguments)]
fn wall(
    o: &mut Out,
    a0: f64,
    b0: f64,
    a1: f64,
    b1: f64,
    y0: f64,
    y1: f64,
    opens: &[WallOpening],
    m: BuildingMat,
    c: Rgb,
    detail: bool,
    l: &Look,
    timbered: bool,
    r: &mut Rng,
) {
    let len = (a1 - a0).hypot(b1 - b0);
    let (da, db) = ((a1 - a0) / len, (b1 - b0) / len);
    let w = Run {
        a0,
        b0,
        da,
        db,
        na: db,
        nb: -da,
    };
    let n = w.n();
    if o.dress && detail && l.flowers {
        wall_dressing(o, &w, len, y0, y1, opens);
    }
    // The face, split on a grid at the openings' edges.
    let mut ss = vec![0.0, len];
    let mut ts = vec![y0, y1];
    for q in opens {
        ss.extend([q.s0, q.s1]);
        ts.extend([y0 + q.t0, y0 + q.t1]);
    }
    ss.sort_by(f64::total_cmp);
    ss.dedup();
    ts.sort_by(f64::total_cmp);
    ts.dedup();
    for i in 0..ss.len() - 1 {
        for j in 0..ts.len() - 1 {
            let sm = (ss[i] + ss[i + 1]) / 2.0;
            let tm = (ts[j] + ts[j + 1]) / 2.0 - y0;
            if opens
                .iter()
                .any(|q| sm > q.s0 && sm < q.s1 && tm > q.t0 && tm < q.t1)
            {
                continue;
            }
            let (s0, s1, t0, t1) = (ss[i], ss[i + 1], ts[j], ts[j + 1]);
            o.quad(
                [
                    w.p(s0, t0, 0.0),
                    w.p(s1, t0, 0.0),
                    w.p(s1, t1, 0.0),
                    w.p(s0, t1, 0.0),
                ],
                n,
                [[s0, t0], [s1, t0], [s1, t1], [s0, t1]],
                m,
                c,
            );
        }
    }
    let (frame_mat, frame_tint) = if m == BuildingMat::Plaster {
        (BuildingMat::Oak, l.timber)
    } else if m == BuildingMat::Basalt || m == BuildingMat::Blockwork {
        (m, l.stone)
    } else {
        (BuildingMat::Ashlar, l.stone)
    };
    for q in opens {
        let (t0, t1) = (y0 + q.t0, y0 + q.t1);
        let back = if q.door { 0.12 } else { 0.16 };
        if detail {
            // Reveals.
            o.quad(
                [
                    w.p(q.s0, t0, 0.0),
                    w.p(q.s0, t1, 0.0),
                    w.p(q.s0, t1, -back),
                    w.p(q.s0, t0, -back),
                ],
                [da, 0.0, db],
                [[0.0, t0], [0.0, t1], [back, t1], [back, t0]],
                m,
                c,
            );
            o.quad(
                [
                    w.p(q.s1, t0, 0.0),
                    w.p(q.s1, t1, 0.0),
                    w.p(q.s1, t1, -back),
                    w.p(q.s1, t0, -back),
                ],
                [-da, 0.0, -db],
                [[0.0, t0], [0.0, t1], [back, t1], [back, t0]],
                m,
                c,
            );
            o.quad(
                [
                    w.p(q.s0, t1, 0.0),
                    w.p(q.s1, t1, 0.0),
                    w.p(q.s1, t1, -back),
                    w.p(q.s0, t1, -back),
                ],
                [0.0, -1.0, 0.0],
                [[q.s0, 0.0], [q.s1, 0.0], [q.s1, back], [q.s0, back]],
                m,
                c,
            );
            if !q.door {
                o.quad(
                    [
                        w.p(q.s0, t0, 0.0),
                        w.p(q.s1, t0, 0.0),
                        w.p(q.s1, t0, -back),
                        w.p(q.s0, t0, -back),
                    ],
                    [0.0, 1.0, 0.0],
                    [[q.s0, 0.0], [q.s1, 0.0], [q.s1, back], [q.s0, back]],
                    m,
                    c,
                );
            }
        }
        let d = if detail { -back } else { -0.02 };
        let pane = [
            w.p(q.s0, t0, d),
            w.p(q.s1, t0, d),
            w.p(q.s1, t1, d),
            w.p(q.s0, t1, d),
        ];
        let puv = [[q.s0, t0], [q.s1, t0], [q.s1, t1], [q.s0, t1]];
        if q.door {
            // (The roll is kept so the rest of the walls roll as before.)
            r.chance(0.5);
            let (fm, ft) = door_face(l);
            // Open: the doorway stays empty (the leaves stand inside).
            if !o.open {
                let planks = o.dress && detail;
                let c = if planks { shade_rgb(ft, 0.4) } else { ft };
                o.quad(pane, n, puv, fm, c);
                if planks {
                    fittings::plank_door(o, &w, [q.s0, q.s1], [t0, t1], d, fm, ft);
                }
            }
        } else if o.dress && detail {
            let mid = w.p((q.s0 + q.s1) / 2.0, (t0 + t1) / 2.0, d);
            let pane = if lit_window(&o.t, mid) {
                LIT_PANE
            } else {
                WHITE
            };
            let pane = (!o.open).then_some(pane);
            fittings::casement(o, &w, [q.s0, q.s1], [t0, t1], d, l.timber, pane);
        } else if !o.open {
            // (Open: the window is a hole from outside; its pane is drawn
            // from inside, lit by the day, and lets the sun in.)
            let mid = w.p((q.s0 + q.s1) / 2.0, (t0 + t1) / 2.0, d);
            let tint = if lit_window(&o.t, mid) {
                LIT_PANE
            } else {
                WHITE
            };
            o.quad(pane, n, puv, BuildingMat::Glass, tint);
        }
        if !detail {
            continue;
        }
        // Frame, and a sill under windows.
        let (fw, fo) = (0.09, 0.035);
        frame_box(
            o,
            &w,
            q.s0 - fw,
            q.s0,
            t0,
            t1 + fw,
            fo,
            frame_mat,
            frame_tint,
        );
        frame_box(
            o,
            &w,
            q.s1,
            q.s1 + fw,
            t0,
            t1 + fw,
            fo,
            frame_mat,
            frame_tint,
        );
        frame_box(o, &w, q.s0, q.s1, t1, t1 + fw, fo, frame_mat, frame_tint);
        if !q.door {
            frame_box(
                o,
                &w,
                q.s0 - fw - 0.04,
                q.s1 + fw + 0.04,
                t0 - 0.07,
                t0,
                fo,
                frame_mat,
                frame_tint,
            );
            // Shutters, folded back against the wall.
            if r.float() < l.shutters {
                // Half the window wide each, unless the next window's frame is nearer.
                // (Nor past the wall's end: there the house next door has its own.)
                let room = |s: f64, side: f64| {
                    let end = if side < 0.0 { s } else { len - s };
                    (opens.iter())
                        .map(|p| if side < 0.0 { s - p.s1 } else { p.s0 - s })
                        .filter(|&d| d > 0.0)
                        // (Seen close by, both windows' shutters fold into the gap: half of it each.)
                        .fold(end - fw - 0.03, |m, d| {
                            let gap = d - 2.0 * fw - 0.02;
                            m.min(if o.dress { gap / 2.0 } else { gap })
                        })
                };
                let half = (q.s1 - q.s0) / 2.0;
                let (left, right) = (half.min(room(q.s0, -1.0)), half.min(room(q.s1, 1.0)));
                if o.dress {
                    let (m, c) = match l.shutter_paint {
                        Some(c) => (BuildingMat::Plaster, c),
                        None => (BuildingMat::Oak, l.timber),
                    };
                    let (a, b) = (q.s0 - fw - 0.01, q.s1 + fw + 0.01);
                    fittings::shutter(o, &w, [q.s0 - fw - left.max(0.03), a], [t0, t1], m, c);
                    fittings::shutter(o, &w, [b, q.s1 + fw + right.max(0.03)], [t0, t1], m, c);
                    continue;
                }
                let (frame_mat, frame_tint) = match l.shutter_paint {
                    // Paint hides the grain: the smooth light surface takes the colour.
                    Some(c) => (BuildingMat::Plaster, c),
                    None => (frame_mat, frame_tint),
                };
                frame_box(
                    o,
                    &w,
                    q.s0 - fw - left.max(0.03),
                    q.s0 - fw - 0.01,
                    t0,
                    t1,
                    0.03,
                    frame_mat,
                    frame_tint,
                );
                frame_box(
                    o,
                    &w,
                    q.s1 + fw + 0.01,
                    q.s1 + fw + right.max(0.03),
                    t0,
                    t1,
                    0.03,
                    frame_mat,
                    frame_tint,
                );
            }
        }
    }
    if o.dress && detail && l.worn && !timbered && m == BuildingMat::Plaster {
        let opens: Vec<[V2; 2]> = (opens.iter())
            .map(|q| [[q.s0, q.s1], [y0 + q.t0, y0 + q.t1]])
            .collect();
        fittings::lost_plaster(o, &w, [0.0, len], [y0, y1], &opens, y0 < 0.1, c);
    }
    if detail && timbered {
        frame_wall(o, &w, len, y0, y1, opens, l, r);
    }
}

/// Timber framing over a plastered storey: corner posts, rails, posts at the openings, braces.
#[allow(clippy::too_many_arguments)]
fn frame_wall(
    o: &mut Out,
    w: &Run,
    len: f64,
    y0: f64,
    y1: f64,
    opens: &[WallOpening],
    l: &Look,
    r: &mut Rng,
) {
    let (bw, d, c) = (0.2, FRAME_D, l.timber);
    let bx = |o: &mut Out, s0: f64, s1: f64, t0: f64, t1: f64| {
        // No two timbers weathered alike.
        let k = ((s0 + s1) * 40.0) as i32 as u32 ^ ((t0 + t1) * 90.0) as i32 as u32;
        let tone = if o.dress {
            1.0 + 0.12 * wobble(k, 0x7b)
        } else {
            1.0
        };
        frame_box(
            o,
            w,
            s0,
            s1,
            t0,
            t1,
            d,
            BuildingMat::Oak,
            shade_rgb(c, tone),
        )
    };
    bx(o, 0.0, len, y0, y0 + bw);
    bx(o, 0.0, len, y1 - bw, y1);
    bx(o, 0.0, bw, y0 + bw, y1 - bw);
    bx(o, len - bw, len, y0 + bw, y1 - bw);
    // Posts beside the openings, and between them where the gap is wide.
    let mut posts: Vec<f64> = Vec::new();
    for q in opens {
        posts.extend([q.s0 - 0.09 - bw / 2.0, q.s1 + 0.09 + bw / 2.0]);
    }
    posts.sort_by(f64::total_cmp);
    let mut all = vec![bw / 2.0];
    all.extend(posts);
    all.push(len - bw / 2.0);
    let mut keep: Vec<f64> = Vec::new();
    for p in all {
        if let Some(&last) = keep.last() {
            if p - last > 1.7 {
                let k = ((p - last) / 1.5).ceil() as usize;
                for i in 1..k {
                    keep.push(last + ((p - last) * i as f64) / k as f64);
                }
            }
        }
        if keep.last().is_none_or(|&last| p - last > 0.5) {
            keep.push(p);
        }
    }
    if keep.len() > 2 {
        for &p in &keep[1..keep.len() - 1] {
            if !opens.iter().any(|q| p > q.s0 - 0.05 && p < q.s1 + 0.05) {
                bx(o, p - bw / 2.0, p + bw / 2.0, y0 + bw, y1 - bw);
            }
        }
    }
    // A rail at window-sill height, and braces in the blank panels.
    for i in 0..keep.len().saturating_sub(1) {
        let (s0, s1) = (keep[i] + bw / 2.0, keep[i + 1] - bw / 2.0);
        if s1 - s0 < 0.6 {
            continue;
        }
        if opens
            .iter()
            .any(|q| (s0 + s1) / 2.0 > q.s0 && (s0 + s1) / 2.0 < q.s1)
        {
            continue;
        }
        let mid = y0 + (y1 - y0) * 0.42;
        bx(o, s0, s1, mid - 0.08, mid + 0.08);
        if s1 - s0 > 1.1 && r.chance(0.8) {
            let left = r.chance(0.5);
            let (sa, sb) = if left { (s0, s1) } else { (s1, s0) };
            brace_on(o, w, sa, y0 + bw, sb, mid - 0.08, 0.17, d, c);
            brace_on(o, w, sb, mid + 0.08, sa, y1 - bw, 0.17, d, c);
        }
    }
}

/// What carries a storey `[out, wall]` where it stands out over the wall of
/// the one below: joists, boards under them, and the floor's own underside,
/// or one looks up between the joists through the empty house to the sky.
fn jetty_floor(
    o: &mut Out,
    st: &HouseStorey,
    below: &HouseStorey,
    [out, wall]: [f64; 2],
    hu: f64,
    l: &Look,
    detail: bool,
) {
    if (out - wall).abs() < 0.01 || (out < wall) != (wall < (st.front + st.back) / 2.0) {
        return; // flush, or drawn in
    }
    let y = st.y0;
    let into = (wall - out).signum();
    let end = if below.timbered {
        wall - into * FRAME_D
    } else {
        wall + into * 0.05
    };
    if detail {
        let mut a = -hu + 0.3;
        while a < hu - 0.1 {
            o.cube(
                a - 0.08,
                a + 0.08,
                y - 0.18,
                y,
                out.min(end),
                out.max(end),
                BuildingMat::Oak,
                l.timber,
                true,
            );
            a += 0.62;
        }
    }
    for h in [y - 0.18, y] {
        underside(o, hu, h, [out, wall], l);
    }
}

/// Boards seen from below, the whole width of a house.
fn underside(o: &mut Out, hu: f64, h: f64, [out, wall]: [f64; 2], l: &Look) {
    o.quad(
        [[-hu, h, out], [hu, h, out], [hu, h, wall], [-hu, h, wall]],
        [0.0, -1.0, 0.0],
        [[-hu, out], [hu, out], [hu, wall], [-hu, wall]],
        BuildingMat::Oak,
        l.timber,
    );
}

/// A diagonal timber on the wall face from (s0, t0) to (s1, t1), cut to its panel.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(test, track_caller)]
fn brace_on(o: &mut Out, w: &Run, s0: f64, t0: f64, s1: f64, t1: f64, bw: f64, d: f64, c: Rgb) {
    let (ds, dt) = (s1 - s0, t1 - t0);
    let l = ds.hypot(dt);
    let l = if l == 0.0 { 1.0 } else { l };
    let (os, ot) = ((-dt / l) * (bw / 2.0), (ds / l) * (bw / 2.0));
    let q = clip_to_box(
        vec![
            [s0 - os, t0 - ot],
            [s1 - os, t1 - ot],
            [s1 + os, t1 + ot],
            [s0 + os, t0 + ot],
        ],
        s0.min(s1),
        s0.max(s1),
        t0.min(t1),
        t0.max(t1),
    );
    if q.len() < 3 {
        return;
    }
    let uv_of = |p: V2| {
        [
            (p[0] - s0) * ds / l + (p[1] - t0) * dt / l,
            -(p[0] - s0) * dt / l + (p[1] - t0) * ds / l,
        ]
    };
    for i in 1..q.len() - 1 {
        let f = [q[0], q[i], q[i + 1], q[i + 1]];
        o.quad(
            f.map(|p| w.p(p[0], p[1], d)),
            w.n(),
            f.map(uv_of),
            BuildingMat::Oak,
            c,
        );
    }
    for i in 0..q.len() {
        let ([s, t], [s2, t2]) = (q[i], q[(i + 1) % q.len()]);
        let el = (s2 - s).hypot(t2 - t);
        if el < 1e-4 {
            continue;
        }
        let ms = (s + s2) / 2.0 - (s0 + s1) / 2.0;
        let mt = (t + t2) / 2.0 - (t0 + t1) / 2.0;
        let nrm = [w.da * ms, mt, w.db * ms];
        o.quad(
            [
                w.p(s, t, 0.0),
                w.p(s2, t2, 0.0),
                w.p(s2, t2, d),
                w.p(s, t, d),
            ],
            nrm,
            [[0.0, 0.0], [el, 0.0], [el, d], [0.0, d]],
            BuildingMat::Oak,
            c,
        );
    }
}

/// A convex polygon (s, t points) cut to the box s0..s1 × t0..t1.
fn clip_to_box(poly: Vec<V2>, s0: f64, s1: f64, t0: f64, t1: f64) -> Vec<V2> {
    let mut out = poly;
    for (k, v, keep) in [
        (0usize, s0, 1.0),
        (0, s1, -1.0),
        (1, t0, 1.0),
        (1, t1, -1.0),
    ] {
        let mut next = Vec::new();
        for i in 0..out.len() {
            let (a, b) = (out[i], out[(i + 1) % out.len()]);
            let (da, db) = ((a[k] - v) * keep, (b[k] - v) * keep);
            if da >= 0.0 {
                next.push(a);
            }
            if (da >= 0.0) != (db >= 0.0) {
                let f = da / (da - db);
                next.push([a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]);
            }
        }
        out = next;
        if out.len() < 3 {
            return Vec::new();
        }
    }
    out
}

fn cover_mat(c: RoofCover) -> BuildingMat {
    match c {
        RoofCover::Thatch => BuildingMat::Thatch,
        RoofCover::Tile => BuildingMat::Tile,
        RoofCover::Slate => BuildingMat::Slate,
        RoofCover::Shingle => BuildingMat::Shingle,
        RoofCover::Turf => BuildingMat::Turf,
        // Smooth sheet: the light layer takes the green.
        RoofCover::Copper => BuildingMat::Plaster,
        RoofCover::Flat => BuildingMat::Basalt,
    }
}

/// The roof's thickness at the eave (m).
pub fn roof_thick(b: &TownBuilding) -> f64 {
    match b.cover {
        RoofCover::Thatch => 0.38,
        RoofCover::Turf => 0.3,
        RoofCover::Flat => super::fortress::SLAB,
        _ => 0.14,
    }
}

/// How the roof is drawn: ridge along u or v, hip or gable, attached or not.
struct RoofForm {
    chimney: Option<ChimneyStack>,
    along_u: bool,
    hip: bool,
    attached: bool,
}

/// The roof over the rectangle a0..a1 × b0..b1 whose walls end at `y`.
#[allow(clippy::too_many_arguments)]
fn roof(
    o: &mut Out,
    b: &TownBuilding,
    form: &RoofForm,
    a0: f64,
    a1: f64,
    b0: f64,
    b1: f64,
    y: f64,
    l: &Look,
    detail: bool,
) {
    if b.cover == RoofCover::Flat {
        super::fortress::flat_roof(
            o,
            (a0, a1, b0, b1),
            y,
            l.stone,
            b.style.band,
            l.timber,
            true,
            b.seed,
            detail,
            b.id,
        );
        return;
    }
    let m = cover_mat(b.cover);
    let thick = roof_thick(b);
    let eave = eave_of(b);
    let tint: Rgb = match b.cover {
        _ if b.style.crest.is_some() => crest::GLAZE,
        RoofCover::Thatch => [255, 246, 228],
        RoofCover::Tile => [255, 236, 226],
        RoofCover::Copper => COPPER_GREEN,
        _ => WHITE,
    };
    let along_u = form.along_u;
    let (pp, qq) = if along_u {
        ((a1 - a0) / 2.0, (b1 - b0) / 2.0)
    } else {
        ((b1 - b0) / 2.0, (a1 - a0) / 2.0)
    };
    let (ca, cb) = ((a0 + a1) / 2.0, (b0 + b1) / 2.0);
    let to_local = |p: f64, h: f64, q: f64| -> V3 {
        if along_u {
            [ca + p, h, cb + q]
        } else {
            [ca + q, h, cb + p]
        }
    };
    let rise = qq * b.pitch;
    let verge = if form.attached && along_u { 0.02 } else { 0.3 };
    let hip = form.hip && pp > qq * 0.6;
    let eave_y = y - eave * b.pitch;
    let down = |v: V3| [v[0], v[1] - thick, v[2]];
    if !hip {
        for side in [-1.0, 1.0] {
            let n = normalise([0.0, qq, side * rise]);
            let nl = if along_u {
                [0.0, n[1], n[2]]
            } else {
                [n[2], n[1], 0.0]
            };
            let qe = side * (qq + eave);
            let slope = (qq + eave).hypot(rise + eave * b.pitch);
            let top = [
                to_local(-pp - verge, eave_y, qe),
                to_local(pp + verge, eave_y, qe),
                to_local(pp + verge, y + rise, 0.0),
                to_local(-pp - verge, y + rise, 0.0),
            ];
            let uv = [
                [-pp - verge, 0.0],
                [pp + verge, 0.0],
                [pp + verge, slope],
                [-pp - verge, slope],
            ];
            o.quad(top, nl, uv, m, tint);
            let under = top.map(down);
            o.quad(under, neg(nl), uv, BuildingMat::Oak, l.timber);
            // The eave's edge and the verges.
            let en = if along_u {
                [0.0, 0.0, side]
            } else {
                [side, 0.0, 0.0]
            };
            o.quad(
                [top[0], top[1], under[1], under[0]],
                en,
                [[-pp, 0.0], [pp, 0.0], [pp, thick], [-pp, thick]],
                m,
                tint,
            );
            for e in [0, 1] {
                let (i, j) = if e == 0 { (0, 3) } else { (1, 2) };
                let s = if e == 0 { -1.0 } else { 1.0 };
                let vn = if along_u {
                    [s, 0.0, 0.0]
                } else {
                    [0.0, 0.0, s]
                };
                o.quad(
                    [top[i], top[j], under[j], under[i]],
                    vn,
                    [[0.0, 0.0], [slope, 0.0], [slope, thick], [0.0, thick]],
                    m,
                    tint,
                );
            }
        }
        // The gables: wall triangles at both ends, framed on timber houses.
        for e in [-1.0, 1.0] {
            let p = e * pp;
            let gm = if let Some(crest) = b.style.crest {
                crest.masonry()
            } else if b.wall == WallKind::Stone {
                BuildingMat::Rubble
            } else {
                BuildingMat::Plaster
            };
            let gc = if b.wall == WallKind::Stone {
                l.stone
            } else if detail {
                l.wash
            } else {
                far_wall(l.wash, l, b.wall == WallKind::Timber)
            };
            let n = if along_u {
                [e, 0.0, 0.0]
            } else {
                [0.0, 0.0, e]
            };
            o.tri(
                [
                    to_local(p, y, -qq),
                    to_local(p, y, qq),
                    to_local(p, y + rise - 0.05, 0.0),
                ],
                n,
                [[-qq, y], [qq, y], [0.0, y + rise]],
                gm,
                gc,
            );
            if detail && b.wall == WallKind::Timber && b.style.crest.is_none() {
                let off = e * 0.04;
                let post = |o: &mut Out, q0: f64, q1: f64, h0: f64, h1: f64| {
                    let pts = [
                        to_local(p + off, h0, q0),
                        to_local(p + off, h0, q1),
                        to_local(p + off, h1, q1),
                        to_local(p + off, h1, q0),
                    ];
                    o.quad(
                        pts,
                        n,
                        [[q0, h0], [q1, h0], [q1, h1], [q0, h1]],
                        BuildingMat::Oak,
                        l.timber,
                    );
                };
                let strut = |o: &mut Out, q0: f64, h0: f64, q1: f64, h1: f64| {
                    let (dq, dh) = (q1 - q0, h1 - h0);
                    let ll = dq.hypot(dh);
                    let ll = if ll == 0.0 { 1.0 } else { ll };
                    let (wq, wh) = ((-dh / ll) * 0.08, (dq / ll) * 0.08);
                    let cut = clip_to_box(
                        vec![
                            [q0 - wq, h0 - wh],
                            [q1 - wq, h1 - wh],
                            [q1 + wq, h1 + wh],
                            [q0 + wq, h0 + wh],
                        ],
                        -qq,
                        qq,
                        h0.min(h1),
                        h0.max(h1),
                    );
                    let uv_of = |v: V2| {
                        [
                            ((v[0] - q0) * dq + (v[1] - h0) * dh) / ll,
                            ((v[0] - q0) * -dh + (v[1] - h0) * dq) / ll + 0.08,
                        ]
                    };
                    for i in 1..cut.len().saturating_sub(1) {
                        let f = [cut[0], cut[i], cut[i + 1], cut[i + 1]];
                        o.quad(
                            f.map(|v| to_local(p + off, v[1], v[0])),
                            n,
                            f.map(uv_of),
                            BuildingMat::Oak,
                            l.timber,
                        );
                    }
                };
                let collar = y + rise * 0.45;
                let half = qq * 0.55;
                post(o, -half, half, collar - 0.09, collar + 0.09);
                strut(o, -qq * 0.8, y + 0.1, -half * 0.45, collar - 0.09);
                strut(o, qq * 0.8, y + 0.1, half * 0.45, collar - 0.09);
                post(o, -qq, qq, y - 0.1, y + 0.1);
            }
            // A small window high in the gable.
            if detail && rise > 2.2 && !b.style.hoist {
                let off = e * 0.03;
                let (h0, h1) = (y + rise * 0.3, y + rise * 0.3 + 0.7);
                o.quad(
                    [
                        to_local(p + off, h0, -0.3),
                        to_local(p + off, h0, 0.3),
                        to_local(p + off, h1, 0.3),
                        to_local(p + off, h1, -0.3),
                    ],
                    n,
                    [[-0.3, h0], [0.3, h0], [0.3, h1], [-0.3, h1]],
                    BuildingMat::Glass,
                    WHITE,
                );
            }
        }
        // The ridge.
        let ry = y + rise + 0.06;
        let rc = [
            to_local(-pp - verge, ry, -0.14),
            to_local(pp + verge, ry, -0.14),
            to_local(pp + verge, ry, 0.14),
            to_local(-pp - verge, ry, 0.14),
        ];
        o.quad(
            rc,
            [0.0, 1.0, 0.0],
            [[-pp, 0.0], [pp, 0.0], [pp, 0.28], [-pp, 0.28]],
            m,
            tint,
        );
    } else {
        // A hip roof: two trapezoids along the ridge and two triangles at the ends, all at one pitch.
        let ex = qq + eave;
        let ridge = (pp - qq).max(0.0);
        let mut tops: Vec<([V3; 4], V3)> = Vec::new();
        for side in [-1.0, 1.0] {
            let n = normalise([0.0, qq, side * rise]);
            let nl = if along_u {
                [0.0, n[1], n[2]]
            } else {
                [n[2], n[1], 0.0]
            };
            tops.push((
                [
                    to_local(-pp - eave, eave_y, side * ex),
                    to_local(pp + eave, eave_y, side * ex),
                    to_local(ridge, y + rise, 0.0),
                    to_local(-ridge, y + rise, 0.0),
                ],
                nl,
            ));
        }
        for side in [-1.0, 1.0] {
            let n = normalise([side * rise, qq, 0.0]);
            let nl = if along_u {
                [n[0], n[1], 0.0]
            } else {
                [0.0, n[1], n[0]]
            };
            let apex = to_local(side * ridge, y + rise, 0.0);
            let a = to_local(side * (pp + eave), eave_y, -ex);
            let c = to_local(side * (pp + eave), eave_y, ex);
            o.tri(
                [a, c, apex],
                nl,
                [[-ex, 0.0], [ex, 0.0], [0.0, (qq + eave).hypot(rise)]],
                m,
                tint,
            );
            o.tri(
                [down(a), down(c), down(apex)],
                neg(nl),
                [[-ex, 0.0], [ex, 0.0], [0.0, 1.0]],
                BuildingMat::Oak,
                l.timber,
            );
        }
        for (p, n) in tops {
            let slope = (qq + eave).hypot(rise);
            o.quad(
                p,
                n,
                [[-pp, 0.0], [pp, 0.0], [ridge, slope], [-ridge, slope]],
                m,
                tint,
            );
            o.quad(
                p.map(down),
                neg(n),
                [[-pp, 0.0], [pp, 0.0], [ridge, 1.0], [-ridge, 1.0]],
                BuildingMat::Oak,
                l.timber,
            );
            o.quad(
                [p[0], p[1], down(p[1]), down(p[0])],
                [n[0], 0.0, n[2]],
                [[-pp, 0.0], [pp, 0.0], [pp, thick], [-pp, thick]],
                m,
                tint,
            );
        }
    }
    if b.style.crest.is_some() {
        crest::Ridge {
            along_u,
            ca,
            cb,
            half: pp + verge,
            run: qq + eave,
            high: y + rise,
            pitch: b.pitch,
        }
        .draw(o, b, form.chimney, detail);
        return;
    }
    if o.dress && detail {
        // The roof's edges as lines (local): eaves, verges or hips, ridge.
        let mut eaves: Vec<(V3, V3)> = Vec::new();
        let mut rakes: Vec<(V3, V3)> = Vec::new();
        let mut ridges: Vec<(V3, V3)> = Vec::new();
        // Each slope as (eave start, eave end, top end, top start).
        let mut faces: Vec<[V3; 4]> = Vec::new();
        let mid = eave_y - thick * 0.5;
        if !hip {
            for side in [-1.0, 1.0] {
                let qe = side * (qq + eave);
                faces.push([
                    to_local(-pp - verge, eave_y, qe),
                    to_local(pp + verge, eave_y, qe),
                    to_local(pp + verge, y + rise, 0.0),
                    to_local(-pp - verge, y + rise, 0.0),
                ]);
                eaves.push((
                    to_local(-pp - verge, mid, qe),
                    to_local(pp + verge, mid, qe),
                ));
                if !(form.attached && along_u) {
                    for e in [-1.0, 1.0] {
                        let p = e * (pp + verge);
                        rakes.push((
                            to_local(p, mid, qe),
                            to_local(p, y + rise - thick * 0.5, 0.0),
                        ));
                    }
                }
            }
            // A finger past the verges, or its ends flicker in their faces.
            ridges.push((
                to_local(-pp - verge - PROUD, y + rise, 0.0),
                to_local(pp + verge + PROUD, y + rise, 0.0),
            ));
        } else {
            let ex = qq + eave;
            let px = pp + eave;
            let ridge = (pp - qq).max(0.0);
            let c = |s: f64, t: f64| to_local(s * px, mid, t * ex);
            let ct = |s: f64, t: f64| to_local(s * px, eave_y, t * ex);
            let (r0, r1) = (
                to_local(-ridge, y + rise, 0.0),
                to_local(ridge, y + rise, 0.0),
            );
            faces.push([ct(-1.0, -1.0), ct(1.0, -1.0), r1, r0]);
            faces.push([ct(1.0, 1.0), ct(-1.0, 1.0), r0, r1]);
            faces.push([ct(-1.0, 1.0), ct(-1.0, -1.0), r0, r0]);
            faces.push([ct(1.0, -1.0), ct(1.0, 1.0), r1, r1]);
            eaves.push((c(-1.0, -1.0), c(1.0, -1.0)));
            eaves.push((c(-1.0, 1.0), c(1.0, 1.0)));
            eaves.push((c(-1.0, -1.0), c(-1.0, 1.0)));
            eaves.push((c(1.0, -1.0), c(1.0, 1.0)));
            for s in [-1.0, 1.0] {
                for t in [-1.0, 1.0] {
                    rakes.push((c(s, t), to_local(s * ridge, y + rise, 0.0)));
                }
            }
            if ridge > 0.05 {
                ridges.push((
                    to_local(-ridge, y + rise, 0.0),
                    to_local(ridge, y + rise, 0.0),
                ));
            }
        }
        let seed = b.seed;
        let mut n = 0u32;
        let mut roll = |o: &mut Out, (a, bb): (V3, V3), r: f64, lumps: f64, mat, c| {
            n += 1;
            let sides = if r < 0.07 { 5 } else { 10 };
            o.tube(
                a,
                bb,
                r,
                sides,
                lumps,
                seed ^ n.wrapping_mul(0x51ed),
                mat,
                c,
            );
        };
        match b.cover {
            RoofCover::Thatch => {
                // Hand-laid thatch: a thick rounded edge all round, a raised ridge.
                let ridge_tint = [228, 214, 190];
                // Courses: each layer of straw laid over the one below
                // shows as a rounded step across the slope.
                let course_tint = [214, 200, 176];
                for f in &faces {
                    let lerp = |a: V3, c: V3, t: f64| {
                        [
                            a[0] + (c[0] - a[0]) * t,
                            a[1] + (c[1] - a[1]) * t,
                            a[2] + (c[2] - a[2]) * t,
                        ]
                    };
                    let up = sub(f[3], f[0]);
                    let slope = dot(up, up).sqrt();
                    let k = (slope / 0.34).floor() as usize;
                    for i in 1..k {
                        let t = i as f64 / k as f64;
                        let (a, bb) = (lerp(f[0], f[3], t), lerp(f[1], f[2], t));
                        let d = sub(bb, a);
                        if dot(d, d) < 0.09 {
                            continue;
                        }
                        // Sunk so that a third shows above the slope, and
                        // ending short of the verges' faces.
                        let short = if verge < 0.1 { 0.055 } else { PROUD } / dot(d, d).sqrt();
                        let sunk = |p: V3| [p[0], p[1] - 0.025, p[2]];
                        let (a, bb) = (sunk(lerp(a, bb, short)), sunk(lerp(bb, a, short)));
                        roll(o, (a, bb), 0.055, 0.18, m, course_tint);
                    }
                }
                for e in eaves {
                    roll(o, e, thick * 0.62, 0.12, m, tint);
                }
                for e in rakes {
                    roll(o, e, thick * 0.55, 0.1, m, tint);
                }
                for e in ridges {
                    roll(o, e, 0.3, 0.06, m, ridge_tint);
                }
            }
            RoofCover::Tile | RoofCover::Slate => {
                // Half-round ridge and hip tiles.
                let (rm, rc) = if b.cover == RoofCover::Tile {
                    (BuildingMat::Tile, [236, 206, 196])
                } else {
                    (BuildingMat::Slate, [200, 200, 204])
                };
                for e in ridges
                    .into_iter()
                    .chain(if hip { rakes } else { Vec::new() })
                {
                    roll(o, e, 0.13, 0.0, rm, rc);
                }
            }
            RoofCover::Shingle => {
                for e in ridges {
                    roll(o, e, 0.09, 0.0, m, tint);
                }
            }
            RoofCover::Copper => {
                // Standing seams down every slope, a rolled ridge.
                let seam = shade_rgb(COPPER_GREEN, 0.86);
                for f in &faces {
                    let lerp = |a: V3, c: V3, t: f64| {
                        [
                            a[0] + (c[0] - a[0]) * t,
                            a[1] + (c[1] - a[1]) * t,
                            a[2] + (c[2] - a[2]) * t,
                        ]
                    };
                    let along = sub(f[1], f[0]);
                    let k = (dot(along, along).sqrt() / 0.55).round() as usize;
                    for i in 1..k {
                        let t = i as f64 / k as f64;
                        let (a, bb) = (lerp(f[0], f[1], t), lerp(f[3], f[2], t));
                        roll(o, (a, bb), 0.028, 0.0, m, seam);
                    }
                }
                for e in ridges
                    .into_iter()
                    .chain(if hip { rakes } else { Vec::new() })
                {
                    roll(o, e, 0.08, 0.0, m, seam);
                }
            }
            RoofCover::Flat => {}
            RoofCover::Turf => {
                // Sod laid over boards: the grass hangs over the edges in a
                // lumpy roll, and a heap of it along the ridge.
                let lush = [226, 236, 206];
                for e in eaves {
                    roll(o, e, thick * 0.6, 0.3, m, tint);
                }
                for e in rakes {
                    roll(o, e, thick * 0.55, 0.3, m, tint);
                }
                for e in ridges {
                    roll(o, e, 0.26, 0.25, m, lush);
                }
            }
        }
    }
}

/// A flight's steps: each rises at most this much (m), and is this deep (m).
pub const STEP_RISE: f64 = 0.18;
/// A step's tread (m).
pub const STEP_TREAD: f64 = 0.3;
const STEP_LEAST: f64 = 0.12;

/// A box in a building's frame (u across, v from the front), its top over the floor (m).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntranceBox {
    /// Across.
    pub u0: f64,
    /// Across.
    pub u1: f64,
    /// Along v.
    pub v0: f64,
    /// Along v.
    pub v1: f64,
    /// Top over the building's floor.
    pub top: f64,
    /// Material.
    pub mat: BuildingMat,
}

/// What stands in front of a building's door: platforms and steps, and posts in the way.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Entrance {
    /// Walked on (landings, porch floors).
    pub floors: Vec<EntranceBox>,
    /// The flight up to the door, lowest first.
    pub steps: Vec<EntranceBox>,
    /// The same flight as one slope for a walker's feet: a character walks
    /// a ramp smoothly where it can stall on the nose of a step.
    pub ramp: Option<EntranceRamp>,
    /// Solid from the ground up.
    pub posts: Vec<EntranceBox>,
    /// Where a walker turns between the street and the door, from the
    /// street in (u, v); empty where the way is straight up to the door.
    pub way: Vec<[f64; 2]>,
}

/// A flight of steps as a slope through their noses, in the building's
/// frame: `half` wide about the line from `foot` (on the ground, one tread
/// before the lowest step) to `head` (where it reaches its top). Each end is
/// u, v and the height over the floor. A flight runs straight out from the
/// wall (along v) or along it (along u, [`Style::side_steps`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntranceRamp {
    pub foot: [f64; 3],
    pub head: [f64; 3],
    pub half: f64,
}

impl EntranceRamp {
    /// Its footprint in the building's frame: `[u0, u1, v0, v1]`.
    pub fn bounds(&self) -> [f64; 4] {
        let (f, h) = (self.foot, self.head);
        // Half its width lies across the way it runs.
        let (du, dv) = if (h[0] - f[0]).abs() > (h[1] - f[1]).abs() {
            (0.0, self.half)
        } else {
            (self.half, 0.0)
        };
        [
            f[0].min(h[0]) - du,
            f[0].max(h[0]) + du,
            f[1].min(h[1]) - dv,
            f[1].max(h[1]) + dv,
        ]
    }

    /// Its height over the floor under a point of the building's frame.
    pub fn top_at(&self, u: f64, v: f64) -> Option<f64> {
        let [u0, u1, v0, v1] = self.bounds();
        if u < u0 || u > u1 || v < v0 || v > v1 {
            return None;
        }
        let (f, h) = (self.foot, self.head);
        let (du, dv) = (h[0] - f[0], h[1] - f[1]);
        let t = ((u - f[0]) * du + (v - f[1]) * dv) / (du * du + dv * dv).max(1e-12);
        Some(f[2] + (h[2] - f[2]) * t.clamp(0.0, 1.0))
    }
}

/// How many risers a flight has from the ground before the door up to
/// `top` over the floor, and how high each is; none where the ground is as
/// good as level with it.
fn risers_to(b: &TownBuilding, top: f64) -> Option<(usize, f64)> {
    let rise = top + b.floor_y - b.door_ground_y;
    if rise <= STEP_LEAST {
        return None;
    }
    let risers = ((rise / STEP_RISE).ceil() as usize).max(2);
    Some((risers, rise / risers as f64))
}

/// The ramp over [`steps_up`]'s flight: from the ground one tread before the
/// lowest step up to the top at `front`.
fn ramp_up(b: &TownBuilding, front: f64, top: f64, half: f64) -> Option<EntranceRamp> {
    let (risers, h) = risers_to(b, top)?;
    Some(EntranceRamp {
        foot: [
            0.0,
            front - STEP_TREAD * risers as f64,
            top - h * risers as f64,
        ],
        head: [0.0, front, top],
        half,
    })
}

fn steps_up(b: &TownBuilding, front: f64, top: f64, half: f64) -> Vec<EntranceBox> {
    let Some((risers, h)) = risers_to(b, top) else {
        return Vec::new();
    };
    let n = risers - 1;
    (0..n)
        .map(|i| EntranceBox {
            u0: -half,
            u1: half,
            v0: front - STEP_TREAD * (n - i) as f64,
            v1: front,
            top: top - h * (n - i) as f64,
            mat: BuildingMat::Ashlar,
        })
        .collect()
}

/// A flight along the wall ([`Style::side_steps`]): how far it and its
/// landing stand out from the wall (m).
pub const WALL_FLIGHT_OUT: f64 = 1.2;
/// Half the width of the landing such a flight ends on, before the door (m).
pub const WALL_LANDING_HALF: f64 = 0.9;

/// How far along the front from the door's middle a flight along the wall
/// reaches with `risers` risers: its landing and every step (m).
pub fn wall_flight_run(risers: usize) -> f64 {
    WALL_LANDING_HALF + STEP_TREAD * risers.saturating_sub(1) as f64
}

/// How many risers a building's door steps take from the ground before the
/// door up to its floor (0: the ground is level with it).
pub fn door_risers(b: &TownBuilding) -> usize {
    risers_to(b, 0.0).map_or(0, |(n, _)| n)
}

/// Door steps that keep to the house: a landing before the door and a
/// flight up to it along the wall from `side` (1 from +u, -1 from -u), in
/// place of a flight straight out into the street. `way` is where a walker
/// turns between the street and the door.
fn wall_flight(b: &TownBuilding, side: f64) -> Option<Entrance> {
    let (risers, h) = risers_to(b, 0.0)?;
    let (v0, v1) = (-b.hv - WALL_FLIGHT_OUT, -b.hv - 0.06);
    let n = risers - 1;
    let along = |from: f64, to: f64, top: f64| {
        let (a, c) = (side * from, side * to);
        EntranceBox {
            u0: a.min(c),
            u1: a.max(c),
            v0,
            v1,
            top,
            mat: BuildingMat::Ashlar,
        }
    };
    let landing = along(-WALL_LANDING_HALF, WALL_LANDING_HALF, 0.0);
    let steps = (0..n)
        .map(|i| {
            let k = (n - i) as f64;
            along(
                WALL_LANDING_HALF,
                WALL_LANDING_HALF + STEP_TREAD * k,
                -h * k,
            )
        })
        .collect();
    let (mid, foot) = (
        (v0 + v1) / 2.0,
        side * (WALL_LANDING_HALF + STEP_TREAD * risers as f64),
    );
    Some(Entrance {
        floors: vec![landing],
        steps,
        ramp: Some(EntranceRamp {
            foot: [foot, mid, -h * risers as f64],
            head: [side * WALL_LANDING_HALF, mid, 0.0],
            half: (v1 - v0) / 2.0,
        }),
        posts: Vec::new(),
        way: vec![[foot + side * 0.1, v0 - 0.6], [foot, mid], [0.0, mid]],
    })
}

struct Porch {
    w: f64,
    f0: f64,
    f1: f64,
    top: f64,
    cols: Vec<f64>,
}

fn porch(b: &TownBuilding, detail: bool) -> Porch {
    let w = (b.hu - 0.4).min(3.6);
    let d = 2.2;
    let n = if detail { 4 } else { 2 };
    Porch {
        w,
        f0: -b.hv - d,
        f1: -b.hv,
        top: b.floor_h - 0.6,
        cols: (0..n)
            .map(|i| -w + 0.3 + ((2.0 * w - 0.6) * i as f64) / (n - 1) as f64)
            .collect(),
    }
}

/// A seat of rule's corner towers: half their side (m).
const TOWER_HALF: f64 = 2.12;

fn ruler_towers(b: &TownBuilding) -> [(f64, f64, f64); 2] {
    let top = b.floors as f64 * b.floor_h + 6.5;
    [-1.0, 1.0].map(|s| (s * (b.hu - 0.6), -b.hv + 0.6, top))
}

/// The porch, steps and columns before a building's door.
pub fn building_entrance(b: &TownBuilding) -> Entrance {
    if b.kind == BuildingKind::Temple {
        let p = porch(b, true);
        let floor = EntranceBox {
            u0: -p.w - 0.4,
            u1: p.w + 0.4,
            v0: p.f0 - 0.5,
            v1: p.f1,
            top: 0.25,
            mat: BuildingMat::Rubble,
        };
        let posts = p
            .cols
            .iter()
            .map(|&a| EntranceBox {
                u0: a - 0.25,
                u1: a + 0.25,
                v0: p.f0 + 0.1,
                v1: p.f0 + 0.6,
                top: p.top,
                mat: BuildingMat::Ashlar,
            })
            .collect();
        let (front, half) = (p.f0 - 0.5, p.w.min(1.6));
        return Entrance {
            floors: vec![floor],
            steps: steps_up(b, front, 0.25, half),
            ramp: ramp_up(b, front, 0.25, half),
            posts,
            way: Vec::new(),
        };
    }
    if b.trade == "ruler" {
        let landing = EntranceBox {
            u0: -3.2,
            u1: 3.2,
            v0: -b.hv - 2.4,
            v1: -b.hv - 0.06,
            top: 0.0,
            mat: BuildingMat::Ashlar,
        };
        let floors = vec![landing];
        let steps = steps_up(b, -b.hv - 2.4, 0.0, 3.2);
        let ramp = ramp_up(b, -b.hv - 2.4, 0.0, 3.2);
        let posts = ruler_towers(b)
            .iter()
            .map(|&(a, bb, top)| EntranceBox {
                u0: a - TOWER_HALF,
                u1: a + TOWER_HALF,
                v0: bb - TOWER_HALF,
                v1: bb + TOWER_HALF,
                top,
                mat: BuildingMat::Ashlar,
            })
            .collect();
        return Entrance {
            floors,
            steps,
            ramp,
            posts,
            way: Vec::new(),
        };
    }
    if b.style.side_steps != 0 && b.door_landing.is_none() {
        return wall_flight(b, b.style.side_steps.signum() as f64).unwrap_or_default();
    }
    let mut floors = Vec::new();
    if let Some(d) = b.door_landing {
        floors.push(EntranceBox {
            u0: -0.9,
            u1: 0.9,
            v0: -b.hv - d,
            v1: -b.hv - 0.06,
            top: b.door_ground_y - b.floor_y,
            mat: BuildingMat::Ashlar,
        });
    }
    Entrance {
        floors,
        steps: steps_up(b, -b.hv - 0.06, 0.0, 0.7),
        ramp: ramp_up(b, -b.hv - 0.06, 0.0, 0.7),
        posts: Vec::new(),
        way: Vec::new(),
    }
}

fn draw_entrance(o: &mut Out, b: &TownBuilding, l: &Look) {
    let down = b.floor_y - b.ground_y + 0.3;
    let e = building_entrance(b);
    for f in e.floors.into_iter().chain(e.steps) {
        // (A finger over the street's or the quay's own paving.)
        o.cube(
            f.u0,
            f.u1,
            -down,
            f.top + PROUD,
            f.v0,
            f.v1,
            f.mat,
            l.stone,
            false,
        );
    }
}

fn house(o: &mut Out, b: &TownBuilding, s: &HouseShape, r: &mut Rng, detail: bool) {
    let (hu, l) = (b.hu, &s.look);
    let opening = b.ground_opening().filter(|_| o.open);
    // The foundation's underside becomes visible from a cellar. Match the
    // bottom of the collision slab and draw the underside around the well.
    let plinth_down = if opening.is_some() {
        (b.floor_y - b.ground_y + 0.5).max(1.0 - super::interior::FLOOR)
    } else {
        b.floor_y - b.ground_y + 0.3
    };
    let top = if o.open { 0.0 } else { plinth_top(b) };
    // In a row, houses in one line stand a little before or behind each other.
    let margin = 0.06
        + if b.attached {
            0.007 * (b.id % 3) as f64
        } else {
            0.0
        }
        // A wing that runs back steeply brings all depths closer together.
        + if b.style.bow_m > 0.0 { 0.02 } else { 0.0 };
    super::interior::plinth_parts(b, margin, opening, |a0, a1, b0, b1| {
        o.cube(
            a0,
            a1,
            -plinth_down,
            top,
            b0,
            b1,
            BuildingMat::Rubble,
            l.stone,
            opening.is_some(),
        );
    });
    if detail {
        draw_entrance(o, b, l);
    }
    for (f, st) in s.storeys.iter().enumerate() {
        if f > 0 {
            let below = &s.storeys[f - 1];
            jetty_floor(o, st, below, [st.front, below.front], hu, l, detail);
            jetty_floor(o, st, below, [st.back, below.back], hu, l, detail);
        }
        let tn = if st.mat == BuildingMat::Plaster && !detail {
            far_wall(st.tint, l, st.timbered)
        } else {
            st.tint
        };
        for w in &st.walls {
            if f == 0 && b.style.arcade && w.id == WallSide::Front {
                arcade(o, w, st.y0, st.y1, l, detail);
                continue;
            }
            // (The windows in the free end of a row are none from inside: glazed also when open.)
            let end = b.attached
                && matches!(w.id, WallSide::Right | WallSide::Left)
                && !w.opens.is_empty();
            // Their rolls are their own: the other walls look as they do without them.
            let open = o.open;
            o.open = open && !end;
            let look = Look {
                // (Shutters would lie across the elves' half columns.)
                shutters: if end && b.style.pointed {
                    0.0
                } else {
                    l.shutters
                },
                ..*l
            };
            let mut own = Rng::new(b.seed ^ 0xe4d6 ^ (f as u32 * 8 + w.id as u32));
            wall(
                o,
                w.a0,
                w.b0,
                w.a1,
                w.b1,
                st.y0,
                st.y1,
                &w.opens,
                st.mat,
                tn,
                detail,
                &look,
                st.timbered,
                if end { &mut own } else { &mut *r },
            );
            o.open = open;
        }
    }
    if let Some(bc) = s.balcony {
        balcony(o, &bc, &s.storeys[bc.storey], l, detail);
    }
    if let Some(hs) = s.hoist {
        hoist(o, &hs, l, b.seed, detail);
    }
    if o.dress && detail && b.style.street_life {
        street_life(o, b, s);
    }
    if let Some(crest) = b.style.crest {
        crest.front(o, b, s, detail);
    }
    people_dressing(o, b, s, l, detail);
    if let Some(band) = b.style.band {
        if b.wall == WallKind::Stone {
            super::fortress::band_courses(o, s, band);
        }
    }
    if let (Some(hide), true) = (b.style.awning, detail) {
        let st = &s.storeys[0];
        if let Some(d) = st.walls[0].opens.iter().find(|q| q.door) {
            let w = &st.walls[0];
            super::fortress::door_awning(
                o,
                (w.a0 + d.s0, w.a0 + d.s1),
                st.front,
                (st.y0 + d.t1 + 0.55).min(st.y1 - 0.1),
                hide,
                l.timber,
                b.seed,
            );
        }
    }
    if let (Some(hide), true, Some(_)) = (b.style.awning, detail, b.style.band) {
        // Ragged hides hung down the front from the parapet.
        let st = s.storeys.last().expect("a storey");
        let w = &st.walls[0];
        let n = if (w.a1 - w.a0).abs() > 9.0 { 2 } else { 1 };
        for k in 0..n {
            let a = w.a0 + (w.a1 - w.a0) * (k as f64 + 1.0) / (n as f64 + 1.0);
            super::fortress::hanging_hide(o, a, st.front, s.top, hide, b.seed ^ (k as u32 * 77));
        }
    }
    if b.trade == "ruler" && b.cover == RoofCover::Flat {
        // The keep's upper tier: a stepped block on the hall's roof, behind its own parapet.
        let inset = (b.hu.min(s.back - s.front) * 0.28).clamp(2.0, 5.0);
        let (a0, a1, b0, b1) = (-hu + inset, hu - inset, s.front + inset, s.back - inset);
        let y0 = s.top + super::fortress::SLAB;
        let y1 = y0 + b.floor_h * 1.1;
        o.cube(
            a0,
            a1,
            y0,
            y1,
            b0,
            b1,
            BuildingMat::Blockwork,
            l.stone,
            false,
        );
        if let Some(band) = b.style.band {
            for (c0, c1) in [(y0 + 0.0, y0 + 0.45), (y1 - 0.65, y1 - 0.2)] {
                o.cube(
                    a0 - 0.05,
                    a1 + 0.05,
                    c0,
                    c1,
                    b0 - 0.05,
                    b1 + 0.05,
                    BuildingMat::Blockwork,
                    band,
                    false,
                );
            }
        }
        if detail {
            // Slit windows, dark, two to a side.
            for k in [-1.0, 1.0] {
                let a = (a0 + a1) / 2.0 + k * (a1 - a0) * 0.22;
                o.cube(
                    a - 0.18,
                    a + 0.18,
                    y0 + 1.2,
                    y1 - 1.0,
                    b0 - 0.02,
                    b0 + 0.02,
                    BuildingMat::Iron,
                    [26, 22, 20],
                    false,
                );
            }
        }
        super::fortress::flat_roof(
            o,
            (a0, a1, b0, b1),
            y1,
            l.stone,
            b.style.band,
            l.timber,
            true,
            b.seed ^ 0x7e7,
            detail,
            b.id,
        );
    }
    let form = RoofForm {
        chimney: chimney_stack(b, s),
        along_u: b.ridge_along_u,
        hip: b.roof == RoofKind::Hip,
        attached: b.attached,
    };
    roof(o, b, &form, -hu, hu, s.front, s.back, s.top, l, detail);
    if let Some(k) = form.chimney {
        o.cube(
            k.a - k.half,
            k.a + k.half,
            k.y0,
            k.y1,
            k.b - k.half,
            k.b + k.half,
            BuildingMat::Rubble,
            l.stone,
            false,
        );
        if detail {
            o.cube(
                k.a - 0.4,
                k.a + 0.4,
                k.y1,
                k.y1 + 0.1,
                k.b - 0.4,
                k.b + 0.4,
                BuildingMat::Ashlar,
                l.stone,
                true,
            );
        }
    }
}

/// A ground-floor front of round stone arches (see [`arcade_bays`]): the
/// wall in pale ashlar, each arch a vault 0.75 m deep with a door or a shop
/// counter at its back, voussoirs and imposts on the near mesh. Of a house
/// drawn open only the arches stand, with boards up to the sill in the shops'.
fn arcade(o: &mut Out, w: &HouseWall, y0: f64, y1: f64, l: &Look, detail: bool) {
    // One looks (and walks) through the front of an open house: its arches are as deep as the wall.
    let deep = if o.open { WALL_THICK } else { 0.75 };
    let fb = w.b0;
    let n_arc = if detail { 18 } else { 8 };
    let face = |o: &mut Out, a0: f64, a1: f64, lo0: f64, lo1: f64| {
        o.quad(
            [[a0, lo0, fb], [a1, lo1, fb], [a1, y1, fb], [a0, y1, fb]],
            [0.0, 0.0, -1.0],
            [[a0, lo0], [a1, lo1], [a1, y1], [a0, y1]],
            BuildingMat::Ashlar,
            l.stone,
        );
    };
    // The vault narrows a little toward its back: the room's own reveals stand behind it.
    let taper = |half: f64| (half - 0.04) / half;
    let mut at = w.a0;
    for q in &w.opens {
        let (c, half) = (w.a0 + (q.s0 + q.s1) / 2.0, (q.s1 - q.s0) / 2.0);
        let spring = y0 + q.t1 - half;
        let inner = |x: f64, y: f64| {
            let k = taper(half);
            [c + (x - c) * k, spring + (y - spring) * k, fb + deep]
        };
        // The pier before it, full height.
        if c - half > at + 1e-6 {
            face(o, at, c - half, y0, y0);
        }
        // Over the arch: the wall from the curve up; the vault under it.
        let pts: Vec<(f64, f64)> = (0..=n_arc)
            .map(|k| {
                let th = std::f64::consts::PI * (1.0 - k as f64 / n_arc as f64);
                (c + half * th.cos(), spring + half * th.sin())
            })
            .collect();
        for p in pts.windows(2) {
            let ((xa, ya), (xb, yb)) = (p[0], p[1]);
            face(o, xa, xb, ya, yb);
            let (mx, my) = ((xa + xb) / 2.0 - c, (ya + yb) / 2.0 - spring);
            let ml = mx.hypot(my).max(1e-6);
            o.quad(
                [[xa, ya, fb], [xb, yb, fb], inner(xb, yb), inner(xa, ya)],
                [-mx / ml, -my / ml, 0.0],
                [[xa, 0.0], [xb, 0.0], [xb, deep], [xa, deep]],
                BuildingMat::Ashlar,
                shade_rgb(l.stone, 0.85),
            );
        }
        for (x, nx) in [(c - half, 1.0), (c + half, -1.0)] {
            o.quad(
                [
                    [x, y0, fb],
                    [x, spring, fb],
                    inner(x, spring),
                    [inner(x, spring)[0], y0, fb + deep],
                ],
                [nx, 0.0, 0.0],
                [[0.0, y0], [0.0, spring], [deep, spring], [deep, y0]],
                BuildingMat::Ashlar,
                shade_rgb(l.stone, 0.85),
            );
        }
        // The back of the vault: a door, or a dark shop behind its counter.
        let back = fb + deep;
        let (x0, x1, top) = (c - half, c + half, spring + half);
        if o.open {
            // From the room one sees the wall round the arch, not past it.
            for p in pts.windows(2) {
                let ((xa, ya), (xb, yb)) = (p[0], p[1]);
                let b = fb + 0.012;
                o.quad(
                    [
                        [xa, ya, b],
                        [xb, yb, b],
                        [xb, top + 0.02, b],
                        [xa, top + 0.02, b],
                    ],
                    [0.0, 0.0, 1.0],
                    [[xa, ya], [xb, yb], [xb, top], [xa, top]],
                    BuildingMat::Ashlar,
                    shade_rgb(l.stone, 0.8),
                );
            }
            if !q.door && detail {
                fittings::shop_sill(o, [x0, x1], y0, fb, l.timber);
            }
        } else if q.door {
            let dt = (y0 + DOOR_TOP).min(spring);
            let (dm, dc) = door_face(l);
            if o.dress && detail {
                // Against the wall's own run, `d` counting out of the vault's back.
                let run = Run {
                    a0: 0.0,
                    b0: back,
                    da: 1.0,
                    db: 0.0,
                    na: 0.0,
                    nb: -1.0,
                };
                for leaf in [[x0, c - 0.006], [c + 0.006, x1]] {
                    fittings::plank_door(o, &run, leaf, [y0, dt], 0.01, dm, dc);
                }
                o.cube(
                    x0,
                    x1,
                    dt - 0.05,
                    dt + 0.07,
                    back - 0.09,
                    back,
                    BuildingMat::Oak,
                    l.timber,
                    false,
                );
            }
            o.quad(
                [
                    [x0, y0, back],
                    [x1, y0, back],
                    [x1, dt, back],
                    [x0, dt, back],
                ],
                [0.0, 0.0, -1.0],
                [[x0, y0], [x1, y0], [x1, dt], [x0, dt]],
                dm,
                dc,
            );
            o.quad(
                [
                    [x0, dt, back],
                    [x1, dt, back],
                    [x1, top, back],
                    [x0, top, back],
                ],
                [0.0, 0.0, -1.0],
                [[x0, dt], [x1, dt], [x1, top], [x0, top]],
                BuildingMat::Glass,
                [60, 66, 70],
            );
        } else {
            o.quad(
                [
                    [x0, y0, back],
                    [x1, y0, back],
                    [x1, top, back],
                    [x0, top, back],
                ],
                [0.0, 0.0, -1.0],
                [[x0, y0], [x1, y0], [x1, top], [x0, top]],
                BuildingMat::Plaster,
                shade_rgb(l.wash, 0.32),
            );
            if o.dress && detail {
                fittings::shop_bay(o, [x0, x1], [y0, spring], [fb, back], l.timber);
            } else {
                o.cube(
                    x0 + 0.08,
                    x1 - 0.08,
                    y0,
                    y0 + 0.95,
                    fb + 0.3,
                    fb + 0.5,
                    BuildingMat::Oak,
                    l.timber,
                    false,
                );
            }
        }
        if detail {
            // Voussoirs round the arch, the keystone a little proud; imposts at the spring.
            let ring = 0.3;
            let n = 9;
            for k in 0..n {
                let t0 = std::f64::consts::PI * (1.0 - k as f64 / n as f64);
                let t1 = std::f64::consts::PI * (1.0 - (k as f64 + 0.94) / n as f64);
                let key = k == n / 2;
                let (ri, ro) = (half, half + if key { ring + 0.08 } else { ring });
                let z = fb - if key { 0.05 } else { 0.025 };
                let p = |r: f64, t: f64| [c + r * t.cos(), spring + r * t.sin(), z];
                let tint = shade_rgb(l.stone, 0.95 + 0.06 * wobble(k as u32, c.to_bits() as u32));
                o.quad(
                    [p(ri, t0), p(ri, t1), p(ro, t1), p(ro, t0)],
                    [0.0, 0.0, -1.0],
                    [[0.0, 0.0], [0.3, 0.0], [0.3, 0.3], [0.0, 0.3]],
                    BuildingMat::Ashlar,
                    tint,
                );
                // Its outer face, so the ring has thickness.
                o.quad(
                    [
                        p(ro, t0),
                        p(ro, t1),
                        [p(ro, t1)[0], p(ro, t1)[1], fb],
                        [p(ro, t0)[0], p(ro, t0)[1], fb],
                    ],
                    [((t0 + t1) / 2.0).cos(), ((t0 + t1) / 2.0).sin(), 0.0],
                    [[0.0, 0.0], [0.3, 0.0], [0.3, 0.05], [0.0, 0.05]],
                    BuildingMat::Ashlar,
                    tint,
                );
            }
            for x in [c - half, c + half] {
                o.cube(
                    x - 0.14,
                    x + 0.14,
                    spring - 0.16,
                    spring,
                    fb - 0.06,
                    fb,
                    BuildingMat::Ashlar,
                    l.stone,
                    true,
                );
            }
        }
        at = c + half;
    }
    if w.a1 > at + 1e-6 {
        face(o, at, w.a1, y0, y0);
    }
    // A string course over the arches.
    if detail {
        o.cube(
            w.a0 - 0.02,
            w.a1 + 0.02,
            y1 - 0.17,
            y1,
            fb - 0.07,
            fb + PROUD,
            BuildingMat::Ashlar,
            l.stone,
            true,
        );
    }
}

const IRON: Rgb = [58, 54, 52];
const TERRACOTTA: [Rgb; 3] = [[184, 104, 70], [168, 92, 62], [196, 128, 92]];

/// Lanterns on iron brackets by the front's doors and arches, and rain
/// streaks under every plastered sill (its pots: [`front_pots`]).
/// What a people adds to a house: iron grilles over windows and heavy
/// stone door frames (dwarves), pointed hoods over openings (elves), and
/// spire finials at the roof's ends (seen from afar too).
fn people_dressing(o: &mut Out, b: &TownBuilding, s: &HouseShape, l: &Look, detail: bool) {
    let st = &b.style;
    if st.spires {
        let rise = roof_rise(b, s.front, s.back);
        let top = s.top + rise + roof_thick(b) * 0.6;
        let (hu, mid) = (b.hu, (s.front + s.back) / 2.0);
        let tips: Vec<(f64, f64)> = if b.roof == RoofKind::Gable {
            if b.ridge_along_u {
                vec![(-hu, mid), (hu, mid)]
            } else {
                vec![(0.0, s.front), (0.0, s.back)]
            }
        } else {
            let (pp, qq) = if b.ridge_along_u {
                (hu, (s.back - s.front) / 2.0)
            } else {
                ((s.back - s.front) / 2.0, hu)
            };
            let ridge = (pp - qq).max(0.0);
            if ridge < 0.3 {
                vec![(0.0, mid)]
            } else if b.ridge_along_u {
                vec![(-ridge, mid), (ridge, mid)]
            } else {
                vec![(0.0, mid - ridge), (0.0, mid + ridge)]
            }
        };
        let tall = 1.6 + 1.2 * (wobble(5, b.seed) * 0.5 + 0.5);
        let sides = if detail { 8 } else { 4 };
        for (k, (a, bb)) in tips.into_iter().enumerate() {
            let h = if k == 0 { tall } else { tall * 0.8 };
            o.tube(
                [a, top - 0.3, bb],
                [a, top + 0.25, bb],
                0.12,
                sides,
                0.0,
                b.seed,
                BuildingMat::Plaster,
                COPPER_GREEN,
            );
            // A tapering needle in three steps, a knop between each.
            let mut y = top + 0.25;
            for (j, r) in [0.08, 0.055, 0.03].into_iter().enumerate() {
                let y1 = y + h * [0.4, 0.35, 0.25][j];
                o.tube(
                    [a, y, bb],
                    [a, y1, bb],
                    r,
                    sides,
                    0.0,
                    b.seed,
                    BuildingMat::Plaster,
                    COPPER_GREEN,
                );
                if detail && j < 2 {
                    o.ball(
                        [a, y1, bb],
                        [r * 1.9, r * 1.4, r * 1.9],
                        4,
                        BuildingMat::Plaster,
                        COPPER_GREEN,
                    );
                }
                y = y1;
            }
        }
    }
    if !detail || !(st.grilles || st.heavy || st.pointed) {
        return;
    }
    let iron = [52, 50, 50];
    for (fi, f) in s.storeys.iter().enumerate() {
        for w in &f.walls {
            let len = (w.a1 - w.a0).hypot(w.b1 - w.b0);
            let (da, db) = ((w.a1 - w.a0) / len, (w.b1 - w.b0) / len);
            let run = Run {
                a0: w.a0,
                b0: w.b0,
                da,
                db,
                na: db,
                nb: -da,
            };
            for q in &w.opens {
                let (t0, t1) = (f.y0 + q.t0, f.y0 + q.t1);
                let (s0, s1) = (q.s0, q.s1);
                if st.grilles && !q.door {
                    // Square iron bars a hand in front of the glass.
                    let n = (((s1 - s0) / 0.14).round() as usize).max(2);
                    for i in 1..n {
                        let sv = s0 + (s1 - s0) * i as f64 / n as f64;
                        o.tube(
                            run.p(sv, t0, 0.02),
                            run.p(sv, t1, 0.02),
                            0.014,
                            4,
                            0.0,
                            0,
                            BuildingMat::Iron,
                            iron,
                        );
                    }
                    for tv in [t0 + (t1 - t0) * 0.33, t0 + (t1 - t0) * 0.66] {
                        o.tube(
                            run.p(s0, tv, 0.03),
                            run.p(s1, tv, 0.03),
                            0.016,
                            4,
                            0.0,
                            0,
                            BuildingMat::Iron,
                            iron,
                        );
                    }
                }
                if st.heavy {
                    // A massive lintel block over every opening; a door gets carved posts too.
                    let k = if q.door { 0.32 } else { 0.2 };
                    let mut top = t1 + 0.09 + k * 1.3;
                    // Level with the band's upper course or the roof's beam ends, it rises over them.
                    let band = super::fortress::band_top(f.y1);
                    if top > band - 0.12 && top < band + 0.03 {
                        top = band + 0.03;
                    }
                    frame_box(
                        o,
                        &run,
                        s0 - k,
                        s1 + k,
                        t1 + 0.09,
                        top,
                        0.1,
                        BuildingMat::Basalt,
                        shade_rgb(l.stone, 0.9),
                    );
                    if q.door && fi == 0 {
                        for (a0, a1) in [(s0 - k, s0 - 0.09), (s1 + 0.09, s1 + k)] {
                            frame_box(
                                o,
                                &run,
                                a0,
                                a1,
                                t0,
                                t1 + 0.09,
                                0.08,
                                BuildingMat::Basalt,
                                shade_rgb(l.stone, 0.9),
                            );
                        }
                        // Iron studs and straps on the door: on its leaf, so
                        // none when drawn open (they would float across the doorway).
                        for tv in [t0 + 0.4, t0 + (t1 - t0) * 0.5, t1 - 0.35] {
                            if o.open {
                                break;
                            }
                            o.tube(
                                run.p(s0 + 0.06, tv, -0.1),
                                run.p(s1 - 0.06, tv, -0.1),
                                0.025,
                                4,
                                0.0,
                                0,
                                BuildingMat::Iron,
                                iron,
                            );
                        }
                    }
                }
                if st.pointed {
                    // A hood moulding: two arcs from the jambs meeting in a point above the head.
                    // Each side an arc of radius 1.5 times the half width, centred
                    // beyond the middle, so the two meet in a point.
                    let (mid, half) = ((s0 + s1) / 2.0, (s1 - s0) / 2.0 + 0.12);
                    let rr = half * 1.5;
                    let top_th = ((rr - half) / rr).acos();
                    let base = t1 + 0.1;
                    // It stays in its own storey: over a wide door it is a flatter
                    // one, or it stood across the shutters of the window above.
                    let room = f.y1 - base - 0.24;
                    let rise = (rr * top_th.sin()).min(room);
                    if rise < 0.15 {
                        continue;
                    }
                    let flat = rise / (rr * top_th.sin());
                    let arc = |side: f64, i: usize, out: f64| -> V3 {
                        let th = top_th * i as f64 / 6.0;
                        let sv = mid + side * (half - rr) + side * rr * th.cos();
                        run.p(sv, base + rr * th.sin() * flat, out)
                    };
                    for side in [-1.0, 1.0] {
                        let p: Vec<V3> = (0..=6).map(|i| arc(side, i, 0.05)).collect();
                        for pair in p.windows(2) {
                            o.tube(
                                pair[0],
                                pair[1],
                                0.055,
                                5,
                                0.0,
                                0,
                                BuildingMat::Ashlar,
                                shade_rgb(l.stone, 0.94),
                            );
                        }
                    }
                    // The tympanum under it, a shade darker than the wall, and a carved leaf on the point.
                    // It fills the arch: a plain triangle left the wall showing beside it.
                    let foot = run.p(mid, base, 0.02);
                    for side in [-1.0, 1.0] {
                        for i in 0..6 {
                            let (p, q) = (arc(side, i, 0.02), arc(side, i + 1, 0.02));
                            let uv = |v: V3| {
                                [(v[0] - foot[0]) * da + (v[2] - foot[2]) * db, v[1] - base]
                            };
                            o.tri(
                                [foot, p, q],
                                run.n(),
                                [[0.0, 0.0], uv(p), uv(q)],
                                BuildingMat::Ashlar,
                                shade_rgb(l.stone, 0.86),
                            );
                        }
                    }
                    o.ball(
                        run.p(mid, base + rise + 0.06, 0.07),
                        [0.07, 0.11, 0.05],
                        3,
                        BuildingMat::Ashlar,
                        shade_rgb(l.stone, 0.94),
                    );
                }
            }
        }
    }
}

fn street_life(o: &mut Out, b: &TownBuilding, s: &HouseShape) {
    let seed = b.seed ^ 0x57ee;
    // Streaks: a darker wash fading down the wall under each sill.
    for st in &s.storeys {
        if st.mat != BuildingMat::Plaster {
            continue;
        }
        let dark = shade_rgb(st.tint, 0.58);
        for (wi, w) in st.walls.iter().enumerate() {
            let len = (w.a1 - w.a0).hypot(w.b1 - w.b0);
            let (da, db) = ((w.a1 - w.a0) / len, (w.b1 - w.b0) / len);
            let (na, nb) = (db, -da);
            for (qi, q) in w.opens.iter().enumerate() {
                if q.door || q.t0 < 0.3 {
                    continue;
                }
                let k = (wi * 31 + qi) as u32;
                let drop = 0.7 + 0.6 * (wobble(k, seed) * 0.5 + 0.5);
                let top = st.y0 + q.t0 - 0.03;
                let bot = (top - drop).max(st.y0 + 0.05);
                let inset = 0.08 + 0.06 * wobble(k + 9, seed);
                let (s0, s1) = (q.s0 + inset, q.s1 - inset);
                let pt =
                    |s: f64, y: f64| [w.a0 + da * s + na * 0.006, y, w.b0 + db * s + nb * 0.006];
                // Three tongues of uneven length, darkest under the sill.
                let n = 3;
                for j in 0..n {
                    let (u0, u1) = (
                        s0 + (s1 - s0) * j as f64 / n as f64,
                        s0 + (s1 - s0) * (j + 1) as f64 / n as f64,
                    );
                    let b2 =
                        top - (top - bot) * (0.55 + 0.45 * (wobble(k * 7 + j, seed) * 0.5 + 0.5));
                    let quad = [pt(u0, b2), pt(u1, b2), pt(u1, top), pt(u0, top)];
                    let cols = [st.tint, st.tint, dark, dark];
                    let wp = quad.map(|p| o.t.point(p[0], p[1], p[2]));
                    let wn = o.t.dir(na, 0.0, nb);
                    let base = o.m.position.len() as u32;
                    for i in 0..4 {
                        o.vertex(
                            wp[i],
                            f32s(wn),
                            [quad[i][0] + quad[i][2], quad[i][1]],
                            BuildingMat::Plaster,
                            cols[i],
                        );
                    }
                    let cr = cross(sub(wp[2], wp[0]), sub(wp[3], wp[1]));
                    if dot(cr, wn) >= 0.0 {
                        o.m.index.extend_from_slice(&[
                            base,
                            base + 1,
                            base + 2,
                            base,
                            base + 2,
                            base + 3,
                        ]);
                    } else {
                        o.m.index.extend_from_slice(&[
                            base,
                            base + 2,
                            base + 1,
                            base,
                            base + 3,
                            base + 2,
                        ]);
                    }
                }
            }
        }
    }
    // Lanterns along the ground floor's front.
    let Some(g) = s.storeys.first() else { return };
    let Some(front) = g.walls.iter().find(|w| w.id == WallSide::Front) else {
        return;
    };
    let fb = front.b0;
    let mut spots: Vec<(f64, f64)> = Vec::new(); // (a, lantern height)
    let arcade = b.style.arcade;
    for (i, q) in front.opens.iter().enumerate() {
        let (a0, a1) = (front.a0 + q.s0, front.a0 + q.s1);
        if arcade {
            if i % 2 == 0 {
                spots.push((a0 - 0.31, g.y0 + q.t1 - (a1 - a0) / 2.0 + 0.35));
            }
        } else if q.door {
            let side = if wobble(3, seed) > 0.0 {
                a1 + 0.35
            } else {
                a0 - 0.35
            };
            spots.push((side, g.y0 + q.t1 + 0.2));
        }
    }
    for &(a, y) in &spots {
        if a.abs() > b.hu - 0.2 {
            continue;
        }
        let out = 0.5;
        // The bracket: an arm out of the wall with a brace under it and a curl at its end.
        o.tube(
            [a, y, fb],
            [a, y, fb - out],
            0.018,
            4,
            0.0,
            seed,
            BuildingMat::Iron,
            IRON,
        );
        o.tube(
            [a, y - 0.32, fb],
            [a, y - 0.01, fb - out * 0.7],
            0.012,
            4,
            0.0,
            seed,
            BuildingMat::Iron,
            IRON,
        );
        o.ball(
            [a, y + 0.03, fb - out * 0.45],
            [0.05, 0.05, 0.02],
            3,
            BuildingMat::Iron,
            IRON,
        );
        // The lantern hangs from its end: cap, glass, frame and base.
        let (cx, cb, top) = (a, fb - out + 0.02, y - 0.08);
        let sz = 1.35;
        let c = |o: &mut Out, h: f64, y0: f64, y1: f64, m: BuildingMat, t: Rgb, bottom: bool| {
            o.cube(
                cx - h * sz,
                cx + h * sz,
                top - y1 * sz,
                top - y0 * sz,
                cb - h * sz,
                cb + h * sz,
                m,
                t,
                bottom,
            );
        };
        o.tube(
            [cx, y, cb],
            [cx, top, cb],
            0.01,
            3,
            0.0,
            seed,
            BuildingMat::Iron,
            IRON,
        );
        c(o, 0.035, -0.05, 0.0, BuildingMat::Iron, IRON, false);
        c(o, 0.11, 0.0, 0.05, BuildingMat::Iron, IRON, true);
        c(
            o,
            0.08,
            0.05,
            0.33,
            BuildingMat::Glass,
            [255, 214, 150],
            false,
        );
        c(o, 0.1, 0.33, 0.38, BuildingMat::Iron, IRON, true);
        for (pa, pb) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let (x, z) = (cx + 0.085 * sz * pa, cb + 0.085 * sz * pb);
            o.cube(
                x - 0.014,
                x + 0.014,
                top - 0.34 * sz,
                top - 0.05 * sz,
                z - 0.014,
                z + 0.014,
                BuildingMat::Iron,
                IRON,
                false,
            );
        }
    }
}

/// The ground's height at a point of the land (x, z).
type GroundAt<'a> = &'a dyn Fn(f64, f64) -> f64;

/// A pot before a house: its number, where it stands (a, y, b), its radius
/// and height.
struct Pot {
    k: u32,
    at: V3,
    r: f64,
    h: f64,
}

/// Little groups of pots against the front wall, clear of the doors, each on
/// the ground where it stands: before a house on a slope the ground falls
/// away from the door. Without `ground` they stand level with the door's.
fn front_pots(b: &TownBuilding, s: &HouseShape, ground: Option<GroundAt>) -> Vec<Pot> {
    let seed = b.seed ^ 0x57ee;
    let Some(front) = s
        .storeys
        .first()
        .and_then(|g| g.walls.iter().find(|w| w.id == WallSide::Front))
    else {
        return Vec::new();
    };
    let curve = b.crescent();
    let (uz, ux) = b.angle.sin_cos();
    let stands = |a: f64, pb: f64| {
        let v = curve.map(a, pb);
        let y = ground.map_or(b.door_ground_y, |at| {
            at(b.cx + ux * a + b.vx * v, b.cz + uz * a + b.vz * v)
        });
        y - b.floor_y
    };
    let mut busy: Vec<(f64, f64)> = front
        .opens
        .iter()
        .filter(|q| q.door || b.style.arcade)
        .map(|q| (front.a0 + q.s0 - 0.1, front.a0 + q.s1 + 0.1))
        .collect();
    // And of a flight of door steps along the wall, with its landing.
    let e = building_entrance(b);
    if !e.way.is_empty() {
        let along = e.floors.iter().chain(&e.steps);
        let (lo, hi) = along.fold((f64::MAX, f64::MIN), |(lo, hi), f| {
            (lo.min(f.u0), hi.max(f.u1))
        });
        busy.push((lo, hi));
    }
    let mut pots = Vec::new();
    let mut a = -b.hu + 0.35;
    let mut k = 0u32;
    while a < b.hu - 0.3 {
        k += 1;
        let free = !busy.iter().any(|&(lo, hi)| a > lo - 0.25 && a < hi + 0.25);
        if free && wobble(k, seed ^ 0x9077) > 0.25 {
            let r = 0.12 + 0.07 * (wobble(k + 40, seed) * 0.5 + 0.5);
            let h = r * (1.4 + 0.5 * wobble(k + 80, seed));
            let pb = front.b0 - r * 1.12 - 0.08;
            // Its lower edge on the ground, its upper one let into it.
            let foot = stands(a - r, pb).min(stands(a + r, pb));
            let at = [a, foot, pb];
            pots.push(Pot { k, at, r, h });
            a += r * 2.0 + 0.08;
        } else {
            a += 0.55;
        }
    }
    pots
}

fn draw_pot(o: &mut Out, pot: &Pot, seed: u32) {
    let &Pot {
        k,
        at: [a, foot, pb],
        r,
        h,
    } = pot;
    let c = TERRACOTTA[(k % 3) as usize];
    for (y0, y1, r, c) in [
        (-0.02, h, r, c),
        (h - 0.04, h + 0.03, r * 1.12, shade_rgb(c, 0.92)),
    ] {
        o.tube(
            [a, foot + y0, pb],
            [a, foot + y1, pb],
            r,
            8,
            0.0,
            seed,
            BuildingMat::Plaster,
            c,
        );
    }
    let bloom = BLOOMS[(k as usize * 7) % BLOOMS.len()];
    greenery::potted(
        o,
        [a, foot + h, pb],
        r,
        (wobble(k + 11, seed) > 0.0).then_some(bloom),
        seed ^ k,
    );
}

/// A timber balcony: a plank floor on brackets, posts, rails and balusters.
/// A warehouse's hoist (see [`Hoist`]): a beam out over the street on a
/// brace, a pulley block at its tip, and a rope down to a crate or a bale
/// (the near mesh only, past the beam itself).
fn hoist(o: &mut Out, hs: &Hoist, l: &Look, seed: u32, detail: bool) {
    let (f, y) = (hs.front, hs.y);
    let reach = 1.35;
    let tip = f - reach;
    o.cube(
        -0.11,
        0.11,
        y - 0.24,
        y,
        tip,
        f + 0.05,
        BuildingMat::Oak,
        l.timber,
        true,
    );
    // A hatch in the gable under the beam.
    let (h0, h1) = (hs.eaves + 0.12, y - 0.32);
    if h1 - h0 > 0.8 {
        let (fm, ft) = door_face(l);
        o.quad(
            [
                [-0.45, h0, f - 0.03],
                [0.45, h0, f - 0.03],
                [0.45, h1, f - 0.03],
                [-0.45, h1, f - 0.03],
            ],
            [0.0, 0.0, -1.0],
            [[-0.45, h0], [0.45, h0], [0.45, h1], [-0.45, h1]],
            fm,
            ft,
        );
        if detail {
            for (a0, a1, y0, y1) in [
                (-0.55, -0.45, h0, h1 + 0.1),
                (0.45, 0.55, h0, h1 + 0.1),
                (-0.55, 0.55, h1, h1 + 0.1),
                (-0.6, 0.6, h0 - 0.08, h0),
            ] {
                o.cube(
                    a0,
                    a1,
                    y0,
                    y1,
                    f - 0.06,
                    f,
                    BuildingMat::Oak,
                    l.timber,
                    false,
                );
            }
        }
    }
    if !detail {
        return;
    }
    // A knee brace under the beam, back to the wall.
    beam(
        o,
        [0.0, y - 1.05, f - 0.02],
        [0.0, y - 0.24, f - 0.75],
        0.08,
        l.timber,
        BuildingMat::Oak,
    );
    // The pulley block hanging under the tip, its wheel showing.
    let px = tip + 0.18;
    o.cube(
        -0.07,
        0.07,
        y - 0.5,
        y - 0.24,
        px - 0.09,
        px + 0.09,
        BuildingMat::Oak,
        [70, 58, 46],
        true,
    );
    o.tube(
        [-0.05, y - 0.43, px],
        [0.05, y - 0.43, px],
        0.13,
        8,
        0.0,
        seed,
        BuildingMat::Oak,
        [96, 80, 62],
    );
    // The rope down to the load, and its hauling end back into the top door.
    let rope = [176, 150, 108];
    let top = hs.load + 0.62;
    o.tube(
        [0.0, y - 0.5, px - 0.1],
        [0.0, top + 0.18, px - 0.1],
        0.018,
        4,
        0.0,
        seed,
        BuildingMat::Oak,
        rope,
    );
    o.tube(
        [0.0, y - 0.5, px + 0.1],
        [0.0, y - 1.3, f - 0.05],
        0.018,
        4,
        0.0,
        seed,
        BuildingMat::Oak,
        rope,
    );
    // A sling over the load: four ropes to a hook.
    let hook = [0.0, top + 0.18, px - 0.1];
    let crate_box = wobble(3, seed) > -0.6;
    let (hw, hd) = if crate_box { (0.34, 0.3) } else { (0.3, 0.42) };
    let mid = px - 0.1;
    for (da, db) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        o.tube(
            hook,
            [da * hw * 0.9, top - 0.02, mid + db * hd * 0.9],
            0.012,
            3,
            0.0,
            seed,
            BuildingMat::Oak,
            rope,
        );
    }
    if crate_box {
        o.cube(
            -hw,
            hw,
            hs.load,
            top,
            mid - hd,
            mid + hd,
            BuildingMat::Oak,
            [168, 140, 104],
            true,
        );
        // Battens round it.
        for t in [hs.load + 0.08, top - 0.1] {
            o.cube(
                -hw - 0.02,
                hw + 0.02,
                t - 0.04,
                t + 0.04,
                mid - hd - 0.02,
                mid + hd + 0.02,
                BuildingMat::Oak,
                [128, 104, 76],
                true,
            );
        }
    } else {
        // A bale of cloth or wool, bound twice.
        o.ball(
            [0.0, (hs.load + top) / 2.0, mid],
            [hw, (top - hs.load) / 2.0, hd],
            5,
            BuildingMat::Plaster,
            [196, 182, 150],
        );
        for db in [-0.18, 0.18] {
            o.cube(
                -hw - 0.01,
                hw + 0.01,
                hs.load + 0.05,
                top - 0.05,
                mid + db - 0.03,
                mid + db + 0.03,
                BuildingMat::Oak,
                rope,
                false,
            );
        }
    }
}

fn balcony(o: &mut Out, bc: &Balcony, st: &HouseStorey, l: &Look, detail: bool) {
    let (a0, a1, y, fb) = (bc.a0, bc.a1, st.y0, st.front);
    let out = fb - bc.depth;
    let t = l.timber;
    let dark = shade_rgb(t, 0.8);
    o.cube(
        a0,
        a1,
        y - 0.1,
        y + 0.03,
        out,
        fb,
        BuildingMat::Oak,
        t,
        true,
    );
    // Brackets from the wall to the floor's outer edge.
    let n = ((a1 - a0) / 1.1).ceil().max(1.0) as usize;
    for k in 0..=n {
        let a = a0 + 0.12 + (a1 - a0 - 0.24) * k as f64 / n as f64;
        beam(
            o,
            [a, y - 0.85, fb],
            [a, y - 0.12, out + 0.12],
            0.05,
            dark,
            BuildingMat::Oak,
        );
        if detail {
            o.cube(
                a - 0.05,
                a + 0.05,
                y - 0.22,
                y - 0.1,
                out + 0.02,
                fb,
                BuildingMat::Oak,
                dark,
                true,
            );
        }
    }
    // Corner posts, the hand rail on three sides, and a bottom rail.
    let top = y + 1.0;
    for (pa, pb) in [(a0, out), (a1, out)] {
        o.cube(
            pa - 0.05,
            pa + 0.05,
            y + 0.03,
            top + 0.05,
            pb,
            pb + 0.1,
            BuildingMat::Oak,
            t,
            false,
        );
    }
    for yy in [top, y + 0.12] {
        let th = if yy == top { 0.07 } else { 0.05 };
        o.cube(
            a0,
            a1,
            yy - th,
            yy,
            out,
            out + 0.08,
            BuildingMat::Oak,
            t,
            true,
        );
        o.cube(
            a0 - 0.04,
            a0 + 0.04,
            yy - th,
            yy,
            out,
            fb,
            BuildingMat::Oak,
            t,
            true,
        );
        o.cube(
            a1 - 0.04,
            a1 + 0.04,
            yy - th,
            yy,
            out,
            fb,
            BuildingMat::Oak,
            t,
            true,
        );
    }
    let gap = if detail { 0.14 } else { 0.3 };
    let bal = |o: &mut Out, a: f64, b: f64| {
        o.cube(
            a - 0.02,
            a + 0.02,
            y + 0.12,
            top - 0.07,
            b - 0.02,
            b + 0.02,
            BuildingMat::Oak,
            t,
            false,
        );
    };
    let mut a = a0 + gap;
    while a < a1 - gap * 0.5 {
        bal(o, a, out + 0.04);
        a += gap;
    }
    let mut b = out + gap;
    while b < fb - 0.05 {
        bal(o, a0, b);
        bal(o, a1, b);
        b += gap;
    }
}

fn temple(o: &mut Out, b: &TownBuilding, s: &HouseShape, r: &mut Rng, detail: bool) {
    let (hu, hv, l) = (b.hu, b.hv, &s.look);
    let plinth_down = b.floor_y - b.ground_y + 0.3;
    let stone = if b.style.band.is_some() {
        BuildingMat::Blockwork
    } else {
        BuildingMat::Ashlar
    };
    o.cube(
        -hu - 0.15,
        hu + 0.15,
        -plinth_down,
        if o.open { 0.0 } else { 0.25 },
        -hv - 0.15,
        hv + 0.15,
        BuildingMat::Rubble,
        l.stone,
        false,
    );
    let h = b.floor_h;
    for w in &s.storeys[0].walls {
        wall(
            o, w.a0, w.b0, w.a1, w.b1, 0.0, h, &w.opens, stone, l.stone, detail, l, false, r,
        );
    }
    roof(
        o,
        b,
        &RoofForm {
            chimney: None,
            along_u: false,
            hip: true,
            attached: false,
        },
        -hu,
        hu,
        -hv,
        hv,
        h,
        l,
        detail,
    );
    portico(o, b, l, detail);
    let bare = b.style.band.is_none() && b.style.ruin.is_none() && !b.style.clad;
    if detail && o.dress && bare {
        ends::buttresses(o, b, s);
    }
    // The sanctuary: a round drum rising out of the hall's middle, a ring of windows, a dome and a lantern.
    let Some(sa) = b.sanctuary else { return };
    let n = 16;
    let rr = sa.r;
    let ring = |rad: f64, k: usize| -> V2 {
        let t = (k as f64 / n as f64) * std::f64::consts::TAU;
        [t.cos() * rad, t.sin() * rad]
    };
    for k in 0..n {
        let ([a0, b0], [a1, b1]) = (ring(rr, k), ring(rr, k + 1));
        let len = (a1 - a0).hypot(b1 - b0);
        let y0 = h - 0.6;
        let opens = if k % 2 == 0 {
            vec![WallOpening {
                s0: len / 2.0 - 0.3,
                s1: len / 2.0 + 0.3,
                t0: sa.h - y0 - 2.3,
                t1: sa.h - y0 - 0.9,
                door: false,
            }]
        } else {
            Vec::new()
        };
        // Under a dome without its cornice the drum itself reaches up to it.
        let top = if detail { sa.h } else { sa.h + 0.3 };
        wall(
            o, a0, b0, a1, b1, y0, top, &opens, stone, l.stone, detail, l, false, r,
        );
    }
    let cr = rr + 0.25;
    if detail {
        for k in 0..n {
            let ([a0, b0], [a1, b1], [c0, d0], [c1, d1]) =
                (ring(rr, k), ring(rr, k + 1), ring(cr, k), ring(cr, k + 1));
            let (ma, mb) = ((a0 + a1) / 2.0, (b0 + b1) / 2.0);
            let ml = ma.hypot(mb).max(1e-9);
            let seg = (c1 - c0).hypot(d1 - d0);
            o.quad(
                [
                    [c0, sa.h, d0],
                    [c1, sa.h, d1],
                    [c1, sa.h + 0.3, d1],
                    [c0, sa.h + 0.3, d0],
                ],
                [ma / ml, 0.0, mb / ml],
                [[0.0, 0.0], [seg, 0.0], [seg, 0.3], [0.0, 0.3]],
                stone,
                l.stone,
            );
            // Its underside: without it one looks up past the drum into the sky.
            o.quad(
                [
                    [a0, sa.h, b0],
                    [a1, sa.h, b1],
                    [c1, sa.h, d1],
                    [c0, sa.h, d0],
                ],
                [0.0, -1.0, 0.0],
                [[0.0, 0.0], [seg, 0.0], [seg, 0.25], [0.0, 0.25]],
                stone,
                l.stone,
            );
            o.quad(
                [
                    [a0, sa.h + 0.3, b0],
                    [a1, sa.h + 0.3, b1],
                    [c1, sa.h + 0.3, d1],
                    [c0, sa.h + 0.3, d0],
                ],
                [0.0, 1.0, 0.0],
                [[0.0, 0.0], [seg, 0.0], [seg, 0.25], [0.0, 0.25]],
                stone,
                l.stone,
            );
        }
    }
    if b.cover == RoofCover::Flat {
        // A war people's sanctuary: the drum ends flat, fire cages round its rim.
        let y = sa.h + 0.3;
        for k in 0..n {
            let ([a0, b0], [a1, b1]) = (ring(rr, k), ring(rr, k + 1));
            o.tri(
                [[a0, y, b0], [a1, y, b1], [0.0, y, 0.0]],
                [0.0, 1.0, 0.0],
                [[a0, b0], [a1, b1], [0.0, 0.0]],
                BuildingMat::Blockwork,
                l.stone,
            );
        }
        if detail {
            for k in 0..4 {
                let [a, bb] = ring(rr - 0.7, k * n / 4);
                super::camp::brazier(o, a, y, bb, b.seed ^ k as u32);
            }
        }
        return;
    }
    let bands = if detail { 5 } else { 3 };
    let rise = rr * 0.9;
    let y0 = sa.h + 0.3;
    let lr = (rr * 0.2).max(0.7);
    let dome = BuildingMat::Slate;
    let at = |i: usize| -> V2 {
        let t = (i as f64 / bands as f64) * (lr / rr).acos();
        [t.cos() * rr, y0 + t.sin() * rise]
    };
    for i in 0..bands {
        let ([r0, h0], [r1, h1]) = (at(i), at(i + 1));
        let sl = (r0 - r1).hypot(h1 - h0);
        for k in 0..n {
            let ([a0, b0], [a1, b1]) = (ring(1.0, k), ring(1.0, k + 1));
            let (ma, mb) = ((a0 + a1) / 2.0, (b0 + b1) / 2.0);
            let ml = ma.hypot(mb);
            let nrm = normalise([(ma / ml) * (h1 - h0), r0 - r1, (mb / ml) * (h1 - h0)]);
            let seg = (a1 - a0).hypot(b1 - b0);
            let (w0, w1) = (seg * r0, seg * r1);
            let fi = i as f64;
            o.quad(
                [
                    [a0 * r0, h0, b0 * r0],
                    [a1 * r0, h0, b1 * r0],
                    [a1 * r1, h1, b1 * r1],
                    [a0 * r1, h1, b0 * r1],
                ],
                nrm,
                [
                    [0.0, fi * sl],
                    [w0, fi * sl],
                    [(w0 + w1) / 2.0, (fi + 1.0) * sl],
                    [(w0 - w1) / 2.0, (fi + 1.0) * sl],
                ],
                dome,
                DOME,
            );
        }
    }
    // The lantern: a small open drum of posts with a cap and a finial.
    let ly = at(bands)[1];
    let lh = 1.1 + rr * 0.08;
    if detail {
        for k in 0..6 {
            let t = (k as f64 / 6.0) * std::f64::consts::TAU;
            let (px, pz) = (t.cos() * (lr - 0.12), t.sin() * (lr - 0.12));
            o.cube(
                px - 0.1,
                px + 0.1,
                ly,
                ly + lh,
                pz - 0.1,
                pz + 0.1,
                stone,
                l.stone,
                false,
            );
        }
    } else {
        o.cube(
            -lr * 0.8,
            lr * 0.8,
            ly,
            ly + lh,
            -lr * 0.8,
            lr * 0.8,
            stone,
            l.stone,
            false,
        );
    }
    o.cube(
        -lr - 0.1,
        lr + 0.1,
        ly + lh,
        ly + lh + 0.25,
        -lr - 0.1,
        lr + 0.1,
        stone,
        l.stone,
        true,
    );
    o.cube(
        -lr * 0.55,
        lr * 0.55,
        ly + lh + 0.25,
        ly + lh + 0.65,
        -lr * 0.55,
        lr * 0.55,
        dome,
        DOME,
        false,
    );
    o.cube(
        -0.12,
        0.12,
        ly + lh + 0.65,
        ly + lh + 1.4,
        -0.12,
        0.12,
        stone,
        l.stone,
        false,
    );
}

/// The temple's porch: columns before the door under a low pediment.
fn portico(o: &mut Out, b: &TownBuilding, l: &Look, detail: bool) {
    let stone = BuildingMat::Ashlar;
    let p = porch(b, detail);
    let d = p.f1 - p.f0;
    draw_entrance(o, b, l);
    for &a in &p.cols {
        o.cube(
            a - 0.25,
            a + 0.25,
            0.25,
            p.top,
            p.f0 + 0.1,
            p.f0 + 0.6,
            stone,
            l.stone,
            false,
        );
    }
    o.cube(
        -p.w - 0.2,
        p.w + 0.2,
        p.top,
        p.top + 0.55,
        p.f0,
        p.f1,
        stone,
        l.stone,
        true,
    );
    let y = p.top + 0.55;
    let rise = (p.w + 0.2) * 0.38;
    let e = p.w + 0.3;
    o.tri(
        [
            [-e, y, p.f0 - 0.05],
            [e, y, p.f0 - 0.05],
            [0.0, y + rise, p.f0 - 0.05],
        ],
        [0.0, 0.0, -1.0],
        [[-e, 0.0], [e, 0.0], [0.0, rise]],
        stone,
        l.stone,
    );
    let sl = e.hypot(rise);
    let m = if b.cover == RoofCover::Tile {
        BuildingMat::Tile
    } else {
        BuildingMat::Slate
    };
    for side in [-1.0, 1.0] {
        o.quad(
            [
                [side * e, y, p.f0 - 0.1],
                [0.0, y + rise, p.f0 - 0.1],
                [0.0, y + rise, p.f1 + 0.5],
                [side * e, y, p.f1 + 0.5],
            ],
            normalise([side * rise, e, 0.0]),
            [[0.0, 0.0], [sl, 0.0], [sl, d + 0.6], [0.0, d + 0.6]],
            m,
            WHITE,
        );
    }
}

/// What makes a great hall a seat of rule: corner towers with merlons and slate caps, banners by the door.
fn seat_of_rule(o: &mut Out, b: &TownBuilding, s: &HouseShape, detail: bool) {
    let stone = s.look.stone;
    let tower_mat = if b.style.band.is_some() {
        BuildingMat::Blockwork
    } else {
        BuildingMat::Ashlar
    };
    let down = b.floor_y - b.ground_y + 0.3;
    let h = TOWER_HALF;
    for (ta, tb, top) in ruler_towers(b) {
        o.cube(
            ta - h,
            ta + h,
            -down,
            top,
            tb - h,
            tb + h,
            tower_mat,
            stone,
            false,
        );
        if detail {
            for k in 0..4 {
                for i in 0..3 {
                    let sx = -h + 0.35 + i as f64 * 1.4;
                    let w = 0.45;
                    let (a0, a1, b0, b1) = match k {
                        0 => (sx, sx + w * 2.0, -h, -h + 0.5),
                        1 => (sx, sx + w * 2.0, h - 0.5, h),
                        2 => (-h, -h + 0.5, sx, sx + w * 2.0),
                        _ => (h - 0.5, h, sx, sx + w * 2.0),
                    };
                    o.cube(
                        ta + a0,
                        ta + a1,
                        top,
                        top + 0.9,
                        tb + b0,
                        tb + b1,
                        tower_mat,
                        stone,
                        false,
                    );
                }
            }
        }
        if b.cover == RoofCover::Flat {
            // A fire cage on the tower's flat top, behind its merlons.
            if detail {
                super::camp::brazier(o, ta, top, tb, b.seed ^ (ta.to_bits() as u32));
            }
            continue;
        }
        let cap_h = 3.2;
        let y = top;
        let (i0, i1) = (h - 0.3, h - 0.3);
        let apex = [ta, y + cap_h, tb];
        let faces: [([V3; 3], V3); 4] = [
            (
                [[ta - i0, y, tb - i0], [ta + i1, y, tb - i0], apex],
                [0.0, h, -cap_h],
            ),
            (
                [[ta + i1, y, tb - i0], [ta + i1, y, tb + i1], apex],
                [cap_h, h, 0.0],
            ),
            (
                [[ta + i1, y, tb + i1], [ta - i0, y, tb + i1], apex],
                [0.0, h, cap_h],
            ),
            (
                [[ta - i0, y, tb + i1], [ta - i0, y, tb - i0], apex],
                [-cap_h, h, 0.0],
            ),
        ];
        for (p, n) in faces {
            o.tri(
                p,
                n,
                p.map(|q| [q[0] + q[2], q[1]]),
                BuildingMat::Slate,
                [96, 100, 112],
            );
        }
        if detail {
            let mut y0 = 3.0;
            while y0 < top - 2.0 {
                o.cube(
                    ta - 0.12,
                    ta + 0.12,
                    y0,
                    y0 + 1.1,
                    tb - h - 0.02,
                    tb - h + 0.05,
                    BuildingMat::Slate,
                    [34, 30, 28],
                    false,
                );
                y0 += 3.4;
            }
        }
    }
    if detail {
        for sd in [-1.0, 1.0] {
            let a = sd * 2.6;
            let y1 = b.floors as f64 * b.floor_h - 0.6;
            let y0 = (y1 - 4.2).max(1.6);
            let f = -b.hv - 0.08;
            o.quad(
                [
                    [a - 0.55, y0, f],
                    [a + 0.55, y0, f],
                    [a + 0.55, y1, f],
                    [a - 0.55, y1, f],
                ],
                [0.0, 0.0, -1.0],
                [[0.0, 0.0], [1.1, 0.0], [1.1, y1 - y0], [0.0, y1 - y0]],
                BuildingMat::Plaster,
                [168, 40, 40],
            );
            o.quad(
                [
                    [a - 0.55, y1 - 0.9, f - 0.01],
                    [a + 0.55, y1 - 0.9, f - 0.01],
                    [a + 0.55, y1 - 0.6, f - 0.01],
                    [a - 0.55, y1 - 0.6, f - 0.01],
                ],
                [0.0, 0.0, -1.0],
                [[0.0, 0.0], [1.1, 0.0], [1.1, 0.3], [0.0, 0.3]],
                BuildingMat::Plaster,
                [222, 184, 92],
            );
            o.cube(
                a - 0.7,
                a + 0.7,
                y1,
                y1 + 0.08,
                f - 0.08,
                f + 0.02,
                BuildingMat::Oak,
                [84, 62, 48],
                false,
            );
        }
    }
}

/// A square beam `t` half thick from p0 to p1 (a, y, b), its sides turned along it.
#[cfg_attr(test, track_caller)]
pub(crate) fn beam(o: &mut Out, p0: V3, p1: V3, t: f64, c: Rgb, mat: BuildingMat) {
    let d = sub(p1, p0);
    let l = dot(d, d).sqrt();
    let u = [d[0] / l, d[1] / l, d[2] / l];
    let mut s = [-u[2], 0.0, u[0]];
    let sl = s[0].hypot(s[2]);
    s = if sl > 1e-3 {
        [s[0] / sl, 0.0, s[2] / sl]
    } else {
        [1.0, 0.0, 0.0]
    };
    let w = cross(u, s);
    let p = |e: V3, i: f64, j: f64| {
        [
            e[0] + (s[0] * i + w[0] * j) * t,
            e[1] + (s[1] * i + w[1] * j) * t,
            e[2] + (s[2] * i + w[2] * j) * t,
        ]
    };
    let corners = [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]];
    for k in 0..4 {
        let ([i0, j0], [i1, j1]) = (corners[k], corners[(k + 1) % 4]);
        let m = [
            s[0] * (i0 + i1) + w[0] * (j0 + j1),
            s[1] * (i0 + i1) + w[1] * (j0 + j1),
            s[2] * (i0 + i1) + w[2] * (j0 + j1),
        ];
        o.quad(
            [p(p0, i0, j0), p(p0, i1, j1), p(p1, i1, j1), p(p1, i0, j0)],
            normalise(m),
            [[0.0, 0.0], [t * 2.0, 0.0], [t * 2.0, l], [0.0, l]],
            mat,
            c,
        );
    }
}

/// A building as a mesh, positions relative to `origin`. `detail` false gives
/// the far version: the same shape without frames, beams, shutters and reveals.
pub fn building_mesh(b: &TownBuilding, origin: [f64; 3], detail: bool) -> BuildingMesh {
    building_mesh_with(b, origin, detail, false)
}

/// The building drawn to be walked into: as [`building_mesh_with`], but
/// the front door's doorway stands empty and the plinth's top is the
/// floor. Merge it with [`super::interior::interior_mesh`] (the inside's
/// floors, walls, stairs and furniture) for a hollow building.
pub fn open_building_mesh(
    b: &TownBuilding,
    origin: [f64; 3],
    detail: bool,
    dress: bool,
) -> BuildingMesh {
    mesh_of(b, origin, detail, dress, true, None, &Ends::default())
}

/// [`building_mesh`], with its dressing when `dress` is true: rolled thatch
/// at eaves, verges and ridge, half-round ridge tiles (near meshes only).
pub fn building_mesh_with(
    b: &TownBuilding,
    origin: [f64; 3],
    detail: bool,
    dress: bool,
) -> BuildingMesh {
    mesh_of(b, origin, detail, dress, false, None, &Ends::default())
}

/// The near mesh of a building where it stands ([`building_mesh_with`], or
/// [`open_building_mesh`] when `open`): what is set down before it stands on
/// the ground there, and side walls that show (`ends`) are dressed.
pub(super) fn building_mesh_on(
    b: &TownBuilding,
    origin: [f64; 3],
    dress: bool,
    open: bool,
    ground: GroundAt,
    ends: &Ends,
) -> BuildingMesh {
    mesh_of(b, origin, true, dress, open, Some(ground), ends)
}

/// The far mesh of a building where it stands, windows in the side walls
/// that show (`ends`).
pub(super) fn far_mesh_on(b: &TownBuilding, origin: [f64; 3], ends: &Ends) -> BuildingMesh {
    mesh_of(b, origin, false, false, false, None, ends)
}

/// [`house_shape`] of a building of `plan`, with the windows its side walls
/// get where a row stops and they show. Those are on the outside only: the
/// rooms ([`super::interior`]) and colliders go by [`house_shape`].
pub fn house_shape_in(plan: &super::town::TownPlan, b: &TownBuilding) -> HouseShape {
    let mut s = house_shape(b);
    Ends::of(plan, b).open(b, &mut s);
    s
}

fn mesh_of(
    b: &TownBuilding,
    origin: [f64; 3],
    detail: bool,
    dress: bool,
    open: bool,
    ground: Option<GroundAt>,
    ends: &Ends,
) -> BuildingMesh {
    let mut s = house_shape(b);
    let end_windows = ends.open(b, &mut s);
    // The small things from a stream of their own: near and far draw different ones, the shape must not move.
    let mut r = Rng::new(b.seed ^ 0x5eed);
    let frame = Frame {
        cx: b.cx,
        cz: b.cz,
        ux: b.angle.cos(),
        uz: b.angle.sin(),
        vx: b.vx,
        vz: b.vz,
        y: b.floor_y,
        o: origin,
    };
    let mut o = Out {
        t: frame,
        m: BuildingMesh::default(),
        dress,
        open,
    };
    if b.form == BuildingForm::Burrow {
        super::burrow::burrow(&mut o, b, detail);
        draw_entrance(&mut o, b, &s.look);
    } else if b.kind == BuildingKind::Temple {
        temple(&mut o, b, &s, &mut r, detail);
    } else {
        house(&mut o, b, &s, &mut r, detail);
        if dress && detail {
            ends.dress(&mut o, b, &s, &end_windows, ground);
        }
        if dress && detail && b.style.street_life {
            for pot in front_pots(b, &s, ground) {
                draw_pot(&mut o, &pot, b.seed ^ 0x57ee);
            }
        }
    }
    if b.trade == "ruler" {
        seat_of_rule(&mut o, b, &s, detail);
    }
    if let Some(fall) = b.style.ruin.and_then(|r| r.fall) {
        if b.form != BuildingForm::Burrow {
            fallen::fall_in(&mut o, b, &s, &fall);
        }
    }
    if dress {
        rising_damp(&mut o.m, b.ground_y - origin[1]);
    }
    b.crescent().deform(b, origin, &mut o.m);
    o.m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settlement::town::{
        plan_town, BuildingKind, Culture, RoofCover, RoofKind, Sanctuary, TownSite, WallKind,
    };
    use serde_json::Value;

    /// Before a house on a slope every pot stands on the ground, bent fronts
    /// included. Level with the door they hung in the air at its low end.
    #[test]
    #[ignore = "full"]
    fn pots_stand_on_the_ground_before_a_house_on_a_slope() {
        let hill = |x: f64, z: f64| 0.12 * x - 0.09 * z;
        let mut site = TownSite::new(7, 0.0, 0.0, 3.0, &hill);
        site.culture = Culture::coastal();
        let (mut pots, mut in_the_air) = (0, 0);
        for house in &plan_town(&site).buildings {
            for bow in [0.0, 1.5] {
                let mut b = house.clone();
                b.bend(bow);
                let s = house_shape(&b);
                let over_ground = |p: &Pot| {
                    let v = b.crescent().map(p.at[0], p.at[2]);
                    let (uz, ux) = b.angle.sin_cos();
                    let x = b.cx + ux * p.at[0] + b.vx * v;
                    b.floor_y + p.at[1] - hill(x, b.cz + uz * p.at[0] + b.vz * v)
                };
                for pot in front_pots(&b, &s, Some(&hill)) {
                    let y = over_ground(&pot);
                    assert!(
                        (-0.05..=0.001).contains(&y),
                        "a pot {y:.2} m over the ground"
                    );
                    pots += 1;
                }
                let level = front_pots(&b, &s, None);
                in_the_air += level.iter().filter(|p| over_ground(p) > 0.2).count();
            }
        }
        assert!(pots > 100 && in_the_air > 10, "{pots} pots, {in_the_air}");
    }

    fn building(v: &Value) -> TownBuilding {
        let f = |k: &str| v[k].as_f64().unwrap();
        let kind = match v["kind"].as_str().unwrap() {
            "house" => BuildingKind::House,
            "cottage" => BuildingKind::Cottage,
            "inn" => BuildingKind::Inn,
            "smithy" => BuildingKind::Smithy,
            "bakery" => BuildingKind::Bakery,
            "workshop" => BuildingKind::Workshop,
            "temple" => BuildingKind::Temple,
            "hall" => BuildingKind::Hall,
            "stable" => BuildingKind::Stable,
            "mill" => BuildingKind::Mill,
            "farmhouse" => BuildingKind::Farmhouse,
            _ => BuildingKind::Barn,
        };
        let wall = match v["wall"].as_str().unwrap() {
            "timber" => WallKind::Timber,
            "stone" => WallKind::Stone,
            _ => WallKind::Plaster,
        };
        let cover = match v["cover"].as_str().unwrap() {
            "thatch" => RoofCover::Thatch,
            "tile" => RoofCover::Tile,
            "slate" => RoofCover::Slate,
            _ => RoofCover::Shingle,
        };
        let door = v["door"].as_array().unwrap();
        TownBuilding {
            id: v["id"].as_u64().unwrap() as usize,
            kind,
            trade: v["trade"].as_str().unwrap().into(),
            cx: f("cx"),
            cz: f("cz"),
            hu: f("hu"),
            hv: f("hv"),
            angle: f("angle"),
            vx: f("vx"),
            vz: f("vz"),
            poly: v["poly"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect(),
            floors: v["floors"].as_i64().unwrap(),
            floor_h: f("floorH"),
            wall,
            roof: if v["roof"] == "hip" {
                RoofKind::Hip
            } else {
                RoofKind::Gable
            },
            ridge_along_u: v["ridgeAlongU"].as_bool().unwrap(),
            cover,
            pitch: f("pitch"),
            floor_y: f("floorY"),
            floor_opening: None,
            ground_y: f("groundY"),
            door_ground_y: f("doorGroundY"),
            door_landing: v["doorLanding"].as_f64(),
            attached: v["attached"].as_bool().unwrap(),
            door: [
                door[0].as_f64().unwrap(),
                door[1].as_f64().unwrap(),
                door[2].as_f64().unwrap(),
            ],
            household: v["household"].as_i64().unwrap(),
            sanctuary: v
                .get("sanctuary")
                .filter(|s| s.is_object())
                .map(|s| Sanctuary {
                    cx: s["cx"].as_f64().unwrap(),
                    cz: s["cz"].as_f64().unwrap(),
                    r: s["r"].as_f64().unwrap(),
                    h: s["h"].as_f64().unwrap(),
                }),
            seed: v["seed"].as_u64().unwrap() as u32,
            form: BuildingForm::Framed,
            style: Default::default(),
        }
    }

    /// A coastal town plasters and roofs its houses its own way, opens some
    /// ground floors in arches and hangs balconies; every mesh is whole and
    /// the arches stay inside their wall.
    #[test]
    #[ignore = "full"]
    fn coastal_towns_build_arcades_and_balconies() {
        use crate::settlement::town::{plan_town, Culture, TownSite};
        let height = |x: f64, z: f64| 2.0 * (x / 45.0).sin() + 1.5 * (z / 60.0).cos();
        let mut site = TownSite::new(3, 0.0, 0.0, 3.0, &height);
        site.culture = Culture::coastal();
        let plan = plan_town(&site);
        let (mut arcades, mut balconies) = (0, 0);
        for b in &plan.buildings {
            if b.kind == BuildingKind::Temple || b.trade == "ruler" {
                continue;
            }
            assert!(b.style.no_jetty);
            if !matches!(b.cover, RoofCover::Thatch | RoofCover::Turf) {
                assert!(b.pitch <= 0.5 + 1e-9, "pitch {}", b.pitch);
            }
            let s = house_shape(b);
            if b.style.arcade {
                arcades += 1;
                let front = &s.storeys[0].walls[0];
                let len = 2.0 * b.hu;
                assert!(!front.opens.is_empty());
                assert!(front.opens.iter().any(|q| q.door));
                for q in &front.opens {
                    assert!(q.s0 > 0.0 && q.s1 < len && q.t1 < s.storeys[0].y1);
                }
            }
            balconies += s.balcony.is_some() as usize;
            let m = building_mesh_with(b, [b.cx, b.floor_y, b.cz], true, true);
            assert!(!m.index.is_empty());
            assert!(m.index.iter().all(|&i| (i as usize) < m.position.len()));
            assert!(m.position.iter().flatten().all(|v| v.is_finite()));
        }
        assert!(arcades >= 3, "only {arcades} arcades");
        assert!(balconies >= 3, "only {balconies} balconies");
    }

    /// A town with quarters of other peoples: buildings in a quarter build
    /// that people's way (dwarves in basalt with grilles, elves under copper
    /// with spires), the rest stay the town's own; every mesh is whole.
    #[test]
    #[ignore = "full"]
    fn quarters_build_their_peoples_way() {
        use crate::settlement::town::{plan_town, Culture, District, TownSite};
        let height = |x: f64, z: f64| 2.0 * (x / 45.0).sin() + 1.5 * (z / 60.0).cos();
        let mut site = TownSite::new(3, 0.0, 0.0, 3.0, &height);
        site.culture = Culture::coastal();
        site.districts = vec![
            District {
                culture: Culture::dwarf(),
                dir: 0.0,
                spread: 0.6,
                from: 0.3,
            },
            District {
                culture: Culture::elf(),
                dir: std::f64::consts::PI,
                spread: 0.6,
                from: 0.3,
            },
        ];
        let plan = plan_town(&site);
        let mut count = [0usize; 3];
        for b in &plan.buildings {
            count[b.style.people] += 1;
            let held = |i: usize| site.districts[i].holds(0.0, 0.0, plan.radius, b.cx, b.cz);
            match b.style.people {
                0 => assert!(
                    b.kind == BuildingKind::Temple || b.trade == "ruler" || !(held(0) || held(1))
                ),
                1 => {
                    assert!(held(0) && b.style.heavy && b.style.grilles);
                    assert!(b.floors <= 2 && b.cover == RoofCover::Slate);
                    let s = house_shape(b);
                    assert!(s.storeys.iter().all(|st| st.mat == BuildingMat::Basalt));
                }
                _ => {
                    assert!(held(1) && b.style.pointed && b.cover == RoofCover::Copper);
                    assert!(b.pitch >= 0.95 - 1e-9);
                }
            }
            let m = building_mesh_with(b, [b.cx, b.floor_y, b.cz], true, true);
            assert!(!m.index.is_empty());
            assert!(m.index.iter().all(|&i| (i as usize) < m.position.len()));
            assert!(m.position.iter().flatten().all(|v| v.is_finite()));
        }
        assert!(count[1] >= 3 && count[2] >= 3, "quarters {count:?}");
        assert!(count[0] > count[1] && count[0] > count[2]);
    }

    /// A heavy (orc, dwarf) door drawn open to be walked into keeps its stone
    /// frame but has no iron straps: they belong on the leaf, and floated
    /// as bars across the empty doorway (Grom-Vash's hall, 2026-12-12).
    #[test]
    fn open_heavy_door_has_no_straps_across_the_doorway() {
        let data: Value = serde_json::from_str(include_str!("testdata_meshes.json")).unwrap();
        let iron = |m: &BuildingMesh| m.mat.iter().filter(|k| **k == BuildingMat::Iron).count();
        let mut doors = 0;
        for case in data.as_array().unwrap() {
            let mut b = building(&case["b"]);
            let s = house_shape(&b);
            if b.kind == BuildingKind::Temple
                || !s.storeys[0]
                    .walls
                    .iter()
                    .any(|w| w.opens.iter().any(|q| q.door))
            {
                continue;
            }
            doors += 1;
            b.style.heavy = true;
            let shut = building_mesh_with(&b, [b.cx, 0.0, b.cz], true, false);
            let open = open_building_mesh(&b, [b.cx, 0.0, b.cz], true, false);
            // The straps go with the leaf.
            assert!(
                iron(&open) < iron(&shut),
                "open {} shut {}",
                iron(&open),
                iron(&shut)
            );
            break;
        }
        assert_eq!(doors, 1);
    }

    /// What closes the jetties and the TypeScript's houses do not have: the
    /// upper floor's underside in front, the whole floor over the back wall.
    fn closed_since(b: &TownBuilding, detail: bool) -> BuildingMesh {
        let s = house_shape(b);
        let l = &s.look;
        let mut o = Out {
            t: Frame {
                cx: b.cx,
                cz: b.cz,
                ux: b.angle.cos(),
                uz: b.angle.sin(),
                vx: b.vx,
                vz: b.vz,
                y: b.floor_y,
                o: [b.cx, 0.0, b.cz],
            },
            m: BuildingMesh::default(),
            dress: false,
            open: false,
        };
        for f in 1..s.storeys.len() {
            let (st, below) = (&s.storeys[f], &s.storeys[f - 1]);
            if st.front < below.front {
                underside(&mut o, b.hu, st.y0, [st.front, below.front], l);
            }
            jetty_floor(&mut o, st, below, [st.back, below.back], b.hu, l, detail);
        }
        o.m
    }

    /// The meshes match the TypeScript generator's: vertex and triangle
    /// counts and materials exactly, positions and uvs to rounding.
    #[test]
    #[ignore = "full"]
    fn meshes_match_typescript() {
        let data: Value = serde_json::from_str(include_str!("testdata_meshes.json")).unwrap();
        for case in data.as_array().unwrap() {
            let b = building(&case["b"]);
            if b.sanctuary.is_some() {
                continue; // no gap under the dome's cornice since
            }
            if crate::settlement::interior::widest_hearth(&b) > 2.0 {
                continue; // no window behind an inn's wide fireplace since
            }
            let detail = case["detail"].as_bool().unwrap();
            let m = building_mesh(&b, [b.cx, 0.0, b.cz], detail);
            let label = format!("{:?} {} detail {detail}", b.kind, b.id);
            let new = closed_since(&b, detail);
            assert_eq!(
                (m.position.len() - new.position.len()) as u64,
                case["verts"].as_u64().unwrap(),
                "{label} vertices"
            );
            assert_eq!(
                (m.triangle_count() - new.triangle_count()) as u64,
                case["tris"].as_u64().unwrap(),
                "{label} triangles"
            );
            let mut mats = [0u64; BUILDING_MAT_COUNT];
            for k in &m.mat {
                mats[*k as usize] += 1;
            }
            for k in &new.mat {
                mats[*k as usize] -= 1;
            }
            let want: Vec<u64> = case["mats"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap())
                .collect();
            // Materials added since (turf, brick) come after the ones the
            // TypeScript knows, and the ported meshes use none of them.
            assert_eq!(mats[..want.len()].to_vec(), want, "{label} materials");
            assert!(
                mats[want.len()..].iter().all(|&n| n == 0),
                "{label} materials"
            );
            let mut sum = [0f64; 4];
            for p in &m.position {
                for i in 0..3 {
                    sum[i] += p[i] as f64;
                }
            }
            for uv in &m.uv {
                sum[3] += (uv[0] + uv[1]) as f64;
            }
            for (p, uv) in new.position.iter().zip(&new.uv) {
                for i in 0..3 {
                    sum[i] -= p[i] as f64;
                }
                sum[3] -= (uv[0] + uv[1]) as f64;
            }
            // Storeys taller than real ones (a hall's) get game-sized doors
            // and windows ([`openings`]): only the counts are the TypeScript's.
            if b.floor_h > 2.9 && b.kind != BuildingKind::Temple {
                continue;
            }
            // Since the port some pieces moved a finger so that none is flush
            // with another (`flicker_tests`): a millimetre a corner on average.
            let slack = 0.05 + 0.001 * m.position.len() as f64;
            for i in 0..4 {
                let want = case["sum"][i].as_f64().unwrap();
                assert!(
                    (sum[i] - want).abs() < slack + want.abs() * 1e-5,
                    "{label} sum {i}: {} vs {want}",
                    sum[i]
                );
            }
        }
    }
}
