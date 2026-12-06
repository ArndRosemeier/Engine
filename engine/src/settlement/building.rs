//! A planned building's shape: its look (washes, timbers, paint), its storeys
//! (jettied out over the street), every window and door on every wall, and
//! the chimney. The mesh ([`super::building_mesh`]) draws it from outside; an
//! interior planner can furnish it from within, and both read this, so they
//! agree.

use super::rng::Rng;
use super::town::{BuildingKind, RoofKind, TownBuilding, WallKind};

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
}

/// How many [`BuildingMat`]s there are.
pub const BUILDING_MAT_COUNT: usize = 9;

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
    ];
}

/// An sRGB colour, 0..255.
pub type Rgb = [u8; 3];

/// Lime washes, ochres and pale earth colours for plaster.
pub(crate) const WASHES: [Rgb; 8] = [[244, 238, 224], [238, 228, 204], [232, 214, 178], [226, 206, 170], [236, 222, 212], [214, 222, 214], [240, 232, 214], [222, 196, 160]];
/// Old oak, from weathered silver-brown to almost black.
pub(crate) const TIMBERS: [Rgb; 5] = [[150, 120, 96], [110, 82, 62], [86, 62, 48], [66, 48, 38], [128, 104, 86]];
/// Painted shutters and doors.
pub(crate) const PAINTS: [Rgb; 6] = [[120, 150, 110], [150, 70, 54], [80, 104, 130], [176, 140, 74], [116, 92, 70], [96, 120, 96]];
pub(crate) const STONES: [Rgb; 4] = [[236, 228, 214], [222, 214, 200], [210, 204, 196], [232, 220, 196]];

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
    let shutters = r.range(0.2, 0.8);
    let jetty = if b.kind != BuildingKind::Temple && b.floors > 1 && b.wall != WallKind::Stone && r.chance(if b.attached { 0.7 } else { 0.4 }) { r.range(0.3, 0.5) } else { 0.0 };
    let bay = r.range(2.4, 3.1);
    let door_painted = Rng::new(b.seed ^ 0xd00e).chance(0.5);
    Look { wash, timber, paint, stone, shutters, jetty, bay, door: if door_painted { paint } else { timber }, door_painted }
}

/// The shape of `b` (see [`HouseShape`]). Pure and seeded.
pub fn house_shape(b: &TownBuilding) -> HouseShape {
    let mut r = Rng::new(b.seed);
    let look = look_of(b, &mut r);
    let (hu, hv) = (b.hu, b.hv);
    if b.kind == BuildingKind::Temple {
        // The hall: a low square of stone, small windows high up, a wide door at the front.
        let h = b.floor_h;
        let sides = [(hu, -hv, hu, hv, WallSide::Right), (hu, hv, -hu, hv, WallSide::Back), (-hu, hv, -hu, -hv, WallSide::Left), (-hu, -hv, hu, -hv, WallSide::Front)];
        let mut walls = Vec::new();
        for (a0, b0, a1, b1, id) in sides {
            let len = (a1 - a0).hypot(b1 - b0);
            let mut opens = Vec::new();
            if id != WallSide::Front {
                let mut s = 1.8;
                while s < len - 1.2 {
                    opens.push(WallOpening { s0: s - 0.35, s1: s + 0.35, t0: h - 2.1, t1: h - 1.3, door: false });
                    s += 2.6;
                }
            } else {
                opens.push(WallOpening { s0: len / 2.0 - 1.1, s1: len / 2.0 + 1.1, t0: 0.0, t1: 3.2, door: true });
            }
            walls.push(HouseWall { id, a0, b0, a1, b1, opens });
        }
        return HouseShape {
            look,
            storeys: vec![HouseStorey { y0: 0.0, y1: h, front: -hv, back: hv, mat: BuildingMat::Ashlar, tint: look.stone, timbered: false, walls }],
            top: h,
            front: -hv,
            back: hv,
            chimney: None,
        };
    }
    let wall_mat = if b.wall == WallKind::Stone {
        if r.chance(0.6) {
            BuildingMat::Rubble
        } else {
            BuildingMat::Ashlar
        }
    } else {
        BuildingMat::Plaster
    };
    let tint = if b.wall == WallKind::Stone { look.stone } else { look.wash };
    // The chimney first: no window where its breast stands against the wall inside.
    let chim = chimney_of(b, &mut r);
    let breast = match chim {
        Some(_) if matches!(b.kind, BuildingKind::Smithy | BuildingKind::Bakery) => 1.2,
        Some(_) => 0.9,
        None => 0.0,
    };
    let mut storeys = Vec::new();
    let (mut y, mut front, mut back) = (0.0, -hv, hv);
    for f in 0..b.floors {
        let h = b.floor_h;
        // A jetty: each upper storey stands out over the street (and on free-standing houses over the back too).
        if f > 0 && look.jetty > 0.0 {
            front -= look.jetty;
            if !b.attached {
                back += look.jetty * 0.6;
            }
        }
        let ground = f == 0;
        // A stone ground floor under plastered or timbered upper floors, now and then.
        let mat = if ground && b.wall != WallKind::Stone && b.floors > 1 && r.chance(0.3) { BuildingMat::Rubble } else { wall_mat };
        let sides = [(-hu, front, hu, front, WallSide::Front), (hu, front, hu, back, WallSide::Right), (hu, back, -hu, back, WallSide::Back), (-hu, back, -hu, front, WallSide::Left)];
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
            let door = if ground && id == WallSide::Front { Some(door_at(a0, a1, len)) } else { None };
            let mut opens = if blind { Vec::new() } else { openings(len, h, look.bay, door, ground, b.kind, &mut r) };
            if let Some(at) = at {
                opens.retain(|q| q.s1 < at - breast || q.s0 > at + breast);
            }
            walls.push(HouseWall { id, a0, b0, a1, b1, opens });
        }
        let timbered = b.wall == WallKind::Timber && mat == BuildingMat::Plaster;
        storeys.push(HouseStorey { y0: y, y1: y + h, front, back, mat, tint: if mat == BuildingMat::Plaster { tint } else { look.stone }, timbered, walls });
        y += h;
    }
    HouseShape { look, storeys, top: y, front, back, chimney: chim }
}

/// Where the hearth and its chimney go: over the forge or the oven at the back
/// of a smithy or bakery, else against a gable wall; the inn's on its left
/// wall, clear of the counter across the back.
fn chimney_of(b: &TownBuilding, r: &mut Rng) -> Option<HouseChimney> {
    if matches!(b.kind, BuildingKind::Stable | BuildingKind::Barn | BuildingKind::Temple) {
        return None;
    }
    let ha = (b.hu - WALL_THICK).max(1.6);
    let hb = (b.hv - WALL_THICK).max(1.6);
    if b.kind == BuildingKind::Smithy {
        let s = if r.chance(0.5) { -1.0 } else { 1.0 };
        return Some(HouseChimney { a: s * (ha - 1.0).min(1.2), b: hb - 0.6, wall: ChimneyWall::Back });
    }
    if b.kind == BuildingKind::Bakery {
        return Some(HouseChimney { a: 0.0, b: hb - 0.7, wall: ChimneyWall::Back });
    }
    if b.kind == BuildingKind::Inn {
        return Some(if b.ridge_along_u {
            HouseChimney { a: -(ha - 0.45), b: r.range(-0.5, 0.5), wall: ChimneyWall::Left }
        } else {
            HouseChimney { a: r.range(-0.5, 0.5), b: hb - 0.45, wall: ChimneyWall::Back }
        });
    }
    let side = if r.chance(0.5) { -1.0 } else { 1.0 };
    if b.ridge_along_u || hb < 2.2 {
        return Some(HouseChimney { a: side * (ha - 0.45), b: r.range(-0.3, 0.3), wall: if side < 0.0 { ChimneyWall::Left } else { ChimneyWall::Right } });
    }
    Some(HouseChimney { a: side * r.range(0.25, 0.5) * ha, b: hb - 0.45, wall: ChimneyWall::Back })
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
fn openings(len: f64, h: f64, bay: f64, door: Option<f64>, ground: bool, kind: BuildingKind, r: &mut Rng) -> Vec<WallOpening> {
    let mut out: Vec<WallOpening> = Vec::new();
    let shop = ground && matches!(kind, BuildingKind::Workshop | BuildingKind::Bakery | BuildingKind::Smithy | BuildingKind::Inn);
    if let Some(door) = door {
        // A barn's doors take a loaded wagon.
        let w = match kind {
            BuildingKind::Barn => 3.4,
            BuildingKind::Stable | BuildingKind::Smithy | BuildingKind::Mill => 1.9,
            BuildingKind::Inn => 1.3,
            _ => 1.05,
        };
        let top = match kind {
            BuildingKind::Barn => 3.4,
            BuildingKind::Stable => 2.5,
            _ => DOOR_TOP,
        };
        out.push(WallOpening { s0: door - w / 2.0, s1: door + w / 2.0, t0: 0.0, t1: (h - 0.3).min(top), door: true });
    }
    // Barns are dark inside: a few small vents high up, no windows.
    if kind == BuildingKind::Barn {
        for c in [len * 0.2, len * 0.8] {
            if door.is_none_or(|d| (c - d).abs() > 2.6) {
                out.push(WallOpening { s0: c - 0.3, s1: c + 0.3, t0: h - 1.2, t1: h - 0.7, door: false });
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
        if c - w / 2.0 < 0.45 || c + w / 2.0 > len - 0.45 {
            continue;
        }
        if out.iter().any(|q| q.door && c + w / 2.0 > q.s0 - 0.5 && c - w / 2.0 < q.s1 + 0.5) {
            continue;
        }
        if !shop && r.chance(0.12) {
            continue; // a blank bay now and then
        }
        out.push(WallOpening { s0: c - w / 2.0, s1: c + w / 2.0, t0, t1: (h - 0.3).min(t0 + hh), door: false });
    }
    out
}

/// How far the roof reaches out past the walls (m).
pub fn eave_of(b: &TownBuilding) -> f64 {
    if b.cover == super::town::RoofCover::Thatch {
        0.6
    } else {
        0.42
    }
}

/// The roof's rise over the walls' top (m) for the rectangle front..back.
pub fn roof_rise(b: &TownBuilding, front: f64, back: f64) -> f64 {
    (if b.ridge_along_u { (back - front) / 2.0 } else { b.hu }) * b.pitch
}

/// The roof's top surface over (a, b) of a house (m over its floor).
pub fn roof_at(b: &TownBuilding, s: &HouseShape, a: f64, bb: f64) -> f64 {
    let along_u = b.ridge_along_u;
    let mid = (s.front + s.back) / 2.0;
    let (p_half, q_half) = if along_u { (b.hu, (s.back - s.front) / 2.0) } else { ((s.back - s.front) / 2.0, b.hu) };
    let (p, q) = if along_u { (a, bb - mid) } else { (bb - mid, a) };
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
    let c = s.chimney?;
    let mut r = Rng::new(b.seed ^ 0xc41e);
    let half = 0.32;
    let y1 = s.top + roof_rise(b, s.front, s.back) + r.range(0.7, 1.2);
    let mut y0 = f64::INFINITY;
    for da in [-half, half] {
        for db in [-half, half] {
            y0 = y0.min(roof_at(b, s, c.a + da, c.b + db));
        }
    }
    Some(ChimneyStack { a: c.a, b: c.b, half, y0: y0 - 0.25, y1 })
}
