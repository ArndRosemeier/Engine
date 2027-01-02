//! Which rooms the ship has and what stands in them: 24 decks, 720 m long.
//!
//! Two corridors run the whole length of every deck. Cabins with a window
//! lie outside them, holds and machine rooms between them, a crossing with
//! stairs every 60 m, and amidships a hall ten decks high.
use crate::kit::{lamplight, Kit, Sizes, AISLE, DOOR, HIGH, PANEL};
use engine::prelude::*;
use engine::rng::{hash2i, unit_of_u32, SplitMix64};

pub const DECKS: usize = 24;
pub const BAYS: usize = 120;
pub const BAY: f32 = 6.0;
pub const RISE: f32 = 3.6;
/// The middle of a corridor, off the middle of the ship.
pub const LANE: f32 = 13.0;
/// Half the width of what lies between the corridors.
const MID: f32 = LANE - AISLE;
const OUTER: f32 = 6.0;
const INNER: f32 = 10.5;
const HALL_DECKS: std::ops::Range<usize> = 7..17;
const HALL_BAYS: std::ops::Range<usize> = 46..76;
/// Bays of the hall in one room.
const HALL_ROOM: usize = 3;

pub const SIZES: Sizes = Sizes {
    rise: RISE,
    outer: OUTER,
    inner: INNER,
    hall: MID,
    hall_decks: HALL_DECKS.end - HALL_DECKS.start,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// A stretch of corridor on the left (-1) or right (1).
    Lane {
        side: i32,
    },
    Cabin {
        side: i32,
    },
    Hold {
        side: i32,
    },
    /// A crossing with the stairs to the next deck.
    Crossing,
    Hall {
        first: bool,
        last: bool,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct Unit {
    pub kind: Kind,
    pub deck: usize,
    pub bay: usize,
}

/// A door that slides, and the rooms on both sides of it.
#[derive(Clone, Copy, Debug)]
pub struct Door {
    pub doorway: usize,
    pub lane: usize,
    pub room: usize,
    /// The middle of its sill, and the turn of its leaf.
    pub at: Vec3,
    pub yaw: f32,
}

pub struct Ship {
    pub plan: InteriorPlan,
    pub units: Vec<Unit>,
    pub doors: Vec<Door>,
}

pub fn mid(bay: usize) -> f32 {
    (bay as f32 + 0.5 - BAYS as f32 * 0.5) * BAY
}

pub fn floor(deck: usize) -> f32 {
    deck as f32 * RISE
}

fn in_hall(deck: usize, bay: usize) -> bool {
    HALL_DECKS.contains(&deck) && HALL_BAYS.contains(&bay)
}

fn crossing(bay: usize) -> bool {
    bay % 10 == 5
}

/// The same answer each time for a bay of a deck: 0 to 1.
fn dice(what: u32, deck: usize, bay: usize, side: i32) -> f32 {
    unit_of_u32(hash2i(
        what * 97 + (side + 2) as u32,
        deck as i32,
        bay as i32,
    ))
}

/// Whether the door stands open for good.
pub fn stands_open(deck: usize, bay: usize, side: i32, hold: bool) -> bool {
    dice(if hold { 3 } else { 4 }, deck, bay, side) < 0.14
}

impl Ship {
    pub fn new() -> Self {
        let mut me = Self {
            plan: InteriorPlan::new(),
            units: Vec::new(),
            doors: Vec::new(),
        };
        let half_high = Vec3::Y * RISE * 0.5;
        // The corridors first: everything else opens onto them.
        let lane =
            |deck: usize, bay: usize, side: i32| (deck * BAYS + bay) * 2 + usize::from(side > 0);
        for deck in 0..DECKS {
            for bay in 0..BAYS {
                for side in [-1, 1] {
                    let at = Vec3::new(side as f32 * LANE, floor(deck), mid(bay));
                    let room = Room::new(at + half_high, (AISLE, RISE * 0.5, BAY * 0.5));
                    // Its light ends at its walls, not where the next
                    // stretch begins or where it opens onto the hall.
                    let past = if in_hall(deck, bay) { 14.0 } else { 0.0 };
                    let room = room.walled_past((past, 0.0, 9.0));
                    me.add(room, Kind::Lane { side }, deck, bay);
                    if bay > 0 {
                        let sill = at - Vec3::Z * BAY * 0.5;
                        let (a, b) = (lane(deck, bay - 1, side), lane(deck, bay, side));
                        let way = Doorway::rect(a, Some(b), sill, Vec3::Z, AISLE * 2.0, RISE);
                        me.plan.add_doorway(way);
                    }
                }
            }
        }
        for deck in 0..DECKS {
            for bay in 0..BAYS {
                let z = mid(bay);
                for side in [-1, 1] {
                    let s = side as f32;
                    // Out to the hull, with a window.
                    let x = LANE + AISLE;
                    let at = Vec3::new(s * (x + OUTER * 0.5), floor(deck), z);
                    let box_ = Room::new(at + half_high, (OUTER * 0.5, RISE * 0.5, BAY * 0.5));
                    let room = me.add(box_.walled(), Kind::Cabin { side }, deck, bay);
                    let pane = Vec3::new(s * (x + OUTER), floor(deck) + 0.95, z);
                    let view = Doorway::rect(room, None, pane, Vec3::X, 3.4, 1.3);
                    me.plan.add_doorway(view.window());
                    let open = stands_open(deck, bay, side, false);
                    let sill = Vec3::new(s * x, floor(deck), z - s * 1.5);
                    me.door(lane(deck, bay, side), room, sill, open);
                    if in_hall(deck, bay) || crossing(bay) {
                        continue;
                    }
                    // In towards the middle of the ship.
                    let at = Vec3::new(s * (MID - INNER * 0.5), floor(deck), z);
                    let box_ = Room::new(at + half_high, (INNER * 0.5, RISE * 0.5, BAY * 0.5));
                    let room = me.add(box_.walled(), Kind::Hold { side }, deck, bay);
                    let open = stands_open(deck, bay, side, true);
                    let sill = Vec3::new(s * MID, floor(deck), z + s * 1.5);
                    me.door(lane(deck, bay, side), room, sill, open);
                }
            }
        }
        for bay in (0..BAYS).filter(|b| crossing(*b)) {
            let mut below = None;
            for deck in 0..DECKS {
                if in_hall(deck, bay) {
                    below = None;
                    continue;
                }
                let at = Vec3::new(0.0, floor(deck), mid(bay));
                let box_ = Room::new(at + half_high, (MID, RISE * 0.5, BAY * 0.5));
                let room = me.add(box_.walled_past((3.0, 1.5, 0.0)), Kind::Crossing, deck, bay);
                for side in [-1, 1] {
                    let sill = at + Vec3::new(side as f32 * MID, 0.0, -1.5);
                    let to = lane(deck, bay, side);
                    me.plan
                        .add_doorway(Doorway::rect(room, Some(to), sill, Vec3::X, 2.4, 2.6));
                }
                if let Some(below) = below {
                    let hole = at + Vec3::new(0.0, 0.0, 1.5);
                    me.plan
                        .add_doorway(Doorway::level(below, Some(room), hole, 8.2, 2.5));
                }
                below = Some(room);
            }
        }
        // The hall, in lengths of three bays.
        let high = (HALL_DECKS.end - HALL_DECKS.start) as f32 * RISE;
        let mut before = None;
        for bay in HALL_BAYS.step_by(HALL_ROOM) {
            let z = mid(bay) + BAY * (HALL_ROOM - 1) as f32 * 0.5;
            let at = Vec3::new(0.0, floor(HALL_DECKS.start), z);
            let half = Vec3::new(MID, high * 0.5, BAY * HALL_ROOM as f32 * 0.5);
            let box_ = Room::new(at + Vec3::Y * half.y, half);
            let kind = Kind::Hall {
                first: bay == HALL_BAYS.start,
                last: bay + HALL_ROOM >= HALL_BAYS.end,
            };
            let room = me.add(
                box_.walled_past((3.6, 0.0, 30.0)),
                kind,
                HALL_DECKS.start,
                bay,
            );
            if let Some(before) = before {
                let sill = at - Vec3::Z * half.z;
                let way = Doorway::rect(before, Some(room), sill, Vec3::Z, MID * 2.0, high);
                me.plan.add_doorway(way);
            }
            before = Some(room);
            for deck in HALL_DECKS {
                for side in [-1, 1] {
                    for b in bay..bay + HALL_ROOM {
                        let sill = Vec3::new(side as f32 * MID, floor(deck), mid(b));
                        let to = lane(deck, b, side);
                        me.plan.add_doorway(Doorway::rect(
                            room,
                            Some(to),
                            sill,
                            Vec3::X,
                            BAY,
                            RISE,
                        ));
                    }
                }
            }
        }
        me
    }

    fn add(&mut self, room: Room, kind: Kind, deck: usize, bay: usize) -> usize {
        self.units.push(Unit { kind, deck, bay });
        self.plan.add_room(room)
    }

    fn door(&mut self, lane: usize, room: usize, at: Vec3, open: bool) {
        let way = Doorway::rect(lane, Some(room), at, Vec3::X, DOOR.0 * 2.0, DOOR.1);
        let doorway = self.plan.add_doorway(if open { way } else { way.shut() });
        if !open {
            let yaw = 0.0;
            self.doors.push(Door {
                doorway,
                lane,
                room,
                at,
                yaw,
            });
        }
    }
}

// ---- What is in a room. In metres from the middle of its box. ----

/// Plain boxes that stop one: middle and size.
fn stop(content: RoomContent, boxes: &[(Vec3, Vec3)]) -> EngineResult<RoomContent> {
    let mut all = Mesh::new();
    for (at, size) in boxes {
        all.add_box(*at, *size, Color::WHITE)?;
    }
    Ok(content.solid(all))
}

fn p(x: f32, y: f32, z: f32) -> Place {
    Place::new(x, y - RISE * 0.5, z)
}

fn lane(kit: &Kit, u: &Unit, side: i32, detail: RoomDetail) -> EngineResult<RoomContent> {
    let (deck, bay) = (u.deck, u.bay);
    let s = side as f32;
    let hall = in_hall(deck, bay);
    // The wall towards the middle of the ship is the left one on the right side.
    let inner = if side > 0 { 0.0 } else { 180.0 };
    let outer = 180.0 - inner;
    let mut c = RoomContent::default();
    if bay == 0 {
        c = kit.bulkhead.put(c, vec![p(0.0, 0.0, -PANEL)]);
    } else if bay == BAYS - 1 {
        c = kit
            .bulkhead
            .put(c, vec![p(0.0, 0.0, PANEL).with_yaw_deg(180.0)]);
    }
    if detail == RoomDetail::Far {
        let model = if hall { &kit.far_open } else { &kit.far_closed };
        return Ok(model.put(c, vec![p(0.0, 0.0, 0.0).with_yaw_deg(inner)]));
    }
    let both = vec![p(0.0, 0.0, -PANEL * 0.5), p(0.0, 0.0, PANEL * 0.5)];
    c = kit.deck.put(c, both.clone());
    c = kit.ceiling.put(c, both.clone());
    c = kit.rib.put(c, vec![p(0.0, 0.0, -PANEL), p(0.0, 0.0, 0.0)]);
    let wall = |what: u32| &kit.walls[(dice(what, deck, bay, side) * 3.0) as usize % 3];
    c = kit
        .door_wall
        .put(c, vec![p(0.0, 0.0, -s * 1.5).with_yaw_deg(outer)]);
    c = wall(11).put(c, vec![p(0.0, 0.0, s * 1.5).with_yaw_deg(outer)]);
    let (t, y) = (0.3, 1.5 - RISE * 0.5);
    let side_of = |x: f32, z: f32, long: f32| (Vec3::new(x, y, z), Vec3::new(t, HIGH, long));
    let far = s * (AISLE - t * 0.5);
    // A wall with the gap of a door in it, `z` the middle of the gap.
    let gap = |x: f32, z: f32, wide: f32| {
        let (a, b) = (z - wide - -3.0, 3.0 - z - wide);
        [side_of(x, -3.0 + a * 0.5, a), side_of(x, 3.0 - b * 0.5, b)]
    };
    let mut boxes = vec![(
        Vec3::new(0.0, -RISE * 0.5 - 0.1, 0.0),
        Vec3::new(AISLE * 2.0, 0.2, BAY),
    )];
    boxes.extend(gap(far, -s * 1.5, DOOR.0));
    if hall {
        let rails = both.iter().map(|q| q.with_yaw_deg(inner)).collect();
        c = kit.balcony.put(c, rails);
        let rail = Vec3::new(-s * AISLE, 0.6 - RISE * 0.5, 0.0);
        boxes.push((rail, Vec3::new(0.12, 1.2, BAY)));
        if dice(13, deck, bay, side) < 0.45 {
            let x = -s * (AISLE - 0.5);
            c = kit.trough.put(c, vec![p(x, 0.0, 1.4)]);
            let green = |k: usize| p(x, 0.55, 0.5 + k as f32 * 0.85).with_yaw_deg(k as f32 * 77.0);
            let plants = (0..3).map(|k| green(k).with_scale(0.24)).collect();
            c = c.place(
                kit.plants[usize::from(dice(14, deck, bay, side) < 0.5)],
                plants,
            );
            boxes.push((
                Vec3::new(x, 0.3 - RISE * 0.5, 1.4),
                Vec3::new(0.8, 0.6, 2.6),
            ));
        }
    } else if crossing(bay) {
        c = wall(12).put(c, vec![p(0.0, 0.0, 1.5).with_yaw_deg(inner)]);
        c = kit
            .passage
            .put(c, vec![p(0.0, 0.0, -1.5).with_yaw_deg(inner)]);
        boxes.extend(gap(-far, -1.5, 1.2));
    } else {
        c = kit
            .door_wall
            .put(c, vec![p(0.0, 0.0, s * 1.5).with_yaw_deg(inner)]);
        c = wall(12).put(c, vec![p(0.0, 0.0, -s * 1.5).with_yaw_deg(inner)]);
        boxes.extend(gap(-far, s * 1.5, DOOR.0));
    }
    if dice(15, deck, bay, side) < 0.22 {
        let what = (dice(16, deck, bay, side) * 3.0) as usize % 3;
        let x = s * (AISLE - 0.62);
        let mut stack = vec![p(x, 0.0, s * 2.1).with_yaw_deg(90.0)];
        if what != 1 {
            stack.push(p(x + 0.02, 0.74, s * 2.12).with_yaw_deg(86.0));
        }
        c = kit.crates[what].put(c, stack);
        boxes.push((
            Vec3::new(x, 0.7 - RISE * 0.5, s * 2.1),
            Vec3::new(0.85, 1.4, 1.15),
        ));
    }
    // Two lights, one over each stretch of wall.
    for z in [-1.5, 1.5] {
        let at = Vec3::new(if z > 0.0 { 1.0 } else { -1.0 }, 2.4 - RISE * 0.5, z);
        c = c.lamp(lamp(at, 0.85, 6.0));
    }
    stop(c, &boxes)
}

/// `SHIP_DECKS_SHADOWS=1`: the nearest lamps cast shadows.
fn lamp(at: impl Into<Vec3>, glow: f32, reach: f32) -> Lamp {
    let shadows = engine::env::flag("SHIP_DECKS_SHADOWS", false);
    Lamp::point(at, lamplight(), glow, reach).shadows(shadows)
}

/// Turns what is laid out from a door wall at x = 0 inwards into the room.
fn cabin(kit: &Kit, u: &Unit, side: i32, hold: bool) -> EngineResult<RoomContent> {
    let deep = if hold { INNER } else { OUTER };
    // +x of the layout runs out to the hull, or in towards the middle.
    let turn = (side > 0) != hold;
    let yaw = if turn { 0.0 } else { 180.0 };
    let put = |x: f32, y: f32, z: f32, a: f32| {
        let (x, z) = (x - deep * 0.5, z);
        let (x, z) = if turn { (x, z) } else { (-x, -z) };
        p(x, y, z).with_yaw_deg(yaw + a)
    };
    let at = |x: f32, y: f32, z: f32| {
        let q = put(x, y, z, 0.0);
        q.position
    };
    let mut c = RoomContent::default();
    let shell = if hold { &kit.inner } else { &kit.outer };
    c = shell.put(c, vec![put(0.0, 0.0, 0.0, 0.0)]);
    let mut boxes = vec![
        (at(deep * 0.5, -0.1, 0.0), Vec3::new(deep, 0.2, BAY)),
        (at(deep * 0.5, 1.5, -2.93), Vec3::new(deep, HIGH, 0.14)),
        (at(deep * 0.5, 1.5, 2.93), Vec3::new(deep, HIGH, 0.14)),
        (at(deep - 0.15, 1.5, 0.0), Vec3::new(0.3, HIGH, BAY)),
        (at(0.06, 1.5, -2.55), Vec3::new(0.12, HIGH, 0.9)),
        (at(0.06, 1.5, 1.05), Vec3::new(0.12, HIGH, 3.9)),
    ];
    let mut block = |x: f32, z: f32, sx: f32, sz: f32, high: f32| {
        boxes.push((at(x, high * 0.5, z), Vec3::new(sx, high, sz)));
    };
    let mut rng = SplitMix64::new(
        (u.deck * 1000 + u.bay * 4) as u64 + u64::from(hold) * 2 + (side > 0) as u64,
    );
    if !hold {
        // Two to a cabin: bunks, a desk under the window, things they own.
        c = kit.bunk.put(c, vec![put(2.1, 0.0, 2.84, 90.0)]);
        block(3.15, 2.4, 2.1, 0.95, 2.0);
        c = kit.desk.put(c, vec![put(5.66, 0.0, -0.2, 180.0)]);
        block(5.3, -0.95, 0.8, 1.5, 1.0);
        if rng.chance(0.6) {
            c = kit.trough.put(c, vec![put(3.4, 0.0, -2.4, 90.0)]);
            block(3.4, -2.4, 2.6, 0.8, 0.6);
            let plants = (0..3)
                .map(|k| put(2.6 + k as f32 * 0.8, 0.55, -2.4, k as f32 * 70.0).with_scale(0.24));
            c = c.place(kit.plants[rng.int(0, 1) as usize], plants.collect());
        } else {
            c = kit.crates[2].put(
                c,
                vec![put(3.0, 0.0, -2.45, 0.0), put(4.3, 0.0, -2.42, 4.0)],
            );
            block(3.65, -2.4, 2.5, 0.8, 0.75);
        }
    } else if rng.chance(0.3) {
        let places = [(3.4, -0.2), (6.4, -0.2), (9.0, 1.4)];
        c = kit.machine.put(
            c,
            places
                .iter()
                .map(|(x, z)| put(*x, 0.0, *z, rng.unit() * 360.0))
                .collect(),
        );
        places
            .iter()
            .for_each(|(x, z)| block(*x, *z, 1.6, 1.6, 2.2));
        c = kit.shelves.put(c, vec![put(5.6, 0.0, 2.86, 90.0)]);
        block(6.9, 2.5, 2.6, 0.6, 2.4);
    } else {
        // A store: shelves along the sides, crates in the middle.
        let back = [
            put(2.0, 0.0, 2.86, 90.0),
            put(4.8, 0.0, 2.86, 90.0),
            put(7.6, 0.0, 2.86, 90.0),
            put(7.2, 0.0, -2.86, -90.0),
        ];
        c = kit.shelves.put(c, back.to_vec());
        block(6.0, 2.55, 8.2, 0.6, 2.4);
        block(5.9, -2.55, 2.6, 0.6, 2.4);
        for (i, x) in [3.4, 5.2, 7.0, 8.8].into_iter().enumerate() {
            let what = rng.int(0, 2) as usize;
            let a = rng.range(-9.0, 9.0);
            let mut pile = vec![put(x, 0.0, 0.5, a)];
            if (i + what).is_multiple_of(2) {
                pile.push(put(x + 0.05, 0.74, 0.52, a + 5.0));
            }
            c = kit.crates[what].put(c, pile);
            block(x, 0.5, 1.2, 0.95, 1.4);
        }
    }
    for x in [deep * 0.27, deep * 0.73] {
        c = c.lamp(lamp(at(x, 2.7, 0.0), 1.9, 7.5));
    }
    stop(c, &boxes)
}

fn crossing_room(kit: &Kit, u: &Unit) -> EngineResult<RoomContent> {
    let up = u.deck + 1 < DECKS && !in_hall(u.deck + 1, u.bay);
    let down = u.deck > 0 && !in_hall(u.deck - 1, u.bay);
    let mut c = RoomContent::default();
    // A floor with the hole of the stairs from below in it.
    let (w, y) = (MID, -RISE * 0.5);
    let mut floor = vec![(
        Vec3::new(0.0, y - 0.1, -1.375),
        Vec3::new(w * 2.0, 0.2, 3.25),
    )];
    let ends = [(w - 4.1) * 0.5 + 4.1, -(w - 4.1) * 0.5 - 4.1];
    if down {
        floor.extend(ends.map(|x| (Vec3::new(x, y - 0.1, 1.5), Vec3::new(w - 4.1, 0.2, 2.5))));
    } else {
        floor.push((Vec3::new(0.0, y - 0.1, 1.5), Vec3::new(w * 2.0, 0.2, 2.5)));
    }
    floor.push((
        Vec3::new(0.0, y - 0.1, 2.875),
        Vec3::new(w * 2.0, 0.2, 0.25),
    ));
    let mut boxes = floor;
    for z in [-2.93, 2.93] {
        boxes.push((Vec3::new(0.0, 0.0, z), Vec3::new(w * 2.0, RISE, 0.14)));
    }
    for x in [-w, w] {
        boxes.push((Vec3::new(x, 0.0, 1.45), Vec3::new(0.2, RISE, 3.1)));
    }
    c = kit.crossing(down).put(c, vec![p(0.0, 0.0, 0.0)]);
    if up {
        c = kit.stairs.put(c, vec![p(0.0, 0.0, 1.5)]);
        // A slope under the steps, so nobody trips.
        let long = (8.0f32 * 8.0 + RISE * RISE).sqrt();
        let mut slope = Mesh::new();
        slope.add_box(
            Vec3::new(0.0, -0.1, 0.0),
            Vec3::new(long, 0.2, 2.2),
            Color::WHITE,
        )?;
        let tilt = Quat::from_rotation_z((RISE / 8.0).atan());
        let mut turned = Mesh::new();
        let built = slope.build();
        let ids = (built.positions.iter())
            .map(|q| turned.add_point(tilt * *q + Vec3::new(0.0, 0.0, 1.5)))
            .collect::<EngineResult<Vec<_>>>()?;
        for t in built.indices.chunks_exact(3) {
            turned.add_triangle(ids[t[0] as usize], ids[t[1] as usize], ids[t[2] as usize])?;
        }
        c = c.solid(turned);
    }
    for x in [-6.5, 0.0, 6.5] {
        c = c.lamp(lamp((x, 1.0, -1.2), 2.2, 8.5));
    }
    stop(c, &boxes)
}

fn hall(
    kit: &Kit,
    u: &Unit,
    first: bool,
    last: bool,
    detail: RoomDetail,
) -> EngineResult<RoomContent> {
    let high = SIZES.hall_decks as f32 * RISE;
    let low = -high * 0.5;
    let at = |x: f32, y: f32, z: f32| Place::new(x, low + y, z);
    let long = BAY * HALL_ROOM as f32;
    let bays: Vec<f32> = (0..HALL_ROOM)
        .map(|i| (i as f32 + 0.5) * BAY - long * 0.5)
        .collect();
    let mut c = RoomContent::default();
    c = kit
        .plaza
        .put(c, bays.iter().map(|z| at(0.0, 0.0, *z)).collect());
    c = kit
        .lid
        .put(c, bays.iter().map(|z| at(0.0, high - 0.3, *z)).collect());
    let feet = bays.iter().step_by(2).map(|z| z - BAY * 0.5);
    let pillars = feet.flat_map(|z| {
        [
            at(-MID + 0.1, 0.0, z),
            at(MID - 0.1, 0.0, z).with_yaw_deg(180.0),
        ]
    });
    c = kit.pillar.put(c, pillars.collect());
    let lights = [(-4.2, high - 9.5), (4.2, high - 9.5), (0.0, high - 9.0)];
    let hung = |z: f32| {
        lights
            .iter()
            .enumerate()
            .map(move |(i, l)| at(l.0, l.1, z + i as f32 * 2.0 - 2.0))
    };
    c = kit
        .hanging
        .put(c, bays.iter().step_by(2).flat_map(|z| hung(*z)).collect());
    if first {
        c = kit.end_wall.put(c, vec![at(0.0, 0.0, -long * 0.5 + 0.3)]);
    }
    if last {
        c = kit
            .end_wall
            .put(c, vec![at(0.0, 0.0, long * 0.5 - 0.3).with_yaw_deg(180.0)]);
    }
    let mut boxes = vec![(
        Vec3::new(0.0, low - 0.1, 0.0),
        Vec3::new(MID * 2.0, 0.2, long),
    )];
    // A garden in the middle, freight round it.
    let mut rng = SplitMix64::new(u.bay as u64 * 31 + 5);
    let mut plants = [Vec::new(), Vec::new(), Vec::new()];
    let beds = [(-1.6, 90.0), (1.6, 90.0)];
    let bed = at(0.0, 0.0, 0.0);
    c = kit.trough.put(
        c,
        beds.iter()
            .flat_map(|(z, a)| [-1.35, 1.35].map(|x| at(x, 0.0, *z).with_yaw_deg(*a)))
            .collect(),
    );
    boxes.push((bed.position + Vec3::Y * 0.3, Vec3::new(5.4, 0.6, 4.0)));
    for _ in 0..22 {
        let k = rng.int(0, 2) as usize;
        let z = if rng.chance(0.5) { -1.6 } else { 1.6 };
        let q = at(rng.range(-2.5, 2.5), 0.52, z + rng.range(-0.2, 0.2));
        let size = if k == 2 {
            rng.range(0.3, 0.5)
        } else {
            rng.range(0.3, 0.62)
        };
        plants[k].push(q.with_yaw_deg(rng.unit() * 360.0).with_scale(size));
    }
    for (id, places) in kit.plants.iter().zip(plants) {
        c = c.place(*id, places);
    }
    let mut piles = [Vec::new(), Vec::new(), Vec::new()];
    for _ in 0..9 {
        let side = if rng.chance(0.5) { -1.0 } else { 1.0 };
        let (x, z) = (side * rng.range(5.4, 8.4), rng.range(-7.5, 7.5));
        let a = rng.int(0, 1) as f32 * 90.0 + rng.range(-6.0, 6.0);
        let many = rng.int(1, 3);
        let k = rng.int(0, 2) as usize;
        for i in 0..many {
            piles[k].push(at(x, i as f32 * 0.74, z).with_yaw_deg(a + i as f32 * 4.0));
        }
        let size = Vec3::new(1.2, many as f32 * 0.74, 1.2);
        boxes.push((at(x, size.y * 0.5, z).position, size));
    }
    for (crates, places) in kit.crates.iter().zip(piles) {
        c = crates.put(c, places);
    }
    for (x, y, z, k, reach) in [
        (0.0, high - 10.5, -4.5, 30.0, 34.0),
        (0.0, high - 10.5, 4.5, 30.0, 34.0),
        (-5.5, 5.0, 0.0, 9.0, 15.0),
        (5.5, 5.0, 0.0, 9.0, 15.0),
    ] {
        c = c.lamp(lamp(at(x, y, z).position, k, reach));
    }
    if detail == RoomDetail::Far {
        return Ok(c);
    }
    stop(c, &boxes)
}

/// What the engine asks for, on its worker threads.
pub fn furnish(
    kit: &Kit,
    units: &[Unit],
    room: usize,
    detail: RoomDetail,
) -> EngineResult<RoomContent> {
    let u = &units[room];
    match u.kind {
        Kind::Lane { side } => lane(kit, u, side, detail),
        Kind::Cabin { side } => cabin(kit, u, side, false),
        Kind::Hold { side } => cabin(kit, u, side, true),
        Kind::Crossing => crossing_room(kit, u),
        Kind::Hall { first, last } => hall(kit, u, first, last, detail),
    }
}
