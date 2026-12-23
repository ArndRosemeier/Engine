//! The free ends of a row. A house in a row is planned with blind side walls,
//! since its neighbour stands against them. Where the row stops, or the house
//! next door is lower or stands back, that wall shows: here it gets windows
//! (some walled up again), corner stones, wall anchors and what grows at its
//! foot. All of it is on the outside: the rooms behind keep their blind wall,
//! so plans, colliders and interiors do not change.

use super::super::geom2::point_in_poly;
use super::super::town::{dist_to_poly, TownPlan};
use super::*;

/// How far apart (m) the wall is asked whether something stands before it.
const STEP: f64 = 0.25;
/// Nothing may stand this near before a wall that shows (m).
const REACH: f64 = 1.3;
/// Wall left bare on both sides of a window: room for its shutters.
const JAMB: f64 = 0.6;

/// What stands before the side walls of a house in a row: for every step
/// along its depth the height (over its floor) up to which it is hidden.
#[derive(Clone, Default)]
pub(crate) struct Ends {
    b0: f64,
    /// The right (+a) and the left (-a) side.
    hidden: [Vec<f64>; 2],
}

/// A window walled up: where it was, on which wall of which storey.
struct WalledUp {
    storey: usize,
    side: WallSide,
    hole: WallOpening,
}

/// The free ends as they are drawn: walled-up windows (the others are among
/// the shape's own openings).
#[derive(Default)]
pub(super) struct EndWindows(Vec<WalledUp>);

fn side_of(id: WallSide) -> Option<usize> {
    match id {
        WallSide::Right => Some(0),
        WallSide::Left => Some(1),
        _ => None,
    }
}

impl Ends {
    /// Looks along both sides of `b` for the other houses of its town.
    pub(crate) fn of(plan: &TownPlan, b: &TownBuilding) -> Self {
        let plain = b.form == BuildingForm::Framed
            && b.kind != BuildingKind::Temple
            && b.style.ruin.is_none();
        if !b.attached || !plain {
            return Self::default();
        }
        let near: Vec<&TownBuilding> = (plan.buildings.iter())
            .filter(|o| {
                o.id != b.id
                    && (o.cx - b.cx).hypot(o.cz - b.cz) < (b.hu + b.hv + o.hu + o.hv) + REACH + 2.0
            })
            .collect();
        let (uz, ux) = b.angle.sin_cos();
        let curve = b.crescent();
        // (Upper storeys jut out past the footprint.)
        let b0 = -b.hv - 1.5;
        let steps = ((2.0 * b.hv + 3.0) / STEP).ceil() as usize;
        let hidden = [1.0, -1.0].map(|side| {
            (0..=steps)
                .map(|i| {
                    let mut top = f64::NEG_INFINITY;
                    for out in [0.3, REACH] {
                        let a = side * (b.hu + out);
                        let v = curve.map(a, b0 + i as f64 * STEP);
                        let (x, z) = (b.cx + ux * a + b.vx * v, b.cz + uz * a + b.vz * v);
                        for o in &near {
                            if point_in_poly(&o.poly, x, z) || dist_to_poly(&o.poly, x, z) < 0.45 {
                                top = top.max(roof_top(o) - b.floor_y);
                            }
                        }
                    }
                    top
                })
                .collect()
        });
        Self { b0, hidden }
    }

    /// The stretches of a side wall (from `b_lo` to `b_hi` in depth) that
    /// show from `y` upwards, widest first.
    fn free(&self, side: usize, y: f64, b_lo: f64, b_hi: f64) -> Vec<V2> {
        let mut out: Vec<V2> = Vec::new();
        let mut from: Option<f64> = None;
        for (i, &top) in self.hidden[side].iter().enumerate() {
            let at = self.b0 + i as f64 * STEP;
            if at < b_lo || at > b_hi || top > y + 0.05 {
                if let Some(f) = from.take() {
                    out.push([f, (at - STEP).min(b_hi)]);
                }
                continue;
            }
            from.get_or_insert(if at - STEP < b_lo { b_lo } else { at });
        }
        if let Some(f) = from {
            out.push([f, b_hi]);
        }
        // (A step short of the wall's end: nothing hides the rest of it.)
        for r in &mut out {
            if b_hi - r[1] < STEP && !self.hides(side, b_hi, y) {
                r[1] = b_hi;
            }
        }
        out.retain(|r| r[1] - r[0] > 1.5);
        out.sort_by(|p, q| (q[1] - q[0]).total_cmp(&(p[1] - p[0])));
        out
    }

    fn hides(&self, side: usize, at: f64, y: f64) -> bool {
        let i = ((at - self.b0) / STEP).round().max(0.0) as usize;
        self.hidden[side].get(i).is_some_and(|&top| top > y + 0.05)
    }

    fn any(&self) -> bool {
        !self.hidden[0].is_empty()
    }

    /// The stretches (along the wall, from its first corner) of `w` that show.
    fn runs(&self, w: &HouseWall, y: f64) -> Vec<V2> {
        let Some(side) = side_of(w.id).filter(|_| self.any()) else {
            return Vec::new();
        };
        let (lo, hi) = (w.b0.min(w.b1), w.b0.max(w.b1));
        (self.free(side, y, lo, hi).into_iter())
            .map(|r| {
                // The right wall runs back from the street, the left one towards it.
                if w.b1 > w.b0 {
                    [r[0] - lo, r[1] - lo]
                } else {
                    [hi - r[1], hi - r[0]]
                }
            })
            .collect()
    }

    /// Puts windows into the walls that show, among the shape's openings.
    pub(super) fn open(&self, b: &TownBuilding, s: &mut HouseShape) -> EndWindows {
        let mut walled = Vec::new();
        if !self.any() {
            return EndWindows(walled);
        }
        // A stream of its own: no other roll of the house moves.
        let mut r = Rng::new(b.seed ^ 0xe4d5);
        let kind = match b.kind {
            BuildingKind::Barn => BuildingKind::Barn,
            _ => BuildingKind::House,
        };
        // Elves let in more light than others, orcs and dwarves less.
        let bay = s.look.bay
            * if b.style.pointed {
                1.0
            } else if b.style.heavy {
                1.5
            } else {
                1.2
            };
        for (f, st) in s.storeys.iter_mut().enumerate() {
            let h = st.y1 - st.y0;
            for w in &mut st.walls {
                let runs = self.runs(w, st.y0);
                if runs.is_empty() || !w.opens.is_empty() {
                    continue;
                }
                let len = (w.a1 - w.a0).hypot(w.b1 - w.b0);
                // No window where the hearth and its flue stand inside.
                let flue = s.chimney.and_then(|c| match (c.wall, w.id) {
                    (ChimneyWall::Right, WallSide::Right) => Some(c.b - st.front),
                    (ChimneyWall::Left, WallSide::Left) => Some(st.back - c.b),
                    _ => None,
                });
                for q in openings(len, h, bay, None, f == 0, kind, &mut r) {
                    let roll = r.float();
                    let shows = (runs.iter()).any(|p| q.s0 - JAMB > p[0] && q.s1 + JAMB < p[1]);
                    if !shows || flue.is_some_and(|c| q.s1 > c - 1.0 && q.s0 < c + 1.0) {
                        continue;
                    }
                    // Windows cost tax and warmth: every fourth or so is walled up again.
                    let wall_up = !st.timbered && !b.style.pointed && b.style.crest.is_none();
                    if wall_up && roll < 0.28 {
                        walled.push(WalledUp {
                            storey: f,
                            side: w.id,
                            hole: q,
                        });
                    } else {
                        w.opens.push(q);
                    }
                }
            }
        }
        EndWindows(walled)
    }

    /// Everything on the walls that show beside their windows.
    pub(super) fn dress(
        &self,
        o: &mut Out,
        b: &TownBuilding,
        s: &HouseShape,
        windows: &EndWindows,
        ground: Option<GroundAt>,
    ) {
        if !self.any() {
            return;
        }
        for (f, st) in s.storeys.iter().enumerate() {
            for w in &st.walls {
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
                let runs = self.runs(w, st.y0);
                let wall = End {
                    b,
                    st,
                    w,
                    run: &run,
                    len,
                    l: &s.look,
                    seed: b.seed ^ (w.id as u32 * 0x51) ^ (f as u32 * 0x1f7),
                };
                for free in &runs {
                    wall.dress(o, f, *free);
                }
                for q in &windows.0 {
                    if q.storey == f && q.side == w.id {
                        wall.walled_up(o, &q.hole);
                    }
                }
                if f == 0 {
                    for free in &runs {
                        wall.weeds(o, *free, ground);
                    }
                }
            }
        }
    }
}

/// The part of a side wall that shows where a row of houses stops: which
/// storey, which side, and from where to where along the wall ([m] from its
/// first corner, as [`HouseWall::opens`] counts).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FreeStretch {
    pub storey: usize,
    pub side: WallSide,
    pub from: f64,
    pub to: f64,
}

/// The stretches of an attached house's side walls that no neighbour hides,
/// for a game that lays its own front over the walls
/// ([`super::house_shape_in`] has the windows in them). Empty for a house
/// that stands alone.
pub fn free_stretches(plan: &TownPlan, b: &TownBuilding) -> Vec<FreeStretch> {
    let ends = Ends::of(plan, b);
    let mut out = Vec::new();
    for (storey, st) in house_shape(b).storeys.iter().enumerate() {
        for w in &st.walls {
            out.extend(ends.runs(w, st.y0).into_iter().map(|r| FreeStretch {
                storey,
                side: w.id,
                from: r[0],
                to: r[1],
            }));
        }
    }
    out
}

/// What breaks up the tall bare flanks of a temple under its high windows:
/// buttresses in two stages between them and at the corners, and a moulded
/// course from one to the next at the height of the sills.
pub(super) fn buttresses(o: &mut Out, b: &TownBuilding, s: &HouseShape) {
    let (st, l) = (&s.storeys[0], &s.look);
    let mat = if b.style.heavy {
        BuildingMat::Basalt
    } else {
        BuildingMat::Ashlar
    };
    // (A shade darker than the wall, or in flat light nobody sees them.)
    let stone = shade_rgb(l.stone, 0.86);
    for w in st.walls.iter().filter(|w| w.id != WallSide::Front) {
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
        let sill = w.opens.iter().map(|q| q.t0).fold(st.y1, f64::min) - 0.3;
        if w.opens.is_empty() || sill < 1.5 {
            continue;
        }
        // Between every two windows, and one short of each corner.
        let mut at = vec![0.42, len - 0.42];
        let pairs = w.opens.windows(2);
        at.extend(pairs.map(|q| (q[0].s1 + q[1].s0) / 2.0));
        at.sort_by(f64::total_cmp);
        at.dedup_by(|p, q| (*p - *q).abs() < 1.2);
        let (low, high) = (sill * 0.52, st.y1 - 0.75);
        for &c in &at {
            // (It starts under the plinth's top, which stands out 15 cm.)
            stage(
                o,
                &run,
                [c - 0.36, c + 0.36],
                [0.05, low],
                [0.34, 0.2],
                mat,
                stone,
            );
            stage(
                o,
                &run,
                [c - 0.28, c + 0.28],
                [low, high - 0.3],
                [0.2, 0.02],
                mat,
                stone,
            );
        }
        for p in at.windows(2) {
            let (s0, s1) = (p[0] + 0.27, p[1] - 0.27);
            frame_box(o, &run, s0, s1, sill - 0.1, sill, 0.09, mat, stone);
            frame_box(o, &run, s0, s1, sill, sill + 0.1, 0.16, mat, stone);
        }
    }
}

/// One stage of a buttress, `d[0]` deep, with a sloped head that runs back
/// to `d[1]`.
fn stage(o: &mut Out, w: &Run, s: V2, t: V2, d: V2, m: BuildingMat, c: Rgb) {
    let rise = 1.1 * (d[0] - d[1]).max(0.1);
    frame_box(o, w, s[0], s[1], t[0], t[1], d[0], m, c);
    // The head oversails the shaft a little and throws the rain off.
    let (l, r, out) = (s[0] - 0.03, s[1] + 0.03, d[0] + 0.04);
    frame_box(o, w, l, r, t[1], t[1] + 0.07, out, m, c);
    let (y0, y1) = (t[1] + 0.07, t[1] + 0.07 + rise);
    let slope = normalise([w.na * rise, out - d[1], w.nb * rise]);
    o.quad(
        [
            w.p(l, y0, out),
            w.p(r, y0, out),
            w.p(r, y1, d[1]),
            w.p(l, y1, d[1]),
        ],
        slope,
        [[l, 0.0], [r, 0.0], [r, rise * 1.4], [l, rise * 1.4]],
        m,
        c,
    );
    for (e, x) in [(-1.0, l), (1.0, r)] {
        let n = [w.da * e, 0.0, w.db * e];
        o.quad(
            [
                w.p(x, y0, 0.0),
                w.p(x, y0, out),
                w.p(x, y1, d[1]),
                w.p(x, y1, 0.0),
            ],
            n,
            [[0.0, y0], [out, y0], [d[1], y1], [0.0, y1]],
            m,
            c,
        );
    }
}

/// How high `b` reaches (world), its roof with it.
fn roof_top(b: &TownBuilding) -> f64 {
    let arcade = if b.style.arcade {
        (ARCADE_STOREY - b.floor_h).max(0.0)
    } else {
        0.0
    };
    // (Half the roof: over the eaves beside a gable the wall shows again.)
    b.floor_y + b.floors as f64 * b.floor_h + arcade + roof_rise(b, -b.hv, b.hv) * 0.5
}

/// One storey of a side wall that shows.
struct End<'a> {
    b: &'a TownBuilding,
    st: &'a HouseStorey,
    w: &'a HouseWall,
    run: &'a Run,
    len: f64,
    l: &'a Look,
    seed: u32,
}

impl End<'_> {
    /// Clear of every window (with its frame and shutters) by `room`.
    fn clear(&self, s: V2, t: V2, room: f64) -> bool {
        !self.w.opens.iter().any(|q| {
            s[1] > q.s0 - room
                && s[0] < q.s1 + room
                && t[1] > self.st.y0 + q.t0 - 0.35
                && t[0] < self.st.y0 + q.t1 + 0.35
        })
    }

    fn dress(&self, o: &mut Out, f: usize, free: V2) {
        let (b, st) = (self.b, self.st);
        if st.timbered || b.style.crest.is_some() || b.style.band.is_some() {
            return;
        }
        if b.style.pointed {
            self.pilasters(o, f, free);
            return;
        }
        self.corner_stones(o, free);
        if b.style.heavy {
            // A course of long dressed stones where the storeys meet.
            if free[0] < 0.01 && free[1] > self.len - 0.01 {
                let (t, c) = (st.y1 - 0.26, shade_rgb(self.l.stone, 1.3));
                let (s0, s1) = (0.6, self.len - 0.6);
                frame_box(
                    o,
                    self.run,
                    s0,
                    s1,
                    t,
                    t + 0.23,
                    0.05,
                    BuildingMat::Basalt,
                    c,
                );
            }
        } else if f > 0 {
            self.anchors(o, free);
        }
    }

    /// Long and short stones up the wall's own corners.
    fn corner_stones(&self, o: &mut Out, free: V2) {
        let (st, l) = (self.st, self.l);
        // Paler than a stone wall, or nobody would tell them from it.
        let (mat, pale) = if self.b.style.heavy {
            (BuildingMat::Basalt, 1.3)
        } else if st.mat == BuildingMat::Plaster {
            (BuildingMat::Ashlar, 1.0)
        } else {
            (BuildingMat::Ashlar, 1.14)
        };
        let n = ((st.y1 - st.y0) / 0.36).round().max(1.0);
        let tall = (st.y1 - st.y0) / n;
        for (e, at_corner) in [free[0] < 0.01, free[1] > self.len - 0.01]
            .into_iter()
            .enumerate()
        {
            if !at_corner {
                continue;
            }
            for k in 0..n as u32 {
                let r = |salt: u32| wobble(k * 2 + e as u32, self.seed ^ salt);
                let wide = if k % 2 == 0 { 0.52 } else { 0.31 } + 0.035 * r(0x71);
                let t0 = st.y0 + tall * k as f64 + 0.012;
                // (Never out past the plinth under it.)
                let proud = 0.034 + 0.006 * r(0x35);
                let s = if e == 0 {
                    [0.0, wide]
                } else {
                    [self.len - wide, self.len]
                };
                frame_box(
                    o,
                    self.run,
                    s[0],
                    s[1],
                    t0,
                    t0 + tall - 0.024,
                    proud,
                    mat,
                    shade_rgb(l.stone, pale + 0.09 * r(0x13)),
                );
            }
        }
    }

    /// Iron anchors where the floor's beams are tied through the wall: a
    /// split bar, its ends curled, on a square plate.
    fn anchors(&self, o: &mut Out, free: V2) {
        let y = self.st.y0 + 0.02;
        let from = [free[0] + 0.95, free[1] - 0.95];
        let n = ((from[1] - from[0]) / 2.3).floor().max(0.0) as usize + 1;
        if from[1] < from[0] {
            return;
        }
        let iron = [70, 64, 60];
        for i in 0..n {
            let s = (from[0] + from[1]) / 2.0
                + (i as f64 - (n - 1) as f64 / 2.0) * ((from[1] - from[0]) / n as f64);
            let mut bar = |p: V3, q: V3, r: f64| {
                o.tube(p, q, r, 5, 0.0, self.seed, BuildingMat::Iron, iron);
            };
            let at = |x: f64, t: f64, d: f64| self.run.p(s + x, y + t, d);
            bar(at(0.0, -0.3, 0.035), at(0.0, 0.3, 0.035), 0.022);
            for side in [-1.0, 1.0] {
                for up in [-1.0, 1.0] {
                    let turn = [
                        at(0.0, up * 0.17, 0.035),
                        at(side * 0.09, up * 0.27, 0.036),
                        at(side * 0.15, up * 0.24, 0.036),
                        at(side * 0.15, up * 0.17, 0.034),
                    ];
                    for p in turn.windows(2) {
                        bar(p[0], p[1], 0.015);
                    }
                }
            }
            frame_box(
                o,
                self.run,
                s - 0.06,
                s + 0.06,
                y - 0.06,
                y + 0.06,
                0.05,
                BuildingMat::Iron,
                iron,
            );
        }
    }

    /// Slender half columns between the windows, a moulded course over them.
    fn pilasters(&self, o: &mut Out, f: usize, free: V2) {
        let (st, l) = (self.st, self.l);
        let stone = shade_rgb(l.stone, 0.96);
        let mat = BuildingMat::Ashlar;
        let (lo, hi) = (free[0] + 0.02, free[1] - 0.02);
        // The course round the wall's head, in two steps.
        frame_box(
            o,
            self.run,
            lo,
            hi,
            st.y1 - 0.24,
            st.y1 - 0.12,
            0.05,
            mat,
            stone,
        );
        frame_box(
            o,
            self.run,
            lo,
            hi,
            st.y1 - 0.12,
            st.y1 - 0.02,
            0.085,
            mat,
            stone,
        );
        let head = st.y1 - 0.24;
        let foot = st.y0 + if f == 0 { 0.12 } else { 0.02 };
        let n = ((hi - lo) / 1.9).round().max(1.0) as usize;
        for i in 0..=n {
            let c = (lo + 0.17) + (hi - lo - 0.34) * i as f64 / n as f64;
            if !self.clear([c - 0.16, c + 0.16], [foot, head], 0.14) {
                continue;
            }
            frame_box(
                o,
                self.run,
                c - 0.15,
                c + 0.15,
                foot,
                foot + 0.2,
                0.09,
                mat,
                stone,
            );
            frame_box(
                o,
                self.run,
                c - 0.15,
                c + 0.15,
                head - 0.16,
                head - 0.01,
                0.08,
                mat,
                stone,
            );
            o.tube(
                self.run.p(c, foot + 0.19, 0.012),
                self.run.p(c, head - 0.15, 0.012),
                0.085,
                8,
                0.0,
                self.seed,
                mat,
                stone,
            );
        }
        // A blind arch in every bay without a window.
        for i in 0..n {
            let at = |k: usize| (lo + 0.17) + (hi - lo - 0.34) * k as f64 / n as f64;
            let (c, half) = ((at(i) + at(i + 1)) / 2.0, (at(i + 1) - at(i)) / 2.0 - 0.3);
            let half = half.min(0.55);
            if half < 0.25 || !self.clear([c - half, c + half], [foot, head], 0.2) {
                continue;
            }
            self.blind_arch(o, c, half, [foot + 0.45, head - 0.35], stone);
        }
    }

    /// A pointed arch laid on the wall: its mouldings, and in it a field
    /// in the people's paint, or of dressed stone.
    fn blind_arch(&self, o: &mut Out, c: f64, half: f64, t: V2, stone: Rgb) {
        let rr = half * 1.5;
        let turn = ((rr - half) / rr).acos();
        let rise = rr * turn.sin();
        let spring = t[1] - rise;
        if spring < t[0] + 0.3 {
            return;
        }
        let side = |e: f64| -> Vec<V2> {
            let mut p = vec![[c + e * half, t[0]]];
            p.extend((0..=6).map(|i| {
                let th = turn * i as f64 / 6.0;
                [c + e * (half - rr + rr * th.cos()), spring + rr * th.sin()]
            }));
            p
        };
        let (right, left) = (side(1.0), side(-1.0));
        // In a wall of rough stone the mason's own dressed stone. (Render in
        // the shutters' red glowed orange out of a dark wall.)
        let rough = matches!(
            self.st.mat,
            BuildingMat::Rubble | BuildingMat::Basalt | BuildingMat::Blockwork
        );
        let (fill, field) = if rough {
            (BuildingMat::Ashlar, shade_rgb(self.l.stone, 1.08))
        } else {
            let mix = |k| (self.l.paint[k] as u32 * 2 + self.l.wash[k] as u32 * 3) / 5;
            (BuildingMat::Plaster, [0, 1, 2].map(|k| mix(k) as u8))
        };
        for (p, q) in left.windows(2).zip(right.windows(2)) {
            let v = [p[0], q[0], q[1], p[1]];
            o.quad(
                v.map(|v| self.run.p(v[0], v[1], 0.012)),
                self.run.n(),
                v,
                fill,
                field,
            );
        }
        for rim in [&right, &left] {
            for p in rim.windows(2) {
                o.tube(
                    self.run.p(p[0][0], p[0][1], 0.03),
                    self.run.p(p[1][0], p[1][1], 0.03),
                    0.045,
                    6,
                    0.0,
                    self.seed,
                    BuildingMat::Ashlar,
                    stone,
                );
            }
        }
        frame_box(
            o,
            self.run,
            c - half - 0.1,
            c + half + 0.1,
            t[0] - 0.12,
            t[0],
            0.09,
            BuildingMat::Ashlar,
            stone,
        );
    }

    /// A window walled up long ago: its stone frame still stands, the stones
    /// in it are others than the wall's.
    fn walled_up(&self, o: &mut Out, q: &WallOpening) {
        let (t0, t1) = (self.st.y0 + q.t0, self.st.y0 + q.t1);
        let stone = shade_rgb(self.l.stone, 0.97);
        let frame = if self.b.style.heavy {
            BuildingMat::Basalt
        } else {
            BuildingMat::Ashlar
        };
        let fill = if self.st.mat == BuildingMat::Rubble {
            BuildingMat::Brick
        } else {
            BuildingMat::Rubble
        };
        let v = [[q.s0, t0], [q.s1, t0], [q.s1, t1], [q.s0, t1]];
        let tint = if fill == BuildingMat::Brick {
            [214, 196, 184]
        } else {
            shade_rgb(stone, 0.9)
        };
        o.quad(
            v.map(|v| self.run.p(v[0], v[1], 0.021)),
            self.run.n(),
            v,
            fill,
            tint,
        );
        let k = 0.13;
        for (s0, s1, a, b) in [
            (q.s0 - k, q.s0, t0, t1),
            (q.s1, q.s1 + k, t0, t1),
            (q.s0 - k - 0.06, q.s1 + k + 0.06, t1, t1 + 0.2),
            (q.s0 - k - 0.05, q.s1 + k + 0.05, t0 - 0.12, t0),
        ] {
            frame_box(o, self.run, s0, s1, a, b, 0.045, frame, stone);
        }
    }

    /// Weeds in tufts along the wall's foot, where nobody treads.
    fn weeds(&self, o: &mut Out, free: V2, ground: Option<GroundAt>) {
        let (b, Some(at)) = (self.b, ground) else {
            return;
        };
        if !self.l.flowers || b.style.bow_m > 0.0 {
            return;
        }
        let (uz, ux) = b.angle.sin_cos();
        let n = ((free[1] - free[0]) / 1.1) as u32;
        for k in 0..n {
            let r = |salt: u32| wobble(k, self.seed ^ salt);
            if r(0x81) < -0.1 {
                continue;
            }
            let s = free[0] + (free[1] - free[0]) * (k as f64 + 0.5 + 0.35 * r(0x83)) / n as f64;
            let p = self.run.p(s, 0.0, 0.17 + 0.05 * r(0x87));
            let y = at(
                b.cx + ux * p[0] + b.vx * p[2],
                b.cz + uz * p[0] + b.vz * p[2],
            ) - b.floor_y;
            greenery::weeds(
                o,
                self.run,
                [p[0], y - 0.03, p[2]],
                self.seed ^ k.wrapping_mul(977),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settlement::town::{plan_town, Culture, TownSite};

    /// The free end of a row gets windows, a wall with a neighbour against it
    /// none, and the rooms' own shape stays as it was planned.
    #[test]
    #[ignore = "full"]
    fn only_side_walls_that_show_get_windows() {
        let flat = |_: f64, _: f64| 0.0;
        let mut site = TownSite::new(3, 0.0, 0.0, 3.0, &flat);
        site.culture = Culture::human();
        let plan = plan_town(&site);
        let (mut shown, mut hidden) = (0, 0);
        for b in plan.buildings.iter().filter(|b| b.attached) {
            let (uz, ux) = b.angle.sin_cos();
            let inside = house_shape(b);
            let s = house_shape_in(&plan, b);
            for (st, plain) in s.storeys.iter().zip(&inside.storeys) {
                for (w, was) in st.walls.iter().zip(&plain.walls) {
                    let Some(side) = side_of(w.id) else {
                        assert_eq!(w.opens, was.opens);
                        continue;
                    };
                    assert!(was.opens.is_empty());
                    let a = [1.0, -1.0][side] * (b.hu + 0.5);
                    for q in &w.opens {
                        shown += 1;
                        let along = (q.s0 + q.s1) / 2.0 * (w.b1 - w.b0).signum();
                        let v = w.b0 + along;
                        let (x, z) = (b.cx + ux * a + b.vx * v, b.cz + uz * a + b.vz * v);
                        let before = (plan.buildings.iter()).find(|o| {
                            o.id != b.id
                                && point_in_poly(&o.poly, x, z)
                                && roof_top(o) > b.floor_y + st.y0 + 0.1
                        });
                        assert!(before.is_none(), "a window of {} looks at a wall", b.id);
                    }
                    hidden += w.opens.is_empty() as usize;
                }
            }
        }
        // What a game is told of the walls that show holds every such window.
        for b in plan.buildings.iter().filter(|b| b.attached) {
            let free = free_stretches(&plan, b);
            for (f, st) in house_shape_in(&plan, b).storeys.iter().enumerate() {
                for w in st.walls.iter().filter(|w| side_of(w.id).is_some()) {
                    for q in &w.opens {
                        assert!(free.iter().any(|s| {
                            (s.storey, s.side) == (f, w.id) && s.from < q.s0 && q.s1 < s.to
                        }));
                    }
                }
            }
        }
        assert!(
            shown > 60 && hidden > 5,
            "{shown} windows, {hidden} blind walls"
        );
    }
}
