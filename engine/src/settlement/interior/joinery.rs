//! Stairs and balustrades as joinery: nosed treads between closed strings,
//! risers set back under them, a panelled spandrel, and on every open side a
//! handrail on turned balusters between square newels. A building left to
//! ruin (`wear` over 0) loses some balusters and its treads wear unevenly.
//! Drawing only: the stair's steps and the rails' boxes stay what
//! [`super::interior_solids`] gives, so walking is unchanged.

use super::{InteriorFixture, InteriorStair, InteriorStorey, DARK, TIMBER};
use crate::settlement::building::{beam, shade_rgb, wobble, BuildingMat, Out, Rgb, V3};

/// How far a tread's front overhangs the riser under it (m).
const NOSING: f64 = 0.035;
/// A tread's thickness (m).
const TREAD_T: f64 = 0.045;
/// A string's thickness and how far it stands over the line of the nosings.
const STRING_T: f64 = 0.06;
const STRING_OVER: f64 = 0.07;
/// A string's depth, measured upright.
const STRING_D: f64 = 0.36;
/// The handrail's height over the line of the nosings, and over a landing.
const RAIL_H: f64 = 0.9;
/// Gaps between balusters along a landing's rail (m).
const BALUSTER_GAP: f64 = 0.13;
const NEWEL: f64 = 0.06;

/// A stair's own frame: `x` up the flight from the first riser, `y` up from
/// its storey's floor, `side` -1..1 across it.
struct Flight<'a> {
    s: &'a InteriorStair,
    hw: f64,
}

impl Flight<'_> {
    fn at(&self, x: f64, y: f64, side: f64) -> V3 {
        let s = self.s;
        [
            s.a + s.da * x - s.db * side * self.hw,
            y,
            s.b + s.db * x + s.da * side * self.hw,
        ]
    }

    /// A box in the flight's frame (`s0..s1` across, in metres from the middle).
    #[allow(clippy::too_many_arguments)]
    fn slab(
        &self,
        o: &mut Out,
        (x0, x1): (f64, f64),
        (y0, y1): (f64, f64),
        (s0, s1): (f64, f64),
        m: BuildingMat,
        c: Rgb,
    ) {
        let p = self.at(x0, 0.0, s0 / self.hw);
        let q = self.at(x1, 0.0, s1 / self.hw);
        o.cube(
            p[0].min(q[0]),
            p[0].max(q[0]),
            y0,
            y1,
            p[2].min(q[2]),
            p[2].max(q[2]),
            m,
            c,
            false,
        );
    }

    /// The line of the nosings: the front edge of every tread's top.
    fn pitch_line(&self, x: f64) -> f64 {
        self.s.riser * (x / self.s.tread + 1.0)
    }

    fn run(&self) -> f64 {
        self.s.steps as f64 * self.s.tread
    }

    fn rise(&self) -> f64 {
        self.s.steps as f64 * self.s.riser
    }

    /// The outward normal of a side, in the building's frame.
    fn out(&self, side: f64) -> V3 {
        [-self.s.db * side, 0.0, self.s.da * side]
    }
}

/// Which sides of a flight stand free of the storey's walls (-1, then +1).
fn open_sides(f: &Flight, st: &InteriorStorey) -> [bool; 2] {
    [-1.0, 1.0].map(|side| {
        let edge = f.at(0.0, 0.0, side);
        let gap = if f.s.da != 0.0 {
            (edge[2] - st.b0).min(st.b1 - edge[2])
        } else {
            (edge[0] - st.a0).min(st.a1 - edge[0])
        };
        gap > 0.25
    })
}

/// A flight of stairs in joinery (see the module comment).
pub(super) fn draw_stair(
    o: &mut Out,
    s: &InteriorStair,
    st: &InteriorStorey,
    wear: f64,
    seed: u32,
) {
    let f = Flight { s, hw: s.w / 2.0 };
    let (run, rise) = (f.run(), f.rise());
    let inner = f.hw - STRING_T;
    let key = seed ^ ((s.a * 17.0) as i32 as u32).wrapping_mul(31) ^ (s.storey as u32 * 977);
    for i in 0..s.steps {
        let (x0, y0) = (i as f64 * s.tread, i as f64 * s.riser);
        let (x1, y1) = (x0 + s.tread, y0 + s.riser);
        // Each board weathered its own way; a forsaken house's more so.
        let tone =
            1.0 + 0.06 * wobble(i as u32, key) - wear * 0.12 * wobble(i as u32 + 40, key).abs();
        f.slab(
            o,
            (x0 - NOSING, x1),
            (y1 - TREAD_T, y1),
            (-inner, inner),
            BuildingMat::Oak,
            shade_rgb(TIMBER, tone),
        );
        // The riser, set back under the nosing.
        f.slab(
            o,
            (x0, x0 + 0.02),
            (y0, y1 - TREAD_T),
            (-inner, inner),
            BuildingMat::Oak,
            shade_rgb(DARK, 1.15),
        );
    }
    let panel = shade_rgb(TIMBER, 0.62);
    for side in [-1.0, 1.0] {
        let out = f.out(side);
        // The spandrel under the string: a stepped panel down to the floor.
        for i in 0..s.steps {
            let (x0, x1) = (i as f64 * s.tread, (i + 1) as f64 * s.tread);
            let top = f.pitch_line(x0) - STRING_D + STRING_OVER;
            if top <= 0.0 {
                continue;
            }
            let sw = side * (f.hw - 0.02);
            let from = wobble(i as u32 + 90, key) * 4.0;
            o.quad(
                [
                    f.at(x0, 0.0, sw / f.hw),
                    f.at(x1, 0.0, sw / f.hw),
                    f.at(x1, top + s.riser, sw / f.hw),
                    f.at(x0, top, sw / f.hw),
                ],
                out,
                // One upright board to a step.
                [
                    [from, 0.0],
                    [from, s.tread],
                    [from + top + s.riser, s.tread],
                    [from + top, 0.0],
                ],
                BuildingMat::Oak,
                shade_rgb(panel, 1.0 + 0.14 * wobble(i as u32 + 70, key)),
            );
        }
        string(o, &f, side);
    }
    // The back under the top step.
    o.quad(
        [
            f.at(run, 0.0, -1.0),
            f.at(run, 0.0, 1.0),
            f.at(run, rise - TREAD_T, 1.0),
            f.at(run, rise - TREAD_T, -1.0),
        ],
        [s.da, 0.0, s.db],
        [[-f.hw, 0.0], [f.hw, 0.0], [f.hw, rise], [-f.hw, rise]],
        BuildingMat::Oak,
        panel,
    );
    for (k, open) in open_sides(&f, st).into_iter().enumerate() {
        if open {
            stair_balustrade(o, &f, if k == 0 { -1.0 } else { 1.0 }, wear, key);
        }
    }
}

/// One closed string: a board along the flight that the treads are housed in.
fn string(o: &mut Out, f: &Flight, side: f64) {
    let (run, s0, s1) = (f.run(), side * (f.hw - STRING_T), side * f.hw);
    let top = |x: f64| f.pitch_line(x) + STRING_OVER;
    let bottom = |x: f64| (top(x) - STRING_D).max(0.0);
    // Where the string's foot leaves the floor.
    let lift = ((STRING_D - STRING_OVER - f.s.riser) * f.s.tread / f.s.riser).clamp(0.0, run);
    let xs = if lift > 1e-3 {
        vec![0.0, lift, run]
    } else {
        vec![0.0, run]
    };
    let c = shade_rgb(TIMBER, 0.8);
    let n_out = f.out(side);
    let n_in = f.out(-side);
    for w in xs.windows(2) {
        let (xa, xb) = (w[0], w[1]);
        for (sv, n) in [(s1, n_out), (s0, n_in)] {
            let k = sv / f.hw;
            o.quad(
                [
                    f.at(xa, bottom(xa), k),
                    f.at(xb, bottom(xb), k),
                    f.at(xb, top(xb), k),
                    f.at(xa, top(xa), k),
                ],
                n,
                [
                    [xa, bottom(xa)],
                    [xb, bottom(xb)],
                    [xb, top(xb)],
                    [xa, top(xa)],
                ],
                BuildingMat::Oak,
                c,
            );
        }
        // Its top edge and its soffit.
        let up = [
            -f.s.da * f.s.riser / f.s.tread,
            1.0,
            -f.s.db * f.s.riser / f.s.tread,
        ];
        o.quad(
            [
                f.at(xa, top(xa), s0 / f.hw),
                f.at(xb, top(xb), s0 / f.hw),
                f.at(xb, top(xb), s1 / f.hw),
                f.at(xa, top(xa), s1 / f.hw),
            ],
            up,
            [[xa, 0.0], [xb, 0.0], [xb, STRING_T], [xa, STRING_T]],
            BuildingMat::Oak,
            c,
        );
        if bottom(xa) > 0.0 || bottom(xb) > 0.0 {
            o.quad(
                [
                    f.at(xa, bottom(xa), s0 / f.hw),
                    f.at(xb, bottom(xb), s0 / f.hw),
                    f.at(xb, bottom(xb), s1 / f.hw),
                    f.at(xa, bottom(xa), s1 / f.hw),
                ],
                up.map(|v| -v),
                [[xa, 0.0], [xb, 0.0], [xb, STRING_T], [xa, STRING_T]],
                BuildingMat::Oak,
                shade_rgb(c, 0.7),
            );
        }
    }
}

/// A square newel post from `y0` to `y1` with a moulded cap.
fn newel(o: &mut Out, at: V3, y0: f64, y1: f64) {
    o.cube(
        at[0] - NEWEL,
        at[0] + NEWEL,
        y0,
        y1 + 0.02,
        at[2] - NEWEL,
        at[2] + NEWEL,
        BuildingMat::Oak,
        DARK,
        false,
    );
    let w = NEWEL + 0.02;
    o.cube(
        at[0] - w,
        at[0] + w,
        y1,
        y1 + 0.04,
        at[2] - w,
        at[2] + w,
        BuildingMat::Oak,
        DARK,
        false,
    );
    o.ball(
        [at[0], y1 + 0.09, at[2]],
        [0.055, 0.06, 0.055],
        4,
        BuildingMat::Oak,
        DARK,
    );
}

/// A turned baluster from `y0` to `y1` at (a, b): a vase on a square foot.
fn baluster(o: &mut Out, a: f64, b: f64, y0: f64, y1: f64) {
    let h = y1 - y0;
    if h <= 0.1 {
        return;
    }
    super::lathe(
        o,
        a,
        b,
        y0,
        &[
            (0.026, 0.0),
            (0.026, 0.06),
            (0.016, 0.09),
            (0.03, h * 0.3),
            (0.014, h * 0.62),
            (0.022, h * 0.8),
            (0.018, h - 0.03),
            (0.024, h),
        ],
        6,
        BuildingMat::Oak,
        TIMBER,
    );
}

/// The handrail on its balusters up one open side of a flight.
fn stair_balustrade(o: &mut Out, f: &Flight, side: f64, wear: f64, key: u32) {
    let s = f.s;
    let (run, rise) = (f.run(), f.rise());
    let k = side * (f.hw - STRING_T / 2.0) / f.hw;
    let foot = 0.07;
    let head = run - 0.07;
    let rail = |x: f64| f.pitch_line(x) + RAIL_H;
    let bottom = f.at(foot, 0.0, k);
    let top = f.at(head, 0.0, k);
    newel(o, bottom, 0.0, rail(foot) + 0.12);
    newel(
        o,
        top,
        (f.pitch_line(head) - STRING_D).max(0.0),
        rise + RAIL_H + 0.12,
    );
    let r0 = f.at(foot + NEWEL, rail(foot + NEWEL), k);
    let r1 = f.at(head - NEWEL, rail(head - NEWEL), k);
    beam(o, r0, r1, 0.034, DARK, BuildingMat::Oak);
    for i in 0..s.steps {
        for q in [0.25, 0.75] {
            let x = (i as f64 + q) * s.tread;
            if x < foot + NEWEL + 0.03 || x > head - NEWEL - 0.03 {
                continue;
            }
            // A forsaken house has lost some.
            if wobble(i as u32 * 2 + (q > 0.5) as u32, key ^ 0xba1) < -1.0 + wear * 0.6 {
                continue;
            }
            let p = f.at(x, 0.0, k);
            let y0 = f.pitch_line(x) + STRING_OVER;
            baluster(o, p[0], p[2], y0, rail(x) - 0.034);
        }
    }
}

/// A guard rail round a stair's hole: newels at the ends, a handrail and a
/// bottom rail, turned balusters between. `wear` takes some balusters away.
pub(super) fn landing_balustrade(o: &mut Out, f: &InteriorFixture, wear: f64, seed: u32) {
    let along = f.w > f.d;
    let len = if along { f.w } else { f.d };
    let at = |t: f64| -> V3 {
        if along {
            [f.a + t, 0.0, f.b]
        } else {
            [f.a, 0.0, f.b + t]
        }
    };
    let half = len / 2.0;
    for t in [-half + NEWEL, half - NEWEL] {
        // Where two rails meet at a corner their caps lie one over the other.
        newel(o, at(t), 0.0, f.h + if along { 0.0 } else { 0.015 });
    }
    let (rail_t, base_t) = (0.034, 0.03);
    let span = |o: &mut Out, y: f64, t: f64| {
        beam(
            o,
            [at(-half + NEWEL)[0], y, at(-half + NEWEL)[2]],
            [at(half - NEWEL)[0], y, at(half - NEWEL)[2]],
            t,
            DARK,
            BuildingMat::Oak,
        );
    };
    span(o, f.h - rail_t, rail_t);
    span(o, 0.06, base_t);
    let inner = len - 4.0 * NEWEL;
    let n = (inner / BALUSTER_GAP).floor().max(1.0) as usize;
    let key = seed ^ ((f.a * 13.0) as i32 as u32) ^ ((f.b * 7.0) as i32 as u32).wrapping_mul(131);
    for i in 0..n {
        if wobble(i as u32, key) < -1.0 + wear * 0.6 {
            continue;
        }
        let t = -half + 2.0 * NEWEL + inner * (i as f64 + 0.5) / n as f64;
        let p = at(t);
        baluster(o, p[0], p[2], 0.06 + base_t, f.h - 2.0 * rail_t);
    }
}
